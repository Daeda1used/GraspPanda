"""PRISM-Test top-1 accuracy of GraspMolmo.

Implements the rule stated in https://github.com/abhaybd/GraspMolmo/issues/4. For a view of a scene
(view_id and scene_id of a row), the grasp candidates are the groups obs_<i> of the view, and the
ground-truth grasp is the obs_id of the row. The prediction is the candidate whose grasp_point_px
is nearest to the predicted point.

Per row of PRISM test.csv: the image is view_<v>/rgb and the task is the task of the row. The
released GraspMolmo inference code (graspmolmo.inference.grasp_predictor.GraspMolmo.pred_points,
with its prompt, generation config and point parser) gives a pixel point. The prediction is the
obs_<i> of that view whose grasp_point_px is nearest (Euclidean distance in pixels). The row is
correct if the prediction is the obs_id of the row.

Cases that the rule does not specify: an output without a parsable point counts as incorrect, and
distance ties go to the lowest obs index. The weights are loaded in bfloat16 (stored as float32) on
one GPU and generation runs under torch.autocast(bfloat16), as in the Molmo model card. One change
to the released class: a batch dimension is added to the processor outputs (.unsqueeze(0), as in
the allenai/GraspMolmo model card).

Row order: one fixed random permutation of all test.csv row indices (numpy
default_rng(SEED).permutation). Each prefix is a uniform random sample of the rows, and the value
over all rows does not depend on the order. Results are keyed by row id, one JSON line per row in
<out>/predictions.jsonl. Rows already there are skipped, so a run can stop at any row and resume.
PRISM_MAX_ROWS=<n> scores the next n unscored rows of the permutation and exits. 0 scores all rows.
The HDF5 file of a scene is read from its tar archive by offset. An index of the archives is built
once into <out>/tar_index.json, and nothing is extracted.

<out>/result.json: while the run is partial, the longest fully scored prefix of the permutation with
its top-1 accuracy in percent and a 95 % interval (normal approximation with finite-population
correction). After the last row, the top-1 accuracy over all rows.

LocalGraspMolmo._pred adapts GraspMolmo._pred of graspmolmo/inference/grasp_predictor.py in
https://github.com/abhaybd/GraspMolmo (MIT License, Copyright (c) 2025 Abhay Deshpande).

Usage: python prism_test_eval.py <code-dir> <weights-dir> <prism-dir> <out-dir>
"""

import csv
import io
import json
import os
import sys
import tarfile
import time
from collections import defaultdict

import h5py
import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForCausalLM, AutoProcessor, GenerationConfig

sys.path.insert(0, sys.argv[1])
from graspmolmo.inference.grasp_predictor import GraspMolmo  # released inference class

code, wdir, prism, out = sys.argv[1:5]
MAX_ROWS = int(os.environ.get("PRISM_MAX_ROWS", "0"))  # chunk size; 0 = all rows
SEED = 20261130  # fixed row order


class LocalGraspMolmo(GraspMolmo):
    """The released class with the local snapshot loaded in bfloat16 on one GPU. The released
    __init__ loads the Hub id with torch_dtype='auto', the stored float32 (about 32 GB)."""

    def __init__(self, path):
        self.model_name = path
        # prompt and generation config as released
        self.prompt_pfx = "Point to the grasp that would accomplish the following task: "
        self.processor = AutoProcessor.from_pretrained(
            path, torch_dtype=torch.bfloat16, trust_remote_code=True
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            path, torch_dtype=torch.bfloat16, device_map={"": 0}, trust_remote_code=True
        )
        self.gen_cfg = GenerationConfig(max_new_tokens=256, stop_strings="<|endoftext|>")

    def _pred(self, image, task, verbosity=0):
        """The released _pred with a batch dimension added to the processor outputs
        (.unsqueeze(0), as in the allenai/GraspMolmo model card). generate_from_batch takes batched
        tensors."""
        inputs = self.processor.process(
            text=f"{self.prompt_pfx}{task}", images=[image], return_tensors="pt"
        )
        inputs = {k: v.to(self.model.device).unsqueeze(0) for k, v in inputs.items()}  # model card
        output = self.model.generate_from_batch(
            inputs, self.gen_cfg, tokenizer=self.processor.tokenizer
        )
        generated_tokens = output[0, inputs["input_ids"].size(1) :]
        generated_text = self.processor.tokenizer.decode(generated_tokens, skip_special_tokens=True)
        if verbosity >= 1:
            print("Output:", generated_text)
        return generated_text


def tar_index():
    """{scene member name: [tar file, data offset, size]} for the PRISM-test tars, built once."""
    p = os.path.join(out, "tar_index.json")
    if os.path.exists(p):
        with open(p) as f:
            return json.load(f)
    idx = {}
    tars = sorted(f for f in os.listdir(os.path.join(prism, "PRISM-test")) if f.endswith(".tar"))
    for tname in tars:
        with tarfile.open(os.path.join(prism, "PRISM-test", tname)) as tf:
            for m in tf:
                if m.isfile():
                    idx[m.name] = [tname, m.offset_data, m.size]
    with open(p + ".tmp", "w") as f:
        json.dump(idx, f)
    os.replace(p + ".tmp", p)
    return idx


def summarise(rows, order, pred_path):
    with open(pred_path) as f:
        recs = [json.loads(line) for line in f]
    by_row = {}
    for rec in recs:
        by_row.setdefault(rec["row"], []).append(rec)
    dup = sum(len(v) - 1 for v in by_row.values())
    k = 0
    while k < len(order) and int(order[k]) in by_row:
        k += 1
    pre = [by_row[int(i)][0] for i in order[:k]]
    n = len(rows)
    res = {
        "seed": SEED,
        "scored_rows": len(by_row),
        "duplicate_lines": dup,
        "of": n,
        "prefix_rows": k,
    }
    if k:
        c = sum(x["correct"] for x in pre)
        p = c / k
        fpc = (n - k) / (n - 1) if n > 1 else 0.0
        res.update(
            {
                "prefix_correct": c,
                "prefix_top1_pct": 100.0 * p,
                "prefix_ci95_pm": 100.0 * 1.96 * np.sqrt(p * (1 - p) / k * fpc),
                "prefix_no_point": sum(x["choice"] is None for x in pre),
                "prefix_chance_pct_expected": 100.0
                * float(np.mean([1.0 / x["n_candidates"] for x in pre])),
            }
        )
    res["complete"] = k == n
    if k == n:
        res.update(
            {
                "correct": res["prefix_correct"],
                "top1_pct": res["prefix_top1_pct"],
                "no_point": res["prefix_no_point"],
                "chance_pct_expected": res["prefix_chance_pct_expected"],
            }
        )
    with open(os.path.join(out, "result.json"), "w") as f:
        json.dump(res, f, indent=1)
    print("RESULT", json.dumps(res), flush=True)


def main():
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(prism, "test.csv")) as f:
        rows = list(csv.DictReader(f))
    order = np.random.default_rng(SEED).permutation(len(rows))
    pred_path = os.path.join(out, "predictions.jsonl")
    done = set()
    if os.path.exists(pred_path):
        with open(pred_path) as f:
            for line in f:
                done.add(json.loads(line)["row"])
    todo = [int(i) for i in order if int(i) not in done]
    if MAX_ROWS:
        todo = todo[:MAX_ROWS]
    print(
        f"{len(rows)} rows, {len(done)} already scored, {len(todo)} to score now "
        f"(row order seed {SEED})",
        flush=True,
    )
    if todo:
        idx = tar_index()
        t_load = time.time()
        gm = LocalGraspMolmo(wdir)
        print(f"model loaded in {time.time() - t_load:.0f} s", flush=True)
        # read each scene once per chunk: group this chunk's rows by scene, in tar / offset order
        groups = defaultdict(list)
        for i in todo:
            groups[rows[i]["scene_path"]].append(i)
        t0, n_new = time.time(), 0
        with open(pred_path, "a") as fout:
            for scene in sorted(groups, key=lambda sp: (idx[sp][0], idx[sp][1])):
                tname, off, size = idx[scene]
                with open(os.path.join(prism, "PRISM-test", tname), "rb") as f:
                    f.seek(off)
                    h5 = h5py.File(io.BytesIO(f.read(size)), "r")
                for i in groups[scene]:
                    row = rows[i]
                    view = h5[row["view_id"]]
                    image = Image.fromarray(view["rgb"][:])
                    cands = sorted(
                        (k for k in view if k.startswith("obs_")), key=lambda k: int(k[4:])
                    )
                    pts = np.stack([view[k]["grasp_point_px"][:] for k in cands])
                    # bfloat16 as in the Molmo model card
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        pt = gm.pred_points(image, row["task"])
                    if pt is None:
                        choice = None
                    else:
                        d = np.linalg.norm(pts - np.asarray(pt)[None], axis=1)
                        # argmin returns the first of equal minima
                        choice = cands[int(np.argmin(d))]
                    rec = {
                        "row": i,
                        "scene_id": row["scene_id"],
                        "view_id": row["view_id"],
                        "obs_id": row["obs_id"],
                        "n_candidates": len(cands),
                        "pred_point": None if pt is None else [float(x) for x in pt],
                        "choice": choice,
                        "correct": choice == row["obs_id"],
                    }
                    fout.write(json.dumps(rec) + "\n")
                    fout.flush()
                    done.add(i)
                    n_new += 1
                    if n_new % 100 == 0:
                        rate = (time.time() - t0) / n_new
                        print(f"{len(done)}/{len(rows)} rows, {rate:.2f} s/row", flush=True)
        elapsed = time.time() - t0
        rate = elapsed / n_new
        print(
            f"timing: {n_new} new rows in {elapsed:.0f} s after loading, {rate:.2f} s/row",
            flush=True,
        )
    summarise(rows, order, pred_path)


if __name__ == "__main__":
    main()
