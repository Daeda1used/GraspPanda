# Copyright (c) 2023, NVIDIA CORPORATION. All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto. Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.
#
# Author: Wentao Yuan
#
# This file is a derivative work of NVlabs/M2T2 (commit be2e5f6) and is distributed under the
# NVIDIA License in LICENSE-NVIDIA (this folder), including its Section 3.3 limitation to
# non-commercial use. The Apache-2.0 license of the rest of this repository does not apply to
# this file.
#
# Writes M2T2 grasps on GraspNet-1Billion in the graspnetAPI layout
# (<dump>/scene_XXXX/<camera>/FFFF.npy, (G, 17) arrays in the camera frame). Each frame runs
# through the steps of demo.py: load_rgb_xyz (depth to world points, crop to the scene bounds,
# near-table points flattened, inputs centered), then the loop of load_and_predict (num_runs
# forward passes on 16384 sampled points). The inputs are the GraspNet-1Billion RGB-D images,
# their intrinsics, and the camera pose cam0_wrt_table @ camera_poses[view] (table frame:
# table at z = 0, z up, the world frame of M2T2).
#
# Gripper conversion (M2T2 / Contact-GraspNet Panda frame -> graspnetAPI):
#   M2T2 pose columns: x = closing direction, z = approach, origin at the hand base. The
#   contacts lie at gripper_depth = 0.1034 m along the approach (build_6d_grasp).
#   graspnetAPI: x = approach, y = closing, z = x cross y. The closing line (dexnet center) is
#   at translation + depth * approach. The closing line is placed at the contact level of M2T2
#   with depth = 0.02 m: translation = base + (0.1034 - 0.02) * approach, height = 0.02 m,
#   score = M2T2 grasp confidence.
#   Width: in graspnetAPI, the width is the jaw opening before the gripper closes. The 'offset'
#   of M2T2 is the distance between the two contacts. <dump> holds the Panda aperture, 0.08 m,
#   as width. <dump>_offsetwidth holds the predicted offset as width.
#
# The loading and inference steps adapt load_rgb_xyz (m2t2/dataset.py) and load_and_predict
# (demo.py) of NVlabs/M2T2.
import os
import time

import hydra
import numpy as np
import torch
from m2t2.dataset import collate
from m2t2.dataset_utils import depth_to_xyz, normalize_rgb, sample_points
from m2t2.m2t2 import M2T2
from m2t2.train_utils import to_cpu, to_gpu
from PIL import Image

GRIPPER_DEPTH = 0.1034
GN_DEPTH = 0.02
PANDA_APERTURE = 0.08


def load_g1b_frame(root, scene, camera, frame, cfg, bounds):
    d = f"{root}/scenes/scene_{scene:04d}/{camera}"
    K = np.load(f"{d}/camK.npy")
    cam_pose = np.load(f"{d}/cam0_wrt_table.npy") @ np.load(f"{d}/camera_poses.npy")[frame]
    rgb = normalize_rgb(Image.open(f"{d}/rgb/{frame:04d}.png")).permute(1, 2, 0)
    depth = np.array(Image.open(f"{d}/depth/{frame:04d}.png")).astype(np.float32) / 1000.0
    seg = torch.from_numpy(np.array(Image.open(f"{d}/label/{frame:04d}.png")).astype(np.int64))
    xyz = torch.from_numpy(depth_to_xyz(depth, K)).float()
    xyz, rgb, seg = xyz[depth > 0], rgb[depth > 0], seg[depth > 0]
    cam_pose_t = torch.from_numpy(cam_pose).float()
    xyz_world = xyz @ cam_pose_t[:3, :3].T + cam_pose_t[:3, 3]
    within = (
        (xyz_world[:, 0] > bounds[0])
        & (xyz_world[:, 0] < bounds[3])
        & (xyz_world[:, 1] > bounds[1])
        & (xyz_world[:, 1] < bounds[4])
        & (xyz_world[:, 2] > bounds[2])
        & (xyz_world[:, 2] < bounds[5])
    )
    xyz_world, rgb, seg = xyz_world[within], rgb[within], seg[within]
    xyz_world[np.abs(xyz_world[:, 2]) < cfg.eval.surface_range, 2] = 0
    xyz = xyz_world  # world_coord: True
    data = {
        "inputs": torch.cat([xyz - xyz.mean(dim=0), rgb], dim=1),
        "points": xyz,
        "seg": seg,
        "cam_pose": cam_pose_t,
        "object_inputs": torch.rand(1024, 6),
        "ee_pose": torch.eye(4),
        "bottom_center": torch.zeros(3),
        "object_center": torch.zeros(3),
        "task": "pick",
    }
    return data, cam_pose


def to_graspnet(grasps_world, conf, cam_pose):
    if len(grasps_world) == 0:
        return np.zeros((0, 17), dtype=np.float32)
    g = np.linalg.inv(cam_pose)[None] @ grasps_world  # world -> camera frame
    closing, approach = g[:, :3, 0], g[:, :3, 2]
    binormal = np.cross(approach, closing)
    R = np.stack([approach, closing, binormal], axis=-1)  # columns: x, y, z of graspnetAPI
    t = g[:, :3, 3] + (GRIPPER_DEPTH - GN_DEPTH) * approach
    n = len(g)
    out = np.zeros((n, 17), dtype=np.float32)
    out[:, 0] = conf
    out[:, 2] = 0.02
    out[:, 3] = GN_DEPTH
    out[:, 4:13] = R.reshape(n, 9)
    out[:, 13:16] = t
    out[:, 16] = -1
    return out


@hydra.main(config_path=".", config_name="config", version_base="1.3")
def main(cfg):
    root = os.environ["G1B_ROOT"]
    camera = os.environ.get("G1B_CAMERA", "realsense")
    dump = os.environ["G1B_DUMP"]
    scene_l, scene_r = (
        int(os.environ.get("G1B_SCENE_L", 100)),
        int(os.environ.get("G1B_SCENE_R", 190)),
    )
    bounds = [
        float(x) for x in os.environ.get("G1B_BOUNDS", "-0.6,-0.7,-0.05,0.6,0.5,0.5").split(",")
    ]
    torch.manual_seed(0)
    np.random.seed(0)
    model = M2T2.from_config(cfg.m2t2)
    ckpt = torch.load(cfg.eval.checkpoint)
    model.load_state_dict(ckpt["model"])
    model = model.cuda().eval()
    t0, done = time.time(), 0
    for scene in range(scene_l, scene_r):
        for frame in range(256):
            path = f"{dump}/scene_{scene:04d}/{camera}/{frame:04d}.npy"
            if os.path.exists(path):
                continue
            data, cam_pose = load_g1b_frame(root, scene, camera, frame, cfg, bounds)
            grasps, conf, widths = predict_with_widths(model, data, cfg)
            arr = to_graspnet(grasps, conf, cam_pose)
            arr[:, 1] = PANDA_APERTURE
            os.makedirs(os.path.dirname(path), exist_ok=True)
            np.save(path, arr)
            arr[:, 1] = widths
            alt = path.replace(dump, dump + "_offsetwidth", 1)
            os.makedirs(os.path.dirname(alt), exist_ok=True)
            np.save(alt, arr)
            done += 1
            if done % 64 == 0:
                print(
                    f"scene {scene} frame {frame} done {done} {(time.time() - t0) / done:.3f} s/frame "
                    f"grasps {len(arr)} peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB",
                    flush=True,
                )


def predict_with_widths(model, data, cfg):
    # The opening width is the 'offset' of build_6d_grasp, computed from the pose and the
    # contact point: base = contact + closing * w / 2 - 0.1034 * approach.
    inputs, xyz, seg = data["inputs"], data["points"], data["seg"]
    obj_inputs = data["object_inputs"]
    grasps, conf, contacts = [], [], []
    for _ in range(cfg.eval.num_runs):
        pt_idx = sample_points(xyz, cfg.data.num_points)
        data["inputs"] = inputs[pt_idx]
        data["points"] = xyz[pt_idx]
        data["seg"] = seg[pt_idx]
        pt_idx = sample_points(obj_inputs, cfg.data.num_object_points)
        data["object_inputs"] = obj_inputs[pt_idx]
        data_batch = collate([data])
        to_gpu(data_batch)
        with torch.no_grad():
            out = model.infer(data_batch, cfg.eval)
        to_cpu(out)
        grasps.extend(out["grasps"][0])
        conf.extend(out["grasp_confidence"][0])
        contacts.extend(out["grasp_contacts"][0])
    data["inputs"], data["points"], data["seg"] = inputs, xyz, seg
    data["object_inputs"] = obj_inputs
    if len(grasps) == 0:
        return np.zeros((0, 4, 4)), np.zeros(0), np.zeros(0)
    g = torch.cat(grasps).double().numpy()
    c = torch.cat(contacts).double().numpy()
    base, closing, approach = g[:, :3, 3], g[:, :3, 0], g[:, :3, 2]
    widths = 2 * ((base + GRIPPER_DEPTH * approach - c) * closing).sum(-1)
    return g, torch.cat(conf).double().numpy(), widths


if __name__ == "__main__":
    main()
