"""Run GIGA's scripts/generate_data_parallel.py with one write to grasps.csv per scene.

The official script opens, appends to and closes grasps.csv for every grasp. This wrapper replaces
vgn.io.append_csv: the rows of a scene are buffered and appended in one write when the scene id
changes, and at exit. The rows are formatted by the same code and written in the same order. If
the process is killed, the rows of its last scene are lost, and clean_balance_data.py deletes the
.npz file of that scene because no row refers to it.

Usage: the arguments of scripts/generate_data_parallel.py. Run from the GIGA code folder with
GIGA's src/ on PYTHONPATH, as the gen stage of run.sh does.
"""

import atexit
import runpy
import sys

import vgn.io as io

_buf = {"path": None, "scene": None, "rows": []}


def _flush():
    if _buf["rows"]:
        with _buf["path"].open("a") as f:
            f.write("".join(_buf["rows"]))
        _buf["rows"] = []


def append_csv(path, *args):
    if path.name != "grasps.csv":  # not a grasp row: behave exactly like the original
        return _original(path, *args)
    if args[0] != _buf["scene"] or path != _buf["path"]:
        _flush()
        _buf["path"], _buf["scene"] = path, args[0]
    _buf["rows"].append(",".join([str(arg) for arg in args]) + "\n")
    return None


_original = io.append_csv
io.append_csv = append_csv
atexit.register(_flush)

sys.argv = ["scripts/generate_data_parallel.py", *sys.argv[1:]]
runpy.run_path("scripts/generate_data_parallel.py", run_name="__main__")
