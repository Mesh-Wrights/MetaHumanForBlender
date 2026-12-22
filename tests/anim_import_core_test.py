"""Test of the Animation Round Trip maths (core/anim_import.py), no Blender and no DNA file needed.

python tests/anim_import_core_test.py <out folder>
"""
import json
import math
import sys
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _plainpath  # noqa: E402,F401  (mfb.core without Blender)
from mfb.core import anim_import as A  # noqa: E402

out = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parent / "out" / "anim_import")
out.mkdir(parents=True, exist_ok=True)
results = []


def check(label, cond, detail=""):
    results.append(bool(cond))
    text = str(detail)
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{' - ' + text if text else ''}")


def rot(axis, deg):
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    i, j = [(1, 2), (2, 0), (0, 1)][axis]
    m = np.eye(3)
    m[i, i], m[i, j], m[j, i], m[j, j] = c, -s, s, c
    return m


def mat(r=np.eye(3), t=(0, 0, 0)):
    m = np.eye(4)
    m[:3, :3] = r
    m[:3, 3] = t
    return m


def refused(data):
    p = out / "bad.json"
    p.write_text(json.dumps(data) if not isinstance(data, str) else data)
    try:
        A.load_face_curves(p)
        return False
    except ValueError:
        return True


try:
    p = out / "curves.json"
    p.write_text(json.dumps({"format": A.FORMAT, "version": 1, "fps": 30, "times": [0, 0.5, 1.0],
                             "curves": {"CTRL_expressions_jawOpen": [0, 1, 0]}}))
    fps, times, curves = A.load_face_curves(p)
    check("a face curves file is read", fps == 30 and times == [0, 0.5, 1.0] and list(curves) == ["CTRL_expressions_jawOpen"])
    check("files that can't be used are refused", all(refused(d) for d in (
        "not json", [], {"format": "other", "times": [0], "curves": {"a": [0]}}, {"times": [], "curves": {"a": []}},
        {"times": [0, 0], "curves": {"a": [0, 1]}}, {"times": [0, 1], "curves": {"a": [0]}},
        {"times": [0], "curves": {}}, {"version": 2, "times": [0], "curves": {"a": [0]}})))
    f = A.on_frames(times, curves["CTRL_expressions_jawOpen"], 24)
    check("samples go on the scene's frames, linear in between (24 fps from 0.5 s steps)",
          len(f) == 25 and np.isclose(f[12], 1.0) and np.isclose(f[6], 0.5) and f[-1] == 0.0, f[:13].round(3))
    check("the same frame rate keeps the samples", np.allclose(A.on_frames([0, 1 / 30, 2 / 30], [1, 2, 3], 30), [1, 2, 3]))

    rng = np.random.default_rng(5)
    pts = rng.normal(size=(30, 3))
    r = rot(0, 90) @ rot(2, 30)
    s, rr, t = A.similarity(pts, 0.01 * pts @ r.T + [1, 2, 3])
    check("the fit finds scale, turn and move (cm Y-up to m Z-up)",
          np.isclose(s, 0.01) and np.allclose(rr, r) and np.allclose(t, [1, 2, 3]), f"scale {s:.4f}")
    fit = A.similarity_matrix(s, rr, t)

    # a bone that points another way in the file than in the rig, turned 40 degrees about the file's x axis
    src_rest = mat(rot(1, 90), (10, 0, 0))                # the file's bone: its own axes
    src_pose = mat(rot(0, 40) @ rot(1, 90), (10, 0, 0))
    dst_rest = mat(rot(2, -20) @ np.diag([1, 1, 1]), (fit @ [10, 0, 0, 1])[:3])   # the rig's bone, other axes
    got = A.carry(src_rest, src_pose, dst_rest, fit)
    want_turn = r @ rot(0, 40) @ r.T
    check("a bone takes the file's turn, seen in the rig's space, from its own rest (its axes don't matter)",
          np.allclose(got[:3, :3], want_turn @ dst_rest[:3, :3]) and np.allclose(got[:3, 3], dst_rest[:3, 3]))
    check("at rest a bone stays at rest", np.allclose(A.carry(src_rest, src_rest, dst_rest, fit), dst_rest))

    parent_rest, child_rest = mat(rot(2, 10), (0, 0, 1)), mat(rot(2, 10) @ rot(0, 5), (0, 1, 1))
    lb = mat(rot(1, 25), (0, 0.1, 0))
    parent_pose = mat(rot(0, 30), (0.2, 0, 1)) @ np.linalg.inv(parent_rest) @ parent_rest
    child_pose = parent_pose @ np.linalg.inv(parent_rest) @ child_rest @ lb
    check("a bone's basis from its pose and its parent's", np.allclose(A.basis(child_rest, child_pose, parent_rest,
                                                                              parent_pose), lb))
    check("a root's basis", np.allclose(A.basis(parent_rest, parent_rest @ lb), lb))
    q = A.quat(rot(2, 90))
    check("a turn as a quaternion (w, x, y, z)", np.allclose(q, [math.cos(math.pi / 4), 0, 0, math.sin(math.pi / 4)]))
    qs = A.continuous([[1, 0, 0, 0], [-0.99, 0, 0, -0.141], [0.98, 0, 0, 0.2]])
    check("quaternions stay on one side, frame to frame", all(np.dot(qs[i], qs[i - 1]) > 0 for i in (1, 2)))
except Exception:
    traceback.print_exc()
    results.append(False)
print(f"RESULT {sum(results)}/{len(results)} passed")
sys.exit(0 if results and all(results) else 1)
