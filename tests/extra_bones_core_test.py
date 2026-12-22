"""Plain-Python test of core/extra_bones.py (#82): chain shapes, names, mirroring and weights along a chain.

    python tests/extra_bones_core_test.py
"""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "addon"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _plainpath  # noqa: E402,F401  (mfb.core without Blender)
from mfb.core import extra_bones as E  # noqa: E402

results = []


def check(label, cond, detail=""):
    results.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{(' - ' + str(detail)) if detail != '' else ''}")


# --------------------------------------------------------------------------- names
check("bone names: <name>_01.. and a side suffix for a pair",
      E.bone_names("tail", 3) == ["tail_01", "tail_02", "tail_03"] and E.bone_names("ear", 2, "l") == ["ear_01_l",
                                                                                                        "ear_02_l"])
bad = [n for n in ("", "1tail", "my tail", "ear-l", "FACIAL_ear", "CTRL_x", "tail/1") if not E.name_problem(n)]
check("names a bone can't have, or that look like the face rig's, are refused", not bad, bad)
check("plain names are taken", not any(E.name_problem(n) for n in ("tail", "Ear", "horn_big", "ponytail2")))

# --------------------------------------------------------------------------- chains
p = E.chain_points((0, 0, 1), (0, 1, 0), 0.9, 6)
seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
check("a straight chain: count + 1 joints from the start along the direction, bones of equal length",
      p.shape == (7, 3) and np.allclose(p[0], (0, 0, 1)) and np.allclose(p[-1], (0, 0.9, 1))
      and np.allclose(seg, 0.15), p.round(3).tolist())
c = E.chain_points((0, 0, 0), (0, 1, 0), 1.0, 8, curl=90.0, towards=(0, 0, 1))
first, last = c[1] - c[0], c[-1] - c[-2]
angle = math.degrees(math.acos(np.clip(first @ last / np.linalg.norm(first) / np.linalg.norm(last), -1, 1)))
check("a curled chain bends toward its bend direction, by the curl less one step, keeping its length",
      c[-1][2] > 0.1 and abs(angle - 90 * 7 / 8) < 1e-6 and np.isclose(np.linalg.norm(np.diff(c, axis=0),
                                                                                       axis=1).sum(), 1.0),
      (round(angle, 3), c[-1].round(3).tolist()))
s = E.chain_points((0, 0, 0), (0, 0, 1), 1.0, 4, curl=45.0, towards=(0, 0, 1))
check("bending toward where it points: a straight chain", np.allclose(s[:, :2], 0) and np.isclose(s[-1][2], 1.0))
refused = []
for args in (((0, 0, 0), (0, 0, 0), 1.0, 2), ((0, 0, 0), (0, 0, 1), 0.0, 2), ((0, 0, 0), (0, 0, 1), 1.0, 0)):
    try:
        E.chain_points(*args)
        refused.append(args)
    except ValueError:
        pass
check("a zero direction, a length of zero or no bones are refused", not refused, refused)
m = E.mirror(p + (0.2, 0, 0))
check("mirror: X flipped, the rest kept", np.allclose(m[:, 0], -0.2) and np.allclose(m[:, 1:], p[:, 1:]))
for key, pr in E.PRESETS.items():
    pts = E.chain_points(pr.offset, pr.direction, pr.length, pr.count, pr.curl, pr.towards)
    ok = len(pts) == pr.count + 1 and not E.name_problem(pr.name)
    check(f"preset {pr.label}: a chain of {pr.count} that the names take", ok)

# --------------------------------------------------------------------------- weights
chain = E.chain_points((0, 0, 0), (0, 1, 0), 1.0, 4)            # bone middles at y = 0.125, 0.375, ...
ys = np.array([-0.2, 0.0, 0.125, 0.25, 0.375, 0.875, 1.0, 1.3])
pts = np.stack([np.full_like(ys, 0.03), ys, np.zeros_like(ys)], 1)
w = E.chain_weights(pts, chain)
check("weights: one column for the parent and one per bone, every row adding up to 1",
      w.shape == (8, 5) and np.allclose(w.sum(1), 1.0))
check("before the start the parent takes it all; at a bone's middle that bone; past the last middle the last bone",
      w[0, 0] == 1 and w[2, 1] == 1 and w[4, 2] == 1 and w[5, 4] == 1 and w[6, 4] == 1 and w[7, 4] == 1,
      w.round(3).tolist())
check("between two middles the weight fades from one bone to the next",
      np.allclose(w[3, 1:3], (0.5, 0.5)) and np.isclose(w[1, 0], 1.0))
rigid = E.chain_weights(pts + (0, 0.01, 0), chain, blend=0.0)
check("blend 0: each point wholly on one bone", np.all(np.isclose(rigid.max(1), 1.0)), rigid.round(3).tolist())
bent = E.chain_points((0, 0, 0), (0, 1, 0), 1.0, 4, curl=120.0, towards=(0, 0, 1))
around = bent[1:-1] + (0.0, 0.0, 0.02)
wb = E.chain_weights(around, bent)
check("on a curled chain, a point at a joint shares it between the bones on each side of it",
      all(wb[i, i + 1] > 0.2 and wb[i, i + 2] > 0.2 for i in range(3)), wb.round(3).tolist())

print(f"\n{sum(results)}/{len(results)} passed")
sys.exit(0 if all(results) else 1)
