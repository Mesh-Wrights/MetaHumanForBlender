"""Test of the Clothing Correctives maths (core/correctives.py), no Blender and no DNA file needed.

python tests/correctives_core_test.py
"""
import sys
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _plainpath  # noqa: E402,F401  (mfb.core without Blender)
from mfb.core import correctives as C  # noqa: E402

results = []


def check(label, cond, detail=""):
    results.append(bool(cond))
    text = str(detail)
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{' - ' + text if text else ''}")


def turn_z(deg, at=(0, 0, 0)):
    a = np.radians(deg)
    m = np.eye(4)
    m[:2, :2] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
    t = np.eye(4)
    t[:3, 3] = at
    back = np.eye(4)
    back[:3, 3] = -np.asarray(at, float)
    return t @ m @ back


try:
    rng = np.random.default_rng(3)
    rest = rng.random((6, 3))
    bones = np.stack([np.eye(4), turn_z(90, (1, 0, 0))])
    # vertex 0: bone 0 only; 1: bone 1 only; 2: half and half (unnormalized 0.2 + 0.2); 3: no weight; 4, 5: mixes
    triples = [(0, 0, 1.0), (1, 1, 1.0), (2, 0, 0.2), (2, 1, 0.2), (4, 0, 0.3), (4, 1, 0.7), (5, 1, 2.0), (5, 0, 0.0)]
    v, b, w = zip(*triples)
    m = C.skin_matrices(6, v, b, w, bones)
    posed = C.deform(rest, m)
    check("a vertex on one bone follows it", np.allclose(posed[1], (bones[1] @ [*rest[1], 1])[:3]))
    check("weights are normalized per vertex", np.allclose(m[2], 0.5 * bones[0] + 0.5 * bones[1]))
    check("a vertex with no weight stays put", np.allclose(posed[3], rest[3]))
    check("a weight of 0 counts for nothing", np.allclose(m[5], bones[1]))

    moves = rng.normal(size=(6, 3)) * 0.01
    back = C.to_rest(m, moves)
    check("moves taken back to rest give the same moves posed",
          np.allclose(np.einsum("nij,nj->ni", m[:, :3, :3], back), moves))
    collapsed = np.zeros((1, 4, 4))
    check("a collapsed matrix keeps the move as it is", np.allclose(C.to_rest(collapsed, moves[:1]), moves[:1]))

    # the round trip: a key that plays at weight 0.5 in the pose puts the posed points where the fix wanted them
    target = posed + moves
    key = C.corrective(np.zeros_like(rest), back, 0.5)
    check("the key at the pose's weight gives the sculpted shape",
          np.allclose(C.deform(rest + 0.5 * key, m), target))
    key2 = C.corrective(key, C.to_rest(m, moves), 0.5)
    check("sculpting more adds to the key", np.allclose(C.deform(rest + 0.5 * key2, m), target + moves))
    tiny = moves.copy()
    tiny[0] = 1e-9
    check("points barely moved stay exact", np.all(C.corrective(np.zeros_like(rest), tiny, 1.0)[0] == 0.0))
    try:
        C.corrective(np.zeros_like(rest), back, 0.05)
        check("a pose barely on is refused", False)
    except ValueError:
        check("a pose barely on is refused", True)

    weights = {"default": 1.0, "lowerarm_l_in_90": 0.7, "lowerarm_l_in_75": 0.3, "calf_l_back_90": 0.005}
    check("the strongest poses, the rest pose left out",
          C.strongest(weights) == [("lowerarm_l_in_90", 0.7), ("lowerarm_l_in_75", 0.3)], C.strongest(weights))
except Exception:
    traceback.print_exc()
    results.append(False)
print(f"RESULT {sum(results)}/{len(results)} passed")
sys.exit(0 if results and all(results) else 1)
