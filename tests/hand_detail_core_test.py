"""Hand Detail Baker maths (core/hand_detail.py), in plain Python: no Blender, no Epic data. The hand joints and
weights, the faces of the copy, the normal map, cavity map and base colour bakes.

python tests/hand_detail_core_test.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "addon"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _plainpath  # noqa: E402,F401  (mfb.core without Blender)
from mfb.core import hand_detail as HD  # noqa: E402

results = []


def check(label, cond, detail=""):
    results.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{' - ' + str(detail) if str(detail) else ''}")


# --- the hands on the body
names = ["root", "lowerarm_twist_01_l", "wrist_inner_l", "hand_l", "index_metacarpal_l", "index_01_l",
         "pinky_02_dip_l", "thumb_03_in_l", "indextoe_01_l", "ball_l", "hand_r", "middle_03_r", "hand_ik"]
check("the hand joints: hand, fingers and their helpers, both sides",
      HD.hand_joints(names) == ["hand_l", "index_metacarpal_l", "index_01_l", "pinky_02_dip_l", "thumb_03_in_l",
                                "hand_r", "middle_03_r"], HD.hand_joints(names))
check("not the toes (indextoe_01_l), the forearm's twist and wrist joints, nor hand_ik",
      not {"indextoe_01_l", "lowerarm_twist_01_l", "wrist_inner_l", "hand_ik"} & set(HD.hand_joints(names)))
check("one side only", HD.hand_joints(names, ("r",)) == ["hand_r", "middle_03_r"])

w = HD.hand_weight({"hand_l": [0.0, 0.3, 0.6, 1.0], "index_01_l": [0.0, 0.2, 0.6, 0.0]}, 4)
check("the hand weight adds the hand joints' weights, at most 1", np.allclose(w, [0.0, 0.5, 1.0, 1.0]), w)

# a strip of four quads along x: weight 0, 0, then the hand
faces = [[0, 1, 6, 5], [1, 2, 7, 6], [2, 3, 8, 7], [3, 4, 9, 8]]
weight = np.array([0, 0, 0, 0.4, 1, 0, 0, 0, 0.4, 1], np.float64)
keep = HD.region_faces(faces, weight)
check("the copy's faces: those with a vertex weighted on the hand", keep.tolist() == [2, 3], keep.tolist())
used, local = HD.submesh(faces, keep)
check("their vertices, in order, and the faces numbered over them",
      used.tolist() == [2, 3, 4, 7, 8, 9] and local == [[0, 1, 4, 3], [1, 2, 5, 4]], (used.tolist(), local))
uvs = [[1.2, 0.1], [1.4, 0.1], [1.4, 0.3], [1.2, 0.3], [0.5, 2.5], [0.6, 2.5], [0.55, 2.6], [1.97, 0.5], [1.99, 0.5],
       [2.01, 0.6]]
moved = HD.first_tile(uvs, [4, 3, 3])
check("UVs into the first tile, a face by whole tiles as its middle lies",
      np.allclose(moved, [[0.2, 0.1], [0.4, 0.1], [0.4, 0.3], [0.2, 0.3], [0.5, 0.5], [0.6, 0.5], [0.55, 0.6],
                          [0.97, 0.5], [0.99, 0.5], [1.01, 0.6]]), moved.round(3).tolist())
check("the reach is 2% of the hand's length, in any unit",
      abs(HD.reach([[0, 0, 0], [0.2, 0.05, 0.03]]) - 0.004) < 1e-9
      and abs(HD.reach([[0, 0, 0], [20, 5, 3]]) - 0.4) < 1e-9)

# --- normal maps
rng = np.random.default_rng(3)
n = rng.normal(size=(64, 3)).astype(np.float32)
n[:, 2] = np.abs(n[:, 2]) + 0.2
n = HD._unit(n)
check("encode / decode round trip (OpenGL)", np.allclose(HD.decode(HD.encode(n)), n, atol=1e-5))
check("encode / decode round trip (DirectX)", np.allclose(HD.decode(HD.encode(n, True), True), n, atol=1e-5))
check("DirectX turns the green over", np.allclose(HD.encode(n, True)[:, 1], 1.0 - HD.encode(n)[:, 1], atol=1e-6))
ref = HD._unit(rng.normal(size=(64, 3)).astype(np.float32) * [0.3, 0.3, 1] + [0, 0, 1])
check("a surface seen from itself is flat", np.allclose(HD.relative(ref, ref), [0, 0, 1], atol=1e-5))
tilt = HD._unit(np.float32([[0.3, 0.0, 1.0]]))
check("relative to straight up, a normal stays", np.allclose(HD.relative(tilt, [[0, 0, 1]]), tilt, atol=1e-6))

H = W = 32
base = np.zeros((H, W, 4), np.float32)
base[..., :3] = HD.encode(HD._unit(rng.normal(size=(H, W, 3)).astype(np.float32) * [0.2, 0.2, 1] + [0, 0, 1]),
                          True)
base[..., :3] = np.round(base[..., :3] * 255) / 255          # as an 8-bit file stores it
base[..., 3] = 1
flat = np.zeros((H, W, 3), np.float32)
flat[..., 2] = 1
hand = np.zeros((H, W), np.float32)
hand[8:24, 8:24] = 1.0
hand[8:24, 8] = 0.5                                           # the wrist, fading
rgb, moved = HD.bake_normal(base, flat, hand, 1.0, True)
check("a flat detail (nothing sculpted) changes no texel", np.array_equal(rgb, base[..., :3]) and moved == 0.0,
      moved)
bump = flat.copy()
bump[4:28, 4:28] = HD._unit(np.float32([0.4, -0.2, 1.0]))
rgb, moved = HD.bake_normal(base, bump, hand, 1.0, True)
outside = hand == 0
check("texels outside the hands stay bit for bit", np.array_equal(rgb[outside], base[..., :3][outside]))
check("texels on the hands change", moved > 0.05 and not np.array_equal(rgb[hand > 0], base[..., :3][hand > 0]),
      moved)
d_gl, _ = HD.bake_normal(np.concatenate([HD.encode(flat), np.ones((H, W, 1), np.float32)], 2), bump, hand)
d_dx, _ = HD.bake_normal(np.concatenate([HD.encode(flat, True), np.ones((H, W, 1), np.float32)], 2), bump, hand,
                         directx=True)
check("the same detail in either green convention", np.allclose(HD.decode(d_gl), HD.decode(d_dx, True), atol=1e-5))
weak, m_weak = HD.bake_normal(base, bump, hand, 0.5, True)
check("Strength: half as strong moves less", 0 < m_weak < moved, (m_weak, moved))
half = np.abs(rgb[12, 8] - base[12, 8, :3]).max()
full = np.abs(rgb[12, 12] - base[12, 12, :3]).max()
check("the wrist's half weight changes less than the hand", 0 < half < full, (half, full))

# --- cavity: a crease (a valley along y) and a ridge
x = np.arange(W, dtype=np.float32)
height = -np.exp(-((x - 12) / 1.5) ** 2) + np.exp(-((x - 22) / 1.5) ** 2)   # valley at 12, ridge at 22
slope = np.gradient(height)
det = HD._unit(np.stack([np.broadcast_to(-slope, (H, W)), np.zeros((H, W)), np.ones((H, W))], -1).astype(np.float32))
curv = HD.curvature(det)
check("curvature: negative in the crease, positive on the ridge", curv[16, 12] < -0.05 and curv[16, 22] > 0.05,
      (curv[16, 12], curv[16, 22]))
check("curvature: 0 where it is flat", np.all(curv[:, :4] == 0.0) and np.all(HD.curvature(flat) == 0.0))
covered = np.zeros((H, W), bool)
covered[:, :12] = True
check("curvature: 0 at the edge of what the bake covered", np.all(HD.curvature(det, covered)[:, 11:] == 0.0))

three = np.zeros((H, W, 3), np.float32)
three[..., 0], three[..., 1], three[..., 2] = 0.2, 0.3, 0.6
grey = np.full((H, W, 3), 0.8, np.float32)
check("a three-channel cavity map is told from a grey one",
      HD.cavity_kind(three) == HD.THREE and HD.cavity_kind(grey) == HD.SINGLE)
everywhere = np.ones((H, W), np.float32)
c3, m3 = HD.bake_cavity(three, curv, everywhere, 1.0, HD.THREE)
check("three-channel: R (concavity) brighter in the crease, G (convexity) on the ridge",
      c3[16, 12, 0] > 0.25 and c3[16, 12, 1] == three[16, 12, 1] and c3[16, 22, 1] > 0.35
      and c3[16, 22, 0] == three[16, 22, 0], (c3[16, 12], c3[16, 22]))
check("three-channel: B (micro cavity) stays", np.array_equal(c3[..., 2], three[..., 2]))
c1, _ = HD.bake_cavity(grey, curv, everywhere, 1.0, HD.SINGLE)
check("single-channel: darker in the crease, the ridge stays", c1[16, 12, 0] < 0.75
      and np.array_equal(c1[16, 22], grey[16, 22]), (c1[16, 12], c1[16, 22]))
cz, mz = HD.bake_cavity(three, curv, np.zeros((H, W), np.float32), 1.0, HD.THREE)
check("cavity: weight 0 changes nothing", np.array_equal(cz, three) and mz == 0.0)
cf, mf = HD.bake_cavity(three, HD.curvature(flat), everywhere, 1.0, HD.THREE)
check("cavity: nothing sculpted changes nothing", np.array_equal(cf, three) and mf == 0.0)

# --- colour: the paint is premultiplied (transparent black where unpainted)
skin = np.full((H, W, 3), (0.5, 0.3, 0.25), np.float32)
alpha = np.zeros((H, W), np.float32)
paint = np.zeros((H, W, 3), np.float32)
red = np.float32([0.6, 0.05, 0.05])
alpha[10:14, 10:14] = 1.0
paint[10:14, 10:14] = red
alpha[20:22, 20:22] = 0.5
paint[20:22, 20:22] = red * 0.5
col, mc = HD.bake_colour(skin, paint, alpha, everywhere)
check("colour: fully painted texels take the paint", np.allclose(col[11, 11], red), col[11, 11])
check("colour: half-strength paint mixes half way", np.allclose(col[21, 21], 0.5 * skin[21, 21] + 0.5 * red),
      col[21, 21])
check("colour: unpainted texels stay bit for bit", np.array_equal(col[alpha == 0], skin[alpha == 0]))
col_w, _ = HD.bake_colour(skin, paint, alpha, hand)
check("colour: outside the hands nothing changes", np.array_equal(col_w[outside], skin[outside]))
none, mn = HD.bake_colour(skin, np.zeros_like(paint), np.zeros_like(alpha), everywhere)
check("colour: no paint, no change", np.array_equal(none, skin) and mn == 0.0)

print(f"{sum(results)} passed, {len(results) - sum(results)} failed")
sys.exit(0 if all(results) else 1)
