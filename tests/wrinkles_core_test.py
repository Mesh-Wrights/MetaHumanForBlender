"""Test of the Wrinkle Map Baker maths (core/wrinkles.py), no Blender and no DNA file needed.

python tests/wrinkles_core_test.py
"""
import sys
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _plainpath  # noqa: E402,F401  (mfb.core without Blender)
from mfb.core import wrinkles as W  # noqa: E402

results = []


def check(label, cond, detail=""):
    results.append(bool(cond))
    text = str(detail)
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{' - ' + text if text else ''}")


def tilted(h, w, angle_deg, axis=0):
    n = np.zeros((h, w, 3), np.float32)
    a = np.radians(angle_deg)
    n[..., axis] = np.sin(a)
    n[..., 2] = np.cos(a)
    return n


try:
    values = {"head_wm1_normal.head_wm1_jawOpen": 1.0, "head_cm1_color.head_wm1_jawOpen": 1.0,
              "head_wm1_normal.head_wm1_blink_L": 0.01, "head_wm2_normal.head_wm2_mouthStretch_L": 0.4}
    found = W.driven(values)
    check("the maps an expression drives, by texture, the ones barely on left out",
          found == {"head_cm1_color": ["head_wm1_jawOpen"], "head_wm1_normal": ["head_wm1_jawOpen"],
                    "head_wm2_normal": ["head_wm2_mouthStretch_L"]}, found)

    m1, m2 = np.zeros((4, 4), np.float32), np.zeros((4, 4), np.float32)
    m1[:2], m2[1:3] = 0.8, 0.7
    w = W.mask_weight([m1, m2])
    check("masks add up and clamp, as the face blends them", np.allclose(w[:, 0], [0.8, 1.0, 0.7, 0.0]), w[:, 0])

    px = np.random.default_rng(1).random((8, 8, 3)).astype(np.float32)
    px[..., 2] = 0.9
    for dx in (False, True):
        back = W.encode(W.decode(px, dx), dx)
        check(f"decode and encode give the map back ({'DirectX' if dx else 'OpenGL'})",
              np.abs(back - W.encode(W.decode(back, dx), dx)).max() < 1e-6)
    check("a DirectX map turns its green over", np.isclose(W.decode(np.float32([[0.5, 0.8, 1.0]]), True)[0, 1],
                                                           -W.decode(np.float32([[0.5, 0.8, 1.0]]))[0, 1]))

    ref = tilted(4, 4, 30)
    same = W.relative(ref, ref)
    check("a normal seen from itself is straight up", np.allclose(same, [0, 0, 1], atol=1e-6))
    detail = W.relative(tilted(4, 4, 40), ref)
    check("seen from a reference tilted the same way, only the difference is left (10 degrees)",
          np.allclose(np.degrees(np.arccos(detail[..., 2])), 10.0, atol=1e-3), np.degrees(np.arccos(detail[0, 0, 2])))
    check("the reference pointing straight down is handled",
          np.allclose(W.relative(np.float32([[0, 0, -1]]), np.float32([[0, 0, -1]])), [[0, 0, 1]], atol=1e-6))

    base = np.full((6, 6, 3), W.FLAT, np.float32)
    base[..., 0] = 0.6                                  # an existing wrinkle: the map tilted in x
    det = tilted(6, 6, 20, axis=1)
    weight = np.zeros((6, 6), np.float32)
    weight[2:4, 2:4] = 1.0
    weight[4, 4] = 0.5
    new, moved = W.bake_normal(base, det, weight)
    check("outside the masks the map is exactly as it was", np.array_equal(new[weight == 0], base[..., :3][weight == 0]))
    n = W.decode(new[2:4, 2:4])
    check("inside, the detail is laid over the existing wrinkle: both tilts kept",
          (n[..., 0] > 0.15).all() and (n[..., 1] > 0.3).all() and moved > 0.1, n[0, 0])
    half = W.decode(new[4:5, 4:5])[0, 0]
    check("a half-weighted texel moves part of the way", 0.0 < half[1] < n[0, 0, 1], half)
    flat_detail = np.zeros((6, 6, 3), np.float32)
    flat_detail[..., 2] = 1.0
    same_map, moved0 = W.bake_normal(base, flat_detail, weight)
    check("a flat detail (nothing sculpted) leaves the map as it was", np.abs(same_map - base).max() < 2e-3, moved0)
    weak, _ = W.bake_normal(base, det, weight, strength=0.5)
    strong, _ = W.bake_normal(base, det, weight, strength=2.0)
    g = [W.decode(x[2:3, 2:3])[0, 0, 1] for x in (weak, new, strong)]
    check("Strength scales the detail", g[0] < g[1] < g[2], g)
    unit = W.encode(W.decode(base))
    gl_new, _ = W.bake_normal(unit, det, weight)
    dx_new, _ = W.bake_normal(W.encode(W.decode(base), True), det, weight, directx=True)
    check("a DirectX map gets the same detail, its green turned over",
          np.allclose(W.decode(dx_new, True), W.decode(gl_new), atol=2e-3))

    h = 32
    valley = np.zeros((h, h, 3), np.float32)
    x = np.arange(h)
    tilt = np.clip((x - h / 2) / 4.0, -1, 1) * -0.6          # normals turn towards the middle: a fold
    valley[..., 0] = tilt[None, :]
    valley[..., 2] = 1.0
    valley = W.decode(W.encode(valley))
    dark = W.creases(valley)
    check("creases: darker in the fold, unchanged on flat skin and on a ridge",
          dark[:, h // 2].min() < 0.95 and np.allclose(dark[:, :4], 1.0),
          dark[0, h // 2 - 2:h // 2 + 2])
    ridge = valley.copy()
    ridge[..., 0] *= -1
    check("a ridge isn't darkened", np.allclose(W.creases(ridge), 1.0))
    colour = np.full((h, h, 3), 0.5, np.float32)
    wgt = np.zeros((h, h), np.float32)
    wgt[:, h // 2:] = 1.0
    out, moved = W.bake_colour(colour, dark, wgt)
    check("the colour map darkens only where the masks let it",
          np.array_equal(out[:, :h // 2], colour[:, :h // 2]) and out[:, h // 2:].min() < 0.5 and moved > 0)
except Exception:
    traceback.print_exc()
    results.append(False)
print(f"RESULT {sum(results)}/{len(results)} passed")
sys.exit(0 if results and all(results) else 1)
