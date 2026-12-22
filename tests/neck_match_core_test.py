"""Neck Seam Match maths (core/neck_match.py), plain Python + numpy, no DNA.

python tests/neck_match_core_test.py

Two 10 x 10 cm grids meet along a row of vertices, the "neck seam": the head above it, the body below. Each has its
own UV layout in its own image: the head's island upright, the body's turned upside down and cut in two at x = 5 cm
(a UV seam inside the band). The images are painted with flat colours, a known offset apart, with a fine noise over
them (the texture's own detail). Matching must take the offset away at the seam, keep the noise, fade over the band
without a step, leave everything further from the seam than the band exactly as it was, and give both halves of the
cut island the same change where they meet.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "addon"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _plainpath  # noqa: E402,F401  (mfb.dna / mfb.core without Blender)
from mfb.core import neck_match as N  # noqa: E402
from mfb.core import texture as T  # noqa: E402

FAILS = 0


def check(label, cond, detail=""):
    global FAILS
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{' - ' + str(detail) if not (isinstance(detail, str) and detail == '') else ''}")
    FAILS += 0 if cond else 1


# --- raster: a linear function drawn on a triangle comes back exactly at the texel centres inside it
H = W = 64
tri = np.array([[[0.1, 0.1], [0.8, 0.2], [0.3, 0.9]]])


def lin(uv):
    return np.stack([2 * uv[..., 0] + 3 * uv[..., 1], uv[..., 0] - uv[..., 1]], axis=-1)


y0, x0, vals, inside = N.raster(H, W, tri, lin(tri))
yy, xx = np.nonzero(inside)
centres = np.stack([(xx + x0 + 0.5) / W, (yy + y0 + 0.5) / H], axis=1)
check("raster draws the texels whose centre is in the triangle", 900 < inside.sum() < 1300, int(inside.sum()))
check("raster interpolates the corners' values linearly", np.allclose(vals[yy, xx], lin(centres), atol=1e-9),
      float(np.abs(vals[yy, xx] - lin(centres)).max()))
outside = ~inside
check("raster leaves the rest of its region at 0", not vals[outside].any())

# --- the two meshes
CM, STEPS = 10.0, 20                  # each grid is 10 cm square, 20 x 20 quads


def grid(y_sign):
    xs = np.linspace(0, CM, STEPS + 1)
    ys = np.linspace(0, CM, STEPS + 1) * y_sign
    pos = np.array([(x, y, 0.0) for y in ys for x in xs])
    faces = []
    for j in range(STEPS):
        for i in range(STEPS):
            a = j * (STEPS + 1) + i
            q = [a, a + 1, a + STEPS + 2, a + STEPS + 1]
            faces.append(q if y_sign > 0 else q[::-1])
    return pos, faces


def head_uv(p):
    return np.array([0.1 + p[0] / CM * 0.8, 0.1 + p[1] / CM * 0.8])


def body_uv(p, face_x):
    """Upside down, cut in two at x = 5: the face's side (face_x: its centre) says which half a corner is in."""
    v = 0.9 + p[1] / CM * 0.8                               # y from 0 down to -10: v from 0.9 down to 0.1
    if face_x < CM / 2:
        return np.array([0.05 + p[0] / CM * 0.8, v])        # 0.05 .. 0.45
    return np.array([0.55 + (p[0] - CM / 2) / CM * 0.8, v])  # 0.55 .. 0.95


def as_blender(pos, faces, uv_of):
    """Per face its first corner and count, per corner its vertex and UV; triangles as corner indexes."""
    start, total, vert, uv, tris = [], [], [], [], []
    for f in faces:
        start.append(len(vert)); total.append(len(f))
        cx = pos[f, 0].mean()
        for v in f:
            vert.append(v); uv.append(uv_of(pos[v], cx))
        s = start[-1]
        tris += [(s, s + 1, s + 2), (s, s + 2, s + 3)]
    edges = sorted({(min(a, b), max(a, b)) for f in faces for a, b in zip(f, f[1:] + f[:1])})
    return {"pos": pos, "start": np.array(start), "total": np.array(total), "vert": np.array(vert),
            "uv": np.array(uv), "tris": np.array(tris), "edges": np.array(edges)}


hp, hf = grid(+1)
bp, bf = grid(-1)
head = as_blender(hp, hf, lambda p, cx: head_uv(p))
body = as_blender(bp, bf, lambda p, cx: body_uv(p, cx) + [1.0, 0.0])     # in the second tile, as a MetaHuman body's
body["uv"] = N.in_tile(body["start"], body["total"], body["uv"])
check("in_tile: the body's UVs moved back by a whole tile", np.allclose(body["uv"][:, 0] < 1, True)
      and np.allclose(body["uv"], as_blender(bp, bf, body_uv)["uv"]))
head_seam = np.arange(STEPS + 1)                       # the row at y = 0, in both
body_seam = np.arange(STEPS + 1)
check("the two grids meet at the seam", np.allclose(hp[head_seam], bp[body_seam]))

ho = N.open_edges(head["start"], head["total"], head["vert"], head["uv"])
bo = N.open_edges(body["start"], body["total"], body["vert"], body["uv"])
check("open edges: a grid's border", len(ho["key"]) == 4 * STEPS and len(bo["key"]) == 4 * STEPS,
      (len(ho["key"]), len(bo["key"])))
se = N.seam_edges(ho, bo, head_seam, body_seam)
check("seam edges: every edge of the seam, on both meshes", len(se["ends"]) == STEPS, len(se["ends"]))
i = int(np.flatnonzero((se["ends"] == [3, 4]).all(1) | (se["ends"] == [4, 3]).all(1))[0])
a, b = se["ends"][i]
check("seam edges: each end's UV on each mesh is that vertex's UV in the edge's face",
      np.allclose(se["head_uv"][i], [head_uv(hp[a]), head_uv(hp[b])])
      and np.allclose(se["body_uv"][i], [body_uv(bp[a], 0.0), body_uv(bp[b], 0.0)]),
      (se["head_uv"][i].tolist(), se["body_uv"][i].tolist()))

# --- the images: flat colours a known offset apart, with a fine noise
S = 256
rng = np.random.default_rng(7)
A = T.srgb_to_linear(np.array([0.72, 0.53, 0.46])).astype(np.float64)   # the head's tone
B = T.srgb_to_linear(np.array([0.62, 0.45, 0.41])).astype(np.float64)   # the body's, darker
noise_h = 1 + 0.04 * rng.standard_normal((S, S, 1))
noise_b = 1 + 0.04 * rng.standard_normal((S, S, 1))
head_img = (A * noise_h).astype(np.float32)
body_img = (B * noise_b).astype(np.float32)

pts, hc, bc = N.samples(se, hp[head_seam], head_img, body_img)
check("samples: SAMPLES_PER_EDGE points per seam edge", len(pts) == STEPS * N.SAMPLES_PER_EDGE, len(pts))
hm, bm = N.seam_colours(pts, hc, bc, hp[head_seam])
lv = N.levels(hm, bm)
want = np.abs(np.array([0.72, 0.53, 0.46]) - np.array([0.62, 0.45, 0.41])) * 255
check("the measured difference is the painted offset (within 1.5 of 255 levels)",
      np.abs(lv.mean(0) - want).max() < 1.5, (lv.mean(0).round(2).tolist(), want.round(2).tolist()))
check("averaged along the seam, the noise is gone from the tone", np.abs(hm / A - 1).max() < 0.02
      and np.abs(bm / B - 1).max() < 0.02, (float(np.abs(hm / A - 1).max()), float(np.abs(bm / B - 1).max())))

for side in N.SIDES:
    g_h, g_b = N.gains(hm, bm, side)
    check(f"gains ({side}): both sides then meet at the seam", np.allclose(hm * g_h, bm * g_b, rtol=1e-9))
g_h, g_b = N.gains(hm, bm, "BODY")
check("gains (BODY): the head stays", np.array_equal(g_h, np.ones_like(g_h)))
check("gains are clipped", np.allclose(N.gains([[1.0, 1.0, 1.0]], [[1e-9, 1.0, 100.0]], "BODY")[1],
                                       [[N.GAIN_RANGE[1], 1.0, N.GAIN_RANGE[0]]]))
try:
    N.gains(hm, bm, "NECK")
    check("an unknown side is refused", False)
except ValueError:
    check("an unknown side is refused", True)

# --- distance across the mesh
BAND = 3.0
dist, near = N.seam_distance(bp, body["edges"], body_seam, BAND)
row = np.abs(bp[:, 1])
check("seam distance: along the mesh, straight down the grid", np.allclose(dist[row <= BAND], row[row <= BAND]),
      float(np.abs(dist[row <= BAND] - row[row <= BAND]).max()))
check("seam distance: beyond the band, none", np.isinf(dist[row > BAND + 1e-9]).all() and (near[row > BAND + 1e-9] < 0).all())
check("seam distance: each vertex's nearest seam vertex is the one above it",
      np.array_equal(near[row <= BAND], np.rint(bp[row <= BAND, 0] / (CM / STEPS)).astype(int)))
check("fade: 1 on the seam, 0 at the band, smooth between",
      N.fade(0.0, BAND) == 1.0 and N.fade(BAND, BAND) == 0.0 and abs(float(N.fade(BAND / 2, BAND)) - 0.5) < 1e-12)

# --- matching, the body changes
PAD = 4


def match(img, mesh, gain, seam):
    dist, near = N.seam_distance(mesh["pos"], mesh["edges"], seam, BAND)
    vals = N.band_values(dist, near, gain, BAND)
    tri_uv, tri_vert = mesh["uv"][mesh["tris"]], mesh["vert"][mesh["tris"]]
    got = N.correction(S, S, tri_uv, tri_vert, vals, BAND, PAD)
    out = img.copy()
    if got is None:
        return out, np.zeros((S, S), bool)
    y0, x0, change, changed = got
    region = out[y0:y0 + change.shape[0], x0:x0 + change.shape[1]]
    region[changed] = N.apply(region[changed], change[changed])
    mask = np.zeros((S, S), bool)
    mask[y0:y0 + change.shape[0], x0:x0 + change.shape[1]] = changed
    return out, mask


def remeasure(h_img, b_img):
    _, hc2, bc2 = N.samples(se, hp[head_seam], h_img, b_img)
    return N.seam_colours(pts, hc2, bc2, hp[head_seam])


new_body, changed = match(body_img, body, g_b, body_seam)
h2, b2 = remeasure(head_img, new_body)
check("BODY: the offset is gone at the seam (under 1 level of 255)", N.levels(h2, b2).max() < 1.0,
      N.levels(h2, b2).max().round(3))


def texel_v(y):
    return (y + 0.5) / S


v = texel_v(np.arange(S))[:, None] * np.ones((1, S))
u = (np.arange(S) + 0.5)[None, :] / S * np.ones((S, 1))
in_island = (((u > 0.05) & (u < 0.45)) | ((u > 0.55) & (u < 0.95))) & (v > 0.1) & (v < 0.9)
depth_cm = (0.9 - v) / 0.8 * CM                         # how far below the seam a body texel is
far = in_island & (depth_cm > BAND + 0.1)
check("BODY: texels further from the seam than the band are exactly as they were",
      far.sum() > 10000 and np.array_equal(new_body[far], body_img[far]), int(far.sum()))
check("BODY: nothing changes away from the band and its padding",
      not changed[(v < 0.9 - (BAND + 0.1) / CM * 0.8) | (v > 0.9 + (PAD + 1) / S)].any())
ratio = (new_body / body_img)[..., 0]
near_seam = in_island & (depth_cm < 0.2)
gain3 = (new_body / body_img)[near_seam]
check("BODY: at the seam the body takes the head's tone, each channel its own gain, its noise kept (the same gain "
      "on neighbouring texels)", np.abs(gain3.mean(0) - A / B).max() < 0.02 and gain3.std(0).max() < 0.01,
      (gain3.mean(0).round(3).tolist(), (A / B).round(3).tolist(), gain3.std(0).max().round(4)))
band_rows = in_island & (depth_cm < BAND + 0.5)
step = np.abs(np.diff(ratio, axis=0))
both = band_rows[1:] & band_rows[:-1]
smooth = 1.5 * (g_b[:, 0].max() - 1) / (BAND / CM * 0.8 * S)     # the steepest a smoothstep over the band gets
check("BODY: no new edge: from one texel to the next the change is never steeper than the band's fade",
      step[both].max() < 1.25 * smooth, (float(step[both].max()), float(smooth)))
check("BODY: the change fades from the seam to the band's edge",
      ratio[in_island & (np.abs(depth_cm - BAND / 2) < 0.1)].mean() - 1 < 0.6 * ((A / B)[0] - 1)
      and np.allclose(ratio[in_island & (depth_cm > BAND)], 1.0))
cut = (v > 0.6) & (v < 0.9)
left = ratio[:, int(0.45 * S) - 2][cut[:, 0]]
right = ratio[:, int(0.55 * S) + 1][cut[:, 0]]
check("BODY: both halves of the island cut by a UV seam take the same change where they meet",
      np.abs(left - right).max() < 0.01, float(np.abs(left - right).max()))
gutter = changed & ~in_island
check("BODY: the change goes past the island's border (its padding)", gutter.sum() > 0, int(gutter.sum()))

# --- the head changes, then both
new_head, changed_h = match(head_img, head, N.gains(hm, bm, "HEAD")[0], head_seam)
h3, b3 = remeasure(new_head, body_img)
check("HEAD: the offset is gone at the seam", N.levels(h3, b3).max() < 1.0, N.levels(h3, b3).max().round(3))
check("HEAD: the head's image far from the seam is as it was",
      np.array_equal(new_head[(v > 0.1 + (BAND + 0.1) / CM * 0.8)], head_img[(v > 0.1 + (BAND + 0.1) / CM * 0.8)]))
g_h, g_b = N.gains(hm, bm, "BOTH")
nh, _ = match(head_img, head, g_h, head_seam)
nb, _ = match(body_img, body, g_b, body_seam)
h4, b4 = remeasure(nh, nb)
mid = np.sqrt(A * B)
check("BOTH: they meet halfway, at the geometric mean", N.levels(h4, b4).max() < 1.0
      and np.abs(h4 / mid - 1).max() < 0.02, (N.levels(h4, b4).max().round(3), (h4 / mid).mean(0).round(3).tolist()))

# --- nothing to change
check("no change when the gains are 1", N.correction(S, S, body["uv"][body["tris"]], body["vert"][body["tris"]],
                                                     np.zeros((len(bp), 4)), BAND, PAD) is None)

print(f"\n{'ALL PASSED' if not FAILS else f'{FAILS} FAILED'}")
sys.exit(1 if FAILS else 0)
