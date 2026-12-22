"""Garment Atlas maths (core/atlas.py), plain Python + numpy, no DNA.

python tests/atlas_core_test.py
"""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "addon"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _plainpath  # noqa: E402,F401  (mfb.dna / mfb.core without Blender)
from mfb.core import atlas as A  # noqa: E402

FAILS = 0


def check(label, cond, detail=""):
    global FAILS
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{' - ' + str(detail) if not (isinstance(detail, str) and detail == '') else ''}")
    FAILS += 0 if cond else 1


def grid(n, uv0=(0.0, 0.0), uv1=(1.0, 1.0), first=0):
    """An n x n grid of quads as triangles: vertex numbers (from `first`), UVs from uv0 to uv1, and 3D points on a
    1 x 1 square."""
    tv, tuv, tp = [], [], []
    for j in range(n):
        for i in range(n):
            q = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)]
            ids = [first + b * (n + 1) + a for a, b in q]
            uv = [(uv0[0] + (uv1[0] - uv0[0]) * a / n, uv0[1] + (uv1[1] - uv0[1]) * b / n) for a, b in q]
            p = [(a / n, b / n, 0.0) for a, b in q]
            for t in ((0, 1, 2), (0, 2, 3)):
                tv.append([ids[k] for k in t])
                tuv.append([uv[k] for k in t])
                tp.append([p[k] for k in t])
    return np.array(tv), np.array(tuv, float), np.array(tp, float)


# --- islands
tv, tuv, tp = grid(4)
check("one grid with shared UVs is one island", len(np.unique(A.islands(tv, tuv))) == 1)
seam = tuv.copy()
right = tp[:, :, 0].mean(1) > 0.5
seam[right] += [0.0, 0.0]
seam[right, :, 0] += 0.25                                   # the right half's UVs moved: a seam down the middle
isl = A.islands(tv, seam)
check("a seam splits the grid in two islands", len(np.unique(isl)) == 2 and len(np.unique(isl[right])) == 1
      and len(np.unique(isl[~right])) == 1 and isl[right][0] != isl[~right][0])
tv2, tuv2, _ = grid(2, first=100)
isl = A.islands(np.r_[tv, tv2], np.r_[tuv, tuv2])
check("two meshes with the same UVs are two islands", len(np.unique(isl)) == 2)
check("islands are numbered by their first triangle", isl[0] == 0 and isl[-1] == 1)

# --- cover / rasterize
tri = np.array([[[0, 0], [8, 0], [0, 8]]], float)
held = list(A.cover(tri, 16, 16))
n = sum(len(t) for t, _, _ in held)
check("cover: a right triangle of 32 texels' area holds 36 centres (8 + 7 + ... + 1)", n == 36, n)
flip = tri[:, ::-1]
check("cover: the winding doesn't matter", sum(len(t) for t, _, _ in A.cover(flip, 16, 16)) == 36)
check("cover: a triangle without area holds none", sum(len(t) for t, _, _ in A.cover(
    np.array([[[0, 0], [4, 4], [8, 8]]], float), 16, 16)) == 0)
owner = A.rasterize(tuv, 64)
check("rasterize: a grid filling the square holds every texel", (owner >= 0).all(), int((owner < 0).sum()))
check("rasterize: small chunks give the same", np.array_equal(
    owner, (lambda: (lambda o: [np.maximum.at(o, y * 64 + x, t) for t, x, y in A.cover(tuv * 64, 64, 64, chunk=7)]
                     and o.reshape(64, 64))(np.full(64 * 64, -1, np.int64)))()))

# --- stacked
tvm, tuvm, tpm = grid(4)
left = tpm[:, :, 0].mean(1) < 0.5
tuvm[~left, :, 0] = 1.0 - tuvm[~left, :, 0]                # the right half mirrored onto the left half's UVs
tuvm[~left] = tuvm[~left][:, ::-1]                          # (keep each triangle's corners in step)
tvm[~left] = tvm[~left][:, ::-1] + 1000                   # split down the middle (two parts)
isl = A.islands(tvm, tuvm)
check("a mirrored garment in two parts: two islands", len(np.unique(isl)) == 2, len(np.unique(isl)))
key = np.zeros(len(tvm), int)
grp = A.stacked(isl, key, tuvm)
check("stacked: same mesh and slot, lying over each other: one group", len(np.unique(grp)) == 1)
grp = A.stacked(isl, np.where(left, 0, 1), tuvm)
check("stacked: another slot keeps them apart", len(np.unique(grp)) == 2)
side = tuv.copy()
side[right, :, 0] += 0.0
isl2 = A.islands(tv, seam)
grp = A.stacked(isl2, np.zeros(len(tv), int), seam)
check("stacked: islands that only touch along a seam stay apart", len(np.unique(grp)) == 2)

# --- best_turn
sq = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)
check("best_turn: an upright square stays", abs(A.best_turn(sq)) < 1e-12)
diamond = sq @ A.turn(math.radians(30)).T
a = A.best_turn(diamond)
check("best_turn: a square turned 30 degrees turns back", abs(abs(math.degrees(a)) % 90 - 60) < 1e-6
      or abs(abs(math.degrees(a)) % 90 - 30) < 1e-6, math.degrees(a))
q = diamond @ A.turn(a).T
ext = q.max(0) - q.min(0)
check("best_turn: ... to its own bounding square", np.allclose(ext, 1.0, atol=1e-9), ext)
tall = np.array([[0, 0], [1, 0], [1, 3], [0, 3]], float)
q = tall @ A.turn(A.best_turn(tall)).T
ext = q.max(0) - q.min(0)
check("best_turn: a tall rectangle lies down", np.allclose(sorted(ext), [1, 3]) and ext[0] > ext[1], ext)

# --- shelves
at, ok = A.shelves([[0.5, 0.5]] * 4)
check("shelves: four quarters fill the square", ok and sorted(map(tuple, at)) == [(0, 0), (0, 0.5), (0.5, 0),
                                                                                 (0.5, 0.5)], at.tolist())
check("shelves: five don't", not A.shelves([[0.5, 0.5]] * 5)[1])
check("shelves: one too wide doesn't", not A.shelves([[1.1, 0.1]])[1])

# --- pack: two garments both filling 0-1, a 2 x 1 m one and a 1 x 1 m one
tva, tuva, tpa = grid(3)
tpa[:, :, 0] *= 2.0
tvb, tuvb, tpb = grid(3, first=50)
tvs, tuvs = np.r_[tva, tvb], np.r_[tuva, tuvb]
area = A.surface_areas(np.r_[tpa, tpb])
isl = A.islands(tvs, tuvs)
margin = 4 / 256
p = A.pack(isl, tuvs, area, margin)
new = p.apply(isl, tuvs)
check("pack: inside the square, margin / 2 from its edges", new.min() >= margin / 2 - 1e-9
      and new.max() <= 1 - margin / 2 + 1e-9, (new.min(), new.max()))
box = [(new[isl == g].reshape(-1, 2).min(0), new[isl == g].reshape(-1, 2).max(0)) for g in range(2)]
gap = max(box[1][0][0] - box[0][1][0], box[0][0][0] - box[1][1][0], box[1][0][1] - box[0][1][1],
          box[0][0][1] - box[1][1][1])
check("pack: the islands are at least the margin apart", gap >= margin - 1e-9, gap)
dens = [math.sqrt(A.uv_areas(new[isl == g]).sum() / area[isl == g].sum()) for g in range(2)]
check("pack: the same texels per metre on both", abs(dens[0] - dens[1]) < 1e-9 and abs(dens[0] - p.scale) < 1e-9,
      dens)
check("pack: the 2 m garment takes twice the texels", abs(A.uv_areas(new[isl == 0]).sum()
                                                         / A.uv_areas(new[isl == 1]).sum() - 2) < 1e-9)
check("pack: the islands cover what two squares of 2:1 area can (0.51 of the square, less the margins)",
      0.45 < p.used <= 3 / (1 + math.sqrt(2)) ** 2, p.used)
inv = p.inverse()
back = np.einsum("gij,gj->gi", inv[isl], np.c_[new[:, 0], np.ones(len(new))])
check("pack: inverse maps atlas UVs back to the old ones", np.allclose(back, tuvs[:, 0], atol=1e-9))
owner = A.rasterize(new, 256)
shared = [set(np.flatnonzero((owner >= 0).ravel() & (isl[np.maximum(owner, 0)].ravel() == g)).tolist())
          for g in range(2)]
check("pack: no texel is held by both garments", not (shared[0] & shared[1]) and all(shared))
p2 = A.pack(isl, tuvs, area, margin)
check("pack: deterministic", np.array_equal(p.matrix, p2.matrix) and np.array_equal(p.offset, p2.offset))
dia_uv = 0.5 + (tuvb - 0.5) @ (A.turn(math.radians(45)).T * 0.6)
pd = A.pack(np.zeros(len(tvb), int), dia_uv, A.surface_areas(tpb), margin)
check("pack: a diamond island is turned by 45 degrees",
      abs(abs(math.degrees(math.atan2(pd.rotation[0, 1, 0], pd.rotation[0, 0, 0]))) - 45) < 1e-6)
try:
    A.pack(np.zeros(2, int), np.zeros((2, 3, 2)), np.ones(2), margin)
    check("pack: no UV area is refused", False)
except ValueError:
    check("pack: no UV area is refused", True)

# --- sample
img = np.zeros((2, 2, 4), np.float32)
img[0, 0], img[0, 1], img[1, 0], img[1, 1] = [1, 0, 0, 1], [0, 1, 0, 1], [0, 0, 1, 1], [1, 1, 1, 1]
c = A.sample(img, [[0.25, 0.25], [0.75, 0.75], [0.5, 0.25]])
check("sample: texel centres, and halfway between", np.allclose(c[0], img[0, 0]) and np.allclose(c[1], img[1, 1])
      and np.allclose(c[2], 0.5 * (img[0, 0] + img[0, 1])))
check("sample: REPEAT wraps", np.allclose(A.sample(img, [[1.25, 2.25]]), img[0, 0]))
check("sample: EXTEND holds the edge", np.allclose(A.sample(img, [[-3.0, 0.25]], "EXTEND"), img[0, 0]))
check("sample: MIRROR reflects", np.allclose(A.sample(img, [[-0.25, 0.25]], "MIRROR"), img[0, 0])
      and np.allclose(A.sample(img, [[1.25, 0.25]], "MIRROR"), img[0, 1]))
check("sample: CLIP is zero outside", np.allclose(A.sample(img, [[1.5, 0.25]], "CLIP"), 0))
check("sample: closest", np.allclose(A.sample(img, [[0.49, 0.51]], closest=True), img[1, 0]))
lv = A.mips(np.random.default_rng(1).random((8, 6, 4)).astype(np.float32))
check("mips: down to one texel, the mean kept", lv[-1].shape[:2] == (1, 1) and len(lv) == 4
      and np.allclose(lv[1].mean((0, 1)), lv[0].mean((0, 1)), atol=1e-6))
check("level_for: 1024 px repeated 10 times into 2048 px over the same UV span -> level 2",
      A.level_for(np.eye(2), np.eye(2) * 10, (1024, 1024), 2048) == 2)
check("level_for: an atlas finer than the image -> level 0", A.level_for(np.eye(2), np.eye(2), (256, 256), 1024) == 0)

# --- normals
n = A._unit(np.array([[0.3, -0.2, 0.9]], np.float32))
check("encode / decode round trip", np.allclose(A.decode_normals(A.encode_normals(n)), n, atol=1e-6))
check("DirectX flips green", np.allclose(A.encode_normals(n, True)[0, 1], 1 - A.encode_normals(n)[0, 1]))

# build: one island, a normal map whose x leans +u; turned 90 degrees, it must lean +v'
tvn, tuvn, tpn = grid(2)
tall_uv = tuvn * [0.5, 1.0]                                 # a tall island: the packer lays it down (turns it 90)
tpn[:, :, 1] *= 2.0
g = np.zeros(len(tvn), int)
pk = A.pack(g, tall_uv, A.surface_areas(tpn), 2 / 64)
ang = math.degrees(math.atan2(pk.rotation[0, 1, 0], pk.rotation[0, 0, 0]))
lean = A._unit(np.array([0.5, 0.0, 1.0], np.float32))
nm = np.broadcast_to(np.r_[A.encode_normals(lean), 1.0], (16, 16, 4)).astype(np.float32)
owner = A.rasterize(pk.apply(g, tall_uv), 64)
out = A.build("normal", owner, g, np.zeros(len(tvn), int), pk, [A.Source(image="n")], {"n": A.mips(nm)}, 64)
inside = owner >= 0
want = np.r_[(pk.rotation[0] @ lean[:2]), lean[2]]
check("build: the packer turned the island 90 degrees", abs(abs(ang) - 90) < 1e-6, ang)
check("build: tangent-space normals turn with it", np.allclose(out[inside], want, atol=2e-3),
      (out[inside][0], want))
check("build: a texel no triangle holds is flat", np.allclose(out[~inside], [0, 0, 1]))
weak = A.build("normal", owner, g, np.zeros(len(tvn), int), pk, [A.Source(image="n", strength=0.0)],
               {"n": A.mips(nm)}, 64)
check("build: strength 0 is flat", np.allclose(weak[inside], [0, 0, 1], atol=1e-6))
colour = A.build("color", owner, g, np.zeros(len(tvn), int), pk, [A.Source(value=(0.2, 0.4, 0.6, 1.0))], {}, 64)
check("build: a plain value fills its texels", np.allclose(colour[inside], [0.2, 0.4, 0.6]))
gray = A.build("value", owner, g, np.zeros(len(tvn), int), pk, [A.Source(image="n", channel="g")],
               {"n": A.mips(nm)}, 64)
check("build: one channel of an image", np.allclose(gray[inside, 0], nm[0, 0, 1], atol=1e-5))

# build: the image maps through the old UVs, wherever the island went
ramp = np.zeros((32, 32, 4), np.float32)
ramp[..., 0] = (np.arange(32) + 0.5)[None, :] / 32         # red = u
ramp[..., 1] = (np.arange(32) + 0.5)[:, None] / 32         # green = v
ramp[..., 3] = 1
pr = A.pack(g, tuvn, A.surface_areas(grid(2)[2]), 2 / 64)
owner = A.rasterize(pr.apply(g, tuvn), 64)
got = A.build("color", owner, g, np.zeros(len(tvn), int), pr, [A.Source(image="r")], {"r": A.mips(ramp)}, 64)
ys, xs = np.nonzero(owner >= 0)
old = np.einsum("nij,nj->ni", pr.inverse()[g[owner[ys, xs]]], np.c_[(xs + .5) / 64, (ys + .5) / 64, np.ones(len(xs))])
inner = (old > 1 / 32).all(1) & (old < 1 - 1 / 32).all(1)
check("build: each texel takes the image at its old UV", np.allclose(got[ys, xs][inner, :2], old[inner], atol=1e-4))
m = A.Source(image="r", mapping=np.array([[0.5, 0, 0.25], [0, 0.5, 0.25]]))
got = A.build("color", owner, g, np.zeros(len(tvn), int), pr, [m], {"r": A.mips(ramp)}, 64)
check("build: ... through the image's own mapping", np.allclose(got[ys, xs][:, :2], old * 0.5 + 0.25, atol=1e-4))

# --- density: a 1 m square, UVs 0..10, a 1024 px image: 10,240 texels per metre
tvd, tuvd, tpd = grid(2, uv1=(10.0, 10.0))
before = A.texels_per_length(A.uv_areas(tuvd) * 1024 * 1024, A.surface_areas(tpd))
check("density: 1024 px repeated 10 times over 1 m is 10,240 texels per metre", abs(before - 10240) < 1e-6, before)
pd = A.pack(np.zeros(len(tvd), int), tuvd, A.surface_areas(tpd), 8 / 2048)
after = A.texels_per_length(A.uv_areas(pd.apply(np.zeros(len(tvd), int), tuvd)) * 2048 ** 2, A.surface_areas(tpd))
check("density: in a 2048 px atlas, about 2048 (less the margin)", 2030 < after <= 2048 and
      abs(after - pd.scale * 2048) < 1e-6, after)

print(f"\n{'ALL PASS' if not FAILS else f'{FAILS} FAILED'}")
sys.exit(1 if FAILS else 0)
