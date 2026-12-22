"""Nails and Palms maths (core/nails.py), plain Python + numpy.

python tests/nails_core_test.py [SKM_Body.dna]

Without a DNA file: a made-up finger (a capped cylinder with its joints), the styles and the PNG writer. With the
archetype body DNA (or any MetaHuman body's): the 20 nails are found on the backs of the digits, the two sides alike,
and the palms and soles face the right way.
"""
import struct
import sys
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "addon"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _plainpath  # noqa: E402,F401  (mfb.dna / mfb.core without Blender)
from mfb.core import nails as NL  # noqa: E402

FAILS = 0


def check(label, cond, detail=""):
    global FAILS
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{'' if isinstance(detail, str) and not detail else ' - ' + str(detail)}")
    FAILS += 0 if cond else 1


# --- texels: every texel centre in a triangle, once, with barycentric weights that rebuild its position
size = 64
tri_uv = np.array([[[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], [[1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]])
rows, cols, tri, bary = NL.texels(tri_uv, size)
check("two triangles making the square cover every texel once", len(rows) == size * size
      and len(np.unique(rows * size + cols)) == size * size, len(rows))
pos = (bary[:, :, None] * (tri_uv[tri] * size - 0.5)).sum(axis=1)
check("barycentric weights give back the texel's centre", np.abs(pos - np.stack([cols, rows], 1)).max() < 1e-6)
rows2, cols2, _, _ = NL.texels(tri_uv + np.array([1.0, 0.0]), size)
check("a triangle in the second UV tile is drawn as in the first", np.array_equal(np.sort(rows2 * size + cols2),
                                                                                  np.sort(rows * size + cols)))


# --- a made-up finger: a cylinder along +y, radius 0.8, from y = -2 to its tip, capped by a half sphere; the
# palm side is -z (where index_03_in_l is), so the nail is on +z
def finger(n_around=48, n_along=40, r=0.8, length=4.0):
    pts, uvs = [], []
    ys = np.linspace(-2.0, length - 2.0, n_along)
    cap = np.linspace(0, np.pi / 2, 10)[1:]
    rings = [(y, r) for y in ys] + [(ys[-1] + r * np.sin(a), r * np.cos(a)) for a in cap]
    for i, (y, rr) in enumerate(rings):
        for j in range(n_around):
            th = 2 * np.pi * j / n_around
            pts.append((rr * np.cos(th), y, rr * np.sin(th)))
    pts.append((0.0, ys[-1] + r, 0.0))
    P = np.array(pts)
    tris = []
    for i in range(len(rings) - 1):
        for j in range(n_around):
            a, b = i * n_around + j, i * n_around + (j + 1) % n_around
            c, d = a + n_around, b + n_around
            tris += [(a, c, b), (b, c, d)]
    top = len(P) - 1
    last = (len(rings) - 1) * n_around
    tris += [(last + j, top, last + (j + 1) % n_around) for j in range(n_around)]
    T = np.array(tris)
    # UVs: angle across, height up, a seam at angle 0 (on the side, x > 0) handled by giving each triangle its own
    th = np.arctan2(P[:, 2], P[:, 0]) % (2 * np.pi)
    v = (P[:, 1] + 2.0) / (length + r + 0.1)
    uv = np.stack([th / (2 * np.pi), v], axis=1)[T]
    wrap = uv[:, :, 0].max(axis=1) - uv[:, :, 0].min(axis=1) > 0.5
    uv[wrap] = np.where(uv[wrap][..., :1] < 0.5, uv[wrap] + [1.0, 0.0], uv[wrap])
    uv[:, :, 0] *= 0.98
    uv[:, :, 1] = uv[:, :, 1] * 0.98 + 0.01
    return P, T, uv


P, T, UV = finger()
W = {n: np.zeros(len(P)) for n in ("hand_l", "index_01_l", "index_02_l", "index_03_l")}
W["index_03_l"][P[:, 1] >= 0.0] = 1.0
W["index_02_l"][P[:, 1] < 0.0] = 1.0
J = {"index_02_l": np.array([0.0, -2.0, 0.0]), "index_03_l": np.array([0.0, 0.0, 0.0]),
     "index_03_in_l": np.array([0.0, 0.0, -0.5])}
body = NL.Body(P, NL.vertex_normals(P, T), T, UV, W, J, (0.0, 0.0, 1.0))
N = body.normals
check("vertex normals point out of the cylinder", (np.einsum("ij,ij->i", N[:-1], P[:-1] * [1, 0, 1]) >= 0).all())

digit = next(d for d in NL.digits() if d.key == "index_l")
f = NL.frame(digit, J, P, N, W["index_03_l"] + W["index_02_l"] * 0, body.up)
check("the frame: along +y, dorsal +z (away from index_03_in)", np.allclose(f.along, [0, 1, 0], atol=1e-6)
      and np.allclose(f.dorsal, [0, 0, 1], atol=1e-6), (f.along, f.dorsal))
check("the frame's length reaches the tip (2 + the cap's radius)", abs(f.length - 2.8) < 1e-6, f.length)
check("the nail's half width is a share of the finger's", abs(f.half_width - NL.NAIL_SHAPE["finger"][1] * 0.8) < 0.02,
      f.half_width)
a, u, x = NL.nail(f, P, N, W["index_03_l"])
on = a > 0.5
check("the nail holds vertices, all on the back (+z)", on.sum() > 10 and (P[on, 2] > 0).all(), int(on.sum()))
check("none before the cuticle", (P[on, 1] >= f.cuticle * f.length - 1e-6).all())
check("none on the palm side", (a[P[:, 2] < 0] == 0).all())
check("along the nail: 0 at the cuticle to 1 at the tip", u[on].min() >= -0.01 and u[on].max() <= 1.06,
      (u[on].min(), u[on].max()))
check("across the nail: within -1..1", np.abs(x[on]).max() <= 1.0)
check("no frame for a digit without vertices", NL.frame(digit, J, P, N, np.zeros(len(P)), body.up) is None)

# --- paint: the nail texels change, the rest of the finger keeps its colour, padding stays near the change
grey = np.full((256, 256, 3), 0.3, np.float32)
red = NL.Paint(colour=(0.6, 0.0, 0.0))
s = NL.Settings(fingernails=True, nails={"index_l": red})
out, cover, stats = NL.paint(grey, body, s)
changed = np.abs(out - grey).max(axis=2) > 1e-4
check("paint: the index fingernail is painted", stats["nails"] == ["index_l"], stats)
check("paint: the base image isn't changed in place", np.all(grey == 0.3))
check("paint: polish red where its cover is full", np.allclose(out[cover > 0.99], [0.6, 0.0, 0.0], atol=5e-3),
      int((cover > 0.99).sum()))
check("paint: a small share of the finger is nail", 0.002 < changed.mean() < 0.08, changed.mean())
rows, cols, tri, bary = NL.texels(UV, 256)
z = (bary[:, :, None] * P[T[tri]]).sum(axis=1)[:, 2]
check("paint: no texel of the palm side changed", not changed[rows[z < -0.1], cols[z < -0.1]].any())
check("paint: the gloss cover is 0 to 1 and only on the nail", cover.min() >= 0 and cover.max() <= 1
      and not (cover > 0.01)[~changed].any())
none, c0, st0 = NL.paint(grey, body, NL.Settings(fingernails=True, nails={}))
check("paint: a nail without paint settings is left as it is", np.array_equal(none, grey) and not c0.any())
skip, _, _ = NL.paint(grey, body, NL.Settings(fingernails=True, nails={"index_l": NL.Paint(skip=True)}))
check("paint: a skipped nail stays as it is", np.array_equal(skip, grey))
toes, _, _ = NL.paint(grey, body, NL.Settings(fingernails=False, toenails=True, nails={"index_l": red}))
check("paint: Fingernails off paints no fingernail", np.array_equal(toes, grey))
palm, _, stp = NL.paint(grey, body, NL.Settings(fingernails=False, palms=True, tint=(0.5, 0.3, 0.3), strength=1.0))
pch = np.abs(palm - grey).max(axis=2) > 1e-3
check("palms: the palm side (-z) is tinted", pch[rows[z < -0.5], cols[z < -0.5]].mean() > 0.9 and stp["palms"] > 0,
      pch[rows[z < -0.5], cols[z < -0.5]].mean())
check("palms: the back (+z) isn't", not pch[rows[z > 0.3], cols[z > 0.3]].any())
check("palms: the tint keeps within the colour range", palm.min() >= 0)
try:
    NL.paint(np.zeros((8, 16, 3), np.float32), body, s)
    check("paint refuses a texture that isn't square", False)
except ValueError:
    check("paint refuses a texture that isn't square", True)

# --- the styles, on a strip of nail texels: u from cuticle to tip, x across the middle
n = 200
uu = np.linspace(0.0, 1.0, n)
xx = np.zeros(n)
al = np.ones(n)
base = np.full((n, 3), 0.3)
col, cov = NL.polish(base, al, uu, xx, NL.Paint(style="PLAIN", colour=(1.0, 0.0, 0.0)), 1)
check("Plain: the colour over the nail, a hair of bare nail at the cuticle",
      np.allclose(col[uu > 0.2], [1, 0, 0]) and np.allclose(col[0], 0.3), col[0])
col, cov = NL.polish(base, al, uu, xx, NL.Paint(style="PLAIN", colour=(1, 0, 0), coverage=0.5), 1)
check("Coverage 0.5: the cuticle half bare, the tip half painted",
      np.allclose(col[uu < 0.45], 0.3) and np.allclose(col[uu > 0.6], [1, 0, 0]))
col, cov = NL.polish(base, al, uu, xx, NL.Paint(style="FRENCH", colour=(1, 0.8, 0.8), colour2=(1, 1, 1), tip=0.3), 1)
check("French: the tip in the second colour, the rest a sheer first colour",
      np.allclose(col[uu > 0.8], 1.0) and np.allclose(col[(uu > 0.2) & (uu < 0.6)],
                                                       0.3 * (1 - NL.FRENCH_BASE) + np.array([1, 0.8, 0.8])
                                                       * NL.FRENCH_BASE))
side = NL.polish(base[:1], al[:1], np.array([0.65]), np.array([0.95]),
                 NL.Paint(style="FRENCH", colour=(1, 0.8, 0.8), colour2=(1, 1, 1), tip=0.3), 1)[0]
mid = NL.polish(base[:1], al[:1], np.array([0.65]), np.array([0.0]),
                NL.Paint(style="FRENCH", colour=(1, 0.8, 0.8), colour2=(1, 1, 1), tip=0.3), 1)[0]
check("French: the smile line is deeper at the sides", np.allclose(side, 1.0) and not np.allclose(mid, 1.0))
col, _ = NL.polish(base, al, uu, xx, NL.Paint(style="TWO_COLOUR", colour=(1, 0, 0), colour2=(0, 0, 1), tip=0.4), 1)
check("Two Colour: the first colour from the cuticle, the second at the tip",
      np.allclose(col[(uu > 0.1) & (uu < 0.55)], [1, 0, 0]) and np.allclose(col[uu > 0.65], [0, 0, 1]))
xs = np.tile(np.linspace(-1, 1, 41), 41)
us = np.repeat(np.linspace(0, 1, 41), 41)
_, chip = NL.polish(np.full((len(us), 3), 0.3), np.ones(len(us)), us, xs, NL.Paint(style="CHIPPED"), 7)
_, chip2 = NL.polish(np.full((len(us), 3), 0.3), np.ones(len(us)), us, xs, NL.Paint(style="CHIPPED"), 7)
_, chip3 = NL.polish(np.full((len(us), 3), 0.3), np.ones(len(us)), us, xs, NL.Paint(style="CHIPPED"), 8)
bare = chip < 0.5
check("Chipped: some polish is gone, most of it stays", 0.02 < bare[us > 0.1].mean() < 0.5, bare[us > 0.1].mean())
check("Chipped: more is gone at the free edge than near the cuticle",
      bare[us > 0.8].mean() > bare[(us > 0.1) & (us < 0.4)].mean())
check("Chipped: the same seed chips the same, another seed elsewhere", np.array_equal(chip, chip2)
      and not np.array_equal(chip, chip3))
col, cov = NL.polish(base, al, uu, xx, NL.Paint(style="NATURAL"), 1)
check("Natural: a paler free edge, a nail bed close to the skin",
      col[-1].mean() > base[-1].mean() + 0.1 and np.abs(col[n // 3] - base[n // 3]).max() < 0.05)
col, cov = NL.polish(base, np.zeros(n), uu, xx, NL.Paint(colour=(1, 0, 0)), 1)
check("off the nail (alpha 0) nothing changes", np.allclose(col, base) and not cov.any())


# --- PNG
def unpng(data):
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    w, h, depth, kind = struct.unpack(">IIBB", data[16:26])
    raw = zlib.decompress(data[41:-12])
    ch = 1 if kind == 0 else 3
    rows = np.frombuffer(raw, np.uint8).reshape(h, w * ch + 1)
    return rows[:, 1:].reshape(h, w, ch) if ch == 3 else rows[:, 1:].reshape(h, w)


rgb8 = (np.arange(4 * 5 * 3) % 256).astype(np.uint8).reshape(4, 5, 3)
check("PNG: an RGB image round-trips", np.array_equal(unpng(NL.png(rgb8)), rgb8))
check("PNG: a greyscale image round-trips", np.array_equal(unpng(NL.png(rgb8[..., 0])), rgb8[..., 0]))


# --- the body DNA, when given
def dna_body(path):
    from mfb.core.skeleton import local_matrices, world_matrices
    from mfb.dna.reader import read_dna
    d = read_dna(path, blend_shapes=False, meshes={0})
    m, df = d.meshes[0], d.definition
    pts = np.asarray(m.positions, np.float64)
    tris, tuv = [], []
    for face in m.faces:
        vp, vu = m.layout_positions[face], m.layout_uvs[face]
        for k in range(1, len(face) - 1):
            tris.append((vp[0], vp[k], vp[k + 1]))
            tuv.append((vu[0], vu[k], vu[k + 1]))
    tris = np.array(tris)
    names = df.joint_names
    weights = {nm: np.zeros(len(pts)) for nm in names}
    for v, (js, ws) in enumerate(zip(m.skin_joints, m.skin_weights)):
        for j, w in zip(js, ws):
            weights[names[j]][v] = w
    wm = world_matrices(local_matrices(df.neutral_translations, df.neutral_rotations), df.joint_parents)
    up_axis = np.zeros(3)
    up_axis[list(d.descriptor.coordinate_system).index("up")] = 1.0      # MetaHuman DNA: y up
    return NL.Body(pts, NL.vertex_normals(pts, tris), tris, np.asarray(m.uvs, np.float64)[np.array(tuv)], weights,
                   {nm: wm[i][:3, 3] for i, nm in enumerate(names)}, tuple(up_axis)), len(pts)


if len(sys.argv) > 1:
    real, count = dna_body(sys.argv[1])
    print(f"body LOD 0: {count} vertices")
    check("the body's skeleton has every joint the masks need", not NL.needed(list(real.joints)),
          NL.needed(list(real.joints)))
    names = list(real.weights)
    sizes = {}
    for d in NL.digits():
        m = NL._part_weight(real, NL.members(names, d.prefix, d.side))
        fr = NL.frame(d, real.joints, real.positions, real.normals, m, real.up)
        if fr is None:
            check(f"{d.key}: a frame", False)
            continue
        tri_on = np.flatnonzero((m[real.triangles] > 0.05).all(axis=1))
        r, c, t, b = NL.texels(real.uvs[tri_on], 2048)
        pts = NL._blend(real.positions, real.triangles[tri_on], t, b)
        nrm = NL._blend(real.normals, real.triangles[tri_on], t, b)
        nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
        al, _, _ = NL.nail(fr, pts, nrm, NL._blend(m, real.triangles[tri_on], t, b))
        on = al > 0.5
        sizes[d.key] = int(on.sum())
        facing = float((nrm[on] @ fr.dorsal).mean()) if on.any() else 0.0
        away = float(((pts[on] - real.joints[d.last]) @ fr.along).min() / fr.length) if on.any() else 0.0
        check(f"{d.key}: its nail is on the back of the digit, past the last joint", on.sum() > 20 and facing > 0.6
              and away > 0.3, f"{int(on.sum())} texels at 2K, normal . dorsal {facing:.2f}, from {away:.2f}")
    for d in NL.digits():
        if d.side == "l" and d.key in sizes:
            other = sizes.get(d.key[:-1] + "r", 0)
            check(f"{d.key[:-2]}: left and right nails alike", abs(sizes[d.key] - other) <= 0.2 * max(other, 1),
                  (sizes[d.key], other))
    texture = np.full((2048, 2048, 3), 0.3, np.float32)
    every = NL.Settings(fingernails=True, toenails=True, nails={d.key: NL.Paint() for d in NL.digits()},
                        palms=True, soles=True)
    _, _, st = NL.paint(texture, real, every)
    check("the archetype: all 20 nails painted, palms and soles tinted", len(st["nails"]) == 20 and not st["missing"]
          and st["palms"] > 1000 and st["soles"] > 1000, st)

print(f"\n{'All passed' if not FAILS else f'{FAILS} failed'}")
sys.exit(1 if FAILS else 0)
