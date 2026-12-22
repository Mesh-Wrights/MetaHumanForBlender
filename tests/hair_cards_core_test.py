"""Hair Cards maths (core/hair_cards.py), in plain Python: no Blender, no Epic data.

python tests/hair_cards_core_test.py

Synthetic hair: strands resample evenly, clumps are found, one card follows each clump flat to the scalp and as wide as
it, the UVs read as Unreal's card importer reads them (HairCardsBuilder.cpp, after the FBX importer flips V), and the
strands drawn into the atlas give the coverage, depth, tangent, root-to-tip, seed and colour they should.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "addon"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _plainpath  # noqa: E402,F401  (mfb.core without Blender)
from mfb.core import hair_cards as H  # noqa: E402

results = []


def check(label, cond, detail=""):
    results.append(bool(cond))
    detail = str(detail)
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{' - ' + detail if detail else ''}")


def lying_clumps(centres_x, per=40, n=10, length=0.1, spread=0.004, seed=3):
    """Strands lying on a flat scalp (z = 0, normal +z), running along +y, in clumps around each x."""
    rng = np.random.default_rng(seed)
    pos, clump = [], []
    for c, cx in enumerate(centres_x):
        for _ in range(per):
            x = cx + rng.uniform(-spread, spread)
            z = rng.uniform(0.0005, 0.002)
            y = np.linspace(0.0, length * rng.uniform(0.9, 1.0), n)
            pos.append(np.stack([np.full(n, x), y, np.full(n, z)], 1))
            clump.append(c)
    S = len(pos)
    return H.HairStrands(np.full(S, n), np.concatenate(pos), np.full(S * n, 0.00004),
                         root_normals=np.tile((0.0, 0.0, 1.0), (S, 1))), np.array(clump)


# --- strands
sizes = np.array([3, 5])
pos = np.array([[0, 0, 0], [0, 0, 1], [0, 0, 3], [1, 0, 0], [1, 1, 0], [1, 2, 0], [1, 3, 0], [1, 4, 0]], float)
idx, nxt, frac, lengths = H.resample(sizes, pos, 4)
pts = H._lerp(pos, idx, nxt, frac)
check("resample: lengths of each strand", np.allclose(lengths, [3.0, 4.0]), lengths)
check("resample: points evenly spaced along each strand, ends kept",
      np.allclose(pts[0, :, 2], [0, 1, 2, 3]) and np.allclose(pts[1, :, 1], [0, 4 / 3, 8 / 3, 4]))
ok = H.usable_strands([1, 2, 2], np.array([[0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 1]], float))
check("strands with one point or no length are left out", ok.tolist() == [False, False, True], ok)
check("LOD card counts halve, at least one, at most four LODs",
      H.lod_card_counts(400, 3) == [400, 200, 100] and H.lod_card_counts(3, 4) == [3, 2, 1, 1]
      and len(H.lod_card_counts(10, 9)) == H.MAX_LODS)
sphere = np.random.default_rng(0).normal(size=(50, 3))
sphere /= np.linalg.norm(sphere, axis=1, keepdims=True)
nrm = H.scalp_normals(sphere * 0.1, sphere * 0.11)
check("without a surface, normals point away from the middle of the roots", (np.sum(nrm * sphere, 1) > 0.95).all())
seeds = H.strand_seed(np.arange(1000))
check("seeds: in [0, 1), spread out, the same every time", seeds.min() >= 0 and seeds.max() < 1
      and len(np.unique(seeds)) == 1000 and np.array_equal(seeds, H.strand_seed(np.arange(1000))))

# --- clumps
rng = np.random.default_rng(1)
blobs = np.concatenate([rng.normal(c, 0.05, (60, 3)) for c in ((0, 0, 0), (5, 0, 0), (0, 5, 0))])
lab = H.kmeans(blobs, 3, seed=0)
truth = np.repeat([0, 1, 2], 60)
check("k-means finds three separate blobs", all(len(np.unique(lab[truth == t])) == 1 for t in range(3))
      and len(np.unique(lab)) == 3)
check("k-means is deterministic for a seed", np.array_equal(lab, H.kmeans(blobs, 3, seed=0)))
check("k-means: more clusters than points gives one per point, none empty",
      sorted(H.kmeans(blobs[:5], 9).tolist()) == [0, 1, 2, 3, 4])
check("k-means on identical points: one cluster", len(np.unique(H.kmeans(np.zeros((20, 3)), 4))) == 1)

# --- cards on two clumps
hair, truth = lying_clumps([-0.02, 0.02])
opts = H.CardOptions(cards=2, segments=6, texture_size=512)
lods, warns = H.make_cards(hair, opts)
lod = lods[0]
check("two clumps make two cards, no warning", lod.cards == 2 and not warns, (lod.cards, warns))
m1 = opts.segments + 1
check("two vertices per row, one quad per segment, per card",
      lod.vertices.shape == (2 * 2 * m1, 3) and lod.faces.shape == (2 * opts.segments, 4))
cx = sorted(float(lod.vertices[lod.card_of_vertex == c, 0].mean()) for c in range(2))
check("each card lies over its clump", np.allclose(cx, [-0.02, 0.02], atol=0.002), cx)
v = lod.vertices
e1 = v[lod.faces[:, 1]] - v[lod.faces[:, 0]]
e2 = v[lod.faces[:, 3]] - v[lod.faces[:, 0]]
fn = np.cross(e1, e2)
fn /= np.linalg.norm(fn, axis=1, keepdims=True)
check("cards lie flat to the scalp, facing away from it", (fn[:, 2] > 0.99).all(), fn[:, 2].min())
w = np.linalg.norm(v[1::2] - v[::2], axis=1)
check("cards are about as wide as their clump (8 mm spread)", 0.005 < w.mean() < 0.012, f"{w.mean() * 1000:.2f} mm")
lens = [np.ptp(v[lod.card_of_vertex == c, 1]) for c in range(2)]
check("cards run as long as the clump's long strands", all(0.085 < L < 0.101 for L in lens), lens)

# shared vertices: none; each card is one connected strip
shared = set()
for c in range(2):
    verts = set(lod.faces[np.isin(lod.faces[:, 0], np.flatnonzero(lod.card_of_vertex == c))].ravel().tolist())
    shared |= verts & set(np.flatnonzero(lod.card_of_vertex != c).tolist())
check("cards share no vertex (Unreal finds each card by adjacent triangles)", not shared)

# --- UVs, read as Unreal reads them
uv = lod.uvs.copy()
uv_ue = np.stack([uv[:, 0], 1.0 - uv[:, 1]], 1)            # the FBX importer flips V
ok_ue = True
detail = ""
for c in range(2):
    sel = lod.card_of_vertex == c
    cu, cv = uv_ue[sel, 0], uv_ue[sel, 1]

    def groups(a):
        a = np.sort(a)
        return 1 + int((np.diff(a) >= H.MIN_UV_STEP).sum())

    gu, gv = groups(cu), groups(cv)
    main_v = gv > gu
    pos_c = lod.vertices[sel]
    root_rows = pos_c[np.isclose(cv, cv.min())]
    tip_rows = pos_c[np.isclose(cv, cv.max())]
    roots_near_scalp_roots = abs(root_rows[:, 1].mean()) < 0.005 and tip_rows[:, 1].mean() > 0.08
    if not (main_v and gv == m1 and gu == 2 and roots_near_scalp_roots):
        ok_ue = False
        detail = f"card {c}: U groups {gu}, V groups {gv}, root y {root_rows[:, 1].mean():.3f}"
check("Unreal reads each card along V: one row per segment, the lowest V' (top of the tile) at the roots",
      ok_ue, detail)
t = lod.tiles
check("tiles sit inside the atlas and don't overlap", (t[:, :2] >= 0).all() and (t[:, 0] + t[:, 2] <= 512).all()
      and (t[:, 1] + t[:, 3] <= 512).all() and not (
          (t[0, 0] < t[1, 0] + t[1, 2]) and (t[1, 0] < t[0, 0] + t[0, 2]) and
          (t[0, 1] < t[1, 1] + t[1, 3]) and (t[1, 1] < t[0, 1] + t[0, 3])))
check("no card too small for Unreal to read", H.uv_problems(t, opts.segments, 512) == 0)
check("a card under 1/1024 per row is counted", H.uv_problems(np.array([[0, 0, 20, 4]]), 8, 4096) == 1)
try:
    H.pack_atlas(np.ones((3000, 2)), 512, 4)
    check("too many cards for the texture: refused", False)
except H.CardsError as e:
    check("too many cards for the texture: refused, saying what to do", "fewer cards" in str(e), e)

# --- textures
tx = lod.textures
check("Depth, Coverage, Tangent and Attributes at the texture size, 1/1/3/4 channels, 8 bit; no colour, no "
      "Material", [tx[k].shape for k in ("Depth", "Coverage", "Tangent", "Attributes")]
      == [(512, 512, 1), (512, 512, 1), (512, 512, 3), (512, 512, 4)]
      and all(a.dtype == np.uint8 for a in tx.values()) and "Material" not in tx)
cov = tx["Coverage"][..., 0]
inside = np.zeros_like(cov, bool)
for x0, y0, tw, th in t:
    inside[y0:y0 + th, x0:x0 + tw] = True
check("strands are drawn only inside the tiles", cov[~inside].max() == 0 and cov[inside].max() > 0)
covered = cov > 0
check("depth: 1 where there is no hair, under 1 where there is", (tx["Depth"][~covered] == 255).all()
      and tx["Depth"][covered].mean() < 255)
tan = tx["Tangent"][covered].astype(float) / 127.5 - 1.0
check("tangent: along the card, root to tip (G near 1)", tan[:, 1].mean() > 0.95, tan.mean(0).round(3))
x0, y0, tw, th = t[0]
B = tx["Attributes"][..., 2].astype(float)
c0 = cov[y0:y0 + th, x0:x0 + tw] > 0
rows_u = [B[y0:y0 + th, x0:x0 + tw][r][c0[r]].mean() for r in range(th) if c0[r].any()]
check("CoordU rises from the root (top of the tile) to the tip", rows_u[-1] < 40 and rows_u[0] > 200,
      (rows_u[-1], rows_u[0]))
A = tx["Attributes"][..., 3][covered]
check("each strand has its own seed", len(np.unique(A)) > 20, len(np.unique(A)))
lods2, _ = H.make_cards(hair, opts)
check("the same hair gives the same cards and textures", all(np.array_equal(lods2[0].textures[k], tx[k]) for k in tx)
      and np.array_equal(lods2[0].vertices, lod.vertices))

# coverage: a strand one texel wide covers it, half a texel half of it
for frac_w, want in ((1.0, 255), (0.5, 128)):
    one = H.HairStrands(np.array([2]), np.array([[0, 0, 0], [0, 0.05, 0]], float), None,
                        root_normals=np.array([[0, 0, 1.0]]))
    o = H.CardOptions(cards=1, segments=2, width=0.004, texture_size=512, across_boost=1.0)
    L1 = H.make_cards(one, o)[0][0]
    texel = 0.004 / L1.tiles[0, 2]
    one.radius = np.full(2, texel * frac_w / 2.0)
    L1 = H.make_cards(one, o)[0][0]
    c = L1.textures["Coverage"][..., 0]
    middle = c[L1.tiles[0, 1] + 5:L1.tiles[0, 1] + L1.tiles[0, 3] - 5].max(axis=1)
    check(f"a strand {frac_w:g} texel wide covers {want / 255:.0%} of each texel it crosses",
          abs(int(np.median(middle)) - want) <= 3, int(np.median(middle)))

# depth: nearer the viewer is darker
S3 = np.array([[-0.0012, 0.0, 0.002], [0.0, 0.0, 0.0], [0.0012, 0.0, -0.001]])
pos3 = np.concatenate([np.stack([np.full(6, x), np.linspace(0, 0.05, 6), np.full(6, z)], 1) for x, _y, z in S3])
three = H.HairStrands(np.full(3, 6), pos3, np.full(18, 0.0001), root_normals=np.tile((0, 0, 1.0), (3, 1)))
L3 = H.make_cards(three, H.CardOptions(cards=1, segments=2, width=0.004, texture_size=512, across_boost=1.0))[0][0]
d = L3.textures["Depth"][..., 0]
x0, y0, tw, th = L3.tiles[0]
row = y0 + th // 2
cols = [x0 + int((xx / 0.004 + 0.5) * tw) for xx, _y, _z in S3]
dv = [int(d[row, cc]) for cc in cols]
# the card runs through the strands' middle (z = 0.33 mm): the strand at z = 0 is just behind it
check("depth: the strand in front of the card is darkest, the ones behind it lighter, in order", dv[0] < 40
      and 128 < dv[1] < 180 and dv[1] < dv[2] < 255, dv)

# colour
hair_c, _ = lying_clumps([0.0], per=20)
hair_c.color = np.tile((0.2, 0.1, 0.05), (len(hair_c.positions), 1))
Lc = H.make_cards(hair_c, H.CardOptions(cards=1, texture_size=512))[0][0]
mat = Lc.textures["Material"]
want = np.round(H.linear_to_srgb(np.array([0.2, 0.1, 0.05])) * 255)
got = mat[Lc.textures["Coverage"][..., 0] > 0][:, :3].mean(0)
check("Material: the strands' colour, sRGB", mat.shape == (512, 512, 4) and np.allclose(got, want, atol=1.5),
      (got.round(1), want))

# clumps from an attribute, LODs
lods_a, _ = H.make_cards(H.HairStrands(hair.sizes, hair.positions, hair.radius, root_normals=hair.root_normals,
                                       clumps=truth * 7 + 3), H.CardOptions(cards=50, lods=2, texture_size=512))
check("a clump attribute: one card per value at LOD 0 (whatever Cards says), merged at LOD 1",
      [L.cards for L in lods_a] == [2, 1], [L.cards for L in lods_a])
lods_k, _ = H.make_cards(lying_clumps([-0.03, -0.01, 0.01, 0.03])[0], H.CardOptions(cards=4, lods=3,
                                                                                    texture_size=512))
wid = [float(np.mean(np.linalg.norm(L.vertices[1::2] - L.vertices[::2], axis=1))) for L in lods_k]
check("lower LODs: fewer, wider cards", [L.cards for L in lods_k] == [4, 2, 1] and wid[0] < wid[1] < wid[2],
      ([L.cards for L in lods_k], [round(x * 1000, 1) for x in wid]))

# a strand straight out of the scalp: no NaN
up = H.HairStrands(np.array([4]), np.array([[0, 0, 0], [0, 0, 0.01], [0, 0, 0.02], [0, 0, 0.03]], float),
                   root_normals=np.array([[0, 0, 1.0]]))
Lu = H.make_cards(up, H.CardOptions(cards=1, texture_size=512))[0][0]
check("a strand straight out of the scalp still makes a card", np.isfinite(Lu.vertices).all()
      and np.linalg.norm(Lu.vertices[1] - Lu.vertices[0]) > 0.001)

# refusals
for label, call in (("a texture size Unreal-like tools don't offer", lambda: H.make_cards(hair, H.CardOptions(
        texture_size=1000))), ("no strands", lambda: H.make_cards(H.HairStrands(np.zeros(0, int), np.zeros((0, 3))),
                                                                  opts)),
        ("only one-point strands", lambda: H.make_cards(H.HairStrands(np.array([1]), np.zeros((1, 3))), opts))):
    try:
        call()
        check(f"refused: {label}", False)
    except H.CardsError as e:
        check(f"refused: {label}", True, e)

# PNG
for ch in (1, 3, 4):
    img = np.random.default_rng(ch).integers(0, 256, (7, 5, ch), dtype=np.uint8)
    data = H.png_bytes(img)
    back = H.read_png(data)
    colour_type = data[25]
    check(f"PNG with {ch} channel(s) reads back the same, colour type {colour_type}", np.array_equal(back, img)
          and colour_type == {1: 0, 3: 2, 4: 6}[ch])
img = np.zeros((4, 3, 1), np.uint8)
img[0] = 200                                           # the bottom row
raw = __import__("zlib").decompress(H.png_bytes(img)[41:-12])
check("PNG rows go top first: array row 0 (the bottom) is the file's last row", raw[-3:] == bytes([200] * 3)
      and raw[1:4] == bytes(3))
info = H.info(lod, opts, "Hair")
check("the info names Unreal's layout and slot order", info["texture_layout"] == "Card Default"
      and info["slots"] == ["Depth", "Coverage", "Tangent", "Attributes", "Material", "Auxiliary"]
      and info["cards"] == 2)

print(f"\n{sum(results)}/{len(results)} checks passed")
sys.exit(0 if all(results) else 1)
