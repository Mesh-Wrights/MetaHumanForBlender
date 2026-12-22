"""Hairstyle Library maths and file (core/hair_style.py), in plain Python: no Blender, no Epic data.

    python tests/hair_style_core_test.py

A made-up scalp (part of an ellipsoid, with a UV layout) stands in for the MetaHuman head; strands grow on it. Checks
the skin's frames, the round trip of a style onto the same head, onto the head at another unit size and moved, the fit
onto a head of another shape, the packing of the points, and the file: written, read back, refused when it isn't one.
"""
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "addon"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _plainpath  # noqa: E402,F401  (mfb.core without Blender)
from mfb.core import hair_style as H  # noqa: E402
from mfb.core.refit import closest_points  # noqa: E402

results = []


def check(label, cond, detail=""):
    results.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{' - ' + str(detail) if detail != '' else ''}")


def scalp(radii=(0.08, 0.1, 0.12), rows=14, cols=28):
    """(verts, tris, corner_uvs): the top of an ellipsoid (metres), its corners counter-clockwise seen from outside,
    UVs laid out as longitude and latitude in 0..1, none overlapping."""
    lat = np.linspace(np.radians(5), np.radians(80), rows)
    lon = np.linspace(0.0, np.radians(300), cols)
    la, lo = np.meshgrid(lat, lon, indexing="ij")
    verts = np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], -1).reshape(-1, 3) * radii
    uvs = np.stack([lo / lo.max(), la / la.max()], -1).reshape(-1, 2)
    tris = []
    for i in range(rows - 1):
        for j in range(cols - 1):
            a, b, c, d = i * cols + j, i * cols + j + 1, (i + 1) * cols + j + 1, (i + 1) * cols + j
            tris += [(a, b, c), (a, c, d)]
    tris = np.array(tris)
    return verts, tris, uvs[tris]


def nearest(points, verts, tris):
    """(nearest point, triangle, face normal) of each point on the mesh, by brute force."""
    a, b, c = (verts[tris[:, k]] for k in range(3))
    best_d = np.full(len(points), np.inf)
    best_q, best_t = np.zeros((len(points), 3)), np.zeros(len(points), np.int64)
    for t in range(len(tris)):
        q, _ = closest_points(points, np.repeat(a[t:t + 1], len(points), 0), np.repeat(b[t:t + 1], len(points), 0),
                              np.repeat(c[t:t + 1], len(points), 0))
        d = np.linalg.norm(points - q, axis=1)
        better = d < best_d
        best_d[better], best_q[better], best_t[better] = d[better], q[better], t
    fn = np.cross(b - a, c - a)
    fn /= np.linalg.norm(fn, axis=1, keepdims=True)
    return best_q, best_t, fn[best_t]


def bary3(p, verts, tris, t):
    a, b, c = (verts[tris[t, k]] for k in range(3))
    v0, v1, v2 = b - a, c - a, p - a
    d00, d01, d11 = (v0 * v0).sum(1), (v0 * v1).sum(1), (v1 * v1).sum(1)
    d20, d21 = (v2 * v0).sum(1), (v2 * v1).sum(1)
    den = d00 * d11 - d01 * d01
    v, w = (d11 * d20 - d01 * d21) / den, (d00 * d21 - d01 * d20) / den
    return np.stack([1 - v - w, v, w], 1)


def find_uv(uv, corner_uvs):
    """(triangle, weights) of each UV point: the UV triangle holding it (brute force)."""
    tri = np.zeros(len(uv), np.int64)
    w = np.zeros((len(uv), 3))
    for t in range(len(corner_uvs)):
        a, b, c = corner_uvs[t]
        bw = H.barycentric_2d(uv, np.repeat(a[None], len(uv), 0), np.repeat(b[None], len(uv), 0),
                              np.repeat(c[None], len(uv), 0))
        back = bw[:, :1] * a + bw[:, 1:2] * b + bw[:, 2:] * c
        inside = np.linalg.norm(back - uv, axis=1) < 1e-9
        tri[inside], w[inside] = t, bw[inside]
    return tri, w


def grow(verts, tris, n=60, points=12, seed=3):
    """Strands on the scalp: roots on random triangles, the first third along the skin a little above it, then out
    and down. (points (P, 3), sizes (S,))."""
    rng = np.random.default_rng(seed)
    t = rng.integers(0, len(tris), n)
    w = rng.dirichlet((2, 2, 2), n)
    root = (verts[tris[t]] * w[:, :, None]).sum(1)
    normal = H.at_bary(H.vertex_normals(verts, tris), t, w, tris)
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    side = np.cross(normal, [0.0, 0.0, 1.0])
    side /= np.linalg.norm(side, axis=1, keepdims=True) + 1e-12
    sizes = rng.integers(points - 3, points + 1, n)
    out = []
    for s in range(n):
        p = [root[s]]
        for k in range(1, sizes[s]):
            step = 0.004 * side[s] + (0.0006 if k < sizes[s] // 3 else 0.003) * normal[s] + [0, 0, -0.002 * (k > 4)]
            p.append(p[-1] + step)
        out += p
    return np.array(out), sizes, t, w


verts, tris, corner_uvs = scalp()
normals = H.vertex_normals(verts, tris)
tangents = H.vertex_tangents(verts, tris, corner_uvs)

# --- the skin's frame
out_dir = verts / np.array([0.08, 0.1, 0.12]) ** 2               # the ellipsoid's outward normal direction
check("vertex normals point out of the skin", (np.einsum("ij,ij->i", normals, out_dir / np.linalg.norm(
    out_dir, axis=1, keepdims=True)) > 0.95).all())
tw = np.random.default_rng(1).dirichlet((1, 1, 1), len(tris))
F = H.frames(np.arange(len(tris)), tw, tris, normals, tangents)
check("frames are rotations: orthonormal, right-handed", np.allclose(np.einsum("nji,njk->nik", F, F), np.eye(3),
                                                                     atol=1e-9) and np.allclose(np.linalg.det(F), 1))
check("a frame's z is the skin's normal, its x the UV's u direction", np.allclose(
    F[:, :, 2], H._unit(H.at_bary(normals, np.arange(len(tris)), tw, tris))) and (np.einsum(
        "ij,ij->i", F[:, :, 0], H._unit(H.at_bary(tangents, np.arange(len(tris)), tw, tris))) > 0.99).all())
flat_t = np.zeros_like(tangents)
Ff = H.frames(np.arange(len(tris)), tw, tris, normals, flat_t)
check("without a u direction the frame is still a rotation about the normal", np.allclose(
    np.linalg.det(Ff), 1) and np.allclose(Ff[:, :, 2], F[:, :, 2]))

# --- UVs: from a skin point and back
uv = H.uv_at(np.arange(len(tris)), tw, corner_uvs)
t_back, w_back = find_uv(uv[:200], corner_uvs)
check("a skin point's UV finds its triangle and weights again", (t_back == np.arange(200)).all()
      and np.allclose(w_back, tw[:200], atol=1e-9))
check("barycentric_2d clips a point outside to the triangle", np.allclose(
    H.barycentric_2d([[2.0, 0.0]], [[0, 0]], [[1, 0]], [[0, 1]]), [[0, 1, 0]]))

# --- strands on the same head, at another unit size, and moved
pts, sizes, rt, rw = grow(verts, tris)
starts = H.root_indices(sizes)
check("root_indices and strand_of_points", starts[0] == 0 and (np.diff(starts) == sizes[:-1]).all()
      and (H.strand_of_points(sizes)[starts] == np.arange(len(sizes))).all())
foot = H.at_bary(verts, rt, rw, tris)
frame = H.frames(rt, rw, tris, normals, tangents)
local = H.encode(pts, sizes, foot, frame, 1.0)
check("a root is at its foot (0, 0, 0) in its frame", np.abs(local[starts]).max() < 1e-12)
check("a style comes back where it was on the same head", np.abs(H.place(local, sizes, foot, frame, 1.0)
                                                                  - pts).max() < 1e-12)
v_cm = verts * 100.0
pts_cm = H.place(local, sizes, H.at_bary(v_cm, rt, rw, tris), H.frames(
    rt, rw, tris, H.vertex_normals(v_cm, tris), H.vertex_tangents(v_cm, tris, corner_uvs)), 100.0)
check("on the head at 1 unit = 1 cm, the same strands in centimetres", np.abs(pts_cm - pts * 100).max() < 1e-9)
local_cm = H.encode(pts_cm, sizes, H.at_bary(v_cm, rt, rw, tris), H.frames(
    rt, rw, tris, H.vertex_normals(v_cm, tris), H.vertex_tangents(v_cm, tris, corner_uvs)), 0.01)
check("saved from a centimetre head, a style is in metres all the same", np.abs(local_cm - local).max() < 1e-12)
ang = np.radians(30)
R = np.array([[np.cos(ang), -np.sin(ang), 0], [np.sin(ang), np.cos(ang), 0], [0, 0, 1]])
v_mv = verts @ R.T + [0.3, -1.0, 1.6]
pts_mv = H.place(local, sizes, H.at_bary(v_mv, rt, rw, tris), H.frames(
    rt, rw, tris, H.vertex_normals(v_mv, tris), H.vertex_tangents(v_mv, tris, corner_uvs)), 1.0)
check("on a turned and moved head the strands turn and move with it",
      np.abs(pts_mv - (pts @ R.T + [0.3, -1.0, 1.6])).max() < 1e-12)

# --- heights and the fit
q, qt, qn = nearest(pts, verts, tris)
h = H.heights(pts, q, qn)
near = np.abs(h) < H.FIT_WITHIN
check("heights: the roots are on the skin, the strands above it", np.abs(h[starts]).max() < 1e-9
      and (h > -1e-9).all(), f"roots {np.abs(h[starts]).max():.1e} m, points {h.min():.1e} .. {h.max():.4f} m")
above = np.array([[0.5, 0.3, 0.3]])
n1, n2 = np.array([[0.0, 0.0, 1.0]]), np.array([[0.0, 1.0, 0.0]])
on_edge = np.array([[0.5, 0.0, 0.0]])
check("a point above an edge: the same height and way out whichever face is found",
      np.isclose(H.heights(above, on_edge, n1), H.heights(above, on_edge, n2)).all()
      and np.allclose(H.outward(above, on_edge, n1), H.outward(above, on_edge, n2))
      and np.isclose(H.heights(above, on_edge, n1)[0], np.hypot(0.3, 0.3))
      and H.heights(-above, on_edge, n1)[0] < 0 and np.allclose(H.outward(on_edge, on_edge, n2), n2))
same = H.fit(pts, sizes, h, q, qn, H.FIT_WITHIN)
check("fitting a style to the head it was made on changes nothing", np.abs(same - pts).max() < 1e-9,
      f"{np.abs(same - pts).max():.2e} m")
check("fit within 0 changes nothing", np.array_equal(H.fit(pts, sizes, h, q, qn, 0.0), pts))

v_big = verts * [1.12, 1.05, 0.95]                 # another head shape: wider, a little flatter
n_big, t_big = H.vertex_normals(v_big, tris), H.vertex_tangents(v_big, tris, corner_uvs)
f_big = H.at_bary(v_big, rt, rw, tris)
placed = H.place(local, sizes, f_big, H.frames(rt, rw, tris, n_big, t_big), 1.0)
q2, _, n2 = nearest(placed, v_big, tris)
fitted = H.fit(placed, sizes, h, q2, n2, H.FIT_WITHIN)
q3, _, n3 = nearest(fitted, v_big, tris)
h_after = H.heights(fitted, q3, n3)
h_before = H.heights(placed, q2, n2)
on_skin = h < 0.002                                # points that lay on the skin, within 2 mm
err_before = np.abs(h_before - h)[on_skin].max()
err_after = np.abs(h_after - h)[on_skin].max()
check("on another head shape, the roots grow from its skin", np.abs(fitted[starts] - f_big).max() < 1e-9
      and np.abs(h_after[starts]).max() < 1e-9)
check("points that lay on the skin keep their height above the new skin", err_after < 0.3e-3 and err_after
      < err_before, f"worst {err_after * 1000:.3f} mm, {err_before * 1000:.3f} mm before the fit")
check("no point that was above the skin ends up under it", (h_after[h > 0.0005] > 0).all())
check("each segment keeps its length", np.abs(H.segment_lengths(fitted, sizes) - H.segment_lengths(pts, sizes)
                                              ).max() < 1e-12)
tip_dir = []
for s in range(len(sizes)):
    e = starts[s] + sizes[s] - 1
    a1, b1 = fitted[e] - fitted[e - 1], placed[e] - placed[e - 1]
    tip_dir.append(np.dot(a1, b1) / np.linalg.norm(a1) / np.linalg.norm(b1))
check("the ends of the strands keep their shape", min(tip_dir) > 0.98, f"worst cosine {min(tip_dir):.4f}")
settled = H.settle(fitted, h, q3, n3, H.FIT_WITHIN)
q4, _, n4 = nearest(settled, v_big, tris)
h_settled = H.heights(settled, q4, n4)
seg_change = np.abs(H.segment_lengths(settled, sizes) - H.segment_lengths(pts, sizes)).max()
check("settle: points that lay on the skin get their height back, the segments change a little",
      np.abs(h_settled - h)[on_skin].max() <= err_after and np.abs(h_settled - h)[on_skin].max() < 0.05e-3
      and seg_change < 0.2e-3, f"worst {np.abs(h_settled - h)[on_skin].max() * 1000:.4f} mm, segments within "
                               f"{seg_change * 1000:.4f} mm")
check("settle on the head the style was made on changes nothing", np.abs(H.settle(pts, h, q, qn, H.FIT_WITHIN)
                                                                          - pts).max() < 1e-12)
h_far = np.where(near, h, np.inf)
check("points with no height (not near the skin) follow the strand", np.isfinite(
    H.fit(placed, sizes, h_far, q2, n2, H.FIT_WITHIN)).all())

# --- keep_lengths on its own
line = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0], [0, 0, 0], [0, 1, 0]], float)
moved = line + [[0, 0, 0], [0, 1, 0], [0, 1, 0], [0, 0, 0], [0, 0, 0]]
kept = H.keep_lengths(moved, [3, 2], H.segment_lengths(line, [3, 2]))
check("keep_lengths: segments back to their lengths, roots stay", np.allclose(H.segment_lengths(kept, [3, 2]),
                                                                              [0, 1, 1, 0, 1])
      and np.allclose(kept[[0, 3]], line[[0, 3]]))

# --- packing
packed = H.pack(local, sizes)
check("points packed as whole micrometres, each less the one before", packed.dtype == np.int32 and
      np.abs(H.unpack(packed, sizes) - local).max() <= 0.5e-6 + 1e-12 and np.abs(packed[starts]).max() <= 1
      and np.abs(np.delete(packed, starts, axis=0)).max() < 10000)
check("pack and unpack: no strands", H.unpack(H.pack(np.zeros((0, 3)), []), []).shape == (0, 3))

# --- the file
tmp = Path(tempfile.mkdtemp(prefix="hair_style_"))
rng = np.random.default_rng(7)
radius = rng.uniform(0.00003, 0.00006, len(pts))
color = rng.uniform(0, 1, (len(sizes), 4)).astype(np.float32)
part = H.Part("Scalp hair", sizes, H.uv_at(rt, rw, corner_uvs), local, np.where(near, h, np.inf),
              [H.Attribute("radius", "POINT", "FLOAT", radius), H.Attribute("color", "CURVE", "FLOAT_COLOR", color),
               H.Attribute("clump", "CURVE", "INT", np.arange(len(sizes)))], ["Hair_MAT"])
brows = H.Part("Brows", sizes[:5], part.root_uv[:5], local[:int(sizes[:5].sum())],
               np.zeros(int(sizes[:5].sum())))
thumb = rng.integers(0, 255, (H.THUMB_SIZE, H.THUMB_SIZE, 4), dtype=np.uint8)
style = H.Style("Short Crop", [part, brows], thumb, {"tool": "test", "head": {"vertices": len(verts)}})
path = tmp / H.file_name(style.name)
size = H.write_style(path, style)
check("file name from the style's name", path.name == "Short Crop.mfbhair" and H.file_name("a/b:c?") ==
      "a_b_c_.mfbhair" and H.file_name("  ") == "Style.mfbhair")
back = H.read_style(path)
bp = back.parts[0]
check("read back: name, parts, strands", back.name == "Short Crop" and [p.name for p in back.parts] ==
      ["Scalp hair", "Brows"] and back.strands == style.strands and np.array_equal(bp.sizes, sizes))
check("read back: points within half a micrometre, root UVs and heights", np.abs(bp.local - local).max() <= 5e-7
      and np.abs(bp.root_uv - part.root_uv).max() < 1e-6 and np.abs(bp.height[near] - h[near]).max() <= 5e-7
      and np.isinf(bp.height[~near]).all())
names = {a.name: a for a in bp.attributes}
check("read back: attributes by domain and type, materials", set(names) == {"radius", "color", "clump"}
      and np.allclose(names["radius"].values, radius) and names["color"].values.shape == (len(sizes), 4)
      and names["clump"].domain == "CURVE" and bp.materials == ["Hair_MAT"])
meta, th = H.read_summary(path)
check("the summary: settings and thumbnail without the strands", meta["name"] == "Short Crop" and
      meta["strands"] == style.strands and th is not None and np.array_equal(th, thumb)
      and meta["info"]["head"]["vertices"] == len(verts))

big = 20000
bsz = np.full(big, 32)
bl = np.tile(np.cumsum(rng.normal(0, 0.003, (32, 3)), 0), (big, 1)) + rng.normal(0, 0.0005, (big * 32, 3))
bh = np.where(rng.uniform(0, 1, big * 32) < 0.3, rng.uniform(0, 0.02, big * 32), np.inf)
bigpath = tmp / "big.mfbhair"
nbytes = H.write_style(bigpath, H.Style("Big", [H.Part("Hair", bsz, rng.uniform(0, 1, (big, 2)), bl, bh)]))
raw = big * 32 * 3 * 4
check("a big groom's file: smaller than its points as plain floats", nbytes < 0.8 * raw,
      f"{big} strands x 32 points: {nbytes / 1e6:.1f} MB, {raw / 1e6:.1f} MB as float32, "
      f"{nbytes / (big * 32):.1f} bytes a point")


def refused(p, text):
    try:
        H.read_style(p)
    except H.StyleError as exc:
        return text in str(exc)
    return False


(tmp / "junk.mfbhair").write_bytes(b"not a zip")
check("a file that isn't a style: refused, saying so", refused(tmp / "junk.mfbhair", "not a hairstyle file"))
cut = tmp / "cut.mfbhair"
cut.write_bytes(path.read_bytes()[:2000])
check("a damaged (cut short) style: refused", refused(cut, "damaged") or refused(cut, "not a hairstyle file"))
np.savez(tmp / "other.npz", meta=np.frombuffer(b'{"format": "something"}', np.uint8))
check("an .npz of something else: refused", refused(tmp / "other.npz", "not a hairstyle file"))
newer = tmp / "newer.mfbhair"
np.savez(open(newer, "wb"), meta=np.frombuffer(f'{{"format": "{H.FORMAT}", "version": 99, "parts": []}}'.encode(),
                                               np.uint8))
check("a style from a newer add-on: refused, saying to update", refused(newer, "newer MetaHuman for Blender"))
try:
    H.write_style(tmp / "bad.mfbhair", H.Style("Bad", [H.Part("x", np.array([3]), np.zeros((1, 2)), np.zeros((2, 3)),
                                                                np.zeros(2))]))
    ok = False
except H.StyleError as exc:
    ok = "don't match" in str(exc)
check("writing strand arrays that don't match: refused, no file left", ok and not (tmp / "bad.mfbhair").exists()
      and not (tmp / "bad.mfbhair.tmp").exists())

print(f"\n{sum(results)}/{len(results)} checks passed")
sys.exit(0 if all(results) else 1)
