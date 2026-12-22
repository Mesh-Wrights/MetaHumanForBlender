"""Grow Hair maths (core/hair_regions.py) and its region data (data/hair_regions.json), in plain Python: no Blender,
no Epic data. Regions weigh the right places in UV space, mirror, comb and skip the face's holes; roots come at the
density asked on any unit; strands leave the skin at the lift angle along the comb and lie down toward the tip.

python tests/hair_regions_core_test.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "addon"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _plainpath  # noqa: E402,F401  (mfb.core without Blender)
from mfb.core import hair_regions as H  # noqa: E402

results = []


def check(label, cond, detail=""):
    results.append(bool(cond))
    detail = str(detail)
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{' - ' + detail if detail else ''}")


# --- the shipped data
data = H.load()
check("the regions the issue names are all there", set(data.regions) == {
    "scalp", "hairline", "sideburns", "brows", "beard", "moustache", "peach_fuzz"}, sorted(data.regions))
check("styles: the issue's examples are there", {"BROWS_SHORT", "BEARD_FULL", "STUBBLE", "PEACH_FUZZ",
                                                 "SCALP_SHORT"} <= set(data.styles), sorted(data.styles))
check("every style names a region and has sizes above 0", all(
    s.region in data.regions and s.density > 0 and s.length_mm > 0 and s.width_mm > 0 and s.points >= 2
    and 0 < s.viewport_share <= 1 and 0 <= s.lie <= 1 for s in data.styles.values()))
names = {}
for r in data.regions.values():
    names.setdefault(r.group_id, set()).add(r.group_name)
check("regions sharing a group ID share its name (one Unreal group, one name)",
      all(len(v) == 1 for v in names.values()), names)
check("every region has an include outline inside the UV square (give or take the fold margin)", all(
    r.include and all(((p >= -0.1) & (p <= 1.1)).all() for p in r.include + r.exclude)
    for r in data.regions.values()))
check("dense hair shows a share in the viewport", data.styles["PEACH_FUZZ"].viewport_share < 0.5)

# --- polygons
sq = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
pts = np.array([[0.5, 0.5], [0.9, 0.5], [1.5, 0.5], [-0.25, 0.0]])
check("inside: even-odd", H.inside(pts, sq).tolist() == [True, True, False, False])
check("signed distance: + inside, - outside", np.allclose(H.signed_distance(pts, sq), [0.5, 0.1, -0.5, -0.25]))

# --- weights: landmarks of the shared head layout
brows, beard, fuzz, scalp = (data.regions[k] for k in ("brows", "beard", "peach_fuzz", "scalp"))
w = H.uv_weights(brows, [[0.62, 0.687], [0.38, 0.687], [0.5, 0.8], [0.62, 0.62]])
check("brows: over both eyes, not between them nor on the eye", w[0] > 0.99 and w[1] > 0.99 and w[2] == 0
      and w[3] == 0, w.round(2).tolist())
w = H.uv_weights(beard, [[0.5, 0.33], [0.7, 0.4], [0.5, 0.41], [0.5, 0.62]])
check("beard: on the chin and cheek, not on the lips or the nose", w[0] > 0.99 and w[1] > 0.99 and w[2] == 0
      and w[3] == 0, w.round(2).tolist())
w = H.uv_weights(fuzz, [[0.62, 0.62], [0.5, 0.5], [0.5, 0.41], [0.6, 0.75]])
check("peach fuzz: not in the eye, the nostrils or on the lips; on the forehead",
      w[0] == 0 and w[1] == 0 and w[2] == 0 and w[3] > 0.99, w.round(2).tolist())
w = H.uv_weights(scalp, [[0.5, 0.95], [0.02, 0.6], [0.98, 0.6], [0.5, 0.6]])
check("scalp: top and back of the head (both sides of the back seam), not the face",
      w[0] > 0.99 and w[1] > 0.99 and w[2] > 0.99 and w[3] == 0, w.round(2).tolist())
rng = np.random.default_rng(1)
uv = rng.random((500, 2))
mirrored = uv.copy()
mirrored[:, 0] = 1 - uv[:, 0]
check("mirrored regions weigh both halves alike", all(np.allclose(H.uv_weights(r, uv), H.uv_weights(r, mirrored))
                                                      for r in data.regions.values()))
check("no seam down the middle of the face: the beard is whole at u = 0.5",
      H.uv_weights(beard, [[0.5, 0.3]])[0] > 0.99 and H.uv_weights(scalp, [[0.5, 0.9]])[0] > 0.99)
w = H.uv_weights(brows, np.stack([np.linspace(0.6, 0.6, 50), np.linspace(0.64, 0.72, 50)], 1))
check("soft edge: weights fall off smoothly, not in a step", len(np.unique(w.round(3))) > 5
      and np.all(w >= 0) and np.all(w <= 1))

# --- comb
d = H.comb(brows, [[0.65, 0.69], [0.35, 0.69]])
check("comb: unit vectors", np.allclose(np.linalg.norm(d, axis=1), 1.0))
check("comb: brows grow outward on both sides (mirrored du)", d[0, 0] > 0.8 and d[1, 0] < -0.8, d.round(2).tolist())
d = H.comb(data.regions["beard"], [[0.5, 0.3]])
check("comb: the beard grows down on the chin", d[0, 1] < -0.9, d.round(2).tolist())

# --- skin island
# two quads sharing an edge (one island of 2 faces) and a lone quad elsewhere in UV space on the same vertices
cv = np.array([0, 1, 2, 3, 1, 4, 5, 2, 0, 1, 2, 3])
cuv = np.array([[0, 0], [1, 0], [1, 1], [0, 1], [1, 0], [2, 0], [2, 1], [1, 1],
                [5, 5], [6, 5], [6, 6], [5, 6]], float)
check("skin: the largest UV island; the same vertices with other UVs are another island",
      H.skin_faces([4, 4, 4], cv, cuv).tolist() == [True, True, False])


# --- growing on a flat sheet: 10 x 10 cm in a mesh in metres (UV = x, y in metres * 10)
def sheet(n=20, size=0.1, z=0.0):
    xs = np.linspace(0, size, n + 1)
    gx, gy = np.meshgrid(xs, xs)
    p = np.stack([gx.ravel(), gy.ravel(), np.full(gx.size, z)], 1)
    tris = []
    for j in range(n):
        for i in range(n):
            a, b, c, e = j * (n + 1) + i, j * (n + 1) + i + 1, (j + 1) * (n + 1) + i + 1, (j + 1) * (n + 1) + i
            tris += [(a, b, c), (a, c, e)]
    tris = np.array(tris)
    uv = p[:, :2] / size
    return p, tris, uv[tris]


p, tris, tri_uv = sheet()
flat = H.Region("flat", "Flat", 0, "Flat", False, 0.0, [sq * 2 - 0.5], [], np.array([[0.5, 0.5, 0.0, 1.0]]))
style = H.Style("T", "Test", "flat", density=50, length_mm=10, length_random=0.0, width_mm=0.1, tip_width=0.5,
                lift_deg=30, lie=0.5, spread_deg=0.0, points=5)
g = H.grow(style, flat, p, tris, tri_uv, np.ones(len(p)), unit_mm=0.001, seed=3)
n = len(g.sizes)
check("density: about 50 per cm² over 100 cm²", abs(n - 5000) < 5000 * 0.05, n)
check("area reported in cm²", abs(g.area_cm2 - 100) < 1e-6, g.area_cm2)
pos = g.positions.reshape(n, 5, 3)
check("roots on the surface, strands above it", np.allclose(pos[:, 0, 2], 0) and np.all(pos[:, 1:, 2] > 0))
seg = pos[:, 1] - pos[:, 0]
ang = np.degrees(np.arcsin(seg[:, 2] / np.linalg.norm(seg, axis=1)))
check("strands leave the skin at the lift angle", np.allclose(ang, ang.mean(), atol=7) and 20 < ang.mean() < 40,
      f"{ang.mean():.1f}°")
last = pos[:, -1] - pos[:, -2]
check("and lie down toward the tip", np.all(last[:, 2] / np.linalg.norm(last, axis=1) < seg[:, 2]
                                             / np.linalg.norm(seg, axis=1)))
check("comb +v grows along +y here", np.all(seg[:, 1] > 0) and np.abs(seg[:, 0]).max() < 1e-9)
length = np.linalg.norm(np.diff(pos, axis=1), axis=2).sum(1)
check("strand length is the length asked (mm, in the surface's units)", np.allclose(length, 0.010), length[:3])
check("radius: half the width at the root, thinner at the tip", np.isclose(g.radius[0], 0.00005)
      and np.isclose(g.radius[4], 0.000025))
check("root UVs where the roots are", np.allclose(g.root_uv, pos[:, 0, :2] / 0.1, atol=1e-9))
check("every strand has the style's points", set(g.sizes.tolist()) == {5} and len(g.positions) == n * 5)
g2 = H.grow(style, flat, p, tris, tri_uv, np.ones(len(p)), unit_mm=0.001, seed=3)
check("the same seed grows the same hair", np.array_equal(g.positions, g2.positions))

# the same sheet in centimetres: the same hair, 100 times larger in the units
g_cm = H.grow(style, flat, p * 100, tris, tri_uv, np.ones(len(p)), unit_mm=0.1, seed=3)
check("centimetres: the same strands per cm² and the same mm",
      len(g_cm.sizes) == n and np.allclose(g_cm.positions, g.positions * 100), len(g_cm.sizes))

half = (p[:, 0] < 0.05).astype(float)
g = H.grow(style, flat, p, tris, tri_uv, half, unit_mm=0.001, seed=4)
roots = g.positions.reshape(-1, 5, 3)[:, 0]
check("painted weights: no roots where the weight is 0", np.all(roots[:, 0] < 0.05 + 0.1 / 20 + 1e-9))
g = H.grow(style, flat, p, tris, tri_uv, np.full(len(p), 0.5), unit_mm=0.001, seed=5)
check("half the weight, about half the strands", abs(len(g.sizes) - 2500) < 2500 * 0.08, len(g.sizes))
ok = np.zeros(len(tris), bool)
ok[: len(tris) // 2] = True
g = H.grow(style, flat, p, tris, tri_uv, np.ones(len(p)), unit_mm=0.001, tri_ok=ok, seed=6)
check("only triangles on the skin grow hair", np.all(ok[g.triangles]) and abs(len(g.sizes) - 2500) < 250,
      len(g.sizes))
g = H.grow(style, flat, p, tris, tri_uv, np.zeros(len(p)), unit_mm=0.001)
check("an empty region grows nothing", len(g.sizes) == 0)
g = H.grow(style, flat, p, tris, tri_uv, np.ones(len(p)), unit_mm=0.001, density=10, length_mm=4, width_mm=0.2)
check("density, length and width given override the style's", abs(len(g.sizes) - 1000) < 120
      and np.allclose(np.linalg.norm(np.diff(g.positions.reshape(-1, 5, 3), axis=1), axis=2).sum(1), 0.004)
      and np.isclose(g.radius[0], 0.0001))
try:
    H.grow(style, flat, p, tris, tri_uv, np.ones(len(p)), unit_mm=0.001, density=1e6)
    refused = False
except ValueError as exc:
    refused = "lower the density" in str(exc)
check("too many strands: refused, saying what to do", refused)
spread = H.Style("S", "S", "flat", density=50, length_mm=10, spread_deg=20, points=3)
g = H.grow(spread, flat, p, tris, tri_uv, np.ones(len(p)), unit_mm=0.001, seed=7)
s = g.positions.reshape(-1, 3, 3)
d = s[:, 1, :2] - s[:, 0, :2]
turn = np.degrees(np.arctan2(d[:, 0], d[:, 1]))
check("spread turns strands about the normal, around the comb", 10 < turn.std() < 30 and abs(turn.mean()) < 2,
      f"{turn.std():.1f}°")

print(f"{sum(results)} passed, {len(results) - sum(results)} failed")
sys.exit(0 if all(results) else 1)
