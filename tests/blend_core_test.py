"""Character Blend maths (core/blend.py): the regions, how the mixes lay over each other, lining up and blending.

python tests/blend_core_test.py [<head.dna> [<another head.dna>]]

With a head DNA, it also checks the regions on its LOD 0 mesh against the head's own landmarks, and blends it with a
moved and reshaped copy of itself; with a second head DNA, it blends the two.
"""
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "addon"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _plainpath  # noqa: E402,F401  (mfb.dna / mfb.core without Blender)
from mfb.core import blend as B  # noqa: E402

results = []


def check(label, cond, detail=""):
    results.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{' - ' + str(detail) if detail != '' else ''}")


R = {name: i for i, name in enumerate(B.REGIONS)}

# --- ellipse_weight: 1 inside, smooth fade outside, 0 beyond the fade
shape = (((0.5, 0.5), (0.1, 0.2)),)
uv = np.array([[0.5, 0.5], [0.599, 0.5], [0.5, 0.699], [0.62, 0.5], [0.64, 0.5], [0.66, 0.5], [0.9, 0.9]])
w = B.ellipse_weight(uv, shape, 0.5)
check("ellipse: 1 inside, up to its edge", np.allclose(w[:3], 1.0), w[:3].round(3).tolist())
check("ellipse: fades smoothly past it, 0 a fade beyond", 1 > w[3] > w[4] > 0 and w[5] == 0 and w[6] == 0,
      w[3:].round(3).tolist())
check("ellipse: halfway through the fade is half", abs(B.ellipse_weight([[0.625, 0.5]], shape, 0.5)[0] - 0.5) < 1e-9)
check("ellipse: no fade is a hard edge", B.ellipse_weight(uv, shape, 0.0).tolist() == [1, 1, 1, 0, 0, 0, 0])
two = (((0.2, 0.5), (0.05, 0.05)), ((0.8, 0.5), (0.05, 0.05)))
check("two ellipses: either counts", B.ellipse_weight([[0.2, 0.5], [0.8, 0.5], [0.5, 0.5]], two, 0.2).tolist()
      == [1, 1, 0])

# --- edges, filling the inside, smoothing
#   a strip of 4 quads: positions 0-4 along the top, 5-9 along the bottom
faces = [np.array([i, i + 1, i + 6, i + 5]) for i in range(4)]
lay = np.arange(10)
e = B.edges_of(faces, lay)
check("edges: each once", len(e) == 13 and len({tuple(x) for x in e.tolist()}) == 13, len(e))
check("edges: none without faces", B.edges_of([], lay).shape == (0, 2))
w = np.zeros((10, 1)); w[[0, 5]] = 1.0
outside = np.zeros(10, bool); outside[[0, 1, 5, 6]] = True
filled = B._fill_inside(w, outside, e)
check("inside: takes the weights of the outside it hangs from, along the edges",
      np.allclose(filled[[0, 5]], 1) and np.allclose(filled[[1, 6]], 0) and np.allclose(filled[[2, 7, 3, 8]], 0),
      filled[:, 0].round(2).tolist())
w2 = np.zeros((10, 1)); w2[[1, 6]] = 1.0
filled = B._fill_inside(w2, outside, e)
check("inside: the whole strip beyond takes it", np.allclose(filled[[2, 3, 4, 7, 8, 9]], 1),
      filled[:, 0].round(2).tolist())
s = B.smooth(np.ones((10, 2)) * 0.3, e, 5)
check("smoothing keeps an even weight", np.allclose(s, 0.3))
step = np.zeros((10, 1)); step[[0, 1, 5, 6]] = 1.0
s = B.smooth(step, e, 4)
jump = lambda x: np.abs(x[e[:, 0]] - x[e[:, 1]]).max()     # noqa: E731
check("smoothing softens a step", jump(s) < jump(step) and 0 < s[2, 0] < 1, f"{jump(step)} -> {jump(s):.3f}")

# --- region_weights on the small strip: the head column is 1, a region with no UV there is 0
uvs = np.array([[0.0, 0.0]] * 10)
rw = B.region_weights(10, uvs, lay, lay, faces)
check("region weights: one column per region, head everywhere", rw.shape == (10, len(B.REGIONS))
      and np.allclose(rw[:, 0], 1) and np.allclose(rw[:, 1:], 0))
uvs[:] = B.SHAPES["nose"][0][0]
rw = B.region_weights(10, uvs, lay, lay, faces)
check("region weights: a UV in the nose is nose", np.allclose(rw[:, R["nose"]], 1))
check("region weights: no faces, only the head", np.allclose(B.region_weights(3, uvs, lay, lay, [])[:, 1:], 0))

# --- amounts: the regions lay over each other in order
w = np.zeros((4, len(B.REGIONS))); w[:, 0] = 1
w[1, R["nose"]] = 1.0                          # in the nose
w[2, R["nose"]] = 0.5                          # half way out of the nose
w[3, R["jaw"]] = 1.0; w[3, R["mouth"]] = 1.0   # where the mouth lies over the jaw: the mouth
mix = np.zeros((1, len(B.REGIONS))); mix[0, R["head"]] = 0.2; mix[0, R["nose"]] = 1.0; mix[0, R["jaw"]] = 0.6
a = B.amounts(w, mix)[:, 0]
check("amounts: the head's mix where no region is", abs(a[0] - 0.2) < 1e-12, a.round(3).tolist())
check("amounts: a region's mix in it", abs(a[1] - 1.0) < 1e-12)
check("amounts: between the two at its fade", abs(a[2] - 0.6) < 1e-12)
check("amounts: a later region over an earlier one", abs(a[3] - 0.0) < 1e-12)
two = np.array([[0.8] * len(B.REGIONS), [0.6] * len(B.REGIONS)])
a = B.amounts(w, two)
check("amounts: others adding up to more than 1 share the vertex", np.allclose(a.sum(1), 1)
      and np.allclose(a[:, 0] / a[:, 1], 0.8 / 0.6))
a = B.amounts(w, [[0.3] * len(B.REGIONS), [0.2] * len(B.REGIONS)])
check("amounts: under 1, each its own", np.allclose(a, [[0.3, 0.2]] * 4))
check("amounts: all 0, nothing", not B.amounts(w, np.zeros((1, len(B.REGIONS)))).any())

# --- line_up, blend
base = np.random.default_rng(1).normal(size=(20, 3))
other = base * 1.1 + [3.0, -2.0, 7.0]
seam = [0, 1, 2]
lined = B.line_up(base, other, seam)
check("line up: the seam's middle on the base's", np.allclose(lined[seam].mean(0), base[seam].mean(0)))
check("line up: only moved", np.allclose(lined - other, lined[0] - other[0]))
check("line up: no seam, the middles", np.allclose(B.line_up(base, other, []).mean(0), base.mean(0)))
amount = np.zeros((20, 2)); amount[:5, 0] = 1.0; amount[5:10, 0] = 0.5; amount[10:15, 1] = 0.25
third = base + 4.0
got = B.blend(base, [lined, third], amount)
check("blend: all of another, half, none, a quarter of a second",
      np.allclose(got[:5], lined[:5]) and np.allclose(got[5:10], (base[5:10] + lined[5:10]) / 2)
      and np.allclose(got[10:15], base[10:15] + 1.0) and np.allclose(got[15:], base[15:]))

# --- same_topology
m = NS(positions=np.zeros((10, 3)), faces=faces, layout_positions=lay)
check("same topology: itself", B.same_topology(m, NS(**vars(m))) == "")
check("same topology: another count", "vertices" in B.same_topology(m, NS(positions=np.zeros((9, 3)), faces=faces,
                                                                           layout_positions=lay)))
check("same topology: other faces", "faces" in B.same_topology(m, NS(positions=m.positions, faces=faces[::-1],
                                                                     layout_positions=lay)))
check("same topology: another order", "order" in B.same_topology(m, NS(positions=m.positions, faces=faces,
                                                                       layout_positions=lay[::-1].copy())))

# --- real heads
heads = []
for path in sys.argv[1:3]:
    from mfb.core import wrap as W
    from mfb.dna.reader import read_dna
    d = read_dna(path, blend_shapes=False, meshes={0})
    mesh = d.meshes[0]
    head = W.Head(mesh)
    heads.append((Path(path).name, mesh, head))
    rw = B.region_weights(len(mesh.positions), mesh.uvs, mesh.layout_positions, mesh.layout_uvs, mesh.faces,
                          head.outside)
    only = {name: B.amounts(rw, np.eye(len(B.REGIONS))[i:i + 1])[:, 0] for name, i in R.items()}
    v = head.vertex
    print(f"--- {Path(path).name}: {len(mesh.positions)} vertices")
    check("  the nose holds its tip, bridge, base, wings and nostrils", min(
        only["nose"][v[k]] for k in ("nose_tip", "nose_bridge", "nose_base", "wing_l", "wing_r", "nostril_back_l",
                                     "nostril_back_r")) > 0.9)
    check("  the eyes hold their corners and their lids' edges", min(
        [only["eyes"][v[k]] for k in ("eye_in_l", "eye_out_l", "eye_in_r", "eye_out_r")]
        + [only["eyes"][head.loops[k]].min() for k in ("lid_l", "lid_r")]) > 0.99)
    check("  the mouth holds its corners, the line between the lips and the lips' border", min(
        [only["mouth"][v[k]] for k in ("mouth_l", "mouth_r")]
        + [only["mouth"][head.loops[k]].min() for k in ("line", "lip")]) > 0.95)
    check("  the jaw holds the chin", only["jaw"][v["chin"]] > 0.75, f"{only['jaw'][v['chin']]:.2f}")
    ears = [v[k] for k in v if k.startswith("ear_")]
    check("  the ears and the neck edge are the head shape's", np.allclose(only["head"][ears], 1)
          and np.allclose(only["head"][head.seam], 1))
    inside = ~head.outside
    check("  the inside of the mouth is the mouth's, behind the lids the eyes'",
          only["mouth"][inside].max() > 0.99 and only["eyes"][inside].max() > 0.99)
    total = sum(only.values())
    check("  at a mix of 1 everywhere, every vertex takes all of it", np.allclose(total, 1))
    e = B.edges_of(mesh.faces, mesh.layout_positions)
    j = np.abs(rw[e[:, 0]] - rw[e[:, 1]]).max()
    check("  the regions fade: no edge jumps by more than 0.3", j < 0.3, f"{j:.3f}")
    hard = B.region_weights(len(mesh.positions), mesh.uvs, mesh.layout_positions, mesh.layout_uvs, mesh.faces,
                            head.outside, softness=0.0)
    soft = B.region_weights(len(mesh.positions), mesh.uvs, mesh.layout_positions, mesh.layout_uvs, mesh.faces,
                            head.outside, softness=2.0)
    check("  Soft Edges: larger fades over more vertices",
          ((hard[:, 1:] > 0.01) & (hard[:, 1:] < 0.99)).sum() < ((rw[:, 1:] > 0.01) & (rw[:, 1:] < 0.99)).sum()
          < ((soft[:, 1:] > 0.01) & (soft[:, 1:] < 0.99)).sum())
    # a copy moved away, with a longer nose: line_up takes the move away, the nose mix the nose
    p = mesh.positions.astype(np.float64)
    tip = p[v["nose_tip"]]
    longer = p.copy()
    longer[:, 2] += 2.0 * only["nose"]                       # 2 cm forward (z is "front" in a MetaHuman head)
    moved = longer + [10.0, 25.0, -3.0]
    lined = B.line_up(p, moved, head.seam)
    nose_only = np.zeros((1, len(B.REGIONS))); nose_only[0, R["nose"]] = 1.0
    got = B.blend(p, [lined], B.amounts(rw, nose_only))
    check("  a moved copy is lined up at the neck", np.allclose(lined, longer, atol=1e-6))
    check("  Nose at 1: the tip takes the copy's, the ears and the neck stay",
          np.allclose(got[v["nose_tip"]], tip + [0, 0, 2.0]) and np.allclose(got[ears], p[ears])
          and np.allclose(got[head.seam], p[head.seam]))
    half = np.full((1, len(B.REGIONS)), 0.5)
    got = B.blend(p, [lined], B.amounts(rw, half))
    check("  every mix at 0.5: half way everywhere", np.allclose(got, (p + lined) / 2))

if len(heads) == 2:
    (na, a, ha), (nb, b, hb) = heads
    why = B.same_topology(a, b)
    check(f"{na} and {nb} have the same topology", why == "", why)
    if not why:
        pa, pb = a.positions.astype(np.float64), b.positions.astype(np.float64)
        lined = B.line_up(pa, pb, ha.seam)
        rw = B.region_weights(len(pa), a.uvs, a.layout_positions, a.layout_uvs, a.faces, ha.outside)
        got = B.blend(pa, [lined], B.amounts(rw, np.ones((1, len(B.REGIONS)))))
        check("  all at 1: the other head, lined up", np.allclose(got, lined))
        eyes = np.zeros((1, len(B.REGIONS))); eyes[0, R["eyes"]] = 1.0
        got = B.blend(pa, [lined], B.amounts(rw, eyes))
        lid = ha.loops["lid_l"]
        far = ha.seam
        check("  Eyes at 1: the lids take the other's, the neck edge stays",
              np.allclose(got[lid], lined[lid]) and np.allclose(got[far], pa[far]),
              f"lids moved {np.linalg.norm(lined[lid] - pa[lid], axis=1).max():.2f} cm")

print(f"\n{sum(results)}/{len(results)} passed")
sys.exit(0 if all(results) else 1)
