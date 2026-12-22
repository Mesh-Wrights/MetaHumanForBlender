"""Garment LODs maths (core/garment_lod.py), in plain Python: no Blender, no Epic data.

python tests/garment_lod_core_test.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "addon"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _plainpath  # noqa: E402,F401  (mfb.core without Blender)
from mfb.core import bind as B  # noqa: E402
from mfb.core import garment_lod as G  # noqa: E402

results = []


def check(label, cond, detail=""):
    results.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{' - ' + detail if detail else ''}")


# --- names: <garment>_LOD<n>, a suffix there replaced
check("a copy is named <garment>_LOD<n>", G.lod_name("Shirt", 2) == "Shirt_LOD2")
check("a name that ends in _LOD<n> has it replaced", G.lod_name("Shirt_LOD0", 1) == "Shirt_LOD1"
      and G.lod_name("Shirt_LOD12", 3) == "Shirt_LOD3")
check("_LOD elsewhere in the name stays", G.lod_name("My_LOD_Shirt", 1) == "My_LOD_Shirt_LOD1")

# --- ratios: what each lower level of the body keeps of its LOD 0 (the archetype body's face counts)
r = G.ratios([30408, 7606, 3364, 998])
check("ratios follow the body's levels", np.allclose(r, [7606 / 30408, 3364 / 30408, 998 / 30408]), str(r))
check("one level: no lower ones", G.ratios([100]) == [] and G.ratios([]) == [])
check("ratios stay within 0..1", G.ratios([10, 20, 0]) == [1.0, 0.0])

# --- kept ancestors: root(0) - spine(1) - neck(2) - head(3); spine(1) - arm(4) - hand(5) - finger(6)
parents = np.array([-1, 0, 1, 2, 1, 4, 5])
kept = np.array([True, True, False, True, True, False, False])
to = G.kept_ancestors(parents, kept)
check("a kept joint maps to itself", to[0] == 0 and to[1] == 1 and to[3] == 3 and to[4] == 4, str(to))
check("a dropped joint maps to the nearest kept one above it", to[2] == 1 and to[5] == 4 and to[6] == 4, str(to))
check("a root given as its own parent is a root", list(G.kept_ancestors([0, 0], [False, True])) == [-1, 1])
check("nothing kept above: -1", list(G.kept_ancestors(parents, np.zeros(7, bool))) == [-1] * 7)

# --- keep_joints: weight moves up, sums with what is there, then limit normalizes
rows = np.array([0, 0, 0, 1, 1, 2])
joints = np.array([2, 1, 6, 5, 6, 3])
weights = np.array([0.5, 0.25, 0.25, 0.6, 0.4, 1.0])
r2, j2, w2 = G.keep_joints(rows, joints, weights, to, 7)
got = {(int(a), int(b)): round(float(c), 6) for a, b, c in zip(r2, j2, w2)}
check("dropped joints' weights go to the joint above, summed", got == {(0, 1): 0.75, (0, 4): 0.25, (1, 4): 1.0,
                                                                     (2, 3): 1.0}, str(got))
check("no weight is left on a dropped joint", not set(j2.tolist()) & {2, 5, 6})
r3, j3, w3 = G.keep_joints(np.array([0, 0]), np.array([1, 2]), np.array([0.5, 0.5]), np.array([-1, -1, 0]), 3)
check("weight with nothing kept above it is dropped", list(j3) == [0] and np.allclose(w3, [0.5]))
r4, j4, w4 = B.limit(*G.keep_joints(rows, joints, weights, to, 7), 1)
check("then cut to the level's influences and normalized", np.allclose(np.bincount(r4, w4), 1.0)
      and np.bincount(r4).max() == 1 and list(j4) == [1, 4, 3])

# --- protected vertices: a quad strip 0-1-2 / 3-4-5 (two quads), plus a closed-ish inner check
# quads: A = (0, 1, 4, 3), B = (1, 2, 5, 4)
edges = np.array([[0, 1], [1, 2], [3, 4], [4, 5], [0, 3], [1, 4], [2, 5]])
loop_vertex = np.array([0, 1, 4, 3, 1, 2, 5, 4])
loop_edge = np.array([0, 5, 2, 4, 1, 6, 3, 5])
loop_face = np.array([0, 0, 0, 0, 1, 1, 1, 1])
p = G.protected_vertices(6, edges, loop_vertex, loop_edge, loop_face)
check("an open strip: every vertex is on its border", p.all())

# a closed fan, a cap: centre 0, ring 1..4, four triangles; every edge has two faces but the ring's
ring_edges = np.array([[0, 1], [0, 2], [0, 3], [0, 4], [1, 2], [2, 3], [3, 4], [4, 1]])
lv = np.array([0, 1, 2, 0, 2, 3, 0, 3, 4, 0, 4, 1])
le = np.array([0, 4, 1, 1, 5, 2, 2, 6, 3, 3, 7, 0])
lf = np.repeat(np.arange(4), 3)
p = G.protected_vertices(5, ring_edges, lv, le, lf)
check("a cap: the rim is the border, the centre isn't", list(p) == [False, True, True, True, True])
uv = np.zeros((12, 2))
uv[[0, 3]] = [0.5, 0.5]
uv[[6, 9]] = [0.7, 0.5]                     # the centre's corners take two places: a UV seam through it
p = G.protected_vertices(5, ring_edges, lv, le, lf, loop_uvs=[uv])
check("a UV seam through the centre keeps it", p[0])
p = G.protected_vertices(5, ring_edges, lv, le, lf, loop_uvs=[np.zeros((12, 2))])
check("one UV place per vertex: no seam", not p[0])
p = G.protected_vertices(5, ring_edges, lv, le, lf, face_material=np.array([0, 0, 1, 1]))
check("a material edge keeps its vertices (the centre)", p[0])
seams = np.zeros(8, bool)
seams[0] = True
p = G.protected_vertices(5, ring_edges, lv, le, lf, seams=seams)
check("a marked seam keeps its vertices", p[0] and p[1])

# --- fan
t = G.fan([[0, 1, 2, 3], [4, 5, 6]])
check("polygons split as fans", t.tolist() == [[0, 1, 2], [0, 2, 3], [4, 5, 6]])
check("no polygons: no triangles", G.fan([]).shape == (0, 3))

print(f"{sum(results)}/{len(results)} passed")
sys.exit(0 if all(results) else 1)
