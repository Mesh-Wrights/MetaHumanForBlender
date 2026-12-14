"""Plain-Python test of core/topology.py (#73): whether a mesh keeps the vertex order of a DNA mesh, told by its edges.

    python tests/topology_core_test.py [<head.dna> ...]

Without a DNA it runs on a small grid and a strip of quads, the limits of the check included. With some (MetaHuman
heads), it also runs on every mesh of theirs: in the right order, triangulated, with faces deleted or a hole filled
(accepted); and on the head's LODs, the meshes the editors check, with vertices exchanged or sorted (refused).
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "addon"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _plainpath  # noqa: E402,F401  (mfb.dna / mfb.core without Blender)
from mfb.core import expression as X  # noqa: E402
from mfb.core import topology as T  # noqa: E402
from mfb.dna.reader import read_dna  # noqa: E402

results = []


def check(label, cond, detail=""):
    results.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{(' - ' + str(detail)) if detail != '' else ''}")


def edges_of(rings):
    """(E, 2) the edges of faces given as vertex numbers."""
    return np.array([(a, b) for r in rings for a, b in zip(r, np.roll(r, -1))], np.int64).reshape(-1, 2)


def triangles(rings):
    return [t for r in rings for t in ([r[[0, i, i + 1]] for i in range(1, len(r) - 1)])]


def swapped(count, a, b):
    """The new number of each vertex when `a` and `b` are exchanged."""
    order = np.arange(count)
    order[a], order[b] = b, a
    return order


def moved(rings, order):
    return [order[r] for r in rings]


# --- a 5 x 4 grid of quads, its layout numbered backwards: faces hold layout indexes, not vertex numbers
W, H = 6, 5
count = W * H
rings = [np.array([j * W + i, j * W + i + 1, (j + 1) * W + i + 1, (j + 1) * W + i])
         for j in range(H - 1) for i in range(W - 1)]
layout = np.arange(count)[::-1].astype(np.uint32)
faces = [(count - 1 - r).astype(np.uint32) for r in rings]


def found(edges, f=faces, lp=layout, n=count):
    return T.out_of_place(edges, f, lp, n).tolist()


check("grid: the right order", found(edges_of(rings)) == [])
check("grid: edges listed the other way round, twice, and a loose one on itself",
      found(np.concatenate([edges_of(rings)[::-1, ::-1], edges_of(rings), [[3, 3]]])) == [])
check("grid: each quad cut into two triangles, along either diagonal",
      found(edges_of(triangles(rings))) == [] and found(edges_of(triangles([np.roll(r, 1) for r in rings]))) == [])
check("grid: faces deleted", found(edges_of(rings[7:])) == [] and found(edges_of(rings[::2])) == [])
check("grid: the vertices alone (no edge) can't be told", found(np.zeros((0, 2), np.int32)) == [])
check("grid: a DNA mesh without faces can't tell", T.out_of_place(edges_of(rings), [], layout, count).tolist() == [])
got = found(edges_of(moved(rings, swapped(count, 7, 22))))
check("grid: two far vertices swapped", {7, 22} <= set(got), got)
got = found(edges_of(moved(rings, swapped(count, 7, 8))))
check("grid: two vertices of one edge swapped", {7, 8} <= set(got), got)
got = found(edges_of(moved(rings, swapped(count, 7, 14))))
check("grid: two opposite corners of a quad swapped", {7, 14} <= set(got), got)
got = found(edges_of(triangles(moved(rings, swapped(count, 7, 22)))))
check("grid: two vertices swapped, then triangulated", {7, 22} <= set(got), got)
check("grid: every vertex shifted by one", len(found(edges_of(moved(rings, np.roll(np.arange(count), 1))))) > 0)
tri_rings = triangles(rings)                        # a DNA mesh of triangles, with faces of two sizes
tri_rings = [*tri_rings[:6], *rings[3:]]
check("faces of two sizes: the right order, then two vertices swapped",
      found(edges_of(tri_rings), tri_rings, np.arange(count)) == []
      and {7, 22} <= set(found(edges_of(moved(tri_rings, swapped(count, 7, 22))), tri_rings, np.arange(count))))

# --- the same numbers of layout and vertices for two meshes: each is told from its own faces
other = [r.copy() for r in rings[:-1]] + [np.array([0, 13, 29, 16])]
far = edges_of(moved(rings, swapped(count, 7, 22)))
check("a mesh checked between two others is told from its own faces",
      found(far) == found(far) and found(edges_of(other), other, np.arange(count)) == []
      and found(edges_of(rings)) == [] and len(found(edges_of(other))) > 0)
for k in range(T.KEPT + 3):
    found(edges_of(rings), [r.copy() for r in rings], np.arange(count))
check("the faces worked out for the last meshes are kept, no more", len(T._recent) == T.KEPT, len(T._recent))

# --- the limits, on a strip of three quads: 0-1-2-3 above, 4-5-6-7 below
strip = [np.array(r) for r in ([0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6])]
rebuilt = [np.array(r) for r in ([0, 1, 7], [1, 2, 7], [2, 3, 7], [0, 7, 6], [0, 6, 5], [0, 5, 4])]
got = found(edges_of(rebuilt), strip, np.arange(8), 8)
check("limit: the right order, its faces rebuilt with other edges, looks out of place", got == [1, 6], got)
one = moved(strip[:1], swapped(8, 0, 1))
check("limit: two vertices swapped with a single face left to tell don't", found(edges_of(one), strip, np.arange(8), 8) == [])
mirror = np.array([3, 2, 1, 0, 7, 6, 5, 4])
check("limit: an order that maps the mesh onto itself (left and right exchanged) doesn't",
      found(edges_of(moved(strip, mirror)), strip, np.arange(8), 8) == [])

# --- MetaHuman heads
for path in sys.argv[1:]:
    dna = read_dna(path, blend_shapes=False)
    worst, missed, least = {}, [], {}
    for name, m in zip(dna.definition.mesh_names, dna.meshes):
        n, lp = len(m.positions), np.asarray(m.layout_positions, np.int64)
        rings = [lp[np.asarray(f, np.int64)] for f in m.faces]
        height = np.argsort(np.argsort(-m.positions[:, 1], kind="stable"))
        loops = X.boundary_loops(m.faces, m.layout_positions)
        accepted = {"right order": rings, "triangulated": triangles(rings), "a quarter deleted": rings[len(rings) // 4:]}
        refused = {"two far vertices": moved(rings, swapped(n, 0, n // 2)),
                   "two vertices of an edge": moved(rings, swapped(n, *rings[0][:2])),
                   "two corners of a face": moved(rings, swapped(n, rings[0][0], rings[0][2])),
                   "sorted": moved(rings, height)}
        for label, r in accepted.items():
            bad = len(T.out_of_place(edges_of(r), m.faces, m.layout_positions, n))
            worst[label] = max(worst.get(label, 0), bad)
        for label, r in refused.items() if name.startswith("head_lod") else ():
            bad = len(T.out_of_place(edges_of(r), m.faces, m.layout_positions, n))
            least[label] = min(least.get(label, n), bad)
            if not bad:
                missed.append(f"{name}: {label}")
        if name == "head_lod0_mesh":
            # the neck's open edge, closed with a fan of triangles around its first vertex
            edge = {}
            rim, seen = edges_of(rings), {}
            for a, b in np.sort(rim, 1).tolist():
                seen[(a, b)] = seen.get((a, b), 0) + 1
            for (a, b), k in seen.items():
                if k == 1:
                    edge.setdefault(a, []).append(b)
                    edge.setdefault(b, []).append(a)
            hole = max((x for x in loops if all(len(edge[v]) == 2 for v in x.tolist())), key=len)
            walk = [int(hole[0]), edge[int(hole[0])][0]]
            while True:
                nxt = next(v for v in edge[walk[-1]] if v != walk[-2])
                if nxt == walk[0]:
                    break
                walk.append(nxt)
            fan = [np.array([walk[0], walk[i], walk[i + 1]]) for i in range(1, len(walk) - 1)]
            bad = len(T.out_of_place(edges_of(rings + fan), m.faces, m.layout_positions, n))
            check(f"{Path(path).name}: head LOD 0, a {len(walk)}-vertex hole filled", len(walk) > 20 and bad == 0, bad)
            got = [len(T.out_of_place(edges_of(r), m.faces, m.layout_positions, n)) for r in refused.values()]
            check(f"{Path(path).name}: head LOD 0, vertices out of place", all(got) and got[-1] > n // 2,
                  dict(zip(refused, got)))
            ends = edges_of(rings)
            ends = ends[np.random.default_rng(0).choice(len(ends), 100, replace=False)]
            seen = sum(len(T.out_of_place(swapped(n, a, b)[edges_of(rings)], m.faces, m.layout_positions, n)) > 0
                       for a, b in ends.tolist())
            check(f"{Path(path).name}: head LOD 0, the ends of 100 edges swapped, one edge at a time: all seen",
                  seen == 100, seen)
    check(f"{Path(path).name}: {len(dna.meshes)} meshes accepted in the right order, triangulated or with faces deleted",
          not any(worst.values()), worst)
    check(f"{Path(path).name}: the head's LODs refused with vertices swapped or sorted", least and not missed,
          missed or least)

print(f"\n{sum(results)}/{len(results)} checks passed")
sys.exit(0 if all(results) else 1)
