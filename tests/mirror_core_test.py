"""Plain-Python test of core/mirror.py (#89): partners by name, the left/right vertex table and mirrored shapes.

    python tests/mirror_core_test.py [<template.dna>]

Without a DNA it runs on a small grid of quads, made lopsided so the nearest vertex across the middle is the wrong one.
With the expression editor's template.dna it also runs on the MetaHuman head: the table, every expression's partner,
which pairs lie across its middle.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "addon"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _plainpath  # noqa: E402,F401  (mfb.dna / mfb.core without Blender)
from mfb.core import expression as X  # noqa: E402
from mfb.core import mirror as M  # noqa: E402

results = []


def check(label, cond, detail=""):
    results.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{(' - ' + str(detail)) if detail != '' else ''}")


# --------------------------------------------------------------------------- names

pairs = {"mouthCornerPullL": "mouthCornerPullR", "mouthPressUL": "mouthPressUR", "eyeLookLeftL": "eyeLookRightR",
         "jawLeft": "jawRight", "mouthLipsStickyLPh2": "mouthLipsStickyRPh2", "eyelashesUpINR": "eyelashesUpINL",
         "jawOpen": "jawOpen", "mouthStickyUC": "mouthStickyUC", "tongueRoll": "tongueRoll",
         "mouthCornerPullL+jawOpen": "mouthCornerPullR+jawOpen"}
check("names: a side letter at the end, Left and Right, and each input of a corrective swap; the middle stays",
      all(M.mirror_expression_name(a) == b for a, b in pairs.items()),
      [(a, M.mirror_expression_name(a)) for a, b in pairs.items() if M.mirror_expression_name(a) != b])
sides = {"mouthCornerPullL": "L", "jawRight": "R", "jawOpen": "", "mouthCornerPullL+jawOpen": "L",
         "mouthCornerPullL+mouthCornerPullR": "", "jawLeft+mouthLipsTogetherUR": "R",
         "jawRight+jawOpen+mouthLipsTogetherUL": "L", "jawLeft+jawOpen": "L", "jawLeft+jawRight": ""}
check("side_of: L, R or the middle; a corrective by its inputs with a side letter, else by Left or Right",
      all(M.side_of(a) == b for a, b in sides.items()),
      [(a, M.side_of(a)) for a, b in sides.items() if M.side_of(a) != b])
graph = {0: X.Expression(0, "smileL"), 1: X.Expression(1, "smileR"), 2: X.Expression(2, "jawOpen"),
         3: X.Expression(3, "browL"), 10: X.Expression(10, "smileL+jawOpen", [0, 2], True),
         11: X.Expression(11, "smileR+jawOpen", [1, 2], True), 12: X.Expression(12, "smileL+smileR", [0, 1], True)}
check("partner: by name, a corrective by its inputs, itself in the middle, None with no partner",
      M.partner(graph, 0) == 1 and M.partner(graph, 1) == 0 and M.partner(graph, 2) == 2
      and M.partner(graph, 10) == 11 and M.partner(graph, 12) == 12 and M.partner(graph, 3) is None)
loop = {0: X.Expression(0, "smileL"), 1: X.Expression(1, "smileR"),
        20: X.Expression(20, "a", [0, 21], True), 21: X.Expression(21, "b", [1, 20], True)}
check("partner: a corrective that reads another (here in a loop) has none, without recursing",
      M.partner(loop, 20) is None and M.partner(loop, 21) is None)

# --------------------------------------------------------------------------- a grid of quads


def grid(n=4, rows=5):
    """Columns -n..n, rows 0..rows-1; quads turned one way. The mirror of (i, j) is (-i, j)."""
    idx = {}
    pts = []
    for j in range(rows):
        for i in range(-n, n + 1):
            idx[i, j] = len(pts)
            pts.append((float(i), float(j), 0.0))
    faces = [np.array([idx[i, j], idx[i + 1, j], idx[i + 1, j + 1], idx[i, j + 1]])
             for j in range(rows - 1) for i in range(-n, n)]
    mirror = np.array([idx[-i, j] for (i, j) in sorted(idx, key=idx.get)])
    return np.array(pts), faces, mirror


pts, faces, truth = grid()
layout = np.arange(len(pts))
table = M.topology_mirror(faces, layout, pts)
check("a symmetrical grid: the table is the mirror", np.array_equal(table, truth))
rng = np.random.default_rng(89)
lopsided = pts.copy()
lopsided[:, 0] += 0.45 * lopsided[:, 1] + rng.uniform(-0.3, 0.3, len(pts))       # leaning, and uneven
lopsided[:, 0] *= np.where(lopsided[:, 0] > 0, 1.4, 0.8)                        # one half wider
nearest = np.array([np.linalg.norm(lopsided - p * (-1, 1, 1), axis=1).argmin() for p in lopsided])
table2 = M.topology_mirror(faces, layout, lopsided, axis=0)
check("a lopsided grid: the faces still give the mirror, where the nearest vertex across the middle doesn't",
      np.array_equal(table2, truth) and not np.array_equal(nearest, truth),
      f"nearest across the middle is wrong for {(nearest != truth).sum()} of {len(truth)}")
try:
    M.topology_mirror(faces[:-1], layout, pts)
    check("a grid missing a face on one side is refused", False)
except ValueError:
    check("a grid missing a face on one side is refused", True)
check("side axis: the axis the pairs lie apart on", M.side_axis(lopsided, table2) == 0)
check("left sign: the side the left joints are on",
      M.left_sign(["FACIAL_L_Eye", "FACIAL_R_Eye", "head"], np.array([[-3.0, 0, 0], [3.0, 0, 0], [0, 0, 0]]), 0) == -1
      and M.left_sign(["upperarm_l", "upperarm_r"], np.array([[3.0, 0, 0], [-3.0, 0, 0]]), 0) == 1)

delta = rng.normal(size=(len(pts), 3))
mirrored = M.mirrored_shape(delta, truth, 0)
check("mirrored_shape: each vertex takes its partner's move, reflected; twice gives the shape back",
      np.allclose(mirrored[truth][:, 0], -delta[:, 0]) and np.allclose(mirrored[truth][:, 1:], delta[:, 1:])
      and np.allclose(M.mirrored_shape(mirrored, truth, 0), delta))
keep = M.side_mask(lopsided, truth, 0, 1.0)
sym = M.symmetrical_shape(delta, truth, 0, keep)
middle = truth == np.arange(len(truth))
check("side_mask: the vertices on one side of their partner, none in the middle",
      keep.sum() == (pts[:, 0] > 0).sum() and not keep[middle].any() and np.array_equal(keep, pts[:, 0] > 0))
check("symmetrical_shape: the kept half as it was, the other its mirror, the middle without its sideways part",
      np.allclose(sym[keep], delta[keep]) and np.allclose(sym, M.mirrored_shape(sym, truth, 0))
      and np.allclose(sym[middle, 0], 0) and np.allclose(sym[middle, 1:], delta[middle, 1:]))
check("symmetrical_shape copies the half whole: no step at the middle line, whatever the move",
      np.allclose(sym[~keep & ~middle], M.mirrored_shape(delta, truth, 0)[~keep & ~middle]))
level = lopsided.copy()                         # a pair level on the side axis, its two vertices moving differently
a = int(np.flatnonzero(~middle)[0]); b = int(truth[a])
level[[a, b], 0] = 0.25
for sign in (1.0, -1.0):
    keep = M.side_mask(level, truth, 0, sign)
    sym = M.symmetrical_shape(delta, truth, 0, keep)
    check(f"side_mask ({sign:+.0f}): one vertex of each pair kept, a pair level on the axis too, and the result is "
          f"its own mirror", np.array_equal(keep[~middle], ~keep[truth][~middle]) and keep[[a, b]].sum() == 1
          and np.allclose(sym, M.mirrored_shape(sym, truth, 0)) and not np.allclose(delta[a], delta[b]))
check("in_middle by name gives what partner gives (jawOpen, smileL+smileR in the middle; smileL, smileL+jawOpen not)",
      all(M.in_middle(e.name) == (M.partner(graph, c) == c) for c, e in graph.items())
      and M.in_middle("mouthCornerPullL+mouthCornerPullR") and not M.in_middle("jawLeft+jawOpen"))

# --------------------------------------------------------------------------- the MetaHuman head

if len(sys.argv) > 1:
    from mfb.dna.reader import read_dna
    dna = read_dna(sys.argv[1], meshes={0})
    m = dna.meshes[0]
    table = M.topology_mirror(m.faces, m.layout_positions, m.positions)
    n = len(table)
    mid = int((table == np.arange(n)).sum())
    check("head: the table pairs every vertex, both ways", np.array_equal(table[table], np.arange(n)) and mid < n // 20,
          f"{n} vertices, {mid} in the middle")
    axis = M.side_axis(m.positions, table)
    p = m.positions.astype(np.float64)
    off = np.linalg.norm(p[table] - M.reflect(p, axis), axis=1)
    check("head: each pair lies across the middle (to under 2 mm), on the DNA's X axis",
          axis == 0 and off.max() < 0.2, f"largest gap {off.max() * 10:.2f} mm, mean {off.mean() * 10:.3f} mm")
    lean = p.copy()
    lean[:, 0] += 0.05 * (lean[:, 1] - lean[:, 1].mean()) + 0.3 * (lean[:, 0] > 0)
    check("head: a lopsided copy of the face gives the same table",
          np.array_equal(M.topology_mirror(m.faces, m.layout_positions, lean, axis=0), table))
    check("head: the left joints are on +X", M.left_sign(dna.definition.joint_names, X._joints_at(dna), 0) == 1)
    g = X.expression_graph(dna)
    raw = [c for c, e in g.items() if not e.is_psd]
    alone = [g[c].name for c in raw if M.partner(g, c) is None]
    sided = [c for c in raw if M.partner(g, c) not in (None, c)]
    check("head: every expression has a partner", not alone and len(sided) > 150,
          f"{len(sided)} on a side, {len(raw) - len(sided)} in the middle")
    check("head: partners are on opposite sides", all({M.side_of(g[c].name), M.side_of(g[M.partner(g, c)].name)}
                                                       == {"L", "R"} for c in sided))
    psd = [c for c, e in g.items() if e.is_psd and M.partner(g, c) not in (None, c)]
    sideless = [g[c].name for c in psd if {M.side_of(g[c].name), M.side_of(g[M.partner(g, c)].name)} != {"L", "R"}]
    check("head: every corrective with a partner other than itself is on a side, its partner on the other",
          len(psd) > 300 and not sideless, f"{len(psd)} correctives; " + ", ".join(sideless[:4]))
    check("head: in_middle by name gives what partner gives, for every expression with a partner",
          all(M.in_middle(g[c].name) == (M.partner(g, c) == c) for c in g if M.partner(g, c) is not None))
    before = X.shapes_at_lod(dna, 0)
    bare = next(c for c, e in g.items() if not e.is_psd and M.side_of(e.name) == "L" and not X.channels_for(dna, c))
    ch = X.ensure_channel(dna, bare, g[bare].name)
    X.set_target_delta(dna, 0, ch, np.zeros((len(m.positions), 3), np.float32))
    emptied = X.shapes_at_lod(dna, 0)
    lift = np.zeros((len(m.positions), 3), np.float32); lift[7, 2] = 0.1
    X.set_target_delta(dna, 0, ch, lift)
    lifted = X.shapes_at_lod(dna, 0)
    check("head: shapes_at_lod leaves out a channel added and emptied again, and counts it once it moves the face",
          len(before) > 100 and bare not in emptied and emptied.keys() == before.keys()
          and all(np.array_equal(emptied[c], before[c]) for c in before)
          and np.allclose(lifted.get(bare, np.zeros(1)), lift), g[bare].name)
    spoiled = []
    for cut in ("one delta for several vertices", "deltas and no vertex"):
        t = next(t for t in m.blend_shapes if len(t.vertex_indices) > 1)
        kept = t.vertex_indices, t.deltas
        if cut.startswith("one"):
            t.deltas = t.deltas[:1]
        else:
            t.vertex_indices = np.zeros(0, np.uint32)
        try:
            X.shapes_at_lod(dna, 0)
            spoiled.append(f"{cut}: read")
        except ValueError:
            pass
        finally:
            t.vertex_indices, t.deltas = kept
    check("head: shapes_at_lod refuses a blend shape whose deltas and vertices aren't paired (a damaged file)",
          not spoiled and X.shapes_at_lod(dna, 0).keys() == lifted.keys(), "; ".join(spoiled))
print(f"\n{sum(results)}/{len(results)} passed")
sys.exit(0 if all(results) else 1)
