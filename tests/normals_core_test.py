"""Plain-Python test of core/normals.py (#34): which stored normals the head keeps, and how stored normals follow an
edit of the vertices.

    python tests/normals_core_test.py [<head.dna>]

Without a DNA it runs on small meshes. With one (a MetaHuman head), it also checks follow() on the real head mesh:
a translation leaves every normal pointing the same way; a rotation of the whole head turns every normal by it.
"""
import copy
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "addon"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _plainpath  # noqa: E402,F401  (mfb.dna / mfb.core without Blender)
from mfb.core import normals as N  # noqa: E402

results = []


def check(label, cond, detail=""):
    results.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{(' - ' + str(detail)) if detail != '' else ''}")


def grid(n=4):
    """An n x n grid of quads in the XY plane: positions, layout (identity), faces, one normal per vertex."""
    xs, ys = np.meshgrid(np.arange(n, dtype=np.float64), np.arange(n, dtype=np.float64))
    positions = np.stack([xs.ravel(), ys.ravel(), np.zeros(n * n)], axis=1)
    faces = []
    for j in range(n - 1):
        for i in range(n - 1):
            a = j * n + i
            faces.append(np.array([a, a + 1, a + n + 1, a + n], np.uint32))
    layout = np.arange(n * n, dtype=np.uint32)
    return positions, layout, faces


def rot_x(deg):
    t = np.radians(deg)
    return np.array([[1, 0, 0], [0, np.cos(t), -np.sin(t)], [0, np.sin(t), np.cos(t)]])


def unit(v):
    v = np.asarray(v, np.float64)
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def fol(normals, lp, ln, f, old, new, skin=False):
    """follow()'s normals (its layout of normals checked unchanged)."""
    out, out_ln = N.follow(normals, lp, ln, f, old, new, skin=skin)
    assert np.array_equal(out_ln, ln) and len(out) == len(normals)
    return out


pos, layout, faces = grid(4)
g = N.vertex_normals(pos, layout, faces)
check("a flat grid's vertex normals are +Z", np.allclose(g, [0, 0, 1]))
open_ = N.open_vertices(len(pos), layout, faces)
inner = {5, 6, 9, 10}
check("open vertices: the grid's border, not its inside",
      all(open_[i] == (i not in inner) for i in range(16)), np.flatnonzero(~open_).tolist())
check("head_skin: the head's skin meshes, by their DNA name",
      N.head_skin("head_lod0_mesh") and N.head_skin("head_lod3_mesh") and not N.head_skin("teeth_lod0_mesh"))

# keep_stored: within the limit, or kept anyway (open or hard edge)
computed = np.tile([0.0, 0.0, 1.0], (4, 1))
stored = unit([[0, 0, 1], [0, np.sin(np.radians(9)), np.cos(np.radians(9))],
               [0, np.sin(np.radians(11)), np.cos(np.radians(11))], [0, 1, 0]])
keep = N.keep_stored(stored, computed, [False, False, False, True])
check("keep_stored: 0 and 9 degrees kept, 11 dropped, 90 kept on an open edge",
      keep.tolist() == [True, True, False, True], keep.tolist())

# a rotation of the whole mesh turns each stored normal by it, an authored tilt included
tilt = unit(np.tile([0.0, np.sin(np.radians(20)), np.cos(np.radians(20))], (16, 1))).astype(np.float32)
R = rot_x(30)
new_pos = pos @ R.T + [0.0, 0.0, 1.0]                 # turned and lifted: no vertex stays where it was
out = fol(tilt, layout, layout, faces, pos, new_pos)
check("follow: rotating the mesh turns every normal by the same rotation",
      np.allclose(out, tilt @ R.T, atol=1e-6), np.abs(out - tilt @ R.T).max())
check("follow keeps the stored dtype and unit length", out.dtype == np.float32
      and np.allclose(np.linalg.norm(out, axis=1), 1, atol=1e-6))
same = fol(tilt, layout, layout, faces, pos, pos.copy())
check("follow: nothing moved, every normal identical bit for bit", same.tobytes() == tilt.tobytes())

# one inner vertex moved: on the head's skin, the open border (a neck seam that didn't move) stays bit for bit
lifted = pos.copy()
lifted[5] += [0.3, 0.0, 0.5]
out = fol(tilt, layout, layout, faces, pos, lifted, skin=True)
turn = {5, 6, 9, 10}                                     # the inner vertices of the faces around vertex 5
unchanged = [i for i in range(16) if i not in turn]
check("follow, head skin: inner normals around the move turn; open-edge and far ones stay bit for bit",
      all(out[i].tobytes() == tilt[i].tobytes() for i in unchanged)
      and all(not np.array_equal(out[i], tilt[i]) for i in turn))
g0, g1 = N.vertex_normals(pos, layout, faces), N.vertex_normals(lifted, layout, faces)
out_any = fol(tilt, layout, layout, faces, pos, lifted)                # another mesh: the 20-degree tilt is kept
before, after = N.angles(tilt[list(turn)], g0[list(turn)]), N.angles(out_any[list(turn)], g1[list(turn)])
check("follow: a turned normal keeps its angle to the surface", np.allclose(before, after, atol=1e-4),
      (before.round(3).tolist(), after.round(3).tolist()))
check("follow, another mesh: the open border's normals around the move turn too",
      not np.array_equal(out_any[1], tilt[1]) and out_any[15].tobytes() == tilt[15].tobytes())
lifted_edge = pos.copy()
lifted_edge[1, 2] += 0.5
check("follow, head skin: an open-edge vertex that moves turns its normal",
      not np.array_equal(fol(tilt, layout, layout, faces, pos, lifted_edge, skin=True)[1], tilt[1]))

# an open mesh (eyelashes: every vertex on an open edge) turned rigidly about one of its vertices
P = rot_x(90)
about = pos[6]
turned_pos = (pos - about) @ P.T + about
out = fol(tilt, layout, layout, faces, pos, turned_pos)
check("follow, another mesh: turned about its own vertex, every normal turns with it, that vertex's included",
      np.allclose(out, tilt @ P.T, atol=1e-6), N.angles(out, tilt @ P.T).max())

# head skin: a normal the head doesn't show (over KEEP_DEGREES from the surface) becomes the surface's where edited
far_tilt = tilt.copy()
far_tilt[5] = unit([[0.0, np.sin(np.radians(40)), np.cos(np.radians(40))]])[0]
out = fol(far_tilt, layout, layout, faces, pos, lifted, skin=True)
check("follow, head skin: an edited normal over the limit becomes the new surface's normal",
      N.angles(out[5:6], g1[5:6])[0] < 1e-4, N.angles(out[5:6], g1[5:6])[0])
out = fol(far_tilt, layout, layout, faces, pos, lifted)
check("follow, another mesh: it keeps its tilt instead", abs(N.angles(out[5:6], g1[5:6])[0] - 40) < 1e-3)

# head skin: lifting the centre of a symmetric fan tilts all its faces but not the centre's own surface normal; a
# normal the head doesn't show there still becomes the surface's (the faces around it moved)
cp = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0]], np.float64)
cl = np.arange(5, dtype=np.uint32)
cf = [np.array([0, 1, 2], np.uint32), np.array([0, 2, 3], np.uint32), np.array([0, 3, 4], np.uint32),
      np.array([0, 4, 1], np.uint32)]
cn = np.array([[0.6, 0, 0.8]] + [[0, 0, 1.0]] * 4, np.float32)               # 36.87 degrees off at the centre
up = cp.copy()
up[0, 2] += 0.5
out = fol(cn, cl, cl, cf, cp, up, skin=True)
check("follow, head skin: a symmetric lift of the centre still gives it the new surface's normal",
      np.allclose(out[0], [0, 0, 1], atol=1e-6), out[0].round(4).tolist())
flat_line = cp.copy()
flat_line[:, 1] = 0.0                                    # the four triangles collapsed onto a line
out = fol(cn, cl, cl, cf, cp, flat_line, skin=True)
check("follow, head skin: faces collapsed to nothing leave a unit normal, never a zero one",
      np.allclose(np.linalg.norm(out, axis=1), 1, atol=1e-6), out.round(3).tolist())

# the same smooth surface stored with one normal per corner (equal directions, separate indices) follows the edit
# exactly as with one normal per vertex: no hard edge appears
corner_ln = np.arange(sum(len(f) for f in faces), dtype=np.uint32)
corner_n = tilt[np.concatenate(faces)]
per_corner_faces = []
k = 0
for f in faces:
    per_corner_faces.append(np.arange(k, k + len(f), dtype=np.uint32))
    k += len(f)
corner_lp = np.concatenate(faces).astype(np.uint32)
for skin in (False, True):
    a_n = fol(tilt, layout, layout, faces, pos, lifted, skin=skin)[np.concatenate(faces)]
    b_n = fol(corner_n, corner_lp, corner_ln, per_corner_faces, pos, lifted, skin=skin)
    check(f"follow{', head skin' if skin else ''}: one normal per corner moves as one per vertex (smooth stays smooth)",
          np.allclose(a_n, b_n, atol=1e-6), np.abs(a_n - b_n).max())
check("split_vertices: equal directions under separate indices are no hard edge",
      not N.split_vertices(16, corner_lp, corner_ln, per_corner_faces, corner_n).any())

# a hard edge between two flat sides (z = 0 and x = 0), each side stored two ways: one normal per (vertex, side), or
# one per corner with equal directions. Bending one side moves both the same, and the other side stays as it was.
rp = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 1, -1], [0, 0, -1]], np.float64)
r_faces_pos = [(0, 1, 2), (0, 2, 3), (0, 3, 4), (0, 4, 5)]
r_side = [0, 0, 1, 1]
r_dir = {0: [0, 0, 1.0], 1: [-1.0, 0, 0]}
corner_pos, corner_side = [c for f in r_faces_pos for c in f], [r_side[i] for i, f in enumerate(r_faces_pos) for _ in f]
pairs = sorted({(v, sd) for v, sd in zip(corner_pos, corner_side)})
rep_shared = np.array([pairs.index((v, sd)) for v, sd in zip(corner_pos, corner_side)], np.uint32)
n_shared = np.array([r_dir[sd] for _, sd in pairs], np.float32)
rep_corner = np.arange(len(corner_pos), dtype=np.uint32)
n_corner = np.array([r_dir[sd] for sd in corner_side], np.float32)
r_lp = np.array(corner_pos, np.uint32)
r_f = [np.arange(3 * i, 3 * i + 3, dtype=np.uint32) for i in range(4)]
r_new = rp.copy()
r_new[2, 2] += 0.3                                      # side z = 0 bends; side x = 0 doesn't move
a_n, a_l = N.follow(n_shared, r_lp, rep_shared, r_f, rp, r_new)
b_n, b_l = N.follow(n_corner, r_lp, rep_corner, r_f, rp, r_new)
check("hard edge: one normal per side or one per corner (equal directions) bend the same",
      np.allclose(a_n[a_l], b_n[b_l], atol=1e-6), np.abs(a_n[a_l] - b_n[b_l]).max())
side_b = np.array(corner_side) == 1
check("and the side that didn't move keeps its normals bit for bit, the hard edge with them",
      b_n[b_l][side_b].tobytes() == n_corner[side_b].tobytes()
      and N.split_vertices(6, r_lp, rep_corner, r_f, n_corner)[[0, 3]].all())

# six triangles round one vertex, each with its own face normal (hard edges everywhere); two of them flat (+Z) but
# not touching, the faces between them tilted. Editing one flat triangle leaves the other as it is.
ang = np.radians(np.arange(6) * 60.0)
hz = [0.0, 0.0, 0.5, 0.0, 0.0, 0.5]                     # ring heights: triangles 0 and 3 flat, the others tilted
hex_p = np.concatenate([[[0.0, 0.0, 0.0]], np.stack([np.cos(ang), np.sin(ang), hz], axis=1)])
hex_faces_pos = [(0, 1 + i, 1 + (i + 1) % 6) for i in range(6)]
hex_lp = np.array([c for f in hex_faces_pos for c in f], np.uint32)
hex_ln = np.arange(18, dtype=np.uint32)
hex_f = [np.arange(3 * i, 3 * i + 3, dtype=np.uint32) for i in range(6)]
face_n = [unit([np.cross(hex_p[b_] - hex_p[a_], hex_p[c_] - hex_p[a_])])[0] for a_, b_, c_ in hex_faces_pos]
hex_n = np.array([face_n[i] for i in range(6) for _ in range(3)], np.float32)
hex_new = hex_p.copy()
hex_new[1, 2] += 0.3                                    # a vertex of flat triangle 0 (not of triangle 3)
out = fol(hex_n, hex_lp, hex_ln, hex_f, hex_p, hex_new)
check("hard edges: two equal but separate sides at a vertex move apart: the untouched one stays bit for bit",
      out[9:12].tobytes() == hex_n[9:12].tobytes() and not np.array_equal(out[0], hex_n[0]),
      N.angles(out[9:10], hex_n[9:10])[0])

# nine triangles round one vertex, hard edges everywhere; three flat ones (+Z) that don't touch share one normal at
# the centre, and the two the edit doesn't reach share one layout entry there too. Editing the first one gives only
# its own entry a new normal: the shared entry keeps +Z, bit for bit, and its normal index.
ang = np.radians(np.arange(9) * 40.0)
hz = [0.0, 0.0, 0.5] * 3                                # triangles 0, 3 and 6 flat, the others tilted
nine_p = np.concatenate([[[0.0, 0.0, 0.0]], np.stack([np.cos(ang), np.sin(ang), hz], axis=1)])
nine_tris = [(0, 1 + i, 1 + (i + 1) % 9) for i in range(9)]
nine_lp = np.array([c for f in nine_tris for c in f], np.uint32)
nine_n = np.array([unit([np.cross(nine_p[b_] - nine_p[a_], nine_p[c_] - nine_p[a_])])[0]
                   for a_, b_, c_ in nine_tris for _ in range(3)], np.float32)
nine_ln = np.arange(27, dtype=np.uint32)
nine_ln[[9, 18]] = 0                                    # the flat centres all use normal 0 (+Z)
nine_f = [np.arange(3 * i, 3 * i + 3, dtype=np.uint32) for i in range(9)]
nine_f[6] = np.array([9, 19, 20], np.uint32)            # triangle 6's centre corner uses triangle 3's entry
nine_new = nine_p.copy()
nine_new[1, 2] += 0.3                                   # a vertex of triangle 0 only (and its tilted neighbour 8)
got_n, got_ln = N.follow(nine_n, nine_lp, nine_ln, nine_f, nine_p, nine_new)
check("a normal three separate sides share: only the edited side's entry turns, the shared entry stays as it was",
      got_n[got_ln[9]].tobytes() == nine_n[0].tobytes() and got_ln[9] == 0 and got_ln[0] != 0
      and N.angles(got_n[got_ln[0]:got_ln[0] + 1], nine_n[:1])[0] > 1,
      f"entry 0 -> {got_ln[0]}, entry 9 -> {got_ln[9]}")

# the same edit again and again, where two separate sides share one layout entry: the entry takes the edited side's
# direction each time, and the number of normals stays the same
rep_f = list(hex_f)
rep_f[3] = np.array([0, 10, 11], np.uint32)            # triangle 3's centre corner uses triangle 0's entry
rep_n, rep_ln, rep_p, counts = hex_n, hex_ln, hex_p, []
for step in range(5):
    rep_new = rep_p.copy()
    rep_new[1, 2] += 0.1                                # triangle 0 only
    rep_n, rep_ln = N.follow(rep_n, hex_lp, rep_ln, rep_f, rep_p, rep_new)
    rep_p = rep_new
    counts.append(len(rep_n))
check("repeated edits of one side of a shared entry don't add a normal each time", len(set(counts)) == 1, counts)

# unused normals
normals = np.concatenate([tilt, unit([[1.0, 0, 0]]).astype(np.float32)])     # normal 16 used by no corner
out = fol(normals, layout, layout, faces, pos, new_pos)
check("follow: a normal no corner uses stays as it is", out[16].tobytes() == normals[16].tobytes())

# a hard edge: two triangles sharing the edge 1-2, each side with its own normals at the shared vertices
hp = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], np.float64)
hl = np.array([0, 1, 2, 1, 3, 2], np.uint32)            # layout entry -> position
hn_layout = np.arange(6, dtype=np.uint32)               # layout entry -> its own normal
hfaces = [np.array([0, 1, 2], np.uint32), np.array([3, 4, 5], np.uint32)]
hn = unit([[0, -0.3, 1], [0, -0.3, 1], [0, -0.3, 1], [0, 0.3, 1], [0, 0.3, 1], [0, 0.3, 1]]).astype(np.float32)
bent = hp.copy()
bent[3, 2] += 0.6                                       # only the second triangle changes shape
out = fol(hn, hl, hn_layout, hfaces, hp, bent)
check("follow: bending one side of a hard edge leaves the other side's normals bit for bit",
      out[:3].tobytes() == hn[:3].tobytes() and not np.array_equal(out[4], hn[4]))
check("split_vertices: the hard edge's two vertices, not the others",
      N.split_vertices(4, hl, hn_layout, hfaces, hn).tolist() == [False, True, True, False])
check("split_vertices: none on the smooth grid", not N.split_vertices(16, layout, layout, faces, tilt).any())
# three directions at one vertex, 29.1, 30 and 30.9 degrees: a split of 1.8 degrees, whatever the faces' order
fan_p = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [-1, 0, 0]], np.float64)
fan_l = np.array([0, 1, 2, 0, 2, 3, 0, 3, 1], np.uint32)
fan_n_layout = np.array([0, 3, 4, 1, 4, 5, 2, 5, 3], np.uint32)
dirs = [unit([[0, np.sin(np.radians(a)), np.cos(np.radians(a))]])[0] for a in (30.0, 29.1, 30.9)]
fan_n = np.array(dirs + [[0, 0, 1.0]] * 3, np.float32)
fan_f = [np.array([0, 1, 2], np.uint32), np.array([3, 4, 5], np.uint32), np.array([6, 7, 8], np.uint32)]
flags = [N.split_vertices(4, fan_l, fan_n_layout, [fan_f[i] for i in order], fan_n)[0]
         for order in ([0, 1, 2], [1, 2, 0], [2, 0, 1])]
check("split_vertices: three directions 1.8 degrees apart at most are a hard edge in every face order", all(flags))

# a normal two vertices share (two separate triangles), one triangle turned: each gets its own, whatever the order
sp = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [5, 0, 0], [6, 0, 0], [5, 1, 0]], np.float64)
sl = np.arange(6, dtype=np.uint32)
sn_layout = np.array([0, 1, 2, 3, 4, 0], np.uint32)     # positions 0 and 5 share normal 0
sn = unit([[0, 0, 1]] * 5).astype(np.float32)
moved = sp.copy()
c = sp[3:].mean(0)
moved[3:] = (sp[3:] - c) @ rot_x(90).T + c              # the second triangle turned 90 degrees
got = []
for order in ([0, 1], [1, 0]):
    f = [np.array([0, 1, 2], np.uint32), np.array([3, 4, 5], np.uint32)]
    o_n, o_l = N.follow(sn, sl, sn_layout, [f[i] for i in order], sp, moved)
    got.append((o_n[o_l[0]], o_n[o_l[5]], len(o_n)))
check("follow: a shared normal the edit pulls apart is split; the still triangle keeps it bit for bit",
      got[0][0].tobytes() == sn[0].tobytes() and np.allclose(got[0][1], [0, -1, 0], atol=1e-6) and got[0][2] == 6,
      [(a.round(4).tolist(), b.round(4).tolist(), n) for a, b, n in got])
check("and the result doesn't depend on the faces' order",
      all(np.array_equal(a, b) for a, b in zip(got[0][:2], got[1][:2])))
o_n, o_l = N.follow(sn, sl, sn_layout, f, sp, sp + [0.0, 0.0, 1.0])
check("follow: a shared normal both vertices move alike stays shared", len(o_n) == 5 and o_l[5] == 0)

# rotate_between: opposite or zero vectors leave v alone
v = np.array([[0.3, 0.4, 0.5]])
check("rotate_between: opposite directions leave the vector as it is",
      np.array_equal(N.rotate_between([[0, 0, 1.0]], [[0, 0, -1.0]], v), v))
check("rotate_between: a zero direction leaves the vector as it is",
      np.array_equal(N.rotate_between([[0, 0, 0.0]], [[0, 0, 1.0]], v), v))


class _Mesh:
    def __init__(self, positions, normals, layout_positions, layout_normals, faces):
        self.positions, self.normals = positions, normals
        self.layout_positions, self.layout_normals, self.faces = layout_positions, layout_normals, faces


m = _Mesh(pos.astype(np.float32), tilt.copy(), layout, layout.copy(), faces)
N.follow_mesh(m, new_pos)
check("follow_mesh: sets the positions (float32) and turns the normals",
      m.positions.dtype == np.float32 and np.allclose(m.positions, new_pos, atol=1e-6)
      and np.allclose(m.normals, tilt @ R.T, atol=1e-6))
m = _Mesh(pos.astype(np.float32), tilt.copy(), layout, layout.copy(), faces)
N.follow_mesh(m, m.positions.astype(np.float64))
check("follow_mesh: the stored positions back change nothing, bit for bit",
      m.positions.tobytes() == pos.astype(np.float32).tobytes() and m.normals.tobytes() == tilt.tobytes())
m = _Mesh((pos * 40).astype(np.float32), tilt.copy(), layout, layout.copy(), faces)
before_p = m.positions.copy()
tiny = m.positions.astype(np.float64)
tiny[5, 0] += 1e-7                                    # under half a float32 step at 40: rounds back
N.follow_mesh(m, tiny)
check("follow_mesh: a move the stored float32 can't hold changes no position and no normal",
      m.positions.tobytes() == before_p.tobytes() and m.normals.tobytes() == tilt.tobytes())


# join: two meshes that meet at two vertices, the second DNA with other axes (its X, Y, Z are the first's -Y, X, Z)
def meeting():
    turn = np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]])
    quad = [np.array([0, 1, 2, 3], np.uint32)]
    a, b = np.array([[0.0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]]), np.array([[1.0, 1, 0], [0, 1, 0], [0, 2, 0],
                                                                              [1, 2, 0]])
    up = np.tile(np.float32([0, 0, 1]), (4, 1))
    return (_Mesh(a, up.copy(), layout[:4], layout[:4], quad), np.eye(3),
            _Mesh(b @ turn, up.copy(), layout[:4], layout[:4], quad), turn)


body, axes, head, head_axes = meeting()
on_head, on_body = np.array([0, 1]), np.array([2, 3])
check("agree: the same direction in two DNAs with other axes", N.agree(head, on_head, head_axes, body, on_body,
                                                                       axes).tolist() == [True, True])
body.normals[2] = unit([0, 0.1, 1])
check("agree: 5.7 degrees apart isn't the same normal", N.agree(head, on_head, head_axes, body, on_body,
                                                                axes).tolist() == [False, True])
body, axes, head, head_axes = meeting()
old = copy.deepcopy(body)
body.normals[3] = unit([0, 1, 1])                       # the body's vertex 3 moved, and its normal followed
body.positions[3] += np.float32([0, 0, 0.5])
body.normals[2] = unit([1, 0, 1])                       # vertex 2 didn't: its normal turned with the faces around it
head.normals[:2] = unit([[0.2, 0, 1], [0, 0, 1]])
N.join(old, body, axes, [(head, on_head, on_body, head_axes, np.array([True, True]))])
want = unit(unit([0, 1, 1]) + np.array([0, 0, 1]))
check("join: a vertex that moved gets the mean of both normals, on both meshes",
      np.allclose(body.normals[3], want, atol=1e-6) and np.allclose(head_axes @ head.normals[1], want, atol=1e-6))
check("join: one that didn't keeps the body's normal from before, and the head takes it",
      body.normals[2].tobytes() == old.normals[2].tobytes() and np.allclose(head.normals[0], [0, 0, 1], atol=1e-7))
body, axes, head, head_axes = meeting()
body.normals.flags.writeable = False                    # an edit that left the body alone doesn't write to it
head.normals[:2] = unit([[0.2, 0, 1], [0.2, 0, 1]])
tilted = head.normals.copy()
N.join(body, body, axes, [(head, on_head, on_body, head_axes, np.array([True, False]))])
check("join: a body the edit left alone gives the head its normals, at the rows to join only",
      np.allclose(head.normals[0], [0, 0, 1], atol=1e-7) and np.array_equal(head.normals[1:], tilted[1:]))
body, axes, head, head_axes = meeting()
head.layout_normals = np.array([0, 1, 1, 3], np.uint32)         # vertices 1 and 2 share a normal
check("one_normal: a normal two vertices share is neither's own",
      N.one_normal(head, np.arange(4)).tolist() == [0, -1, -1, 3])

if len(sys.argv) > 1:
    from mfb.dna.reader import read_dna
    dna = read_dna(sys.argv[1], blend_shapes=False)
    mesh = dna.meshes[0]
    name = dna.definition.mesh_names[0]
    p = mesh.positions.astype(np.float64)
    args = (mesh.normals, mesh.layout_positions, mesh.layout_normals, mesh.faces)
    out = fol(*args, p, p + [1.0, -2.0, 3.0])
    kept = sum(out[i].tobytes() == mesh.normals[i].tobytes() for i in range(len(out)))
    check(f"{name}: moving the head without turning it leaves its normals pointing the same way "
          f"({kept}/{len(out)} identical bit for bit)", N.angles(out, mesh.normals).max() < 1e-3,
          N.angles(out, mesh.normals).max())
    R = rot_x(90)
    out = fol(*args, p, p @ R.T)
    err = N.angles(out, mesh.normals.astype(np.float64) @ R.T)
    check(f"{name}: turning the head 90 degrees turns its {len(out)} normals by it "
          f"(largest error {err.max():.5f} degree)", err.max() < 1e-3)
    o = N.open_vertices(len(p), mesh.layout_positions, mesh.faces)
    check(f"{name}: it has open edges ({o.sum()} vertices on them), and no hard edge",
          o.sum() > 0 and not N.split_vertices(len(p), mesh.layout_positions, mesh.layout_normals, mesh.faces,
                                               mesh.normals).any())

print(f"\n{sum(results)}/{len(results)} checks passed")
sys.exit(0 if all(results) else 1)
