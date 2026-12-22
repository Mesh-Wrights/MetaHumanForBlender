"""Plain-Python test of core/nail_maker.py: the nail beds and the nail meshes of Nail Maker.

python tests/nail_maker_core_test.py [SKM_Body.dna]

A finger is made here, so the test needs no Epic file: a capsule along +x (radius 8 mm, in centimetres) with the joints
of a MetaHuman index finger, the palm side down. Checks: the digits and the joints asked for, the bed's frame and size,
the skin under a point, and for every shape a closed nail with its faces outwards, its underside a gap above the skin,
its top Thickness above, as long as asked past the tip and no wider than its bed; Curve arches the free edge down.
With a MetaHuman body DNA (the archetype's SKM_Body.dna), all 20 nails are made on it and checked the same way, and
against the whole body: its toes press against each other, and a toenail must keep out of the next toe.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _plainpath  # noqa: E402,F401
from mfb.core import nail_maker as NM  # noqa: E402

results = []


def check(label, cond, detail=""):
    results.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{f' - {detail}' if str(detail) else ''}")


MM = 0.1                                    # centimetres per millimetre


# ---------------------------------------------------------------------------------------------- a finger made here

def capsule(start=-2.0, end=1.4, radius=0.8, rings=40, around=32, cap_rings=10):
    """(points, triangles): a tube along +x from `start` to `end`, closed by a half sphere past `end` and a disc at
    `start`."""
    pts, rows = [], []
    for x in np.linspace(start, end, rings):
        rows.append([(x, radius * np.cos(a), radius * np.sin(a)) for a in np.linspace(0, 2 * np.pi, around,
                                                                                     endpoint=False)])
    for k in range(1, cap_rings):
        phi = 0.5 * np.pi * k / cap_rings
        r, x = radius * np.cos(phi), end + radius * np.sin(phi)
        rows.append([(x, r * np.cos(a), r * np.sin(a)) for a in np.linspace(0, 2 * np.pi, around, endpoint=False)])
    for row in rows:
        pts += row
    tip = len(pts)
    pts.append((end + radius, 0.0, 0.0))
    back = len(pts)
    pts.append((start, 0.0, 0.0))
    tris = []
    for i in range(len(rows) - 1):
        for j in range(around):
            a, b = i * around + j, i * around + (j + 1) % around
            tris += [(a, b, b + around), (a, b + around, a + around)]
    last = (len(rows) - 1) * around
    for j in range(around):
        tris.append((last + j, last + (j + 1) % around, tip))
        tris.append(((j + 1) % around, j, back))
    return np.array(pts, float), np.array(tris, np.int64)


POINTS, TRIS = capsule()
TIP = 1.4 + 0.8
JOINTS = {"index_01_l": np.array([-4.0, 0.0, 0.0]), "index_02_l": np.array([-2.0, 0.0, 0.0]),
          "index_03_l": np.array([0.0, 0.0, 0.0]), "index_03_half_l": np.array([0.0, 0.0, 0.0]),
          "index_03_in_l": np.array([0.1, 0.0, -0.5])}
PARENTS = {"index_01_l": "index_01_l", "index_02_l": "index_01_l", "index_03_l": "index_02_l",
           "index_03_half_l": "index_03_l", "index_03_in_l": "index_03_half_l"}
W3 = np.clip((POINTS[:, 0] + 0.4) / 0.4, 0.0, 1.0)            # the tip segment, blended in at the last knuckle
WEIGHTS = {"index_03_l": W3 * 0.8, "index_03_half_l": W3 * 0.2, "index_02_l": 1.0 - W3}
INDEX = next(d for d in NM.digits() if d.key == "index_l")


def edges_shared(faces) -> bool:
    """Every edge of the quads is shared by two faces, once each way: closed, and consistently wound."""
    e = np.concatenate([np.stack([faces[:, k], faces[:, (k + 1) % 4]], 1) for k in range(4)])
    e = e[e[:, 0] != e[:, 1]]
    fwd = {tuple(x) for x in e.tolist()}
    return len(fwd) == len(e) and all((b, a) in fwd for a, b in fwd)


def volume(points, faces) -> float:
    """The signed volume the quads enclose: positive with their faces outwards."""
    p = points[faces]
    v = 0.0
    for a, b, c in ((0, 1, 2), (0, 2, 3)):
        v += np.einsum("ij,ij->i", p[:, a], np.cross(p[:, b], p[:, c])).sum()
    return v / 6.0


def halves(nail):
    n = len(nail.points) // 2
    return nail.points[:n], nail.points[n:]


def check_nail(label, nail, b, skin, s: NM.Settings, mm: float, strict: bool = True):
    top, under = halves(nail)
    check(f"{label}: a closed nail, its faces outwards",
          edges_shared(nail.faces) and volume(nail.points, nail.faces) > 0,
          f"{len(nail.faces)} faces, volume {volume(nail.points, nail.faces):.3g}")
    rel = under - b.origin
    t, sd, h = rel @ b.along, rel @ b.side, rel @ b.dorsal
    skin_h = skin.height(t, sd)
    have = np.isfinite(skin_h)
    clear = (h - skin_h)[have]
    check(f"{label}: the underside is at least the gap above the skin",
          have.any() and clear.min() >= s.gap_mm * mm - 1e-6,
          f"{clear.min() / mm:.3f} mm at least over {have.sum()} points")
    over_bed = have & (t < b.cuticle + 0.5 * (b.length - b.cuticle))
    if strict:
        check(f"{label}: over the bed it lies on the skin (within 0.6 mm of the gap)",
              np.abs((h - skin_h)[over_bed] - s.gap_mm * mm).max() < 0.6 * mm,
              f"{np.abs((h - skin_h)[over_bed] - s.gap_mm * mm).max() / mm:.3f} mm off at most")
    reach = float(((under - b.origin) @ b.along).max())
    over = float(((top - b.origin) @ b.along).max())
    check(f"{label}: it reaches Length past the tip", abs(reach - (b.length + s.length_mm * mm)) < 1e-6
          and over <= reach + s.thickness_mm * mm, f"{(reach - b.length) / mm:.2f} mm past (asked {s.length_mm})")
    start = float(((nail.points - b.origin) @ b.along).min())
    check(f"{label}: it starts at the cuticle", abs(start - b.cuticle) < 0.3 * mm, f"{(start - b.cuticle) / mm:.3f} mm")
    width = np.abs((under - b.origin) @ b.side).max()
    check(f"{label}: no wider than its bed", width <= b.half_width * 1.0001
          and np.abs((top - b.origin) @ b.side).max() <= b.half_width + s.thickness_mm * mm,
          f"{width / mm:.2f} mm half width, the bed's {b.half_width / mm:.2f}")
    rows = NM.ROWS * NM.COLUMNS
    mid = (NM.ROWS // 2) * NM.COLUMNS + NM.COLUMNS // 2
    gap = np.linalg.norm(top[mid] - under[mid])
    check(f"{label}: Thickness between the top and the underside", abs(gap - s.thickness_mm * mm) < 1e-6,
          f"{gap / mm:.3f} mm in the middle")
    check(f"{label}: thinner at the cuticle", np.linalg.norm(top[COLS_MID] - under[COLS_MID]) < gap * 0.5)
    check(f"{label}: UVs inside the square, the top in its left half",
          nail.uvs.min() >= 0 and nail.uvs.max() <= 1 and nail.uvs[: (NM.ROWS - 1) * (NM.COLUMNS - 1), :, 0].max() < 0.5
          and len(nail.points) == 2 * rows)


COLS_MID = NM.COLUMNS // 2


def main(dna_path=None):
    # the digits and the joints
    check("20 digits, 10 fingers, 10 toes", len(NM.digits()) == 20 and len(NM.digits(True, False)) == 10
          and len(NM.digits(False, True)) == 10 and all(d.is_finger for d in NM.digits(True, False)))
    keys = [d.key for d in NM.digits()]
    check("each digit once, left then right", len(set(keys)) == 20 and keys[0] == "thumb_l" and keys[5] == "thumb_r"
          and keys[10] == "bigtoe_l", keys[:3])
    check("a finger's nail is on its _03 joint, a toe's on its _02",
          INDEX.last == "index_03_l" and INDEX.palm_side == "index_03_in_l"
          and NM.digits(False, True)[0].last == "bigtoe_02_l" and NM.digits(False, True)[0].palm_side == "")
    check("needed: nothing lacking on a full skeleton",
          NM.needed([n for d in NM.digits() for n in (d.last, d.before, d.palm_side) if n]) == [])
    lack = NM.needed(["index_03_l"], True, False)
    check("needed names what a skeleton lacks", "index_02_l" in lack and "index_03_l" not in lack and
          not any("toe" in n for n in lack), f"{len(lack)} joints")
    parents = [0, 0, 1, 2, 2, 4]
    check("under: a joint and those below it", NM.under(parents, 2).tolist() == [False, False, True, True, True, True])

    # the bed
    names = list(PARENTS)
    member = sum(WEIGHTS[n] for n in ("index_03_l", "index_03_half_l"))
    b = NM.bed(INDEX, JOINTS, POINTS, member)
    check("the bed is found", b is not None)
    check("its frame: along to the tip, its back away from the palm side joint, side across",
          np.allclose(b.along, [1, 0, 0], atol=1e-3) and np.allclose(b.dorsal, [0, 0, 1], atol=1e-3)
          and np.allclose(b.side, np.cross(b.along, b.dorsal)), f"{b.along.round(3)}, {b.dorsal.round(3)}")
    check("its length: from the joint to the tip", abs(b.length - TIP) < 1e-6, f"{b.length:.3f}")
    check("the cuticle at its share of the length", abs(b.cuticle - NM.NAIL_BED["finger"][0] * TIP) < 1e-9)
    check("its width: a share of the finger's", 0.5 * 0.8 < b.half_width < 0.8, f"{b.half_width:.3f} cm half width")
    check("no bed without the digit's joints",
          NM.bed(INDEX, {k: v for k, v in JOINTS.items() if k != "index_03_in_l"}, POINTS, member) is None)
    check("no bed without its skin", NM.bed(INDEX, JOINTS, POINTS, np.zeros(len(POINTS))) is None)
    bent = dict(JOINTS, index_02_l=np.array([-2.0, 0.0, -0.6]))   # the middle segment bent: along still to the tip
    bb = NM.bed(INDEX, bent, POINTS, member)
    check("along goes to the tip, however the middle segment points", np.allclose(bb.along, [1, 0, 0], atol=0.02),
          f"{bb.along.round(3)}")

    # the skin
    tri = np.array([[[0, 0, 0], [1, 0, 0], [0, 1, 0]]], float)
    d = NM.drop(np.array([[0.2, 0.2, 5.0], [0.9, 0.9, 5.0], [0.2, 0.2, -1.0]]), np.array([0, 0, -1.0]), tri)
    check("drop: the distance to a triangle below, none beside it or above", abs(d[0] - 5.0) < 1e-12
          and np.isinf(d[1]) and np.isinf(d[2]), d)
    skin = NM.Skin(b, POINTS, TRIS, member)
    h = skin.height(np.array([1.0, 5.0]), np.array([0.0, 0.0]))
    check("the skin's height over the finger, none past it", abs(h[0] - 0.8) < 0.01 and np.isnan(h[1]), h)
    end = NM.bed_end(skin, b)
    check("the bed ends before the tip turns down", b.cuticle < end < TIP and end <= NM.BED_END * TIP + 1e-9,
          f"{end:.3f} of {TIP:.3f}")

    # the nails, every shape
    for shape in NM.SHAPE_KEYS:
        s = NM.Settings(shape=shape, length_mm=6.0, thickness_mm=0.7, curve=0.3, gap_mm=0.1)
        check_nail(shape.title(), NM.make(b, skin, s, MM), b, skin, s, MM)
    tips = {}
    start, stop, free_from = 1.3, 3.2, 2.0
    for shape in NM.SHAPE_KEYS:                 # the width a quarter of the free edge back from its end
        tips[shape] = float(NM.outline(shape, [stop - 0.3], start, stop, free_from, 0.5)[0])
    check("the free edge narrows: square, round, almond, stiletto; a coffin's too",
          tips["SQUARE"] > tips["ROUND"] > tips["ALMOND"] > tips["STILETTO"] > 0 and tips["COFFIN"] < tips["SQUARE"],
          {k: round(v, 3) for k, v in tips.items()})
    ends = {k: float(NM.outline(k, [stop], start, stop, free_from, 0.5)[0]) for k in NM.SHAPE_KEYS}
    check("a square and a coffin end straight, a stiletto in a point",
          ends["SQUARE"] > 0.4 and 0.2 < ends["COFFIN"] < 0.35 and ends["STILETTO"] < 0.02, ends)
    check("the cuticle end is rounded", 0.2 < NM.outline("SQUARE", [start], start, stop, free_from, 0.5)[0] < 0.35)
    short = NM.make(b, skin, NM.Settings(length_mm=0.0), MM)
    check("Length 0 ends at the tip", abs(((halves(short)[1] - b.origin) @ b.along).max() - TIP) < 1e-6)

    def tip_height(curve):
        n = NM.make(b, skin, NM.Settings(shape="SQUARE", length_mm=15.0, curve=curve), MM)
        _, under = halves(n)
        return float((under[-NM.COLUMNS + COLS_MID] - b.origin) @ b.dorsal)
    flat, arched = tip_height(0.0), tip_height(1.0)
    check("Curve arches the free edge down", arched < flat - 2 * MM, f"{(flat - arched) / MM:.2f} mm lower")
    wide = NM.make(b, skin, NM.Settings(gap_mm=1.0), MM)
    check_nail("Gap 1 mm", wide, b, skin, NM.Settings(gap_mm=1.0), MM)

    # a neighbour pressed against the finger (as toes are): the nail keeps out of it
    other, other_tris = capsule()
    other[:, 1] += 1.0
    both = np.concatenate([POINTS, other])
    both_tris = np.concatenate([TRIS, other_tris + len(POINTS)])
    both_member = np.concatenate([member, np.zeros(len(other))])
    nb = NM.bed(INDEX, JOINTS, both, both_member)
    nskin = NM.Skin(nb, both, both_tris, both_member)
    pressed = NM.make(nb, nskin, NM.Settings(), MM)
    free = NM.make(b, skin, NM.Settings(), MM)
    on_axis = np.clip(pressed.points[:, 0], -2.0, 1.4)              # the neighbour: a capsule around y = 1
    into = np.linalg.norm(pressed.points - np.stack([on_axis, np.ones_like(on_axis), 0 * on_axis], 1), axis=1) < 0.8
    width = [float(np.ptp(n.points[:, 1])) for n in (free, pressed)]
    check("a nail pressed by the next digit is narrower, and stays out of it", not into.any() and width[1] < width[0],
          f"{into.sum()} points in it, {width[0] / MM:.1f} mm wide alone, {width[1] / MM:.1f} mm pressed")

    nails, missing = NM.make_all(NM.digits(True, False), JOINTS, POINTS, TRIS, WEIGHTS, PARENTS, NM.Settings(), MM,
                                 up=(0, 0, 1))
    check("make_all: the finger that is there gets its nail, the others are named",
          [n.digit.key for n in nails] == ["index_l"] and len(missing) == 9 and "index_l" not in missing, missing[:3])
    check("make_all: the tip segment is the last joint and those under it",
          np.allclose(halves(nails[0])[1], halves(NM.make(b, skin, NM.Settings(), MM))[1]))

    if dna_path:
        archetype(dna_path)
    failed = results.count(False)
    print(f"{len(results) - failed} passed, {failed} failed")
    return 1 if failed else 0


def archetype(path):
    """All 20 nails on a MetaHuman body DNA (centimetres, y up)."""
    from mfb.core import body as B
    from mfb.dna.reader import read_dna
    dna = read_dna(path, blend_shapes=False, meshes={0})
    d = dna.definition
    names = list(d.joint_names)
    at = B.joint_points(dna)
    mesh = dna.meshes[0]
    points = np.asarray(mesh.positions, np.float64)
    tris = B.triangles(mesh)[0]
    weights = {}
    for v, (js, ws) in enumerate(zip(mesh.skin_joints, mesh.skin_weights)):
        for j, w in zip(js, ws):
            weights.setdefault(names[int(j)], np.zeros(len(points)))[v] = w
    joints = {n: at[i] for i, n in enumerate(names)}
    parents = {n: names[int(p)] for n, p in zip(names, d.joint_parents)}
    check("archetype: it has every joint the nails need", NM.needed(names) == [])
    s = NM.Settings(shape="ALMOND", length_mm=8.0)
    nails, missing = NM.make_all(NM.digits(), joints, points, tris, weights, parents, s, MM, up=(0, 1, 0))
    check("archetype: 20 nails, none missing", len(nails) == 20 and not missing, missing)
    index = {n: i for i, n in enumerate(names)}
    parent_idx = [index[parents[n]] for n in names]
    for n in nails:
        member = sum(weights.get(names[j], 0) for j in np.flatnonzero(NM.under(parent_idx, index[n.digit.last])))
        b = NM.bed(n.digit, joints, points, member, (0, 1, 0))
        skin = NM.Skin(b, points, tris, member)
        check_nail(f"archetype {n.digit.key}", n, b, skin, s, MM)
        if n.digit.palm_side:
            pad = joints[n.digit.palm_side] - joints[n.digit.last]
            check(f"archetype {n.digit.key}: on the back of the finger, away from its pad", pad @ b.dorsal < 0)
    corners = points[tris]
    normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    deepest, where = 0.0, ""
    for n in nails:                         # against the whole body: the next toe presses on a toenail's side
        hit, bary, dist = B.nearest_face(n.points, corners)
        near = (corners[hit] * bary[..., None]).sum(1)
        under = np.einsum("ij,ij->i", n.points - near, normals[hit]) < 0
        if under.any() and dist[under].max() > deepest:
            deepest, where = float(dist[under].max()), n.digit.key
    check("archetype: no nail goes into the body, the next finger or toe included (0.05 mm at most)",
          deepest < 0.05 * MM, f"{deepest / MM:.3f} mm deepest{f' ({where})' if where else ''}")
    by = {n.digit.key: n for n in nails}
    for f in NM.FINGERS + NM.TOES:
        a, b = by[f"{f}_l"], by[f"{f}_r"]
        size = [float(np.ptp(x.points, axis=0).max()) for x in (a, b)]
        check(f"archetype {f}: left and right alike", abs(size[0] - size[1]) < 0.05 * max(size), size)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else None))
