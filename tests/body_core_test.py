"""Plain-Python test of core/body.py: the joints and the lower LODs of a resculpted body.

python tests/body_core_test.py [body.dna]

The body is made here, so it needs no Epic file: tubes of quads along the limbs of a MetaHuman body (its joint names
and hierarchy), the two thighs 2 mm apart and two fingers as close, with a UV island each and the neck open. With a
MetaHuman body DNA (the archetype's SKM_Body.dna), the same is checked on it.
"""
import copy
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _plainpath  # noqa: E402,F401
from mfb.core import body as B  # noqa: E402
from mfb.core import expression as X  # noqa: E402
from mfb.core import normals as N  # noqa: E402
from mfb.core.skeleton import euler_to_matrix  # noqa: E402

results = []


def check(label, cond, detail=""):
    results.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{f' - {detail}' if str(detail) else ''}")


# ---------------------------------------------------------------------------------------------- a body made of tubes

JOINTS = [("root", None, (0, 0, 0)), ("pelvis", "root", (0, 96, 0)), ("spine_01", "pelvis", (0, 102, 0)),
          ("spine_02", "spine_01", (0, 108, 0)), ("spine_03", "spine_02", (0, 115, 0)),
          ("spine_04", "spine_03", (0, 125, 0)), ("spine_05", "spine_04", (0, 135, 0)),
          ("neck_01", "spine_05", (0, 146, 0)), ("neck_02", "neck_01", (0, 150, 0)), ("head", "neck_02", (0, 155, 0)),
          ("belly_fwd", "spine_01", (0, 104, 12))]
for s, x in (("l", 1.0), ("r", -1.0)):
    JOINTS += [
        (f"clavicle_{s}", "spine_05", (3 * x, 140, 0)), (f"upperarm_{s}", f"clavicle_{s}", (17 * x, 140, 0)),
        (f"upperarm_twist_01_{s}", f"upperarm_{s}", (26 * x, 140, 0)),
        (f"upperarm_twist_02_{s}", f"upperarm_{s}", (35 * x, 140, 0)),
        (f"lowerarm_{s}", f"upperarm_{s}", (44 * x, 140, 0)),
        (f"lowerarm_correctiveRoot_{s}", f"lowerarm_{s}", (44 * x, 140, 0)),
        (f"lowerarm_bck_{s}", f"lowerarm_correctiveRoot_{s}", (44 * x, 140, -4)),
        (f"hand_{s}", f"lowerarm_{s}", (70 * x, 140, 0)),
        (f"index_01_{s}", f"hand_{s}", (78 * x, 140, 0.9)), (f"index_02_{s}", f"index_01_{s}", (82 * x, 140, 0.9)),
        (f"middle_01_{s}", f"hand_{s}", (78 * x, 140, -0.9)), (f"middle_02_{s}", f"middle_01_{s}", (82 * x, 140, -0.9)),
        (f"thigh_{s}", "pelvis", (8.1 * x, 92, 0)), (f"thigh_twist_01_{s}", f"thigh_{s}", (8.1 * x, 78, 0)),
        (f"calf_{s}", f"thigh_{s}", (8.1 * x, 50, 0)), (f"calf_knee_{s}", f"calf_{s}", (8.1 * x, 50, 8)),
        (f"foot_{s}", f"calf_{s}", (8.1 * x, 10, 0)), (f"ball_{s}", f"foot_{s}", (8.1 * x, 5, 4))]


def tube(start, end, radii, rings, around, stretch=(1.0, 1.0), open_end=False):
    """(points, quads) of a tube from start to end: `radii` at even steps along it, closed by a ring of no radius."""
    a, b = np.array(start, float), np.array(end, float)
    axis = (b - a) / np.linalg.norm(b - a)
    u = np.cross(axis, [0.0, 0.0, 1.0])
    u /= np.linalg.norm(u)
    w = np.cross(axis, u)
    t = np.linspace(0, 1, rings)
    r = np.interp(t, np.linspace(0, 1, len(radii)), radii)
    turn = 2 * np.pi * np.arange(around) / around
    p = np.concatenate([(a + (b - a) * ti)[None] + ri * (np.cos(turn)[:, None] * u * stretch[0]
                                                        + np.sin(turn)[:, None] * w * stretch[1])
                        for ti, ri in zip(t, r)])
    p = np.concatenate([p, [a] if open_end else [a, b]])
    first = rings * around                                      # the middle of the start's cap, then of the end's
    i = np.arange(around)
    j = (i + 1) % around
    quads = [np.stack([k * around + i, k * around + j, (k + 1) * around + j, (k + 1) * around + i], 1)
             for k in range(rings - 1)]
    caps = [np.stack([np.full(around, first), j, i], 1)]
    if not open_end:
        caps.append(np.stack([np.full(around, first + 1), (rings - 1) * around + i, (rings - 1) * around + j], 1))
    return p, [*np.concatenate(quads), *caps[0], *(caps[1] if not open_end else [])]


def body(detail=1.0, right=1.0):
    """A stand-in DNA with one mesh, the tubes at `detail`; the right arm and leg `right` times finer."""
    names = [j[0] for j in JOINTS]
    at = np.array([j[2] for j in JOINTS], float)
    parents = np.array([names.index(j[1]) if j[1] else i for i, j in enumerate(JOINTS)])
    fine = 1.0
    n = lambda k: max(4, int(round(k * detail * fine)))         # noqa: E731
    parts = [(tube((0, 90, 0), (0, 148, 0), (10, 13, 12, 14, 5), n(40), n(40), open_end=True),
              ["pelvis", "spine_01", "spine_02", "spine_03", "spine_04", "spine_05", "neck_01"])]
    for s, x in (("l", 1.0), ("r", -1.0)):
        fine = right if s == "r" else 1.0
        parts += [(tube((14 * x, 140, 0), (74 * x, 140, 0), (4, 4, 4, 3), n(60), n(20)),
                   [f"upperarm_{s}", f"lowerarm_{s}", f"hand_{s}"]),
                  (tube((73 * x, 140, .9), (85 * x, 140, .9), (.8, .8), n(30), n(16)), [f"index_01_{s}", f"index_02_{s}"]),
                  (tube((73 * x, 140, -.9), (85 * x, 140, -.9), (.8, .8), n(30), n(16)),
                   [f"middle_01_{s}", f"middle_02_{s}"]),
                  (tube((8.1 * x, 94, 0), (8.1 * x, 2, 0), (8, 8), n(70), n(30)),
                   [f"thigh_{s}", f"calf_{s}", f"foot_{s}"])]
    points, faces, uvs, layout_p, layout_uv, joints = [], [], [], [], [], []
    count = entries = 0
    for k, ((p, quads), who) in enumerate(parts):
        who = [names.index(w) for w in who]
        near = np.linalg.norm(p[:, None] - at[who][None], axis=2)
        along = np.argmax(np.where(near <= near.min(1)[:, None] + 1e-9, 1, 0), axis=1)
        points.append(p)
        joints += [np.array([who[q]], np.uint16) for q in along]
        # its UV island: the turn around the tube and the way along it, with the turn closing on a seam of its own
        axis = np.argmax(np.ptp(p, axis=0))
        side = [a for a in range(3) if a != axis]
        turn = np.arctan2(p[:, side[1]] - p[:, side[1]].mean(), p[:, side[0]] - p[:, side[0]].mean()) / (2 * np.pi) + .5
        way = (p[:, axis] - p[:, axis].min()) / np.ptp(p[:, axis])
        for q in quads:
            t = turn[q].copy()
            if np.ptp(t) > .5:
                t[t < .5] += 1
            uvs += [(k + .05 + .85 * a / 1.2, .9 * b) for a, b in zip(t, way[q])]
            layout_p += (np.asarray(q) + count).tolist()
            layout_uv += list(range(entries, entries + len(q)))
            faces.append(np.arange(entries, entries + len(q), dtype=np.uint32))
            entries += len(q)
        count += len(p)
    rotations = np.random.default_rng(1).uniform(-40, 40, (len(names), 3)).astype(np.float32)
    turns = euler_to_matrix(rotations)
    frames = [None] * len(names)
    local = np.zeros((len(names), 3))
    for j, p in enumerate(parents):
        frames[j] = turns[j] if p == j else frames[p] @ turns[j]
        local[j] = at[j] if p == j else frames[p].T @ (at[j] - at[p])
    p = np.concatenate(points)
    mesh = NS(positions=p.astype(np.float32), faces=faces, uvs=np.array(uvs, np.float32),
              layout_positions=np.array(layout_p, np.uint32), layout_uvs=np.array(layout_uv, np.uint32),
              skin_joints=joints, skin_weights=[np.ones(1, np.float32)] * len(p),
              normals=np.zeros((0, 3), np.float32), layout_normals=np.zeros(0, np.uint32))
    normals = N.vertex_normals(p, mesh.layout_positions, faces).astype(np.float32)
    mesh.normals, mesh.layout_normals = normals, mesh.layout_positions.copy()
    mesh.part = np.concatenate([np.full(len(q[0][0]), k) for k, q in enumerate(parts)])
    return NS(definition=NS(joint_names=names, joint_parents=parents, neutral_translations=local.astype(np.float32),
                            neutral_rotations=rotations, mesh_names=["body_lod0_mesh"]),
              descriptor=NS(rotation_unit="degrees", translation_unit="cm"), meshes=[mesh])


def stretched(dna, start, end, share, mesh=0):
    """(vertex moves, joint moves) of the limb from joint `start` to `end` made longer by `share`, what hangs from it
    carried along: what a right answer is."""
    d = dna.definition
    at, names = B.joint_points(dna), d.joint_names
    a, b = at[names.index(start)], at[names.index(end)]
    below = B._under(d.joint_parents, names.index(start))
    p = dna.meshes[mesh].positions.astype(float)
    line = (b - a) / ((b - a) @ (b - a))
    on = np.array([min(float(w[below[j]].sum()), 1.0)
                   for j, w in zip(dna.meshes[mesh].skin_joints, dna.meshes[mesh].skin_weights)])
    how = lambda q, part: (np.clip((q - a) @ line, 0, 1) * part)[:, None] * (share * (b - a))      # noqa: E731
    return how(p, on), how(at, below)


dna = body()
names = dna.definition.joint_names
ix = {n: j for j, n in enumerate(names)}
at = B.joint_points(dna)
mesh = dna.meshes[0]
points = mesh.positions.astype(float)
check("the made-up body: its joints are where it was asked", np.abs(at - [j[2] for j in JOINTS]).max() < 1e-4)

# ------------------------------------------------------------------------------------------------------- the roles
roles = B.joint_roles(dna)
want = {B.STAYS: ("root", "pelvis", "spine_03", "spine_05", "neck_02", "head", "clavicle_l", "upperarm_r", "thigh_l"),
        B.LIMB: ("lowerarm_l", "hand_r", "index_01_l", "middle_02_r", "calf_l", "foot_r", "ball_l"),
        B.TWIST: ("upperarm_twist_01_l", "upperarm_twist_02_r", "thigh_twist_01_l"),
        B.ON_PARENT: ("lowerarm_correctiveRoot_l",), B.SKIN: ("lowerarm_bck_l", "calf_knee_r", "belly_fwd")}
wrong = [n for role, ns in want.items() for n in ns if roles[ix[n]] != role]
check("roles: torso, limbs, twist, on the parent and on the skin", not wrong, wrong or "")
bent = copy.deepcopy(dna)
X.apply_joint_moves(bent, np.array([[0, 0, 3.0] if n == "upperarm_twist_01_l" else [0, 0, 0] for n in names]))
check("roles: a twist joint off its limb's line follows the skin instead",
      B.joint_roles(bent)[ix["upperarm_twist_01_l"]] == B.SKIN
      and B.joint_roles(bent)[ix["upperarm_twist_01_r"]] == B.TWIST)
other = copy.deepcopy(dna)
other.definition.joint_names = [n.replace("lowerarm", "forearm") for n in names]
check("roles: joints without a MetaHuman's names: none, so no joint is moved",
      B.joint_roles(other) is None and B.fit_joints(other, 0, np.ones_like(points)) is None)
shuffled = np.random.default_rng(0).permutation(len(names))
mixed = copy.deepcopy(dna)
place = np.argsort(shuffled)
mixed.definition.joint_names = [names[j] for j in shuffled]
mixed.definition.joint_parents = place[dna.definition.joint_parents[shuffled]]
mixed.definition.neutral_translations = dna.definition.neutral_translations[shuffled]
mixed.definition.neutral_rotations = dna.definition.neutral_rotations[shuffled]
mixed.meshes[0].skin_joints = [place[j] for j in mesh.skin_joints]
check("roles: the same whatever order the joints are listed in", np.array_equal(B.joint_roles(mixed), roles[shuffled]))

# ------------------------------------------------------------------------------------------------------ the joints
still = B.fit_joints(dna, 0, np.zeros_like(points))
check("no edit moves no joint", not still.moves.any() and not still.outside and not still.pulled)


def fit(moves, of=dna, cm=1.0):
    return B.fit_joints(of, 0, moves, cm).moves


def off(got, right, which):
    j = [ix[n] for n in which]
    return float(np.linalg.norm(got[j] - right[j], axis=1).max())


ARM = [n for n in names if n.endswith("_l") and B._under(dna.definition.joint_parents, ix["upperarm_l"])[ix[n]]]
LEG = [n for n in names if n.endswith("_l") and B._under(dna.definition.joint_parents, ix["thigh_l"])[ix[n]]]
for label, start, end, share, limb in (("a forearm 20 % longer", "lowerarm_l", "hand_l", .2, ARM),
                                       ("a forearm 20 % shorter", "lowerarm_l", "hand_l", -.2, ARM),
                                       ("a thigh 15 % longer", "thigh_l", "calf_l", .15, LEG),
                                       ("a shin 15 % shorter", "calf_l", "foot_l", -.15, LEG)):
    moves, right = stretched(dna, start, end, share)
    got = fit(moves)
    rest = [n for n in names if n not in limb]
    check(f"{label}: its joints go with it (largest move {np.linalg.norm(right, axis=1).max():.1f} cm), no other",
          off(got, right, limb) < 0.25 and not got[[ix[n] for n in rest]].any(), f"{off(got, right, limb):.3f} cm off, "
          f"{max(limb, key=lambda n: off(got, right, [n]))} the most")
    if start == "lowerarm_l":
        new = at + got
        check(f"{label}: the hand's fingers keep their place in it",
              np.linalg.norm((new[ix["index_02_l"]] - new[ix["hand_l"]]) - (at[ix["index_02_l"]] - at[ix["hand_l"]]))
              < 0.05)
moves, right = stretched(dna, "thigh_l", "calf_l", .15)
new = at + fit(moves)
share = (new[ix["thigh_twist_01_l"]] - new[ix["thigh_l"]]) @ (new[ix["calf_l"]] - new[ix["thigh_l"]]) / np.sum(
    (new[ix["calf_l"]] - new[ix["thigh_l"]]) ** 2)
check("a twist joint stays at its share of the limb", abs(share - 14 / 42) < 1e-6, f"{share:.6f}")
check("a joint on its parent stays on it",
      np.array_equal(fit(stretched(dna, "upperarm_l", "lowerarm_l", .1)[0])[ix["lowerarm_correctiveRoot_l"]],
                     fit(stretched(dna, "upperarm_l", "lowerarm_l", .1)[0])[ix["lowerarm_l"]]))

on_arm = mesh.part == 1
radial = points - np.stack([points[:, 0], np.full(len(points), 140.0), np.zeros(len(points))], 1)
thick = np.where(on_arm[:, None], .25 * radial * np.exp(-((points[:, :1] - 50) / 10) ** 2), 0)
got = fit(thick)
check("a thicker arm leaves its elbow and hand where they are", off(got, np.zeros_like(got), ["lowerarm_l", "hand_l"])
      < 0.05, f"{off(got, np.zeros_like(got), ['lowerarm_l', 'hand_l']):.3f} cm")
check("and the corrective on its skin follows the skin out", 0.4 < -got[ix["lowerarm_bck_l"]][2] < 1.0,
      got[ix["lowerarm_bck_l"]].round(2))
finger = np.where((mesh.part == 2)[:, None], (points - [73, 140, .9]) * [.3, 0, 0], 0)
got = fit(finger)
check("a longer finger carries its own joints", abs(got[ix["index_02_l"]][0] - 2.7) < .1
      and abs(got[ix["index_01_l"]][0] - 1.5) < .1, got[ix["index_02_l"]].round(2))
check("and not the next finger's, 2 mm away", not got[[ix["middle_01_l"], ix["middle_02_l"]]].any())
uneven = body(.45, right=4.0)                                   # the right thigh cut finer than the left, 2 mm from it
um, up_ = uneven.meshes[0], uneven.meshes[0].positions.astype(float)
quad = up_[um.layout_positions[np.array([f for f in um.faces if len(f) == 4])]]
inner = quad[(um.part[um.layout_positions[np.array([f[0] for f in um.faces if len(f) == 4])]] == 4)]
middle = inner.mean(1)[np.argmin(np.abs(inner.mean(1) - [0, 30, 0]).sum(1))]          # the middle of a face of the left
knee = np.zeros((len(names), 3))
knee[ix["calf_knee_l"]] = middle - at[ix["calf_knee_l"]]
X.apply_joint_moves(uneven, knee)
beside = int(np.linalg.norm(up_ - middle, axis=1).argmin())
leg = {side: np.where((um.part == part)[:, None], [0, 0, 5.0], 0) for side, part in (("left", 4), ("right", 8))}
check("a corrective in the middle of a face, nearer to a vertex of the other thigh: it follows its own thigh only",
      um.part[beside] == 8 and not fit(leg["right"], uneven)[ix["calf_knee_l"]].any()
      and np.allclose(fit(leg["left"], uneven)[ix["calf_knee_l"]], [0, 0, 5]),
      f"{fit(leg['right'], uneven)[ix['calf_knee_l']].round(2)}, {fit(leg['left'], uneven)[ix['calf_knee_l']].round(2)}")
outer = inner[np.argmin(np.abs(inner.mean(1) - [16.1, 30, 0]).sum(1))]
for out_by, told in ((.1, []), (2.0, ["foot_l"])):              # a foot just outside the middle of a face, then further
    beyond = copy.deepcopy(uneven)
    put = np.zeros((len(names), 3))
    put[ix["foot_l"]] = outer.mean(0) + [out_by, 0, 0] - at[ix["foot_l"]]
    X.apply_joint_moves(beyond, put)
    nearest = np.linalg.norm(up_ - outer.mean(0) - [out_by, 0, 0], axis=1).min()
    f = B.fit_joints(beyond, 0, leg["left"])
    check(f"a joint {out_by:g} cm outside the middle of a face, {nearest:.1f} cm from any vertex: "
          + ("left where it is and told" if told else "it goes with the skin"), nearest > 1 and f.outside == told
          and (f.moves[ix["foot_l"]][2] > 4) != bool(told), f"{f.outside} {f.moves[ix['foot_l']].round(2)}")
up = np.where((points[:, 1] > 105)[:, None], (points - [0, 105, 0]) * [0, .2, 0], 0)
f = B.fit_joints(dna, 0, up)
pulled = dict(f.pulled)
check("a longer torso: its joints stay, and what moved around them is told", not f.moves[roles == B.STAYS].any()
      and pulled["spine_05"] > 4 and pulled["pelvis"] < 1, f"spine_05 {pulled['spine_05']:.1f} cm")
apart = copy.deepcopy(dna)
X.apply_joint_moves(apart, np.array([[0, 0, 9.0] if n == "hand_l" else [0, 0, 0] for n in names]))
f = B.fit_joints(apart, 0, stretched(dna, "lowerarm_l", "hand_l", .2)[0])
check("a joint 9 cm outside the skin is told, and stays", f.outside == ["hand_l"] and not f.moves[ix["hand_l"]].any()
      and f.moves[ix["index_01_l"]].any(), f.outside)
metre = copy.deepcopy(dna)
metre.definition.neutral_translations = metre.definition.neutral_translations / 100
metre.meshes[0].positions = mesh.positions / 100
moves = stretched(dna, "lowerarm_l", "hand_l", .2)[0]
check("a DNA in metres gets the same moves", np.array_equal(B.joint_roles(metre, .01), roles)
      and np.abs(fit(moves / 100, metre, .01) * 100 - fit(moves)).max() < 0.05,
      f"within {np.abs(fit(moves / 100, metre, .01) * 100 - fit(moves)).max():.4f} cm")

hang = np.array([names[j].endswith("_l") and B._under(dna.definition.joint_parents, ix["lowerarm_l"])[j]
                 for j in range(len(names))])
turn = euler_to_matrix(np.array([[0, 0, 12.0]]))[0]
swung = np.where(hang[:, None], (at - at[ix["lowerarm_l"]]) @ turn.T - (at - at[ix["lowerarm_l"]]), 0)
said = B.turned(dna, swung, 3.0)
check("turned: a forearm 12 degrees off its line, told once for all it carries", [n for n, _ in said] == ["lowerarm_l"]
      and abs(said[0][1] - 12) < .01, said)
bend = np.where(np.array([n in ("index_02_l",) for n in names])[:, None], [0, 2.0, 0], 0)
said = dict(B.turned(dna, bend, 3.0))
check("turned: a finger that turns on its own is told", set(said) == {"index_01_l"}, said)

moved = copy.deepcopy(dna)
some = fit(stretched(dna, "lowerarm_l", "hand_l", .2)[0])
X.apply_joint_moves(moved, some)
kept = [j for j, p in enumerate(dna.definition.joint_parents) if np.array_equal(some[j], some[p] if p != j else 0 * some[j])]
check("apply_joint_moves: the joints are where they were sent", np.abs(B.joint_points(moved) - at - some).max() < 1e-4)
check("apply_joint_moves: a joint that goes with its parent keeps its translation bit for bit",
      len(kept) > 20 and np.array_equal(moved.definition.neutral_translations[kept],
                                        dna.definition.neutral_translations[kept]), f"{len(kept)} joints")

# -------------------------------------------------------------------------------------------------- the lower LODs
rng = np.random.default_rng(3)
tri = rng.normal(size=(200, 3, 5))
p = rng.normal(size=(200, 5)) * 1.5
bary, dist = B._closest(p, tri[:, None, 0], tri[:, None, 1], tri[:, None, 2])
g = np.linspace(0, 1, 121)
u, v = (q.ravel() for q in np.meshgrid(g, g))
grid = np.stack([1 - u - v, u, v], 1)[u + v <= 1 + 1e-9]
best = np.array([np.linalg.norm(grid @ t - q, axis=1).min() for t, q in zip(tri, p)])
check("_closest: the point of a triangle closest to another, in 5 dimensions, as a dense search finds it",
      np.all(dist[:, 0] <= best + 1e-9) and np.abs(dist[:, 0] - best).max() < 0.02 and bary.min() >= -1e-9
      and np.allclose(bary.sum(-1), 1))

tri *= np.exp(rng.uniform(-4, 1, (200, 1, 1)))                  # small and large ones, some far apart
tri += rng.normal(size=(200, 1, 5)) * 3
p = np.concatenate([p, tri[:40, 0], tri[40:80].mean(1)])
every = B._closest(p, *(np.repeat(tri[None, :, k], len(p), 0) for k in range(3)))[1]
hit, bary, dist = B.nearest_face(p, tri)
check("nearest_face: the one a search of every face finds", np.allclose(dist, every.min(1), atol=1e-9)
      and np.allclose(every[np.arange(len(p)), hit], dist, atol=1e-9)
      and np.allclose(np.linalg.norm(np.einsum("nk,nkd->nd", bary, tri[hit]) - p, axis=1), dist, atol=1e-9))


def sheet(half, z, uv0, uv1):
    """One square face facing z, and its UVs."""
    c = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], float)
    return np.c_[c * half, np.full(4, z)], (np.array(uv0) + np.array(uv1)) / 2 + c * (np.array(uv1) - uv0) / 2


(a_at, a_uv), (b_at, b_uv) = sheet(1, 0, (0, 0), (.5, .5)), sheet(.1, .1, (.6, .225), (.65, .275))
square = [np.arange(4, dtype=np.uint32), np.arange(4, 8, dtype=np.uint32)]
two_sheets = NS(positions=np.r_[a_at, b_at], uvs=np.r_[a_uv, b_uv], faces=square, layout_positions=np.arange(8),
                layout_uvs=np.arange(8))
dot = NS(positions=np.zeros((1, 3)), uvs=np.array([[.25, .25]]), layout_positions=np.zeros(1, int),
         layout_uvs=np.zeros(1, int), faces=[])
check("carry_to: the middle of a large face, beside a small one 1 mm away whose corners are all nearer",
      np.allclose(B.carry_to(two_sheets, dot, np.r_[np.tile([0, 0, 1.0], (4, 1)), np.tile([9.0, 0, 0], (4, 1))]),
                  [[0, 0, 1]]))

lower = body(.45).meshes[0]
verts, weights = B.on_surface(mesh, lower)
hit = np.einsum("nk,nkd->nd", weights, points[verts])
check("on_surface: every vertex of the lower LOD finds its own part of the body",
      np.array_equal(mesh.part[verts[:, 0]], lower.part) and np.linalg.norm(hit - lower.positions, axis=1).max() < 1.5,
      f"up to {np.linalg.norm(hit - lower.positions, axis=1).max():.2f} cm away")
low = lower.positions.astype(float).copy()                      # a lower LOD is cut coarsely: some of its thigh is in the
crossing = (lower.part == 4) & (low[:, 0] < .6) & (low[:, 1] > 10) & (low[:, 1] < 85)          # other thigh's skin
low[crossing, 0] -= .25
crossed = NS(**{**vars(lower), "positions": low.astype(np.float32)})
blind = NS(**{**vars(mesh), "uvs": np.zeros((0, 2))})
thigh = stretched(dna, "thigh_l", "calf_l", .15)[0]
right = B.carry_to(mesh, crossed, thigh)
by_place = B.carry_to(blind, crossed, thigh)
far = np.linalg.norm(right - stretched(body(.45), "thigh_l", "calf_l", .15)[0], axis=1)
check("carry_to: the lower LOD of a longer thigh beside a still one, with vertices inside the other's skin",
      crossing.sum() >= 3 and far.max() < .5 and not right[lower.part == 8].any(), f"{crossing.sum()} crossing, "
      f"{far.max():.2f} cm off")
check("where the nearest surface alone would leave them behind",
      np.linalg.norm(by_place - right, axis=1)[crossing].max() > 1, f"{np.linalg.norm(by_place - right, axis=1).max():.1f} cm")
check("carry_to: nothing moved, nothing moves", not B.carry_to(mesh, lower, np.zeros_like(points)).any())

# -------------------------------------------------------------------------------------------- the edge of the neck
edge = B.neck_edge(dna, mesh)
check("neck_edge: the open ring at the neck", len(edge) == 40 and np.allclose(points[edge][:, 1], 148))
two = copy.deepcopy(mesh)
two.faces = [f for f in mesh.faces if not np.isin(two.layout_positions[f], np.flatnonzero(mesh.part == 4)[-1]).any()]
check("neck_edge: of two open edges, the one at the neck", len(X.boundary_loops(two.faces, two.layout_positions)) == 2
      and np.array_equal(B.neck_edge(dna, two), edge))
below = np.where((mesh.part == 0)[:, None] & ~np.isin(np.arange(len(points)), edge)[:, None] & (points[:, 1:2] > 130),
                 (points - [0, 0, 0]) * [.15, 0, .15], 0)
for label, still_verts in (("with", edge), ("without", None)):
    m = copy.deepcopy(mesh)
    N.follow_mesh(m, points + below, still=still_verts)
    same = np.array_equal(m.normals[edge], mesh.normals[edge])
    turned_away = N.angles(m.normals, mesh.normals).max()
    if still_verts is None:
        check("without them, they turn with the faces next to them", not same)
    else:
        check("follow_mesh: the neck edge's normals stay (still), the others follow", same and turned_away > 2,
              f"{turned_away:.0f} degrees")

# ------------------------------------------------------------------------------------------------- a MetaHuman body
if len(sys.argv) > 1:
    from mfb.core.riglogic import RigLogic
    from mfb.core.skeleton import local_matrices, world_matrices
    from mfb.dna.reader import read_dna
    real = read_dna(sys.argv[1], blend_shapes=False)
    rn, rj = real.definition.joint_names, B.joint_points(real)
    rx = {n: j for j, n in enumerate(rn)}
    roles = B.joint_roles(real)
    count = {k: int((roles == v).sum()) for k, v in (("stay", B.STAYS), ("limb", B.LIMB), ("twist", B.TWIST),
                                                     ("on parent", B.ON_PARENT), ("skin", B.SKIN))}
    check("MetaHuman body: its 342 joints' roles", list(count.values()) == [36, 68, 16, 42, 180], count)
    check("MetaHuman body: the neck's edge at each LOD", [len(B.neck_edge(real, m)) for m in real.meshes]
          == [92, 46, 22, 16])
    main = [n for n in rn if B.is_main(n)]

    def turned_over(m, how):
        """How many faces of a mesh a move turns over."""
        t, q = B.triangles(m)[0], m.positions.astype(float)
        before, after = (np.cross(s[t[:, 1]] - s[t[:, 0]], s[t[:, 2]] - s[t[:, 0]]) for s in (q, q + how))
        return int(((before * after).sum(1) < 0).sum())
    rig = RigLogic(real)
    quat = [j for j, _ in rig.quat_inputs]
    skin = real.meshes[0]
    sv = np.repeat(np.arange(len(skin.positions)), [len(j) for j in skin.skin_joints])
    sj, sw = np.concatenate(skin.skin_joints).astype(int), np.concatenate(skin.skin_weights).astype(float)

    def to_matrix(q):
        x, y, z, w = q / np.linalg.norm(q)
        return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                         [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                         [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])

    def poses(*solvers):
        """The poses the DNA has correctives for, of some solvers: [(rig inputs, {joint: its turn})]"""
        raw, out = real.definition.raw_control_names, []
        for s in real.rbf.solvers:
            if not s.name.startswith(solvers):
                continue
            who = [raw[int(i)].rpartition(".")[0] for i in s.raw_control_indices[::4]]
            for target in np.asarray(s.raw_control_values, float).reshape(len(s.pose_indices), -1, 4):
                if np.linalg.norm(target, axis=1).min() > .5 and np.abs(target[:, :3]).max() > .1:
                    q = np.tile(np.float32([0, 0, 0, 1]), (len(quat), 1))
                    q[[quat.index(n) for n in who]] = target
                    out.append((q, {rx[n]: to_matrix(t) for n, t in zip(who, target)}))
        return out

    def posed(joint_moves, at_rest, inputs, turns):
        """The LOD 0 skin, `at_rest` (P, 3) at rest, in a pose of the body whose joints moved by `joint_moves`."""
        moved = NS(definition=copy.copy(real.definition), descriptor=real.descriptor)
        X.apply_joint_moves(moved, joint_moves)
        f, delta = moved.definition, rig.evaluate_raw(np.zeros(rig.raw_count), inputs).joint_deltas
        local = local_matrices(np.asarray(f.neutral_translations, float), f.neutral_rotations, degrees=True)
        rest = world_matrices(local, f.joint_parents)
        turned_, local = local.copy(), local.copy()
        local[:, :3, :3] = local[:, :3, :3] @ euler_to_matrix(delta[:, 3:6], degrees=True) * (1 + delta[:, None, 6:9])
        local[:, :3, 3] += delta[:, :3]
        for j, turn_ in turns.items():
            local[j, :3, :3] = turned_[j, :3, :3] @ turn_
        m = world_matrices(local, f.joint_parents) @ np.linalg.inv(rest)
        q = (np.einsum("nab,nb->na", m[sj, :3, :3], at_rest[sv]) + m[sj, :3, 3]) * sw[:, None]
        return np.stack([np.bincount(sv, q[:, c], len(at_rest)) for c in range(3)], 1)

    def skin_off(joint_moves, right_moves, vertex_moves, solvers):
        """How far the skin is from where the right joints put it (cm): (the 95th percentile over the vertices a pose
        moves, the largest over all of them), each in the pose where it is the worst."""
        at_rest, worst = skin.positions + vertex_moves, [(0.0, 0.0)]
        for inputs, turns in poses(*solvers):
            want_ = posed(right_moves, at_rest, inputs, turns)
            e = np.linalg.norm(posed(joint_moves, at_rest, inputs, turns) - want_, axis=1)
            moved_ = np.linalg.norm(want_ - at_rest, axis=1) > 1
            worst.append((float(np.percentile(e[moved_], 95)) if moved_.any() else 0.0, float(e.max())))
        return np.max(worst, axis=0)

    bends = {"calf_l": ("calf_l", "foot_l"), "thigh_l": ("thigh_l", "calf_l"), "lowerarm_l": ("lowerarm_l", "hand_l")}
    for label, start, end, share in (("a shin 10 % longer", "calf_l", "foot_l", .1),
                                     ("a thigh 10 % longer", "thigh_l", "calf_l", .1),
                                     ("a forearm 15 % shorter", "lowerarm_l", "hand_l", -.15),
                                     ("a middle finger 20 % longer", "middle_01_l", "middle_03_l", .2)):
        moves, want_j = stretched(real, start, end, share)
        got = B.fit_joints(real, 0, moves)
        err = np.linalg.norm(got.moves - want_j, axis=1)
        right_side = [j for n, j in rx.items() if n.endswith("_r")]
        worst = max(main, key=lambda n: err[rx[n]])
        check(f"MetaHuman body, {label}: main joints within 0.15 cm of the right place, the right side still",
              err[[rx[n] for n in main]].max() < .15 and not np.abs(got.moves[right_side]).max() > .05 and not got.outside,
              f"{worst} {err[rx[worst]]:.3f} cm off, of {np.linalg.norm(want_j, axis=1).max():.1f}")
        if start in bends:
            fitted, as_it_was = skin_off(got.moves, want_j, moves, bends[start]), skin_off(0 * want_j, want_j, moves,
                                                                                           bends[start])
            no_skin = np.where((roles == B.SKIN)[:, None], 0, got.moves)
            check(f"MetaHuman body, {label}: in every pose of its correctives, the skin is where the right joints put it",
                  fitted[1] < .25 and as_it_was[0] > 2.5, f"95 % within {fitted[0]:.2f} cm, "
                  f"all within {fitted[1]:.2f}; with the joints left, {as_it_was[0]:.2f} and {as_it_was[1]:.2f}; with the "
                  f"correctives left, {skin_off(no_skin, want_j, moves, bends[start])[1]:.2f}")
        off_lod, beside, flipped = [], 0.0, []
        under = B._under(real.definition.joint_parents, rx[start])
        for k in (1, 2, 3):
            low = real.meshes[k]
            low_moves = B.carry_to(real.meshes[0], low, moves)
            off_lod.append(float(np.linalg.norm(low_moves - stretched(real, start, end, share, k)[0], axis=1).max()))
            parts = [under[j[w > 0]] for j, w in zip(low.skin_joints, low.skin_weights)]
            clear = np.array([not u.any() for u in parts])          # skinned to nothing the edit carries
            if k < 3:                                               # LOD 3 skins all the fingers to the middle one
                beside = max(beside, float(np.linalg.norm(low_moves[clear], axis=1).max()))
            flipped.append(turned_over(low, low_moves))
        here = turned_over(real.meshes[0], moves)
        check(f"MetaHuman body, {label}: at the lower LODs nothing beside it moves, and no more faces turn over than "
              f"the edit turns at LOD 0", beside < 0.05 and max(flipped) <= here, f"{beside:.4f} cm; {flipped}, {here}")
        if start in ("calf_l", "lowerarm_l"):                       # the lower LODs skin fingers and hips another way
            check(f"MetaHuman body, {label}: the lower LODs go with it", max(off_lod) < 1.0,
                  "up to " + ", ".join(f"{o:.2f}" for o in off_lod) + " cm off")
    p0, hip, knee_ = skin.positions.astype(float), rj[rx["thigh_l"]], rj[rx["calf_l"]]
    under = B._under(real.definition.joint_parents, rx["thigh_l"])
    on = np.array([min(float(w[under[j]].sum()), 1.0) for j, w in zip(skin.skin_joints, skin.skin_weights)])
    t = (p0 - hip) @ (knee_ - hip) / ((knee_ - hip) @ (knee_ - hip))
    out_ = p0 - hip - t[:, None] * (knee_ - hip)
    round_ = np.clip(1 - ((t - .5) / .4) ** 2, 0, None) * on / np.maximum(np.linalg.norm(out_, axis=1), 1e-6)
    waist = rj[rx["spine_01"]]
    front = rj[rx["ball_l"]] - rj[rx["foot_l"]]                     # the way the toes point, level
    front[int(np.argmax(np.abs(rj[rx["head"]] - waist)))] = 0
    front /= np.linalg.norm(front)
    belly = np.clip(1 - (np.linalg.norm(p0 - waist - 10 * front, axis=1) / 16) ** 2, 0, None)
    on_skin = np.flatnonzero(roles == B.SKIN)
    sits_on = [int(np.linalg.norm(p0 - q, axis=1).argmin()) for q in rj[on_skin]]
    check("MetaHuman body: each corrective sits on a vertex of LOD 0",
          np.linalg.norm(p0[sits_on] - rj[on_skin], axis=1).max() < 1e-3, f"{len(on_skin)} joints")
    for label, moves in (("a thigh 2 cm thicker", 2 * round_[:, None] * out_), ("a belly 6 cm forward",
                                                                               6 * belly[:, None] * front)):
        got = B.fit_joints(real, 0, moves)
        worst = max(main, key=lambda n: np.linalg.norm(got.moves[rx[n]]))
        right = np.zeros_like(rj)
        right[on_skin] = moves[sits_on]
        most = skin_off(got.moves, right, moves, ("thigh_l", "calf_l"))
        check(f"MetaHuman body, {label}: no main joint moves by 1 mm, and in every pose of its correctives the skin is "
              f"where it is with each corrective on its vertex", np.linalg.norm(got.moves[rx[worst]]) < .1
              and most[1] < .25, f"{worst} {np.linalg.norm(got.moves[rx[worst]]):.3f} cm; 95 % of the "
              f"skin within {most[0]:.2f} cm, all within {most[1]:.2f}")

print(f"{sum(results)}/{len(results)} passed")
sys.exit(0 if all(results) else 1)
