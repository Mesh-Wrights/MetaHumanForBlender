"""Pose Stress Test maths (core/stress.py, #85), in plain Python: no Blender.

python tests/stress_core_test.py <template.dna> <SKM_Body.dna>
"""
import copy
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "addon"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _plainpath  # noqa: E402,F401  (mfb.core without Blender)
from mfb.core import dna_edit as E  # noqa: E402
from mfb.core import expression as X  # noqa: E402
from mfb.core import stress as S  # noqa: E402
from mfb.core import wrap as W  # noqa: E402
from mfb.core.skeleton import local_matrices, world_matrices  # noqa: E402
from mfb.dna.reader import read_dna  # noqa: E402

head_path, body_path = sys.argv[1:3]
results = []


def check(label, cond, detail=""):
    results.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{' - ' + detail if detail else ''}")


def named(poses, name):
    return next(p for p in poses if p.name == name)


face = read_dna(head_path)
body = read_dna(body_path)
names = face.definition.raw_control_names
quat = {i for i, n in enumerate(names) if n.rpartition(".")[2] in ("qx", "qy", "qz", "qw")}
graph = X.expression_graph(face)

# --- the poses: what the rig has
ps = S.poses(face)
by_kind = {k: [p for p in ps if p.kind == k] for k in S.KINDS}
check("face: expressions, combinations and joint poses, in that order",
      all(by_kind[k] for k in S.KINDS) and [p.kind for p in ps] == sorted((p.kind for p in ps), key=S.KINDS.index),
      str({k: len(v) for k, v in by_kind.items()}))
check("an expression for each raw expression control, alone at 1",
      len(by_kind[S.EXPRESSION]) == sum(not e.is_psd for e in graph.values())
      and all(len(p.raw) == 1 and p.raw[0][1] == 1.0 and p.raw[0][0] not in quat for p in by_kind[S.EXPRESSION]))
check("a combination sets the raw controls of its corrective at 1, never a joint's rotation",
      all(len(p.raw) >= 2 and all(v == 1.0 and i < len(names) and i not in quat for i, v in p.raw)
          for p in by_kind[S.COMBINATION]))
combo = by_kind[S.COMBINATION][0]
c = next(c for c, e in graph.items() if e.is_psd and e.name == combo.name)
check("a combination is named after its corrective, with its inputs", {i for i, _ in combo.raw} == set(graph[c].inputs),
      combo.name)
check("joint poses turn the neck: quaternion parts only, a solver's rest pose left out",
      all(all(i in quat for i, _ in p.raw) for p in by_kind[S.JOINT_POSE])
      and len(by_kind[S.JOINT_POSE]) == len(face.rbf.poses) - sum(
          not S._turns(names, tuple(zip(s.raw_control_indices.tolist(), t)))
          for s in face.rbf.solvers for t in np.asarray(s.raw_control_values).reshape(-1, len(s.raw_control_indices))))
check("only the kinds asked", {p.kind for p in S.poses(face, (S.COMBINATION,))} == {S.COMBINATION})
bp = S.poses(body)
check("body: joint poses only (it has no expressions)", bp and {p.kind for p in bp} == {S.JOINT_POSE}, str(len(bp)))

# --- the helpers
check("quat_matrix: identity, a quarter turn about z takes x to y, scaled quaternions normalised",
      np.allclose(S.quat_matrix((0, 0, 0, 1)), np.eye(3))
      and np.allclose(S.quat_matrix((0, 0, np.sin(np.pi / 4), np.cos(np.pi / 4))) @ [1, 0, 0], [0, 1, 0])
      and np.allclose(S.quat_matrix((0, 0, 2 * np.sin(np.pi / 4), 2 * np.cos(np.pi / 4))) @ [1, 0, 0], [0, 1, 0])
      and np.allclose(S.quat_matrix((0, 0, 0, 0)), np.eye(3)))
fake = type("M", (), {})()
fake.layout_positions = np.array([10, 11, 12, 13, 14, 15, 16])
fake.faces = [np.array([0, 1, 2, 3]), np.array([2, 3, 4, 5, 6]), np.array([0, 1])]
check("triangles: each face a fan of its positions, too small a face left out",
      S.triangles(fake).tolist() == [[10, 11, 12], [10, 12, 13], [12, 13, 14], [12, 14, 15], [12, 15, 16]])
check("colours: grey for none, one colour per problem", np.allclose(S.colours([0, 1, 2, 3]), S.COLOURS)
      and len({tuple(c) for c in S.COLOURS}) == 4)

# --- posing: as the add-on's other posing (core/wrap.posed) does it
poser = S.Poser(face, 0)
diff = max(np.abs(poser.points(p)[0] - W.posed(face, 0, {names[i]: v for i, v in p.raw})).max()
           for p in (named(ps, "jawOpen"), named(ps, "browDownL"), combo))
check("expressions and combinations posed as core/wrap.posed poses them", diff < 1e-9, f"{diff:.2e}")
pts, moved = poser.points(named(ps, "browDownL"))
check("a pose says which vertices it moves: the others stay where they are",
      moved.any() and not moved.all() and np.array_equal(pts[~moved], poser.rest[~moved])
      and np.abs(pts[moved] - poser.rest[moved]).max() > 0.01, f"{int(moved.sum())} moved")

# a body joint pose turns its driver joint: the skin of the joints below it that only follow it (the hand, not a
# twist or corrective joint RigLogic moves) keeps its distance to the driver joint, and moves
bposer = S.Poser(body, 0)
d = body.definition
joints_at = world_matrices(local_matrices(d.neutral_translations, d.neutral_rotations), d.joint_parents)[:, :3, 3]
pose = next(p for p in bp if p.name.startswith("lowerarm_l"))
joint = d.joint_names.index(d.raw_control_names[pose.raw[0][0]].rpartition(".")[0])
driven = bposer.rig.driven_joints()


def follows(j):
    """Whether joint j is below the driver joint, with no joint RigLogic moves on the way."""
    while j != joint:
        if driven[j] or int(d.joint_parents[j]) == j:
            return False
        j = int(d.joint_parents[j])
    return True


rigid = {j for j in range(len(d.joint_names)) if j != joint and follows(j)}
pts, moved = bposer.points(pose)
m = body.meshes[0]
alone = np.array([len(w) > 0 and w.max() > 0.999 and int(j[np.argmax(w)]) in rigid
                  for w, j in zip(m.skin_weights, m.skin_joints)])
r0 = np.linalg.norm(bposer.rest[alone] - joints_at[joint], axis=1)
r1 = np.linalg.norm(pts[alone] - joints_at[joint], axis=1)
check("a body joint pose turns the skin about its driver joint", alone.any() and np.abs(r1 - r0).max() < 1e-3
      and np.linalg.norm(pts[alone] - bposer.rest[alone], axis=1).max() > 1.0,
      f"{pose.name}, {d.joint_names[joint]}: {int(alone.sum())} vertices, {np.abs(r1 - r0).max(initial=0):.2e}")

# --- a DNA compared with itself breaks nothing
sample = ps[::6]
t = S.Tester(face, 0, face)
check("a DNA against itself: no pose has a problem", t.run(sample) == [] and not t.measure(named(ps, "jawOpen")).problems)

# --- an exaggerated sculpt: jawOpen's shape four times over
edited = copy.deepcopy(face)
jaw = names.index("CTRL_expressions.jawOpen")
for target in edited.meshes[0].blend_shapes:
    if target.channel in X.channels_for(edited, jaw):
        target.deltas = target.deltas * 4.0
        jaw_vertices = target.vertex_indices
t = S.Tester(edited, 0, face)
r = t.measure(named(ps, "jawOpen"), marks=True)
check("the exaggerated expression breaks the skin", r.problems > 0 and r.counts.get(S.STRETCHED, 0) > 0
      and r.stretch >= S.DEFAULT_FACTOR, r.summary())
check("the summary names each problem with its numbers", "stretched" in r.summary() and "x (" in r.summary(),
      r.summary())
check("marks: the same counts, each vertex marked once", r.marks is not None and r.problems == int((r.marks > 0).sum())
      and all(int((r.marks == k).sum()) == n for k, n in r.counts.items()))
near = np.zeros(len(r.marks), bool)
tris = t.tris[np.isin(t.tris, jaw_vertices).any(1)]
near[tris.ravel()] = True
check("only the sculpted shape's skin is marked", r.marks[~near].max(initial=0) == 0)
check("an expression the sculpt doesn't touch: no problem", not t.measure(named(ps, "browDownL")).problems)
found = t.run(sample + [named(ps, "jawOpen")])
check("run: the broken poses only, the worst first", found and all(x.problems for x in found)
      and any(x.pose.name == "jawOpen" for x in found)
      and [(-x.counts.get(S.INSIDE_OUT, 0), -x.problems) for x in found]
      == sorted((-x.counts.get(S.INSIDE_OUT, 0), -x.problems) for x in found), f"{len(found)} poses")
check("a higher limit reports less", t.measure(named(ps, "jawOpen")).problems
      >= S.Tester(edited, 0, face, factor=3.0).measure(named(ps, "jawOpen")).problems
      > S.Tester(edited, 0, face, factor=50.0).measure(named(ps, "jawOpen")).problems)
check("the measure is relative: a pose as the reference makes it is fine, however far it stretches",
      not S.Tester(edited, 0, edited).measure(named(ps, "jawOpen")).problems)
alone_t = S.Tester(face, 0, None)
check("without a reference, the MetaHuman's own stretching counts (why the panel always compares)",
      any(alone_t.measure(p).problems for p in by_kind[S.COMBINATION][:40]))

# a triangle turned inside out: one vertex of the jaw's shape pushed through its neighbours
flip = copy.deepcopy(face)
target = next(tg for tg in flip.meshes[0].blend_shapes if tg.channel in X.channels_for(flip, jaw))
tri = t.tris[np.isin(t.tris, target.vertex_indices).all(1)][100]
k = list(target.vertex_indices).index(tri[0])
mid = face.meshes[0].positions[tri[1:]].mean(0)                 # past the opposite edge: the triangle folds
target.deltas = target.deltas.copy()
target.deltas[k] += (mid - face.meshes[0].positions[tri[0]]) * 2.5
r = S.Tester(flip, 0, face).measure(named(ps, "jawOpen"), marks=True)
check("a triangle folded over: inside out, marked as the worst", r.counts.get(S.INSIDE_OUT, 0) > 0
      and (r.marks[tri] == S.INSIDE_OUT).any(), r.summary())

# --- the reference must have the mesh's topology
other = copy.deepcopy(face)
other.meshes[0].faces = other.meshes[0].faces[:-1]
try:
    S.Tester(face, 0, other)
    check("a reference of another topology is refused", False)
except ValueError:
    check("a reference of another topology is refused", True)

# --- the body: a bad neutral edit shows in the joint poses that bend there
check("body against itself: no problem", S.Tester(body, 0, body).run(bp) == [])
bent = copy.deepcopy(body)
bent.meshes[0].positions = bent.meshes[0].positions.copy()
elbow = joints_at[d.joint_names.index("lowerarm_l")]
close = np.argsort(np.linalg.norm(bent.meshes[0].positions - elbow, axis=1))[:150]
bent.meshes[0].positions[close] += np.random.default_rng(1).normal(0, 1.5, (len(close), 3))
found = S.Tester(bent, 0, body).run(bp)
check("a body with a crumpled elbow: the arm's poses break, the leg's don't", found
      and any(x.pose.name.startswith(("lowerarm_l", "upperarm_l")) for x in found)
      and not any(x.pose.name.startswith(("calf_", "thigh_")) for x in found), ", ".join(x.pose.name for x in found[:6]))

# --- a driver joint added since (in the Pose Editor, say): the reference has no raw controls for it
added = copy.deepcopy(body)
half = np.sqrt(0.5)
E.add_pose(added, E.add_solver(added, "spine_03_test", ["spine_03"]), "spine_03_turned", (0, 0, half, half))
turned = named(S.poses(added, (S.JOINT_POSE,)), "spine_03_turned")
t = S.Tester(added, 0, body)
try:
    found, why = t.measure(turned).problems, ""
except IndexError as exc:
    found, why = None, str(exc)
check("a driver joint the reference has no controls for: tested, no problem", found == 0, why or str(found))
mine, moved = t.edited.points(turned)
theirs, _ = t.reference.points(turned, t.edited.names)
check("... as the joint turns there too", moved.any() and np.abs(mine - theirs).max() < 1e-6, f"{moved.sum()} vertices")

# --- a reference that numbers its controls otherwise: the pose is found by name
n = len(added.definition.raw_control_names) - 4
bend = next(p for p in S.poses(added, (S.JOINT_POSE,)) if p.name.startswith("lowerarm_l"))
order = [*range(n, n + 4), *range(n)]
shifted = S.Pose(bend.name, bend.kind, tuple((order.index(i), v) for i, v in bend.raw))
own, others = t.edited._own(shifted, [added.definition.raw_control_names[i] for i in order])
check("a pose of a DNA that numbers its controls otherwise sets the same controls", sorted(own) == sorted(bend.raw)
      and not others)

# --- speed: the whole face, against its reference
start = time.perf_counter()
S.Tester(edited, 0, face).run(ps)
secs = time.perf_counter() - start
print(f"(the whole face, {len(ps)} poses, in {secs:.0f} s)")
check("the whole face in under a minute", secs < 60, f"{secs:.1f} s")

print(f"\n{sum(results)} passed, {len(results) - sum(results)} failed")
sys.exit(0 if all(results) else 1)
