"""Keep My Edits (core/keep_edits.py), in plain Python:
python tests/keep_edits_core_test.py <template.dna> [<out>] [<body .dna with RBF poses>]

With a SKM_Face.dna next to the body DNA, a neutral edit across the neck seam is tested too.

The template stands for the DNA a character was assembled from; a copy with edits for its working copy, and another
copy with changes of its own for a newer export from MetaHuman Creator. Each edit is found, carried onto the newer
export as a difference (its own changes stay), and only the edits chosen.
"""
import dataclasses
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "addon"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _plainpath  # noqa: E402,F401  (mfb.core without Blender)
from mfb.core import dna_edit as E  # noqa: E402
from mfb.core import expression as X  # noqa: E402
from mfb.core import keep_edits as K  # noqa: E402
from mfb.core import normals as Nrm  # noqa: E402
from mfb.core.space import Space  # noqa: E402
from mfb.dna.reader import read_dna  # noqa: E402
from mfb.dna.writer import write_dna  # noqa: E402

results = []


def check(label, cond, detail=""):
    results.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{' - ' + detail if detail else ''}")


args = sys.argv[1:]
out = Path(args[1]) if len(args) > 1 else Path(tempfile.mkdtemp())
out.mkdir(parents=True, exist_ok=True)
original = read_dna(args[0])
d = original.definition
mi = d.mesh_names.index("head_lod0_mesh")
keys = K.control_keys(original)

# the working copy: a neutral edit, a sculpted expression, an expression's joints, a skin weight
edited = E.clone(original)
edited.meshes[mi].positions = edited.meshes[mi].positions.copy()
edited.meshes[mi].positions[:100, 1] += 0.5
joint = 5
edited.definition.neutral_translations = edited.definition.neutral_translations.copy()
edited.definition.neutral_translations[joint, 0] += 0.2
raw = E.raw_count(original)
b = original.behavior
ch, control = next((int(o), int(i)) for i, o in zip(b.blend_shape_inputs, b.blend_shape_outputs)
                   if int(i) < raw and any(t.channel == int(o) for t in original.meshes[mi].blend_shapes))
others = [int(o) for i, o in zip(b.blend_shape_inputs, b.blend_shape_outputs) if int(o) != ch
          and any(t.channel == int(o) for t in original.meshes[mi].blend_shapes)
          and int(i) not in {control}]
ch2 = others[0]
t = next(t for t in edited.meshes[mi].blend_shapes if t.channel == ch)
t.deltas = t.deltas + np.float32(0.3)
g = next(g for g in edited.behavior.joint_groups if len(g.input_indices) and len(g.output_indices))
jcontrol, jrow = int(g.input_indices[0]), 0
jj, jk = divmod(int(g.output_indices[jrow]), E.ATTRS)
g.values = g.values.copy()
g.values[jrow, 0] += 0.1
before_col = E.joint_column(original, jcontrol)
skin_v = 10
edited.meshes[mi].skin_joints[skin_v] = np.array([0], np.uint16)
edited.meshes[mi].skin_weights[skin_v] = np.array([1.0], np.float32)

# the newer export: MetaHuman Creator moved other vertices (some the edit moved too) and changed another shape
new = E.clone(original)
new.meshes[mi].positions = new.meshes[mi].positions.copy()
new.meshes[mi].positions[50:150, 2] += 1.0
t2 = next(t for t in new.meshes[mi].blend_shapes if t.channel == ch2)
t2.deltas = t2.deltas + np.float32(0.2)

check("the same character: nothing in the way", K.problems(original, new) == [], str(K.problems(original, new)))
other = E.clone(original)
other.definition.joint_names = list(other.definition.joint_names)
other.definition.joint_names[3] = "not_a_joint"
check("another character's DNA (other joints): refused, saying why",
      any("Joint set" in p for p in K.problems(original, other)), str(K.problems(original, other)))

nothing, notes = K.find_edits(original, original, new)
check("nothing edited: no edits", nothing == [] and notes == [], f"{nothing} {notes}")

edits, notes = K.find_edits(original, edited, new)
by_kind = {e.kind: e for e in edits}
check("each edit found, once: the neutral, the expressions, the skin weights",
      [e.kind for e in edits].count(K.NEUTRAL) == 1 and K.SKIN in by_kind
      and sum(e.kind == K.EXPRESSION for e in edits) >= 2, "; ".join(f"{e.label}: {e.detail}" for e in edits))
ne = by_kind[K.NEUTRAL]
check("the neutral: the mesh's moved vertices and the joint, and where the new export moved them too",
      "head_lod0_mesh (100 vertices)" in ne.detail and "1 joint" in ne.detail and ne.overlap == 50,
      f"{ne.detail}, overlap {ne.overlap}")
expr = next(e for e in edits if e.kind == K.EXPRESSION and d.blend_shape_channel_names[ch] in e.channels)
check("the sculpted expression, named after its control", expr.key == keys[control]
      and expr.label == K.label(keys[control]) and not expr.label.startswith(K.PREFIX), f"{expr.label}: {expr.detail}")
jexpr = next((e for e in edits if e.kind == K.EXPRESSION and e.key == keys[jcontrol]), None)
check("the expression whose joints changed: its joints, counted", jexpr is not None and jexpr.joints
      and "1 joint" in jexpr.detail, f"{jexpr.label}: {jexpr.detail}" if jexpr else "not found")
check("the skin weights: one vertex", "head_lod0_mesh (1 vertices)" in by_kind[K.SKIN].detail,
      by_kind[K.SKIN].detail)
check("the shape the new export changed isn't an edit of yours",
      not any(d.blend_shape_channel_names[ch2] in e.channels for e in edits))

result, rnotes = K.reapply(original, edited, new, [e.id for e in edits])
rm, nm, om = result.meshes[mi], new.meshes[mi], original.meshes[mi]
want = np.asarray(nm.positions, np.float64).copy()
want[:100, 1] += 0.5
check("the neutral goes on as a difference: your vertices moved, the new export's moves kept, both where both",
      np.abs(np.asarray(rm.positions, np.float64) - want).max() < 1e-4,
      f"{np.abs(np.asarray(rm.positions, np.float64) - want).max():.2e}")
check("... the stored normals follow (they changed only where the vertices moved)",
      not np.array_equal(rm.normals, nm.normals) or not np.array_equal(rm.layout_normals, nm.layout_normals))
check("... the joint too", abs(result.definition.neutral_translations[joint, 0]
                               - new.definition.neutral_translations[joint, 0] - 0.2) < 1e-5)
size = len(om.positions)
got = X.target_delta(result, mi, ch).astype(np.float64)
base = X.target_delta(new, mi, ch).astype(np.float64)
idx = next(t for t in om.blend_shapes if t.channel == ch).vertex_indices
check("the sculpted shape: the new export's plus your change", np.abs(got[idx] - base[idx] - 0.3).max() < 1e-4,
      f"{np.abs(got[idx] - base[idx] - 0.3).max():.2e}")
check("the shape the new export changed stays as it has it",
      np.array_equal(X.target_delta(result, mi, ch2), X.target_delta(new, mi, ch2)))
col = E.joint_column(result, jcontrol)
check("the expression's joints: the new export's plus your change",
      abs(float(col[jj][jk]) - float(before_col[jj][jk]) - 0.1) < 1e-5, f"{col.get(jj)}")
check("the skin weight: yours", list(rm.skin_joints[skin_v]) == [0] and list(rm.skin_weights[skin_v]) == [1.0])
check("the new export itself is left as it was", np.array_equal(new.meshes[mi].skin_weights[skin_v],
                                                                 original.meshes[mi].skin_weights[skin_v]))
check("no notes for a clean carry", rnotes == [], str(rnotes))

only, _ = K.reapply(original, edited, new, [expr.id])
check("only what is chosen: the expression, not the neutral or the weights",
      np.array_equal(only.meshes[mi].positions, nm.positions)
      and np.array_equal(only.meshes[mi].skin_weights[skin_v], nm.skin_weights[skin_v])
      and np.abs(X.target_delta(only, mi, ch)[idx] - base[idx] - 0.3).max() < 1e-4)

path = write_dna(result, out / "kept.dna")
back = read_dna(path)
check("the result writes and reads back", np.abs(np.asarray(back.meshes[mi].positions, np.float64) - want).max()
      < 1e-4 and np.abs(X.target_delta(back, mi, ch)[idx] - base[idx] - 0.3).max() < 1e-4)
check("... and has no edits left to carry against the edited one, but the new export's own changes",
      not any(e.kind == K.SKIN for e in K.find_edits(edited, back)[0]))

# what isn't carried: a channel the original doesn't have, Pose Editor settings
extra = E.clone(edited)
extra.definition.blend_shape_channel_names = list(extra.definition.blend_shape_channel_names) + ["my_new_shape"]
if extra.rbf and extra.rbf.solvers:
    extra.rbf.solvers[0].radius = float(extra.rbf.solvers[0].radius) + 1.0
_, notes = K.find_edits(original, extra, new)
check("a shape channel you added: named as not carried", any("my_new_shape" in n for n in notes), str(notes))
if original.rbf and original.rbf.solvers:
    check("a Pose Editor setting you changed: named as not carried, to set again",
          any("Pose Editor settings" in n for n in notes), str(notes))

# skin weights both changed: yours replace the new export's on that vertex
both = E.clone(new)
both.meshes[mi].skin_joints[skin_v] = np.array([1], np.uint16)
both.meshes[mi].skin_weights[skin_v] = np.array([1.0], np.float32)
skin = next(e for e in K.find_edits(original, edited, both)[0] if e.kind == K.SKIN)
res, _ = K.reapply(original, edited, both, [skin.id])
check("a vertex both reweighted: counted as overlap, and yours replace the new export's", skin.overlap == 1
      and list(res.meshes[mi].skin_joints[skin_v]) == [0], f"overlap {skin.overlap}")

# what problems() refuses, and what it can't tell
check("the same character's export: no problems", K.problems(original, new) == [], str(K.problems(original, new)))
other_units = E.clone(new)
other_units.descriptor = dataclasses.replace(other_units.descriptor,
                                             translation_unit_id=1 - original.descriptor.translation_unit_id)
other_axes = E.clone(new)
ax = original.descriptor.axis_ids
other_axes.descriptor = dataclasses.replace(other_axes.descriptor, axis_ids=(ax[1], ax[0], ax[2]))
check("other units or axes: refused, saying which", any("units" in t for t in K.problems(original, other_units))
      and any("axes" in t for t in K.problems(original, other_axes)),
      str(K.problems(original, other_units) + K.problems(original, other_axes)))
look = E.clone(new)
look.meshes[mi].positions = look.meshes[mi].positions * np.float32(1.1)
check("another face on the same rig passes: the check is of the structure only", K.problems(original, look) == [])

# a pose renamed in Blender (body DNA): its joints are the same pose's, not a change to nothing
if len(args) > 2:
    body = read_dna(args[2])
    bkeys = K.control_keys(body)
    pi, pcol = next((i, c) for i, p in enumerate(body.rbf_ext.poses) for c in p.output_control_indices
                    if E.joint_column(body, int(c)))
    renamed = E.clone(body)
    E.rename_pose(renamed, pi, "my_pose_name")
    bnew = E.clone(body)
    edits, notes = K.find_edits(body, renamed, bnew)
    check("a renamed pose: no edit, and its name named as not carried",
          not any(e.kind == K.EXPRESSION for e in edits) and any("my_pose_name" in n for n in notes),
          str([e.label for e in edits]) + str(notes))
    res, _ = K.reapply(body, renamed, bnew, [e.id for e in edits])
    cols = E.joint_column(res, int(pcol)), E.joint_column(body, int(pcol))
    check("... and Reapply leaves its driven joints as the new export has them",
          cols[0].keys() == cols[1].keys() and all(np.allclose(cols[0][j], cols[1][j]) for j in cols[1]))
    moved = E.clone(renamed)
    col = E.joint_column(moved, int(pcol))
    j0 = next(iter(col))
    col[j0] = col[j0] + 0.25
    E.set_joint_column(moved, int(pcol), col)
    edits, _ = K.find_edits(body, moved, bnew)
    res, _ = K.reapply(body, moved, bnew, [e.id for e in edits])
    check("a renamed pose whose joints you changed: carried onto the pose under its old name",
          np.allclose(E.joint_column(res, int(pcol))[j0], E.joint_column(body, int(pcol))[j0] + 0.25),
          str([e.label for e in edits]))

    # poses moved in the list by a removal: matched by name, never taken for renamed ones
    def solver_of(dna, pi):
        return next(si for si, s in enumerate(dna.rbf.solvers) if pi in [int(p) for p in s.pose_indices])

    def columns(dna):
        """{pose name: its joint column}"""
        return {p.name: E.joint_column(dna, E.pose_control(dna, i, create=False)) for i, p in enumerate(dna.rbf.poses)}

    def same_columns(a, b, skip=()):
        return all(n in b and a[n].keys() == b[n].keys() and all(np.allclose(a[n][j], b[n][j]) for j in a[n])
                   for n in a if n not in skip)

    def renamed_poses(a, b):
        return {b.rbf.poses[i].name: a.rbf.poses[j].name for i, j in K._match(a, b)[1].items()
                if b.rbf.poses[i].name != a.rbf.poses[j].name}

    last = len(body.rbf.poses) - 1
    mpi = next(i for i, p in enumerate(body.rbf_ext.poses) if i < last - 1
               and any(E.joint_column(body, int(c)) for c in p.output_control_indices))
    name = body.rbf.poses[mpi].name
    si = solver_of(body, mpi)
    pos = [int(p) for p in body.rbf.solvers[si].pose_indices].index(mpi)
    target = E.solver_targets(body, si)[pos].copy()
    col = E.joint_column(body, E.pose_control(body, mpi, create=False))
    j0 = next(iter(col))
    mirrored = E.clone(body)                   # Mirror over an existing pose: removed, and made again at the end
    E.remove_pose(mirrored, mpi)
    E.add_pose(mirrored, si, name, target,
               {j: v + (0.25 if j == j0 else 0.0) for j, v in col.items()})
    check("Mirror over a pose that isn't the last: no pose taken for a renamed one",
          renamed_poses(body, mirrored) == {}, str(renamed_poses(body, mirrored)))
    edits, notes = K.find_edits(body, mirrored, bnew)
    check("... only the mirrored pose is an edit, the poses after it in the list aren't",
          [e.label for e in edits if e.kind == K.EXPRESSION] == [f"Pose: {name}"], str([e.label for e in edits]))
    res, _ = K.reapply(body, mirrored, bnew, [e.id for e in edits])
    got, want = columns(res), columns(body)
    check("... and Reapply changes that pose's joints only, under its own name",
          np.allclose(got[name][j0], want[name][j0] + 0.25) and same_columns(got, want, skip=(name,)))

    gone = E.clone(body)                       # a pose removed, and another made on the same solver
    E.remove_pose(gone, mpi)
    other_target = target.copy()
    other_target[0] += 0.1
    E.add_pose(gone, si, "my_new_pose", other_target, {j0: np.full(E.ATTRS, 0.5)})
    edits, notes = K.find_edits(body, gone, bnew)
    check("a pose removed and another made: no rename, both named as not carried",
          renamed_poses(body, gone) == {} and not any(e.kind == K.EXPRESSION for e in edits)
          and any("removed" in n and name in n for n in notes) and any("my_new_pose" in n for n in notes),
          str([e.label for e in edits]) + str(notes))
    res, _ = K.reapply(body, gone, bnew, [e.id for e in edits])
    check("... and Reapply leaves every pose's joints as the new export has them",
          same_columns(columns(res), columns(bnew)))

    # a pose renamed to a name another pose has: neither takes the other's joints
    def control_of(dna, i):
        return E.pose_control(dna, i, create=False)

    def edit_joints(dna, i, by=0.25):
        col = E.joint_column(dna, control_of(dna, i))
        j = next(iter(col))
        col[j] = col[j] + np.float32(by)
        E.set_joint_column(dna, control_of(dna, i), col)
        return j

    driven = [i for i in range(len(body.rbf.poses)) if E.joint_column(body, control_of(body, i))]
    p1, p2 = driven[0], driven[3]
    n1, n2 = body.rbf.poses[p1].name, body.rbf.poses[p2].name
    twice = E.clone(body)
    E.rename_pose(twice, p1, n2)
    edits, notes = K.find_edits(body, twice, bnew)
    res, _ = K.reapply(body, twice, bnew, [e.id for e in edits])
    check("a pose renamed to a name another one has: no edit, the name in the notes, every pose's joints as they were",
          not any(e.kind == K.EXPRESSION for e in edits) and any(n1 in n and "pose names" in n for n in notes)
          and same_columns(columns(res), columns(body)), str([e.label for e in edits]) + str(notes))
    j = edit_joints(twice, p1)
    edits, _ = K.find_edits(body, twice, bnew)
    got = columns(K.reapply(body, twice, bnew, [e.id for e in edits])[0])
    check("... and its joints edited too: that pose only", [e.label for e in edits] == [f"Pose: {n1}"]
          and np.allclose(got[n1][j], columns(body)[n1][j] + 0.25) and same_columns(got, columns(body), skip=(n1,)),
          str([e.label for e in edits]))
    swapped = E.clone(body)
    for i, n in ((p1, "tmp"), (p2, n1), (p1, n2)):
        E.rename_pose(swapped, i, n)
    edits, _ = K.find_edits(body, swapped, bnew)
    check("two poses that swapped names: no edit", not any(e.kind == K.EXPRESSION for e in edits),
          str([e.label for e in edits]))
    reused = E.clone(body)                     # renamed, and a new pose under its old name: or the other way round
    E.rename_pose(reused, mpi, "my_pose_name")
    E.add_pose(reused, si, name, other_target, {j0: np.full(E.ATTRS, 0.5)})
    edits, notes = K.find_edits(body, reused, bnew)
    res, _ = K.reapply(body, reused, bnew, [e.id for e in edits])
    check("a pose renamed and its name given to a new one: neither carried, both in the notes",
          same_columns(columns(res), columns(body)) and any("my_pose_name" in n and name in n for n in notes),
          str(notes))

    # Replace Names renames solvers and poses together
    replaced = E.clone(body)
    E.find_replace(replaced, "calf_l", "shin_left")
    E.find_replace(replaced, "UERBFSolver", "Solver")
    i = next(i for i in driven if replaced.rbf.poses[i].name.startswith("shin_left"))
    was = body.rbf.poses[i].name
    j = edit_joints(replaced, i)
    edits, notes = K.find_edits(body, replaced, bnew)
    got = columns(K.reapply(body, replaced, bnew, [e.id for e in edits])[0])
    check("Replace Names on solvers and poses: the edited pose is carried, under its old name",
          [e.label for e in edits] == [f"Pose: {was}"] and np.allclose(got[was][j], columns(body)[was][j] + 0.25)
          and same_columns(got, columns(body), skip=(was,)), str([e.label for e in edits]))
    check("... and the notes name the solvers renamed", any("solver names" in n and "more" in n for n in notes)
          and not any("removed" in n or "doesn't have" in n for n in notes), str(notes))
    solvers = E.clone(body)
    lost = solvers.rbf.solvers[0].name
    E.remove_solver(solvers, 0)
    E.add_solver(solvers, "my_solver", ["head"])
    _, notes = K.find_edits(body, solvers, bnew)
    check("a solver removed and one added: both in the notes",
          any("solvers you removed" in n and lost in n for n in notes)
          and any("solvers the original doesn't have" in n and "my_solver" in n for n in notes), str(notes))

    # a file without the RBF extension: pose i has control i after the others, as the Pose Editor writes it
    bare = E.clone(body)
    bare.rbf_ext = None
    worked = E.clone(bare)
    E.ensure_rbf_layers(worked)
    j = edit_joints(worked, p1)
    edits, notes = K.find_edits(bare, worked, E.clone(bare))
    res, _ = K.reapply(bare, worked, E.clone(bare), [e.id for e in edits])
    check("a DNA without the RBF extension: a pose's joints are found and carried", [e.label for e in edits]
          == [f"Pose: {n1}"] and not notes and np.allclose(E.joint_column(res, control_of(body, p1))[j],
                                                           E.joint_column(body, control_of(body, p1))[j] + 0.25),
          str([e.label for e in edits]) + str(notes))

# a head's neck poses share their controls: each control has a key of its own
shared = {c: k for c, k in keys.items() if k.startswith(K.SHARED)}
check("every control has a key of its own, those that poses share too", len(set(keys.values())) == len(keys)
      and len(shared) > 1, f"{len(keys)} controls, {len(shared)} shared")
c1 = next(c for c in shared if E.joint_column(original, c))


def same_joints(a, b, controls=None):
    """Whether two DNAs give every control (or `controls`) the same joint deltas."""
    x, y = K._joint_deltas(a), K._joint_deltas(b)
    return not any(K._differs(x.get(c, {}), y.get(c, {}), 1e-5) for c in (x.keys() | y.keys() if controls is None
                                                                          else controls))


necked = E.clone(original)
col = E.joint_column(necked, c1)
j1 = next(iter(col))
col[j1] = col[j1] + np.float32(0.5)
E.set_joint_column(necked, c1, col)
edits, notes = K.find_edits(original, necked, E.clone(original))
res, _ = K.reapply(original, necked, E.clone(original), [e.id for e in edits])
check("one control of a head's neck pose edited: that one listed, and Reapply on the same export gives the edited DNA",
      [e.key for e in edits] == [keys[c1]] and not notes and same_joints(res, necked) and not same_joints(res, original),
      str([e.label for e in edits]) + str(notes))
for what, said, change in (
        ("renamed", "my_1 is", lambda x: [E.rename_pose(x, i, f"my_{i}") for i in (1, len(x.rbf.poses) - 1)]),
        ("removed", f"removed: Pose: {original.rbf.poses[3].name}", lambda x: E.remove_pose(x, 3)),
        ("added", "doesn't have: Pose: mine", lambda x: E.add_pose(x, 0, "mine", np.full(
            len(x.rbf.solvers[0].raw_control_indices), 0.5, np.float32), {j1: np.full(9, 0.5)}))):
    x = E.clone(necked)
    change(x)
    edits, notes = K.find_edits(original, x, E.clone(original))
    res, _ = K.reapply(original, x, E.clone(original), [e.id for e in edits])
    check(f"... with a pose {what} too: still that one only, the pose in the notes",
          [e.key for e in edits] == [keys[c1]] and same_joints(res, necked) and any(said in n for n in notes),
          str([e.label for e in edits]) + str(notes))
old = E.clone(necked)                          # as the Pose Editor of 1.2.0 removed and added a head's poses
del old.rbf_ext.pose_control_names[3]
old.rbf_ext.pose_control_names.append("mine")
edits, notes = K.find_edits(original, old, E.clone(original))
res, _ = K.reapply(original, old, E.clone(original), [e.id for e in edits])
check("a working copy whose controls took each other's names: none of their joints carried, said in the notes",
      same_joints(res, original) and any("another one now" in n for n in notes), str(notes))
double = E.clone(original)
double.rbf_ext.pose_control_names[1] = double.rbf_ext.pose_control_names[0]
x = E.clone(double)
E.set_joint_column(x, c1, col)
base = E.rbf_base(x)
E.set_joint_column(x, base, {j1: np.full(9, 0.5)})
edits, notes = K.find_edits(double, x, E.clone(double))
res, _ = K.reapply(double, x, E.clone(double), [e.id for e in edits])
check("two controls under one name: not merged, not carried, and said in the notes",
      same_joints(res, double, (base, base + 1)) and any("share a name" in n for n in notes), str(notes))

# a sculpt on an expression that had no blend shape: its channel is made in the new export
driven_shapes = {int(i) for i in b.blend_shape_inputs}
bare = next(i for i, n in enumerate(d.raw_control_names) if n.startswith(K.PREFIX) and i not in driven_shapes)
sculpt = E.clone(original)
dense = np.zeros((size, 3), np.float32)
dense[40:60, 1] = 0.25
made = X.ensure_channel(sculpt, bare, d.raw_control_names[bare].removeprefix(K.PREFIX))
X.set_target_delta(sculpt, mi, made, dense)
edits, notes = K.find_edits(original, sculpt, new)
res, rnotes = K.reapply(original, sculpt, new, [e.id for e in edits])
write_dna(res, out / "sculpt.dna")
res = read_dna(out / "sculpt.dna")
check("a sculpt on an expression without a blend shape: listed under it, and carried with its channel",
      [(e.key, e.detail) for e in edits] == [(keys[bare], "1 shape (20 vertices)")] and not notes and not rnotes
      and len(X.channels_for(res, bare)) == 1
      and np.allclose(X.target_delta(res, mi, X.channels_for(res, bare)[0]), dense),
      str([(e.label, e.detail) for e in edits]) + str(notes + rnotes))
X.set_target_delta(sculpt, mi, made, dense * 0)
check("... and one emptied again is no edit", K.find_edits(original, sculpt, new) == ([], []))

# a DNA in metres gets the same shape as one in centimetres, small moves and all
shapes = {}
for unit, scale in ((0, 1.0), (1, 0.01)):
    o_u = E.clone(original)
    o_u.descriptor = dataclasses.replace(o_u.descriptor, translation_unit_id=unit)
    for m in o_u.meshes:
        m.positions = (m.positions * scale).astype(np.float32)
        for t in m.blend_shapes:
            t.deltas = (t.deltas * scale).astype(np.float32)
    e_u = E.clone(o_u)
    x = X.target_delta(e_u, mi, ch).astype(np.float64)
    x[:40] += np.linspace(2e-5, 2e-3, 40)[:, None] * scale          # from a five-thousandth of a millimetre up
    X.set_target_delta(e_u, mi, ch, x)
    edits, _ = K.find_edits(o_u, e_u, o_u)
    res, _ = K.reapply(o_u, e_u, o_u, [e.id for e in edits])
    shapes[unit] = X.target_delta(res, mi, ch) / scale
    check(f"a shape of the new export in {'metres' if unit else 'centimetres'} keeps its small moves",
          np.abs(shapes[unit] - x / scale).max() < 1.1e-5, f"{np.abs(shapes[unit] - x / scale).max():.1e} cm off")
check("the same edit in centimetres and in metres: the same shape", np.abs(shapes[0] - shapes[1]).max() < 1.1e-5,
      f"{np.abs(shapes[0] - shapes[1]).max():.1e} cm apart")

# a neutral edit across the neck: the head and the body keep one normal along the seam
face = Path(args[2]).with_name("SKM_Face.dna") if len(args) > 2 else None
if face is not None and face.is_file():
    pair = {"head": read_dna(face, blend_shapes=False), "body": E.clone(body)}
    spaces = {k: Space.for_dna(x) for k, x in pair.items()}
    hk = pair["head"].definition.mesh_names.index("head_lod0_mesh")
    bk = max((k for k, m in enumerate(body.meshes) if m is not None), key=lambda k: len(body.meshes[k].positions))
    hp, bp = (spaces[k].points(pair[k].meshes[i].positions) for k, i in (("head", hk), ("body", bk)))
    loops = K.X.boundary_loops(pair["head"].meshes[hk].faces, pair["head"].meshes[hk].layout_positions)
    seam, _, partners = X.neck_seam(hp, loops, [(bp, X.boundary_loops(body.meshes[bk].faces,
                                                                      body.meshes[bk].layout_positions))], K.SEAM_PAIR_M)
    centre = hp[seam[0]]
    # MetaHuman Creator's exports give both one normal along the seam, the archetype doesn't: 7 degrees apart
    i, j = Nrm.one_normal(pair["head"].meshes[hk], seam), Nrm.one_normal(pair["body"].meshes[bk], partners)
    pair["head"].meshes[hk].normals[i] = pair["body"].meshes[bk].normals[j] @ spaces["body"].C.T @ spaces["head"].C

    def bulge(dna, space):
        """A lump of 1 cm on the seam, each mesh's normals following its own half."""
        x = E.clone(dna)
        for k, m in enumerate(x.meshes):
            if m is not None and len(m.positions):
                p = space.points(m.positions)
                lift = 0.01 * np.exp(-((p - centre) ** 2).sum(axis=1) / (2 * 0.012 ** 2))
                out_ = centre - hp[seam].mean(axis=0)
                move = lift[:, None] * (out_ / np.linalg.norm(out_))[None] / space.s @ space.C
                Nrm.follow_mesh(m, m.positions + np.where(lift[:, None] > 1e-6, move, 0.0),
                                skin=Nrm.head_skin(x.definition.mesh_names[k]))
        return x

    def apart(head, body_):
        i, j = Nrm.one_normal(head.meshes[hk], seam), Nrm.one_normal(body_.meshes[bk], partners)
        return float(Nrm.angles(head.meshes[hk].normals[i] @ spaces["head"].C.T,
                                body_.meshes[bk].normals[j] @ spaces["body"].C.T).max())

    carried = {}
    for k, x in pair.items():
        edits, _ = K.find_edits(x, bulge(x, spaces[k]), x)
        carried[k] = K.reapply(x, bulge(x, spaces[k]), x, [e.id for e in edits])[0]
    before = apart(carried["head"], carried["body"])
    K.join_seam(pair["head"], pair["body"], carried["head"], carried["body"])
    after = apart(carried["head"], carried["body"])
    check("a neutral edit across the neck: one normal along the seam again", before > Nrm.SPLIT_DEGREES
          and after <= Nrm.SPLIT_DEGREES, f"{before:.1f} degrees apart, {after:.2f} joined")
    # only one part written: the other is the new export's own, and is left alone
    tilted = E.clone(pair["head"])
    i = Nrm.one_normal(tilted.meshes[hk], seam)
    tilted.meshes[hk].normals[i] = Nrm._unit(tilted.meshes[hk].normals[i] + 0.2)
    K.join_seam(pair["head"], pair["body"], tilted, pair["body"])
    check("... with the head written alone, it takes the body's", apart(tilted, pair["body"]) <= Nrm.SPLIT_DEGREES)
    tilted = E.clone(pair["body"])
    j = Nrm.one_normal(tilted.meshes[bk], partners)
    tilted.meshes[bk].normals[j] = Nrm._unit(tilted.meshes[bk].normals[j] + 0.2)
    K.join_seam(pair["head"], pair["body"], pair["head"], tilted)
    check("... with the body written alone, it takes the head's", apart(pair["head"], tilted) <= Nrm.SPLIT_DEGREES)

# a twist/swing setup made in the Pose Editor: named as not carried, not dropped without a word
twisted = E.clone(original)
jn_ = original.definition.joint_names
E.add_twist_setup(twisted, jn_[1], [jn_[2]])
edits, notes = K.find_edits(original, twisted, new)
check("a twist/swing setup you added, the only edit: no edit, and named as not carried",
      edits == [] and any("twist/swing" in n and jn_[2] in n for n in notes), str(notes))

# the tolerance is in the DNA's units: a 0.05 mm edit counts in centimetres and in metres
for unit, step in ((0, 0.005), (1, 0.00005)):
    o_u = E.clone(original)
    o_u.descriptor = dataclasses.replace(o_u.descriptor, translation_unit_id=unit)
    e_u = E.clone(o_u)
    e_u.meshes[mi].positions = e_u.meshes[mi].positions.astype(np.float64)
    e_u.meshes[mi].positions[0, 1] += step
    found = [e for e in K.find_edits(o_u, e_u)[0] if e.kind == K.NEUTRAL]
    check(f"a 0.05 mm edit in a DNA in {'metres' if unit else 'centimetres'}: found",
          found and "(1 vertices)" in found[0].detail, str([e.detail for e in found]))
o_m = E.clone(original)
o_m.descriptor = dataclasses.replace(o_m.descriptor, translation_unit_id=1)
e_m = E.clone(o_m)
e_m.meshes[mi].positions = e_m.meshes[mi].positions.astype(np.float64)
e_m.meshes[mi].positions[0, 1] += 5e-9
check("... and a rounding in metres isn't an edit", K.find_edits(o_m, e_m)[0] == [])

check("labels: the control's short name, a corrective's parts, a pose", K.label("CTRL_expressions.jawOpen") ==
      "jawOpen" and K.label("CTRL_expressions.a+CTRL_expressions.b") == "a+b" and K.label("pose arm_up") ==
      "Pose: arm_up")

print(f"{sum(results)} passed, {len(results) - sum(results)} failed")
sys.exit(0 if all(results) else 1)
