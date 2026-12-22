"""Keep My Edits (core/keep_edits.py), in plain Python:
python tests/keep_edits_core_test.py <template.dna> [<out>] [<body .dna with RBF poses>]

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
          K._renamed_poses(body, mirrored) == {}, str(K._renamed_poses(body, mirrored)))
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
          K._renamed_poses(body, gone) == {} and not any(e.kind == K.EXPRESSION for e in edits)
          and any("removed" in n and name in n for n in notes) and any("my_new_pose" in n for n in notes),
          str([e.label for e in edits]) + str(notes))
    res, _ = K.reapply(body, gone, bnew, [e.id for e in edits])
    check("... and Reapply leaves every pose's joints as the new export has them",
          same_columns(columns(res), columns(bnew)))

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
