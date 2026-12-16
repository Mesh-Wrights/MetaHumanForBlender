"""Headless test of Body Shape (Apply Body): a body resculpted in Blender, given to the character's DNA.

blender -b --factory-startup --python tests/blender_body_shape_test.py -- <head.dna> <body.dna> <out_dir>

Every edit is one whose right answer is known: a limb made longer or shorter along its bone, what hangs from it carried
along, or a volume that moves no joint. Checked on the working copy written to disk and in the scene: the shape is the
sculpt, the joints are at their right place, those of the torso and those the head has too stay bit for bit, nothing
else of the DNA changes, and the edited scene is what assembling the written file gives, at rest and posed.
- one skeleton: two edits in a row, undo and redo, the file reopened, Match Joints and Update Lower LODs off;
- a sculpt across the edge of the neck, a neck raised by 2 cm (no face turns over), a longer torso, a limb that turns,
  clothes bound to the body;
- a failure before the working copy is written gives everything back; what can't be applied is refused;
- a body alone, split skeletons, centimetres, a twist setup deleted;
- Body From Mesh: a mesh of the body's topology standing anywhere, read in world space; what it refuses changes
  nothing, a refusal or failure of Apply Body gives the Basis back, undo gives back the DNA.
"""
import sys
import traceback
from pathlib import Path
from types import SimpleNamespace as NS

import bpy
import numpy as np
from mathutils import Matrix, Quaternion

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "addon"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _testutil import reset_scene  # noqa: E402
import mfb  # noqa: E402
from mfb.blender import body_ui as BU, expression_ui as XU, pose_ui, rig  # noqa: E402
from mfb.blender.assemble import AssembleOptions, assemble  # noqa: E402
from mfb.core import body as B  # noqa: E402
from mfb.core import dna_edit as E  # noqa: E402
from mfb.core.skeleton import euler_to_matrix  # noqa: E402
from mfb.dna.reader import read_dna  # noqa: E402
from mfb.dna.writer import dna_bytes  # noqa: E402

head_path, body_path, out = (str(Path(a)) for a in sys.argv[sys.argv.index("--") + 1:][:3])
Path(out).mkdir(parents=True, exist_ok=True)
out = Path(__import__("tempfile").mkdtemp(dir=out, prefix="run_"))
ctx = bpy.context
results = []
ALL = {0, 1, 2, 3}
POSE = {"calf_l": (1, 70), "thigh_l": (2, 35), "lowerarm_l": (2, 60), "calf_r": (2, 40), "index_01_l": (2, 45)}


def check(label, cond, detail=""):
    results.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{f' - {detail}' if str(detail) else ''}")


def build(name, head=True, body=body_path, lods=frozenset({0, 1, 2, 3}), **options):
    """A character assembled in an emptied scene: its body armature."""
    reset_scene()
    bpy.ops.wm.save_as_mainfile(filepath=str(out / f"{name}.blend"))
    return assemble(AssembleOptions(head_dna=head_path if head else "", body_dna=str(body), name=name, lods=set(lods),
                                    materials=False, blend_shapes=False, **options))["armatures"]["body"]


def meshes(arm):
    """{LOD: the body's mesh object}"""
    return {int(o.data.name.split("_lod")[1][0]): o for o in arm.children
            if o.type == "MESH" and o.get("mfb_role") == "body"}


def apply(arm=None):
    """Apply Body: ({"FINISHED"}, or why not; what it warns of)."""
    said = []
    ctx.view_layer.update()
    try:
        done = BU.apply_body(NS(report=lambda kind, text: said.append((kind, text))), ctx, arm or BU.body_rig(ctx))
    except XU._Refused as exc:
        return str(exc), []
    ctx.view_layer.update()
    return done, [t for k, t in said if k == {"WARNING"}]


def from_mesh(arm, src):
    """Body From Mesh with `src` picked: ({"FINISHED"} or {"CANCELLED"}, or why not; what it reports)."""
    said = []
    ctx.scene.mfb_body.source_mesh = src
    ctx.view_layer.update()
    try:
        done = BU.body_from_mesh(NS(report=lambda kind, text: said.append((kind, text))), ctx, arm)
    except XU._Refused as exc:
        return str(exc), []
    ctx.view_layer.update()
    return done, said


def scan(arm, moves=0.0, where=Matrix(), name="scan", order=None, faces=True):
    """A mesh object of its own with the body's LOD 0 topology: the shape of the body DNA in use moved by `moves` (DNA
    units), where the character shows its body in the world, the object standing at `where`. `order`: its vertex i is
    the body's vertex order[i]; `faces` off: points only, no edges."""
    dna = pose_ui.working_dna(arm, "body")
    ctx.view_layer.update()
    world = XU._world(arm, XU._to_blender(rig.character_space(arm, dna), dna.meshes[0].positions + moves))
    m = np.array(where)
    co = (world - m[:3, 3]) @ np.linalg.inv(m[:3, :3]).T
    polys = [list(f.vertices) for f in meshes(arm)[0].data.polygons] if faces else []
    if order is not None:
        at = np.argsort(order)
        co, polys = co[order], [[int(at[v]) for v in f] for f in polys]
    me = bpy.data.meshes.new(name)
    me.from_pydata(co.tolist(), [], polys)
    obj = bpy.data.objects.new(name, me)
    ctx.scene.collection.objects.link(obj)
    obj.matrix_world = where
    ctx.view_layer.update()
    return obj


def written(arm):
    return read_dna(arm[rig.PROP_BODY_DNA])


def to_dna(arm, dna, points):
    return XU._to_dna(rig.character_space(arm, dna), points)


def longer(dna, start, end, share):
    """(how the LOD 0 vertices move, how the joints move), in DNA units, when the limb from `start` to `end` gets
    longer by `share` and carries what hangs from it."""
    d, m = dna.definition, dna.meshes[0]
    at, names = B.joint_points(dna), d.joint_names
    a, b = at[names.index(start)], at[names.index(end)]
    below = B._under(d.joint_parents, names.index(start))
    on = np.array([min(float(w[below[j]].sum()), 1.0) for j, w in zip(m.skin_joints, m.skin_weights)])
    line = (b - a) / ((b - a) @ (b - a))

    def how(q, part):
        return (np.clip((q - a) @ line, 0, 1) * part)[:, None] * (share * (b - a))
    return how(m.positions.astype(float), on), how(at, below)


def thicker(dna, start, end, by):
    """How the LOD 0 vertices move when the limb from `start` to `end` gets `by` (DNA units) thicker halfway."""
    d, m = dna.definition, dna.meshes[0]
    at, names, p = B.joint_points(dna), d.joint_names, m.positions.astype(float)
    a, b = at[names.index(start)], at[names.index(end)]
    below = B._under(d.joint_parents, names.index(start))
    on = np.array([min(float(w[below[j]].sum()), 1.0) for j, w in zip(m.skin_joints, m.skin_weights)])
    t = (p - a) @ (b - a) / ((b - a) @ (b - a))
    away = p - a - t[:, None] * (b - a)
    return (by * on * np.clip(1 - ((t - .5) / .4) ** 2, 0, None) / np.maximum(np.linalg.norm(away, axis=1), 1e-6)
            )[:, None] * away


def sculpt(arm, moves, dna=None):
    """Move the LOD 0 mesh's Basis by `moves` (DNA units), as a sculpt would."""
    dna = dna or pose_ui.working_dna(arm, "body")
    obj = meshes(arm)[0]
    XU._set_basis(obj, XU._basis_coords(obj).astype(float) + XU._to_blender(rig.character_space(arm, dna), moves))


def pose(arm, turns=None):
    """Turn bones, {name: (axis, degrees)}; none: back to rest."""
    for pb in arm.pose.bones:
        if pb.name in POSE:
            pb.rotation_mode = "QUATERNION"
            axis, angle = (turns or {}).get(pb.name, (0, 0.0))
            v = [0.0, 0.0, 0.0]
            v[axis] = 1.0
            pb.rotation_quaternion = Quaternion(v, np.radians(angle))
    ctx.view_layer.update()
    rig.update_rig(arm, force=True)
    ctx.view_layer.update()


def whole(arm):
    """The body as the scene has it: bones, every LOD at rest with its normals, and LOD 0 posed, in DNA units."""
    ctx.view_layer.update()
    dna = pose_ui.working_dna(arm, "body")
    joints = [n for n in dna.definition.joint_names if n in arm.data.bones]
    unit = 1.0 / rig.character_space(arm, dna).s
    got = {"joints": np.array([arm.data.bones[n].head_local for n in joints]) * unit,
           "frames": np.array([arm.data.bones[n].matrix_local.to_3x3() for n in joints])}
    for lod, obj in meshes(arm).items():
        got[f"LOD {lod}"] = XU._basis_coords(obj).astype(float) * unit
        n = np.zeros(len(obj.data.loops) * 3, np.float32)
        obj.data.corner_normals.foreach_get("vector", n)
        got[f"normals {lod}"] = n.reshape(-1, 3)
    pose(arm, POSE)
    got["posed"] = XU._evaluated_coords(ctx, meshes(arm)[0]).astype(float) * unit
    pose(arm)
    return got


def apart(a, b, normals=0.02):
    """What differs between two whole(): {what: the largest difference}, above 1 micrometre (`normals` for those)."""
    diff = {k: float(np.abs(a[k] - b[k]).max()) if a[k].shape == b[k].shape else a[k].shape for k in a}
    return {k: v for k, v in diff.items() if not isinstance(v, float) or v > (normals if "normals" in k else 2e-3)}


def normals_at(mesh, verts):
    """The normals a DNA mesh has at some vertices."""
    return mesh.normals[mesh.layout_normals[np.isin(mesh.layout_positions, verts)]]


def folded(old, new):
    """How many faces of a DNA mesh an edit turned over."""
    def normals(mesh):
        corners = [mesh.positions[mesh.layout_positions[f]].astype(float) for f in mesh.faces]
        return np.array([np.cross(q, np.roll(q, -1, axis=0)).sum(0) for q in corners])
    return int(((normals(old) * normals(new)).sum(1) < 0).sum())


def same_but_shape(arm, source):
    """Whether the written DNA is `source`'s but for its meshes' positions and normals and its joints' places."""
    got, src = written(arm), read_dna(source)
    E.ensure_rbf_layers(src)
    for a, b in zip(src.meshes, got.meshes):
        a.positions, a.normals, a.layout_normals = b.positions, b.normals, b.layout_normals
    src.definition.neutral_translations = got.definition.neutral_translations
    return dna_bytes(src) == Path(arm[rig.PROP_BODY_DNA]).read_bytes()


def main():
    source = read_dna(body_path)
    names = source.definition.joint_names
    ix = {n: j for j, n in enumerate(names)}
    rest = B.joint_points(source)
    roles = B.joint_roles(source)
    in_head = [ix[n] for n in read_dna(head_path, geometry=False).definition.joint_names if n in ix]
    stays = np.flatnonzero(roles == B.STAYS)
    chief = [ix[n] for n in names if B.is_main(n)]
    edges = [B.neck_edge(source, m) for m in source.meshes]
    check("the joints the head has too are all joints that stay", len(in_head) > 0 and set(in_head) <= set(stays),
          f"{len(in_head)} of the {len(stays)}")

    # ------------------------------------------------------------------------------------------------ one skeleton
    arm = build("one")
    assembled = whole(arm)
    head_dna, head_bytes = arm["mfb_head_dna"], Path(arm["mfb_head_dna"]).read_bytes()
    done, _ = apply()
    check("nothing sculpted: nothing is written", done == {"CANCELLED"} and arm[rig.PROP_BODY_DNA] == body_path
          and not apart(assembled, whole(arm)) and not list(out.glob("*.dna")), done)

    shin, shin_j = longer(source, "calf_l", "foot_l", .12)
    volume = thicker(source, "thigh_l", "calf_l", 1.5)
    sculpt(arm, shin + volume)
    shown = XU._basis_coords(meshes(arm)[0]).astype(float)
    done, said = apply()
    first = arm[rig.PROP_BODY_DNA]
    dna = written(arm)
    check("a longer shin and a thicker thigh: applied, with nothing to warn of", done == {"FINISHED"} and not said,
          f"{done} {said} / {ctx.scene.mfb_body.status}")
    check("the DNA has the sculpt", np.abs(dna.meshes[0].positions - to_dna(arm, dna, shown)).max() < 1e-4
          and np.abs(dna.meshes[0].positions - source.meshes[0].positions - shin - volume).max() < 1e-3)
    off = np.linalg.norm(B.joint_points(dna) - rest - shin_j, axis=1)
    worst = max(chief, key=lambda j: off[j])
    check("its joints are in their right place", off[chief].max() < .1,
          f"{names[worst]} {off[worst]:.3f} cm off, the foot moved {np.linalg.norm(shin_j, axis=1).max():.2f}")
    check("the joints that stay do so bit for bit, the head's DNA is untouched",
          np.array_equal(dna.definition.neutral_translations[stays], source.definition.neutral_translations[stays])
          and arm["mfb_head_dna"] == head_dna and Path(head_dna).read_bytes() == head_bytes)
    check("nothing else of the body DNA changes", same_but_shape(arm, body_path))
    right = [(np.linalg.norm(m.positions - s.positions - B.carry_to(source.meshes[0], s, shin + volume), axis=1).max())
             for m, s in zip(dna.meshes[1:], source.meshes[1:])]
    check("the lower LODs follow", max(right) < 1e-3 and all(np.abs(m.positions - s.positions).max() > 3
                                                            for m, s in zip(dna.meshes, source.meshes)))
    once = whole(arm)
    again = build("again", body=first)
    check("the edited scene is what assembling the written file gives, at rest and posed", not apart(once, whole(again)),
          apart(once, whole(again)))

    # ------------------------------------------------------------------------ two edits in a row, undo, redo, reopen
    arm = build("twice")
    sculpt(arm, shin)
    apply()
    first, first_bytes = arm[rig.PROP_BODY_DNA], Path(arm[rig.PROP_BODY_DNA]).read_bytes()
    once = whole(arm)
    back_shin = longer(written(arm), "calf_l", "foot_l", -.12 / 1.12)[0]
    arm_j = longer(written(arm), "lowerarm_r", "hand_r", -.1)
    bpy.ops.ed.undo_push(message="Before")
    sculpt(arm, arm_j[0] + back_shin)
    done = bpy.ops.mfb.body_apply()
    second = arm[rig.PROP_BODY_DNA]
    off = np.linalg.norm(B.joint_points(written(arm)) - rest - arm_j[1], axis=1)
    check("a second edit, a shorter forearm and the shin back as it was: both are in their right place",
          done == {"FINISHED"} and off[chief].max() < .1, f"{off[chief].max():.3f} cm off")
    check("it writes a working copy of its own, the first stays", second != first
          and Path(first).read_bytes() == first_bytes, f"{Path(first).name}, {Path(second).name}")
    twice, name = whole(arm), arm.name
    if bpy.app.background:                  # in a window, undo and opening a file would stop the test runner
        bpy.ops.ed.undo_push(message="Apply Body")
        bpy.ops.ed.undo()
        arm = bpy.data.objects[name]
        check("undone: the first edit's DNA and scene", arm[rig.PROP_BODY_DNA] == first and not apart(once, whole(arm)),
              apart(once, whole(arm)))
        bpy.ops.ed.redo()
        arm = bpy.data.objects[name]
        check("redone: the second's", arm[rig.PROP_BODY_DNA] == second and not apart(twice, whole(arm)),
              apart(twice, whole(arm)))
        bpy.ops.wm.save_mainfile()
        bpy.ops.wm.open_mainfile(filepath=bpy.data.filepath)
        arm = bpy.data.objects[name]
        check("the file reopened: as it was saved", arm[rig.PROP_BODY_DNA] == second and not apart(twice, whole(arm)),
              apart(twice, whole(arm)))
    sculpt(arm, thicker(written(arm), "calf_r", "foot_r", 1.0))
    done, said = apply()
    check("and it takes another edit", done == {"FINISHED"} and not said and arm[rig.PROP_BODY_DNA] != second)

    # ------------------------------------------------------------------------------------------------- the options
    arm = build("options")
    st = ctx.scene.mfb_body
    st.match_joints = st.transfer_lods = False
    sculpt(arm, shin)
    done, _ = apply()
    dna = written(arm)
    check("Match Joints and Update Lower LODs off: only LOD 0 changes", done == {"FINISHED"}
          and np.array_equal(dna.definition.neutral_translations, source.definition.neutral_translations)
          and all(np.array_equal(a.positions, b.positions) and np.array_equal(a.normals, b.normals)
                  for a, b in zip(dna.meshes[1:], source.meshes[1:]))
          and not {k: v for k, v in apart(assembled, whole(arm)).items() if k not in ("LOD 0", "normals 0", "posed")})
    st.match_joints = st.transfer_lods = True
    done, _ = apply()
    check("on again with nothing sculpted since: nothing to apply", done == {"CANCELLED"}, st.status)
    skipped = written(arm)
    fore, fore_j = longer(skipped, "lowerarm_l", "hand_l", .1)
    sculpt(arm, fore)
    apply()
    off = np.linalg.norm(B.joint_points(written(arm)) - rest - fore_j, axis=1)
    check("on again with another edit: the joints follow that one", off[chief].max() < .1, f"{off[chief].max():.3f} cm off")
    went = [a.positions - b.positions for a, b in zip(written(arm).meshes[1:], source.meshes[1:])]
    late = [float(np.abs(w - B.carry_to(skipped.meshes[0], b, fore)).max()) for w, b in zip(went, source.meshes[1:])]
    check("and so do the lower LODs: the shape applied while the options were off doesn't reach them",
          max(late) < 1e-3 and min(np.abs(w).max() for w in went) > 1, f"{max(late):.5f} cm off, moved by up to "
          + ", ".join(f"{np.abs(w).max():.2f}" for w in went))

    # ---------------------------------------------------------------------------- neck, torso, a limb turned, clothes
    arm = build("limits")
    st = ctx.scene.mfb_body
    p = source.meshes[0].positions.astype(float)
    neck = p[edges[0]].mean(0)
    up = int(np.argmax(np.abs(rest[ix["head"]] - rest[ix["pelvis"]])))
    out_from_neck = p - neck
    out_from_neck[:, up] = 0
    near = np.clip(1 - np.abs(p[:, up] - neck[up]) / 12, 0, None) * (np.linalg.norm(out_from_neck, axis=1) < 12)
    sculpt(arm, .15 * near[:, None] * out_from_neck)
    done, said = apply()
    dna = written(arm)
    reach = float(np.linalg.norm(.15 * near[:, None] * out_from_neck, axis=1)[edges[0]].max())
    check("a thicker neck: its open edge stays, positions and normals, at every LOD", done == {"FINISHED"} and all(
        np.array_equal(a.positions[e], b.positions[e]) and np.array_equal(normals_at(a, e), normals_at(b, e))
        for a, b, e in zip(dna.meshes, source.meshes, edges)), done)
    check("and the report says how far the sculpt moved it", any(f"by up to {reach:.2f} cm" in t for t in said), said)
    check("the sculpt is whole 2 cm further, and the mesh shows what the DNA has",
          np.abs(dna.meshes[0].positions - p).max() > .5
          and np.abs(to_dna(arm, dna, XU._basis_coords(meshes(arm)[0])) - dna.meshes[0].positions).max() < 1e-4)
    arm = build("raised")
    raised = np.zeros_like(p)
    raised[:, up] = np.clip(1 - np.linalg.norm(p - neck, axis=1) / 25, 0, 1)
    raised *= 2 / raised[edges[0]].max()
    sculpt(arm, raised)
    done, said = apply()
    dna = written(arm)
    over = [folded(a, b) for a, b in zip(source.meshes, dna.meshes)]
    check("a neck raised by 2 cm: its edge stays and no face turns over, at any LOD", done == {"FINISHED"}
          and not any(over) and all(np.array_equal(a.positions[e], b.positions[e])
                                    for a, b, e in zip(dna.meshes, source.meshes, edges)), f"{over} faces turned over")
    check("and the report says it fades out over twice that", any("by up to 2.00 cm" in t and "over the 4 cm" in t
                                                                  for t in said), said)
    arm = build("torso")
    chest = rest[ix["spine_03"]]
    above = p[:, up] - chest[up]
    tall = np.zeros_like(p)
    tall[:, up] = .15 * np.clip(above, 0, None)
    sculpt(arm, tall)
    done, said = apply()
    dna = written(arm)
    over = [folded(a, b) for a, b in zip(source.meshes, dna.meshes)]
    check("a torso longer upwards: its joints stay bit for bit, and no face turns over under the neck's edge",
          done == {"FINISHED"} and not any(over) and np.array_equal(dna.definition.neutral_translations[stays],
                                                                    source.definition.neutral_translations[stays]),
          f"{over} faces turned over, {said}")
    arm = build("torso_down")
    tall[:, up] = .3 * np.clip(above, rest[ix["pelvis"]][up] - chest[up], 0)
    sculpt(arm, tall)
    done, said = apply()
    dna = written(arm)
    check("a torso longer downwards: its joints stay bit for bit, and the report says the shape moved around them",
          done == {"FINISHED"} and np.array_equal(dna.definition.neutral_translations[stays],
                                                  source.definition.neutral_translations[stays])
          and any("stay, and the shape moved around them" in t for t in said), said)
    arm = build("turned")
    elbow, below = rest[ix["lowerarm_l"]], B._under(source.definition.joint_parents, ix["lowerarm_l"])
    on = np.array([min(float(w[below[j]].sum()), 1.0) for j, w in zip(source.meshes[0].skin_joints,
                                                                     source.meshes[0].skin_weights)])
    turn = euler_to_matrix(np.array([[0, 0, 12.0]]))[0]
    sculpt(arm, on[:, None] * ((p - elbow) @ turn.T - (p - elbow)))
    cloth = meshes(arm)[0].copy()
    cloth.name, cloth.data, cloth[rig.PROP_BOUND] = "Coat", cloth.data.copy(), True
    for k in ("mfb_role", "mfb_mesh_index"):
        del cloth[k]
    ctx.scene.collection.objects.link(cloth)
    done, said = apply()
    hand = B.joint_points(written(arm))[ix["hand_l"]]
    check("a forearm turned by 12 degrees: the hand goes with it, and the report gives the angle",
          np.linalg.norm(hand - elbow - (rest[ix["hand_l"]] - elbow) @ turn.T) < .3
          and any("(lowerarm_l 1" in t and "°)" in t for t in said), said)
    check("clothes bound to the body: the report names them", any("bound to the body" in t and "Coat" in t
                                                                  for t in said))

    # ----------------------------------------------------------------------------------- a failure gives it all back
    arm = build("failure")
    sculpt(arm, shin + volume + .1 * near[:, None] * out_from_neck)
    sculpted = whole(arm)
    memory = pose_ui.working_dna(arm, "body")
    kept = dna_bytes(memory)
    for where, module, name in (("the bones", XU, "_move_bones"), ("the file", pose_ui, "write_dna")):
        real = getattr(module, name)

        def broken(*a, **k):
            if name == "_move_bones":
                real(*a, **k)
            raise OSError("disk full")
        setattr(module, name, broken)
        try:
            apply()
            failed = False
        except OSError:
            failed = True
        finally:
            setattr(module, name, real)
        check(f"a failure at {where}: the sculpt, the bones and the DNA are given back", failed
              and not apart(sculpted, whole(arm), normals=1e-3) and arm[rig.PROP_BODY_DNA] == body_path
              and dna_bytes(pose_ui.working_dna(arm, "body")) == kept and not list(out.glob("failure*_edit*.dna")),
              apart(sculpted, whole(arm), normals=1e-3))
    done, said = apply()
    off = np.linalg.norm(B.joint_points(written(arm)) - rest - shin_j, axis=1)
    check("and the same sculpt then applies", done == {"FINISHED"} and off[chief].max() < .1)

    # ------------------------------------------------------------------------------------------------- what's refused
    arm = build("refused")
    sculpt(arm, shin)
    before, obj = whole(arm), meshes(arm)[0]

    def refused(label, words):
        got, _ = apply(arm)
        check(f"refused: {label}", isinstance(got, str) and words in got and arm[rig.PROP_BODY_DNA] == body_path, got)
    arm[rig.PROP_EDITING] = "head"
    refused("a pose being edited", f"Finish editing the pose of {arm.name}")
    del arm[rig.PROP_EDITING]
    twin_rig = arm.copy()                                   # another character of the scene, its pose being edited
    twin_rig.name, twin_rig.data = "other_rig", arm.data.copy()
    ctx.scene.collection.objects.link(twin_rig)
    ps = ctx.scene.mfb_pose
    ps.armature, ps.kind, ps.editing, twin_rig[rig.PROP_EDITING] = twin_rig, "head", True, "head"
    refused("a pose being edited on another character", "Finish editing the pose of other_rig")
    check("and the Pose Editor stays on it", ps.armature == twin_rig and ps.kind == "head" and ps.editing)
    ps.editing = False
    del twin_rig[rig.PROP_EDITING]
    twin_rig.data = arm.data                                # linked duplicates (Alt+D)
    refused("an armature another character has too", "shares its armature data with other_rig")
    twin_rig.data = arm.data.copy()
    for lod in (0, 1):
        twin = meshes(arm)[lod].copy()
        twin.name, twin.parent = "other_body", twin_rig
        ctx.scene.collection.objects.link(twin)
        refused(f"a LOD {lod} body another character has too", "shares its mesh with other_body")
        bpy.data.objects.remove(twin)
    bpy.data.objects.remove(twin_rig)
    coat = obj.copy()                                       # a copy of the body kept as a garment, 3 mm out, and the
    coat.data, coat.name = obj.data.copy(), "Coat"          # body itself taken off the rig
    for c in obj.users_collection:
        c.objects.link(coat)
    obj.parent = None
    refused("a copy of the body left on the rig without it", f"{obj.name} is no longer on {arm.name}")
    obj.parent = arm
    bpy.data.objects.remove(coat)
    for lod, label, turn_ in ((0, "its origin moved, its shape where it was", Matrix.Translation((0, 0, .1))),
                              (0, "scaled in Object Mode", Matrix.Scale(1.1, 4)),
                              (1, "moved in Object Mode", Matrix.Translation((.2, 0, 0)))):
        o = meshes(arm)[lod]
        if "origin" in label:
            o.data.transform(turn_.inverted(), shape_keys=True)
        o.matrix_basis = turn_
        refused(f"LOD {lod}, {label}", "All Transforms")
        if "origin" in label:                               # what the message asks for puts it right
            ctx.view_layer.objects.active = o
            with ctx.temp_override(selected_editable_objects=[o], object=o, active_object=o):
                bpy.ops.object.transform_apply()
            check("and with its transforms applied, the body is as it was", not apart(before, whole(arm)),
                  apart(before, whole(arm)))
        o.matrix_basis = Matrix()
    low = meshes(arm)[1]
    kept = XU._basis_coords(low).copy()
    XU._set_basis(low, kept + np.float32([0.002, 0, 0]))
    refused("a LOD 1 reshaped on its own", "was reshaped on its own")
    XU._set_basis(low, kept)
    arm[rig.PROP_BAKE] = {"action": "x"}
    refused("a baked character", "baked animation")
    del arm[rig.PROP_BAKE]
    ctx.view_layer.objects.active = obj
    for mode in ("EDIT", "SCULPT"):
        bpy.ops.object.mode_set(mode=mode)
        refused(f"the body in {mode.title()} Mode", "Object Mode")
        bpy.ops.object.mode_set(mode="OBJECT")
    arm.hide_viewport = True
    refused("an armature disabled in the view", "show it first")
    arm.hide_viewport = False
    for lod in (0, 2):
        twin = meshes(arm)[lod].copy()
        ctx.scene.collection.objects.link(twin)
        refused(f"two LOD {lod} bodies", "delete the copies")
        bpy.data.objects.remove(twin)
    shapes = {lod: o.data for lod, o in meshes(arm).items()}
    for lod, change in ((0, "a vertex more"), (0, "its vertices in another order"), (1, "its vertices in another order")):
        o = meshes(arm)[lod]
        o.data = shapes[lod].copy()
        if change == "a vertex more":
            o.data.vertices.add(1)
        else:
            me = bpy.data.meshes.new("body_other_mesh")
            n = len(o.data.vertices)
            co = XU._basis_coords(o)
            me.from_pydata(co[::-1].tolist(), [], [[n - 1 - v for v in f.vertices] for f in o.data.polygons])
            o.data = me
        refused(f"LOD {lod} with {change}", "topology was changed")
        o.data = shapes[lod]
    check("and what is refused changes nothing", not apart(before, whole(arm)), apart(before, whole(arm)))
    done, _ = apply(arm)
    check("the same sculpt then applies", done == {"FINISHED"}, done)
    arm = build("no body", lods={1})
    refused("no LOD 0 body assembled", "no assembled LOD 0 body mesh")

    # ------------------------------------------------------------------------------------------------ from a mesh
    arm = build("from mesh")
    arm.location, arm.rotation_euler, arm.scale = (.4, .3, 0), (0, 0, .5), (1.1, 1.1, 1.1)
    ctx.view_layer.update()
    before, files = whole(arm), set(out.glob("*.dna"))
    stand = Matrix.Translation((1.0, -.5, .2)) @ Matrix.Rotation(.7, 4, "Z") @ Matrix.Scale(.9, 4)
    src = scan(arm, shin + volume, stand)

    def refused_from(label, picked, words):
        was = arm[rig.PROP_BODY_DNA]
        got, _ = from_mesh(arm, picked)
        check(f"Body From Mesh refuses {label}", isinstance(got, str) and words in got
              and arm[rig.PROP_BODY_DNA] == was, got)
    refused_from("no mesh picked", None, "Pick a mesh")
    refused_from("the body itself", meshes(arm)[0], "own body")
    more = scan(arm, shin + volume, stand, name="more")
    more.data.vertices.add(1)
    more.data.update()
    refused_from("a mesh with a vertex more", more, "it needs the body's LOD 0 topology")
    n = len(source.meshes[0].positions)
    refused_from("a mesh with the body's vertices in another order",
                 scan(arm, shin + volume, stand, name="reversed", order=np.arange(n)[::-1]), "another vertex order")
    arm[rig.PROP_EDITING] = "body"
    refused_from("while a pose is being edited", src, "Finish editing the pose")
    del arm[rig.PROP_EDITING]
    aside = bpy.data.collections.new("aside")               # its shape and place would be its last ones
    ctx.scene.collection.children.link(aside)
    away = scan(arm, shin + volume, stand, name="away")
    ctx.scene.collection.objects.unlink(away)
    aside.objects.link(away)
    ctx.view_layer.layer_collection.children["aside"].exclude = True
    refused_from("a mesh in a collection excluded from the view layer", away, "isn't in the view layer")
    ctx.view_layer.layer_collection.children["aside"].exclude = False
    away.hide_viewport = True
    refused_from("a mesh disabled in viewports", away, "isn't evaluated in the view layer")
    arm.scale = (1.1, 0.0, 1.1)
    refused_from("for a character scaled to 0 on an axis", src, "has a scale of 0")
    arm.scale = (1.1, 1.1, 1.1)
    check("and what it refuses changes nothing", not apart(before, whole(arm)) and set(out.glob("*.dna")) == files,
          apart(before, whole(arm)))

    done, said = from_mesh(arm, src)
    dna = written(arm)
    off = np.linalg.norm(B.joint_points(dna) - rest - shin_j, axis=1)
    p0 = source.meshes[0].positions.astype(float)
    right = [np.linalg.norm(m.positions - s.positions - B.carry_to(source.meshes[0], s, shin + volume), axis=1).max()
             for m, s in zip(dna.meshes[1:], source.meshes[1:])]
    shown = to_dna(arm, dna, XU._basis_coords(meshes(arm)[0]).astype(float))
    check("Body From Mesh, the mesh standing elsewhere, turned and scaled, the character too: the body DNA gets its "
          "shape as it shows in the world, with nothing to warn of", done == {"FINISHED"}
          and not [t for k, t in said if k == {"WARNING"}]
          and np.abs(dna.meshes[0].positions - p0 - shin - volume).max() < 1e-3
          and np.abs(shown - dna.meshes[0].positions).max() < 1e-4, f"{done} {said}")
    check("and as Apply Body would: the joints in their right place, those that stay bit for bit, the lower LODs "
          "following, nothing else changed", off[chief].max() < .1 and max(right) < 1e-3
          and np.array_equal(dna.definition.neutral_translations[stays], source.definition.neutral_translations[stays])
          and same_but_shape(arm, body_path), f"{off[chief].max():.3f} cm, {max(right):.5f} cm off")
    first, kept = arm[rig.PROP_BODY_DNA], XU._basis_coords(meshes(arm)[0]).copy()
    done, said = from_mesh(arm, src)
    check("the same mesh again: nothing to apply, the body's Basis left exactly as it was", done == {"CANCELLED"}
          and arm[rig.PROP_BODY_DNA] == first and np.array_equal(XU._basis_coords(meshes(arm)[0]), kept)
          and "nothing to apply" in ctx.scene.mfb_body.status, f"{done} {said}")
    sculpt(arm, thicker(dna, "calf_r", "foot_r", 1.0))
    done, said = from_mesh(arm, src)
    check("a sculpt not applied, then the mesh the DNA has: the body takes it, nothing is written",
          done == {"FINISHED"} and "which the DNA already had" in ctx.scene.mfb_body.status
          and arm[rig.PROP_BODY_DNA] == first
          and np.abs(to_dna(arm, dna, XU._basis_coords(meshes(arm)[0]).astype(float)) - dna.meshes[0].positions).max()
          < 1e-4, ctx.scene.mfb_body.status)

    dna = written(arm)
    q = dna.meshes[0].positions.astype(float)
    rim = B.neck_edge(dna, dna.meshes[0])
    rise = B.joint_points(dna)[ix["head"]] - B.joint_points(dna)[ix["pelvis"]]
    weight = np.clip(1 - np.linalg.norm(q - q[rim].mean(0), axis=1) / 12.0, 0, 1)
    raised = scan(arm, weight[:, None] * (rise / np.linalg.norm(rise)), name="raised")    # up to 1 cm, its rim too
    done, said = from_mesh(arm, raised)
    held, once_path = written(arm), arm[rig.PROP_BODY_DNA]
    check("a mesh whose neck is raised: applied, the edge of the neck kept on the head", done == {"FINISHED"}
          and np.array_equal(held.meshes[0].positions[rim], dna.meshes[0].positions[rim])
          and np.abs(held.meshes[0].positions - dna.meshes[0].positions).max() > .1
          and any("edge of the neck stays" in t for k, t in said if k == {"WARNING"}), said)
    kept = XU._basis_coords(meshes(arm)[0]).copy()
    done, said = from_mesh(arm, raised)
    check("and the same mesh again: nothing to apply, nothing written, the body as the DNA has it", done == {"CANCELLED"}
          and arm[rig.PROP_BODY_DNA] == once_path and np.array_equal(XU._basis_coords(meshes(arm)[0]), kept),
          f"{done} {said}")

    fore, fore_j = longer(held, "lowerarm_l", "hand_l", .1)
    dna = held
    points = scan(arm, fore, name="points", faces=False)
    done, said = from_mesh(arm, points)
    off = np.linalg.norm(B.joint_points(written(arm)) - B.joint_points(dna) - fore_j, axis=1)
    check("a mesh of points only: applied, and its vertex order said to be unchecked", done == {"FINISHED"}
          and off[chief].max() < .1 and any("points has no edges" in t for k, t in said if k == {"WARNING"}), said)

    body = meshes(arm)[0]                   # a copy of the body taken off the rig, as the docs say, then sculpted
    twin = body.copy()
    twin.data, twin.name = body.data.copy(), "body copy"
    ctx.scene.collection.objects.link(twin)
    twin.parent = None
    twin.matrix_world = arm.matrix_world
    ctx.view_layer.update()
    dna = written(arm)
    calf = thicker(dna, "calf_l", "foot_l", 1.0)
    XU._set_basis(twin, XU._basis_coords(twin).astype(float) + XU._to_blender(rig.character_space(arm, dna), calf))
    done, said = from_mesh(arm, twin)
    check("a copy of the body taken off the rig and sculpted: applied", done == {"FINISHED"}
          and np.abs(written(arm).meshes[0].positions - dna.meshes[0].positions - calf).max() < 1e-3, f"{done} {said}")

    dna, now = written(arm), arm[rig.PROP_BODY_DNA]
    kept = XU._basis_coords(meshes(arm)[0]).copy()
    low = meshes(arm)[1]
    low_kept = XU._basis_coords(low).copy()
    XU._set_basis(low, low_kept + np.float32([0.002, 0, 0]))
    other = scan(arm, longer(dna, "calf_r", "foot_r", .1)[0], name="other")
    refused_from("what Apply Body refuses (a LOD 1 reshaped on its own)", other, "was reshaped on its own")
    check("and the body's Basis is given back", np.array_equal(XU._basis_coords(meshes(arm)[0]), kept)
          and arm[rig.PROP_BODY_DNA] == now)
    XU._set_basis(low, low_kept)
    real = pose_ui.write_dna

    def full(*a, **k):
        raise OSError("disk full")
    pose_ui.write_dna = full
    try:
        from_mesh(arm, other)
        failed = False
    except OSError:
        failed = True
    finally:
        pose_ui.write_dna = real
    check("a failure as the working copy is written gives the body's Basis and its DNA back", failed
          and np.array_equal(XU._basis_coords(meshes(arm)[0]), kept) and arm[rig.PROP_BODY_DNA] == now
          and dna_bytes(pose_ui.working_dna(arm, "body")) == dna_bytes(dna))
    real = XU.MIO.set_positions
    calls = []

    def half(*a, **k):                                      # the first write goes through, then it fails
        real(*a, **k)
        if not calls:
            calls.append(1)
            raise MemoryError("no room")
    XU.MIO.set_positions = half
    try:
        from_mesh(arm, other)
        failed = False
    except MemoryError:
        failed = True
    finally:
        XU.MIO.set_positions = real
    check("a failure as the mesh becomes the body's Basis gives it back", failed and calls
          and np.array_equal(XU._basis_coords(meshes(arm)[0]), kept) and arm[rig.PROP_BODY_DNA] == now)
    if bpy.app.background:                  # in a window, undo would stop the test runner
        ctx.scene.mfb_body.source_mesh = other
        once, name = whole(arm), arm.name
        bpy.ops.ed.undo_push(message="Before")
        done = bpy.ops.mfb.body_from_mesh()
        arm = bpy.data.objects[name]
        applied = arm[rig.PROP_BODY_DNA]
        bpy.ops.ed.undo_push(message="Body From Mesh")
        bpy.ops.ed.undo()
        arm = bpy.data.objects[name]
        check("Body From Mesh undone: the body and its DNA as before", done == {"FINISHED"} and applied != now
              and arm[rig.PROP_BODY_DNA] == now and not apart(once, whole(arm)), apart(once, whole(arm)))

    # ----------------------------------------------------------------------------------------- the other characters
    arm = build("alone", head=False, lods={0})
    arm.location, arm.rotation_euler, arm.scale = (1.5, -2, .3), (0, 0, .6), (1.2, 1.2, 1.2)
    sculpt(arm, shin)
    done, said = apply()
    dna = written(arm)
    off = np.linalg.norm(B.joint_points(dna) - rest - shin_j, axis=1)
    check("a body alone, moved, turned and scaled, its lower LODs not assembled: as with the head, and they are in the "
          "DNA", done == {"FINISHED"}
          and not said and off[chief].max() < .1 and np.abs(dna.meshes[0].positions - p - shin).max() < 1e-3
          and np.array_equal(dna.definition.neutral_translations[stays], source.definition.neutral_translations[stays])
          and all(np.abs(a.positions - b.positions).max() > 3 for a, b in zip(dna.meshes[1:], source.meshes[1:])))

    arm = build("split", combine_skeletons=False)
    head_arm = next(o for o in ctx.scene.objects if o.type == "ARMATURE" and o.get("mfb_role") == "head")
    heads = np.array([b.head_local for b in head_arm.data.bones])
    sculpt(arm, shin)
    ctx.view_layer.objects.active = None
    check("split skeletons: the only body rig is the one picked", BU.body_rig(ctx) == arm)
    head_arm[rig.PROP_EDITING] = "head"
    refused("split skeletons: a pose being edited on the head", f"Finish editing the pose of {head_arm.name}")
    del head_arm[rig.PROP_EDITING]
    done, said = apply()
    off = np.linalg.norm(B.joint_points(written(arm)) - rest - shin_j, axis=1)
    check("split skeletons: the body's bones move, the head's armature stays", done == {"FINISHED"} and not said
          and off[chief].max() < .1 and np.array_equal(heads, np.array([b.head_local for b in head_arm.data.bones])))

    arm = build("centimetres", metres=False)
    sculpt(arm, shin)
    done, said = apply()
    dna = written(arm)
    off = np.linalg.norm(B.joint_points(dna) - rest - shin_j, axis=1)
    check("a character in centimetres: the same DNA", done == {"FINISHED"} and not said and off[chief].max() < .1
          and np.abs(dna.meshes[0].positions - p - shin).max() < 1e-3)

    bare = read_dna(body_path)
    bare.twist_swing.twists = [t for t in bare.twist_swing.twists if not any(
        "lowerarm" in names[int(j)] for j in t.output_joint_indices)]
    (out / "no_twist.dna").write_bytes(dna_bytes(bare))
    arm = build("no twist", body=out / "no_twist.dna")
    fore, fore_j = longer(source, "lowerarm_l", "hand_l", .1)
    sculpt(arm, fore)
    apply()
    at = B.joint_points(written(arm))
    share = [np.linalg.norm(at[ix[f"lowerarm_twist_0{k}_l"]] - at[ix["lowerarm_l"]])
             / np.linalg.norm(at[ix["hand_l"]] - at[ix["lowerarm_l"]]) for k in (1, 2)]
    was = [np.linalg.norm(rest[ix[f"lowerarm_twist_0{k}_l"]] - rest[ix["lowerarm_l"]])
           / np.linalg.norm(rest[ix["hand_l"]] - rest[ix["lowerarm_l"]]) for k in (1, 2)]
    check("a twist setup deleted: the twist joints still keep their share of the limb",
          len(bare.twist_swing.twists) < len(source.twist_swing.twists) and np.allclose(share, was, atol=1e-5), share)

    arm = build("other names")
    sculpt(arm, shin)
    real = B.joint_roles
    B.joint_roles = lambda dna, cm=1.0: None
    try:
        done, said = apply()
    finally:
        B.joint_roles = real
    dna = written(arm)
    check("joints without a MetaHuman's names: the shape is applied, the joints stay and the report says so",
          done == {"FINISHED"} and any("don't have the names" in t for t in said)
          and np.array_equal(dna.definition.neutral_translations, source.definition.neutral_translations)
          and np.abs(dna.meshes[0].positions - p).max() > 3, said)


mfb.register()
try:
    main()
except Exception:
    traceback.print_exc()
    check("the suite ran to the end", False)
print(f"{sum(results)}/{len(results)} passed")
