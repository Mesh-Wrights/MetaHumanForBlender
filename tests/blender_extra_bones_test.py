"""Headless test of Extra Bones (#82): add chains to an assembled character, bind a mesh, drive a bone by an
expression, export, reshape, remove.

    blender -b --factory-startup --python tests/blender_extra_bones_test.py -- <archetype folder> <out>
"""
import math
import sys
import tempfile
import traceback
from pathlib import Path

import bpy
import numpy as np
from mathutils import Euler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "addon"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _testutil import reset_scene  # noqa: E402
import mfb  # noqa: E402
from mfb.blender import export_ue, extra_bones as XB, rig, unreal_check  # noqa: E402
from mfb.blender import expression_ui as XU  # noqa: E402
from mfb.blender.assemble import AssembleOptions, assemble, scan_folder  # noqa: E402
from mfb.dna.reader import read_dna  # noqa: E402

folder, out = sys.argv[sys.argv.index("--") + 1:][:2]
out = Path(out)
out.mkdir(parents=True, exist_ok=True)
reset_scene()
mfb.register()
results = []


def check(label, cond, detail=""):
    results.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{(' - ' + str(detail)) if detail != '' else ''}")


def run(op, **kw):
    """The operator's result, or the error it reported (background Blender raises on an ERROR report)."""
    try:
        return op(**kw)
    except RuntimeError as exc:
        return str(exc).strip()


def said(r) -> str:
    """The line of an operator's error that says what went wrong."""
    lines = [line for line in str(r).splitlines() if line.strip() and not line.startswith("Location:")]
    return lines[-1] if lines else ""


def head(arm, name):
    return np.array(arm.data.bones[name].head_local)


def weights_of(obj):
    """Every weight of a mesh: (vertex, group, weight)."""
    names = {g.index: g.name for g in obj.vertex_groups}
    return sorted((v.index, names[g.group], round(g.weight, 6)) for v in obj.data.vertices for g in v.groups)


def layer_of(layer, collection):
    """The view layer's entry for a collection, or None."""
    if layer.collection == collection:
        return layer
    return next((found for child in layer.children if (found := layer_of(child, collection)) is not None), None)


try:
    scan = scan_folder(folder)
    res = assemble(AssembleOptions(head_dna=scan.head, body_dna=scan.body, name="XB", blend_shapes=False,
                                   materials=False))
    arm = res["armatures"]["body"]
    ctx = bpy.context
    scene = ctx.scene
    dna_joints = len(read_dna(export_ue.body_dna_path(arm), geometry=False).definition.joint_names)
    count0 = len(arm.data.bones)
    u = XB.units_per_metre(arm)

    # --- the body rig before any bone is added: a driven joint's pose with the arm raised
    upper = arm.pose.bones["upperarm_l"]
    upper.rotation_euler = Euler((0.0, 0.0, 0.8))
    rig.update_rig(arm, force=True)
    driven = [n for n in ("upperarm_twist_01_l", "upperarm_correctiveRoot_l", "clavicle_out_l")
              if n in arm.pose.bones]
    before = {n: np.array(arm.pose.bones[n].matrix_basis) for n in driven}

    # --- add a tail (the preset), then ears (a pair)
    r = run(bpy.ops.mfb.add_extra_bones, armature=arm.name, preset="TAIL")
    tail = [f"tail_{i:02d}" for i in range(1, 7)]
    check("Add Bones (Tail): six bones tail_01..06 on the pelvis, in a chain, marked, in the Extra Bones collection",
          r == {"FINISHED"} and all(n in arm.data.bones for n in tail)
          and arm.data.bones["tail_01"].parent.name == "pelvis"
          and all(arm.data.bones[b].parent.name == a for a, b in zip(tail, tail[1:]))
          and all(arm.data.bones[n].get(rig.PROP_EXTRA) == "tail" for n in tail)
          and all(arm.data.bones[n].name in [b.name for b in arm.data.collections[XB.COLLECTION].bones]
                  for n in tail), r)
    pelvis = head(arm, "pelvis")
    end = np.array(arm.data.bones["tail_06"].tail_local)
    check("the tail starts behind the pelvis and ends behind and below it, its length as the preset's",
          head(arm, "tail_01")[1] > pelvis[1] and end[1] > pelvis[1] + 0.3 * u and end[2] < head(arm, "tail_01")[2]
          and abs(sum(arm.data.bones[n].length for n in tail) - 0.9 * u) < 1e-3 * u,
          f"pelvis {pelvis.round(3)}, tail {head(arm, 'tail_01').round(3)} -> {end.round(3)}")
    r = run(bpy.ops.mfb.add_extra_bones, armature=arm.name, preset="EARS")
    ears = ["ear_01_l", "ear_02_l", "ear_01_r", "ear_02_r"]
    l, rr = head(arm, "ear_01_l"), head(arm, "ear_01_r")
    check("Add Bones (Ears): a pair, the left at +X, the right its mirror, on the head",
          r == {"FINISHED"} and all(n in arm.data.bones for n in ears) and l[0] > 0
          and np.allclose(rr, l * (-1, 1, 1), atol=1e-5) and arm.data.bones["ear_01_r"].parent.name == "head",
          f"{l.round(3)} / {rr.round(3)}")
    check("rig.extra_bones and chains name them",
          set(rig.extra_bones(arm)) == set(tail + ears)
          and XB.chains(arm) == {"tail": {"": tail}, "ear": {"l": ears[:2], "r": ears[2:]}}, XB.chains(arm))

    n_before = len(arm.data.bones)
    refusals = {
        "the same name again": dict(preset="TAIL"),
        "a joint the rig hasn't": dict(preset="CUSTOM", chain_name="spike", parent="no_such_joint"),
        "a name like the face rig's": dict(preset="CUSTOM", chain_name="FACIAL_spike", parent="head"),
        "a name with a space": dict(preset="CUSTOM", chain_name="my spike", parent="head"),
        "a zero direction": dict(preset="CUSTOM", chain_name="spike", parent="head", direction=(0, 0, 0)),
    }
    got = {k: run(bpy.ops.mfb.add_extra_bones, armature=arm.name, **kw) for k, kw in refusals.items()}
    check("refused, nothing added: " + ", ".join(refusals),
          all(isinstance(v, str) for v in got.values()) and len(arm.data.bones) == n_before, got)

    # --- the rigs run as before, and leave the new bones alone
    rig.update_rig(arm, force=True)
    after = {n: np.array(arm.pose.bones[n].matrix_basis) for n in driven}
    worst = max((np.abs(after[n] - before[n]).max() for n in driven), default=1.0)
    check("the body rig drives its joints as before the bones were added", driven and worst < 1e-6,
          f"{driven} {worst:.2e}")
    check("RigLogic leaves the new bones at rest",
          all(np.allclose(np.array(arm.pose.bones[n].matrix_basis), np.eye(4)) for n in tail + ears))
    upper.rotation_euler = Euler((0.0, 0.0, 0.0))
    rig.update_rig(arm, force=True)

    # --- a tail mesh: rings along the chain, from a little before its start
    chain_pts = [head(arm, n) for n in tail] + [np.array(arm.data.bones["tail_06"].tail_local)]
    rings = []
    for t in np.linspace(-0.05, 1.0, 22):
        s = t * (len(chain_pts) - 1)
        i = min(int(max(s, 0)), len(chain_pts) - 2)
        f = s - i
        c = chain_pts[i] + (chain_pts[i + 1] - chain_pts[i]) * f
        for a in np.linspace(0, 2 * math.pi, 8, endpoint=False):
            rings.append(c + 0.02 * u * np.array([math.cos(a), 0.0, math.sin(a)]))
    me = bpy.data.meshes.new("TailMesh")
    me.from_pydata([tuple(p) for p in rings], [], [(8 * i + a, 8 * i + (a + 1) % 8, 8 * i + 8 + (a + 1) % 8,
                                                    8 * i + 8 + a) for i in range(21) for a in range(8)])
    tail_mesh = bpy.data.objects.new("TailMesh", me)
    scene.collection.objects.link(tail_mesh)
    tail_mesh.matrix_world = arm.matrix_world
    bpy.ops.object.select_all(action="DESELECT")
    tail_mesh.select_set(True)
    ctx.view_layer.objects.active = tail_mesh
    r = run(bpy.ops.mfb.bind_extra_bones, armature=arm.name, chain="tail")
    groups = sorted(vg.name for vg in tail_mesh.vertex_groups)
    sums = np.zeros(len(me.vertices))
    for v in me.vertices:
        sums[v.index] = sum(g.weight for g in v.groups)
    last = max(range(len(me.vertices)), key=lambda i: rings[i][1])
    on_last = {tail_mesh.vertex_groups[g.group].name: g.weight for g in me.vertices[last].groups}
    first = min(range(len(me.vertices)), key=lambda i: rings[i][1])
    on_first = {tail_mesh.vertex_groups[g.group].name: g.weight for g in me.vertices[first].groups}
    check("Bind to Extra Bones: groups for the tail's bones and the pelvis, every vertex's weights adding up to 1",
          r == {"FINISHED"} and groups == sorted(tail + ["pelvis"]) and np.allclose(sums, 1.0, atol=1e-5),
          f"{r} {groups}")
    check("the tip follows the last bone, the part before the start the pelvis",
          on_last == {"tail_06": 1.0} and on_first == {"pelvis": 1.0}, f"{on_last} {on_first}")
    mods = [m for m in tail_mesh.modifiers if m.type == "ARMATURE"]
    check("the mesh is parented to the rig, deformed by an Armature modifier on it",
          tail_mesh.parent == arm and len(mods) == 1 and mods[0].object == arm and tail_mesh.get(rig.PROP_BOUND))

    def tip():
        ctx.view_layer.update()
        ev = tail_mesh.evaluated_get(ctx.evaluated_depsgraph_get())
        return np.array(ev.matrix_world @ ev.data.vertices[last].co)

    rest_tip = tip()
    arm.pose.bones["tail_01"].rotation_euler = Euler((0.6, 0.0, 0.0))
    moved = tip()
    arm.pose.bones["tail_01"].rotation_euler = Euler((0.0, 0.0, 0.0))
    check("turning the tail's first bone swings the tip; at rest the mesh is where it was",
          np.linalg.norm(moved - rest_tip) > 0.2 * u * arm.matrix_world.to_scale()[0]
          and np.allclose(tip(), np.array(arm.matrix_world @ tail_mesh.matrix_parent_inverse
                                          @ tail_mesh.matrix_basis @ me.vertices[last].co), atol=1e-4 * u),
          f"{np.linalg.norm(moved - rest_tip):.3f}")
    other = bpy.data.objects.new("Other", bpy.data.meshes.new("Other"))
    other.data.from_pydata([(0, 0, 0)], [], [])
    scene.collection.objects.link(other)
    other.select_set(True)
    r = run(bpy.ops.mfb.bind_extra_bones, armature=arm.name, chain="no_such")
    check("binding to a chain the rig hasn't: refused", isinstance(r, str) and "no chain" in r, r)
    other.select_set(False)

    # --- a mesh in Edit Mode can't take weights: refused before its old ones are removed
    held = weights_of(tail_mesh)
    bpy.ops.object.mode_set(mode="EDIT")
    r = run(bpy.ops.mfb.bind_extra_bones, armature=arm.name, chain="tail")
    bpy.ops.object.mode_set(mode="OBJECT")
    check("Bind to Extra Bones with the mesh in Edit Mode: refused without a traceback, its weights as they were",
          isinstance(r, str) and "Traceback" not in r and weights_of(tail_mesh) == held,
          f"{said(r)}; {len(weights_of(tail_mesh))} of {len(held)} weights left")
    if weights_of(tail_mesh) != held:                    # as it was, for what follows
        run(bpy.ops.mfb.bind_extra_bones, armature=arm.name, chain="tail")
    bpy.ops.object.mode_set(mode="EDIT")
    ctx.view_layer.objects.active = other                # the mesh stays in Edit Mode, and isn't the active object
    try:
        XB.bind_chain(arm, "tail", [tail_mesh])
        r = "bound"
    except XB.Refused as exc:
        r = f"Refused: {exc}"
    except Exception as exc:
        r = f"{type(exc).__name__}: {exc}"
    ctx.view_layer.objects.active = tail_mesh
    bpy.ops.object.mode_set(mode="OBJECT")
    check("... and in Edit Mode while another object is active: refused, saying so, its weights as they were",
          r.startswith("Refused") and "Edit Mode" in r and weights_of(tail_mesh) == held,
          f"{r}; {len(weights_of(tail_mesh))} of {len(held)} weights left")
    if weights_of(tail_mesh) != held:
        run(bpy.ops.mfb.bind_extra_bones, armature=arm.name, chain="tail")

    # --- drive an ear by an expression
    arm[rig.PROP_DRIVE] = "RAW"
    r = run(bpy.ops.mfb.drive_extra_bone, armature=arm.name, bone="ear_01_l", expression="browDownL", axis="0",
            degrees=-40.0)
    root = arm.pose.bones[rig.FACE_ROOT]

    def ear_x():
        arm.update_tag()                     # as the face rig does once it has written the attributes
        ctx.view_layer.update()
        ev = arm.evaluated_get(ctx.evaluated_depsgraph_get())
        return ev.pose.bones["ear_01_l"].rotation_euler.x

    root["browDownL"] = 0.0
    at0 = ear_x()
    root["browDownL"] = 0.5
    at_half = ear_x()
    check("Drive Bone: the ear turns with the expression, as far as asked at full value",
          r == {"FINISHED"} and abs(at0) < 1e-6 and abs(at_half - math.radians(-20.0)) < 1e-5,
          f"{r} {at0:.4f} {at_half:.4f}")
    root["browDownL"] = 0.0
    check("drives() lists it", XB.drives(arm) == [("ear_01_l", 0, "browDownL", -40.0)] or
          [(b, a, e, round(d, 6)) for b, a, e, d in XB.drives(arm)] == [("ear_01_l", 0, "browDownL", -40.0)],
          XB.drives(arm))
    bad = {"a bone of the DNA": dict(bone="head", expression="browDownL"),
           "an expression the face hasn't": dict(bone="ear_01_l", expression="noSuchExpression")}
    got = {k: run(bpy.ops.mfb.drive_extra_bone, armature=arm.name, axis="1", degrees=10.0, **kw)
           for k, kw in bad.items()}
    check("refused: " + ", ".join(bad), all(isinstance(v, str) for v in got.values()) and len(XB.drives(arm)) == 1,
          got)
    names = XB._expression_names(arm)
    check("the expressions offered are the face's CTRL_expressions only",
          "browDownL" in names and "jawOpen" in names and not any("_q" in n for n in names), len(names))

    # --- the DNA stays the DNA's; Export to Unreal
    exp = Path(tempfile.mkdtemp(prefix="extra_", dir=out))
    done = export_ue.export_unreal(ctx, arm, exp / "body", skeleton="BODY", animation=False)
    written = sorted(p.name for p in (exp / "body").iterdir())
    check("Export (Body Only): the DNA files, the character FBX and the extra part FBX",
          written == ["XB.fbx", "XB_body.dna", "XB_extra_part.fbx", "XB_head.dna"]
          and not any("Tail" in w for w in done.warnings), f"{written} {done.warnings}")
    exported = read_dna(exp / "body" / "XB_body.dna", geometry=False).definition.joint_names
    check("the body DNA written has its own joints only", len(exported) == dna_joints
          and not any(n.startswith(("tail_", "ear_")) for n in exported), len(exported))

    def read_back(path):
        reset_keep = set(bpy.data.objects)
        bpy.ops.import_scene.fbx(filepath=str(path))
        new = [o for o in bpy.data.objects if o not in reset_keep]
        a = next((o for o in new if o.type == "ARMATURE"), None)
        bones = {b.name: (b.parent.name if b.parent else None) for b in a.data.bones} if a else {}
        meshes = sorted(o.name.split(".")[0] for o in new if o.type == "MESH")
        for o in new:
            bpy.data.objects.remove(o)
        return bones, meshes

    body_set = set(export_ue.body_joints(arm))
    part_bones, part_meshes = read_back(exp / "body" / "XB_extra_part.fbx")
    main_bones, main_meshes = read_back(exp / "body" / "XB.fbx")
    check("the extra part: the tail mesh, on the body's joints and the extra bones, hung as in Blender",
          part_meshes == ["TailMesh"] and set(part_bones) == body_set | set(tail + ears)
          and part_bones["tail_01"] == "pelvis" and part_bones["ear_02_r"] == "ear_01_r",
          f"{part_meshes} {len(part_bones)}")
    check("the character FBX: without the tail mesh and the extra bones",
          "TailMesh" not in main_meshes and not any(n in main_bones for n in tail + ears)
          and set(main_bones) == body_set, f"{len(main_bones)} {main_meshes[:3]}")
    done = export_ue.export_unreal(ctx, arm, exp / "one", skeleton="BODY", animation=False, dna=False,
                                   extra_part=False)
    one_bones, one_meshes = read_back(exp / "one" / "XB.fbx")
    check("Extra Bones Part off: one FBX with the tail mesh, Body Only keeping the extra bones",
          sorted(p.name for p in (exp / "one").iterdir()) == ["XB.fbx"] and "TailMesh" in one_meshes
          and set(one_bones) == body_set | set(tail + ears) and not any("Tail" in w for w in done.warnings),
          done.warnings)
    done = export_ue.export_unreal(ctx, arm, exp / "full", animation=False, dna=False)
    full_bones, _ = read_back(exp / "full" / "XB.fbx")
    part_full, _ = read_back(exp / "full" / "XB_extra_part.fbx")
    check("Full skeleton: the character FBX has every bone but the extra ones; the part has them too",
          len(full_bones) == count0 and not any(n in full_bones for n in tail + ears)
          and len(part_full) == count0 + len(tail + ears), f"{len(full_bones)} {len(part_full)} of {count0}")
    # --- the extra part with levels of detail, on its own, and covering skin
    from mfb.blender import garment_lod, hidden_skin
    from _character import shirt
    garment_lod.make_lods(ctx, [tail_mesh], [0.5])
    done = export_ue.export_unreal(ctx, arm, exp / "lods", animation=False, dna=False, lod_files=True)
    names = sorted(p.name for p in (exp / "lods").glob("*.fbx"))
    held = {n: read_back(exp / "lods" / n) for n in names}
    part_joints = held.get("XB_extra_part_LOD1.fbx", ([],))[0]
    check("LOD Files: the tail's LOD 1 is in the extra part's LOD 1 file, with the tail's bones, and in no other",
          [n for n in names if any("TailMesh_LOD1" in m for m in held[n][1])] == ["XB_extra_part_LOD1.fbx"]
          and set(tail) <= set(part_joints) and not done.warnings, f"{names} {done.warnings}")
    level = garment_lod.copies_of(tail_mesh)[0]
    check("... with every vertex weighted there", part_joints and not export_ue.lost_weights(level, arm, part_joints)
          and all(v.groups for v in level.data.vertices))
    whole = (exp / "lods" / "XB.fbx").read_bytes()
    done = export_ue.export_unreal(ctx, arm, exp / "lods", animation=False, dna=False, selected=[tail_mesh])
    check("then only the tail, to the same folder: XB.fbx is as it was, not listed as written, and that is said",
          (exp / "lods" / "XB.fbx").read_bytes() == whole and "XB.fbx" not in done.files
          and done.files == ["XB_extra_part.fbx"] and any("XB.fbx wasn't written" in w for w in done.warnings),
          f"{done.files} {done.warnings}")
    bpy.data.objects.remove(level)
    skirt = shirt(arm, "Skirt")
    skirt.vertex_groups.new(name="tail_01").add(range(50), 0.5, "ADD")       # part of it swings with the tail
    for o in ctx.view_layer.objects:
        o.select_set(o == skirt)
    ctx.view_layer.objects.active = skirt
    r = run(bpy.ops.mfb.find_covered_skin)
    done = export_ue.export_unreal(ctx, arm, exp / "mask", animation=False, dna=False)
    check("skin covered by a garment on extra bones: the mask is written with the extra part", r == {"FINISHED"}
          and (exp / "mask" / f"XB{hidden_skin.SUFFIX}").is_file()
          and any("extra_part" in w and "Skirt" in w for w in done.written), f"{r} {done.written} {done.warnings}")
    bpy.data.objects.remove(skirt)

    kept = unreal_check.kept_bones(arm, "BODY")
    check("the Ready for Unreal Check counts the extra bones as kept with Body Only",
          kept is not None and set(tail + ears) <= kept)

    # --- a body reshape moves the pelvis: the tail goes with it
    dna = read_dna(export_ue.body_dna_path(arm), geometry=False)
    names = dna.definition.joint_names
    space = rig.character_space(arm, dna)
    moves = np.zeros((len(names), 3))
    moves[names.index("pelvis")] = (1.0, 2.0, 3.0)
    pel0, tail0, ear0 = head(arm, "pelvis"), head(arm, "tail_01"), head(arm, "ear_01_l")
    journal = []
    XU._move_bones(arm, dna, space, moves, journal)
    d_pel, d_tail = head(arm, "pelvis") - pel0, head(arm, "tail_01") - tail0
    check("the body's joints move (Body Shape): bones added under a joint go with it, others stay",
          np.abs(d_pel).max() > 1e-6 and np.allclose(d_pel, d_tail, atol=1e-5)
          and np.allclose(head(arm, "ear_01_l"), ear0, atol=1e-6) and "tail_01" in [n for n, _ in journal],
          f"{d_pel.round(5)} {d_tail.round(5)}")
    XU._put_bones(arm, journal)
    check("... and undo puts them back", np.allclose(head(arm, "tail_01"), tail0, atol=1e-5)
          and np.allclose(head(arm, "pelvis"), pel0, atol=1e-5))

    # --- a rig that can't enter Edit Mode, or a bound mesh in Edit Mode: refused before anything changes
    arm.pose.bones["tail_02"].keyframe_insert("rotation_euler", frame=1)

    def tail_state():
        ad = arm.animation_data
        curves = rig.slot_fcurves(ad.action, getattr(ad, "action_slot", None)) if ad and ad.action else None
        return (weights_of(tail_mesh), [n for n in tail if n in arm.data.bones],
                sorted((fc.data_path, fc.array_index) for fc in curves or () if "tail_" in fc.data_path),
                len(arm.data.bones))

    def refused_whole(r, *words):
        return (isinstance(r, str) and "Traceback" not in r and all(w in r for w in words)
                and tail_state() == held), f"{said(r)}; keys {len(tail_state()[2])} of {len(held[2])}, " \
            f"the mesh's weights {'as they were' if tail_state()[0] == held[0] else 'changed'}"

    held = tail_state()
    select = (tail_mesh.select_get(), ctx.view_layer.objects.active)
    arm.hide_viewport = True
    r = run(bpy.ops.mfb.remove_extra_bones, armature=arm.name, chain="tail")
    check("Remove Bones with the rig disabled in viewports: refused, the weights, keys and bones as they were",
          len(held[2]) == 3 and refused_whole(r, "viewports")[0], refused_whole(r, "viewports")[1])
    held = tail_state()
    r = run(bpy.ops.mfb.add_extra_bones, armature=arm.name, preset="CUSTOM", chain_name="spike", parent="head")
    check("Add Bones on it: refused, saying why, the active object as it was",
          refused_whole(r, "viewports")[0] and ctx.view_layer.objects.active == select[1],
          refused_whole(r, "viewports")[1])
    arm.hide_viewport = False
    entry = layer_of(ctx.view_layer.layer_collection, arm.users_collection[0])
    if entry is not None and entry != ctx.view_layer.layer_collection:
        entry.exclude = True
        held = tail_state()
        r = run(bpy.ops.mfb.remove_extra_bones, armature=arm.name, chain="tail")
        check("... with the rig's collection excluded from the view layer: refused, all as it was",
              refused_whole(r, "view layer")[0], refused_whole(r, "view layer")[1])
        held = tail_state()
        r = run(bpy.ops.mfb.add_extra_bones, armature=arm.name, preset="CUSTOM", chain_name="spike", parent="head")
        check("... and Add Bones", refused_whole(r, "view layer")[0], refused_whole(r, "view layer")[1])
        entry.exclude = False
        ctx.view_layer.update()
    else:
        check("the rig is in a collection of its own, to exclude", False, arm.users_collection[0].name)
    for o in ctx.view_layer.objects:
        o.select_set(o == tail_mesh)
    ctx.view_layer.objects.active = tail_mesh
    held = tail_state()
    bpy.ops.object.mode_set(mode="EDIT")
    r = run(bpy.ops.mfb.remove_extra_bones, armature=arm.name, chain="tail")
    bpy.ops.object.mode_set(mode="OBJECT")
    check("... with a mesh bound to the chain in Edit Mode: refused, all as it was",
          refused_whole(r, "Edit Mode")[0], refused_whole(r, "Edit Mode")[1])

    # --- remove
    bones, meshes = XB.remove_chain(arm, "tail")
    weights = [sum(g.weight for g in v.groups) for v in me.vertices]
    check("Remove Bones: the tail's bones go, the tail mesh follows the pelvis with all its weight",
          not any(n in arm.data.bones for n in tail) and meshes == ["TailMesh"]
          and [vg.name for vg in tail_mesh.vertex_groups] == ["pelvis"] and np.allclose(weights, 1.0, atol=1e-5),
          [vg.name for vg in tail_mesh.vertex_groups])
    XB.remove_chain(arm, "ear")
    ad = arm.animation_data
    check("removing the ears takes their drive too, and the empty collection; the rig is as assembled",
          not (ad and len(ad.drivers)) and XB.COLLECTION not in arm.data.collections
          and len(arm.data.bones) == count0 and not rig.extra_bones(arm))
    r = run(bpy.ops.mfb.remove_extra_bones, armature=arm.name, chain="tail")
    check("removing a chain that's gone: refused", isinstance(r, str) and "no chain" in r, r)
    rig.update_rig(arm, force=True)
    check("the rig runs after", True)
except Exception:
    traceback.print_exc()
    results.append(False)

print(f"\nRESULT {sum(results)}/{len(results)} passed")
sys.exit(0 if all(results) else 1)
