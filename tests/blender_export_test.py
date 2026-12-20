"""Headless test of Export to Unreal:
blender -b --factory-startup --python tests/blender_export_test.py -- <folder> <out> [template head .dna with blend shapes]
"""
import sys
import traceback
from pathlib import Path

import bpy
from mathutils import Vector

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "addon"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _testutil import reset_scene  # noqa: E402
import mfb  # noqa: E402
from mfb.blender import export_ue, rig  # noqa: E402
from mfb.blender.assemble import AssembleOptions, assemble, scan_folder  # noqa: E402
from mfb.dna.reader import read_dna  # noqa: E402

folder, out, *rest = sys.argv[sys.argv.index("--") + 1:]
template = rest[0] if rest else ""
out = Path(out); out.mkdir(parents=True, exist_ok=True)
reset_scene()
mfb.register()
results = []


def check(label, cond, detail=""):
    results.append(bool(cond)); print(f"[{'PASS' if cond else 'FAIL'}] {label}{' - ' + detail if detail else ''}")


try:
    scan = scan_folder(folder)
    res = assemble(AssembleOptions(head_dna=scan.head, body_dna=scan.body, name="UE", materials=False))
    arm = res["armatures"]["head"]
    board = bpy.data.objects[arm[rig.PROP_BOARD_NAME]]
    sc = bpy.context.scene
    sc.frame_start, sc.frame_end = 1, 10
    jaw = board.pose.bones["CTRL_C_jaw"]
    sc.frame_set(1); jaw.location.y = 0; jaw.keyframe_insert("location", index=1, frame=1)
    sc.frame_set(10); jaw.location.y = board["mfb_board_unit"]; jaw.keyframe_insert("location", index=1, frame=10)
    import tempfile
    # a new folder each run, so no file from an earlier run counts; removed at the end
    exp_dir = tempfile.TemporaryDirectory(prefix="export_", dir=out, ignore_cleanup_errors=True)
    exp = Path(exp_dir.name)
    r = bpy.ops.mfb.export_unreal(directory=str(exp), armature=arm.name)
    files = sorted(p.name for p in exp.iterdir())
    check("export writes DNA, FBX, curves and the Unreal script", r == {"FINISHED"} and files == [
        "UE.fbx", "UE_body.dna", "UE_face_curves.json", "UE_head.dna", "mfb_import_face_curves.py"], ", ".join(files))
    check("the exported Unreal script is the add-on's", (exp / "mfb_import_face_curves.py").read_bytes()
          == (ROOT / "addon" / "mfb" / "ue" / "mfb_import_face_curves.py").read_bytes())
    check("exported DNA reads back", read_dna(exp / "UE_head.dna", geometry=False).definition.gui_control_names != [])
    import json
    data = json.loads((exp / "UE_face_curves.json").read_text())
    jaw_c = data["curves"].get("CTRL_expressions_jawOpen", [])
    check("face curves baked per frame", len(data["times"]) == 10 and len(jaw_c) == 10 and abs(jaw_c[0]) < 0.02
          and abs(jaw_c[-1] - 1) < 0.02, f"{len(data['curves'])} curves, jawOpen {jaw_c[0]:.2f} -> {jaw_c[-1]:.2f}")
    check("face curves carry their format and version",
          data.get("format") == "mfb_face_curves" and data.get("version") == 1,
          f"{data.get('format')!r} {data.get('version')!r}")
    # the copied Unreal script reads what was exported (with a stand-in for Unreal's module)
    import importlib.util
    import types
    sys.modules.setdefault("unreal", types.ModuleType("unreal"))
    spec = importlib.util.spec_from_file_location("mfb_import_face_curves", exp / "mfb_import_face_curves.py")
    ue_script = importlib.util.module_from_spec(spec); spec.loader.exec_module(ue_script)
    times, curves = ue_script.load_face_curves(str(exp / "UE_face_curves.json"))
    check("the exported Unreal script accepts the exported curves", len(times) == 10 and curves.keys() == data["curves"].keys()
          and all(abs(a - b) <= 1e-6 for n in curves for a, b in zip(curves[n], data["curves"][n])),
          f"{len(curves)} curves")
    rev = exp / "reversed"
    try:
        r = bpy.ops.mfb.export_unreal(directory=str(rev), armature=arm.name, frame_start=10, frame_end=1)
        msg = ""
    except RuntimeError as exc:   # an operator that reports an error raises in background mode
        r, msg = {"CANCELLED"}, str(exc)
    check("End before Start: refused, and nothing is written", r == {"CANCELLED"} and "before Start" in msg
          and not rev.exists(), msg.strip())

    # --- clothes only, on the body skeleton (#47) ---
    body_dna = read_dna(arm[rig.PROP_BODY_DNA], geometry=False, blend_shapes=False).definition
    body_names = list(body_dna.joint_names)
    body_parents = {n: (None if int(p) == i else body_names[int(p)]) for i, (n, p)
                    in enumerate(zip(body_names, body_dna.joint_parents))}
    facial = next(b.name for b in arm.data.bones if b.name.startswith("FACIAL_"))
    chest = arm.matrix_world @ arm.data.bones["spine_03"].head_local
    garment_me = bpy.data.meshes.new("Garment")
    garment_me.from_pydata([tuple(chest + Vector(d)) for d in
                            ((-.1, -.1, 0), (.1, -.1, 0), (.1, .1, 0), (-.1, .1, 0),
                             (-.1, -.1, .1), (.1, -.1, .1), (.1, .1, .1), (-.1, .1, .1))],
                           [], [(0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4), (2, 3, 7, 6)])
    garment = bpy.data.objects.new("Garment", garment_me)          # deformed by the rig, parented to nothing
    sc.collection.objects.link(garment)
    garment.vertex_groups.new(name="spine_03").add([0, 1, 2, 3, 4, 5], 1.0, "REPLACE")
    garment.vertex_groups.new(name=facial).add([6, 7], 0.5, "REPLACE")   # 6: face joint only, lost on the body
    garment.vertex_groups.new(name="head").add([7], 0.5, "REPLACE")      # 7: keeps "head"
    garment.vertex_groups.new(name="not_a_bone").add([6], 1.0, "REPLACE")
    mod = garment.modifiers.new("Armature", "ARMATURE")
    mod.object = arm
    prop = bpy.data.objects.new("Prop", bpy.data.meshes.new("Prop"))  # selected, but the rig doesn't deform it
    sc.collection.objects.link(prop)
    for o in sc.objects:
        o.select_set(False)
    garment.select_set(True)
    prop.select_set(True)

    def weights(o):
        return [sorted((o.vertex_groups[g.group].name, round(g.weight, 6)) for g in v.groups) for v in o.data.vertices]

    def snapshot():
        return (weights(garment), [vg.name for vg in garment.vertex_groups], garment.parent,
                [(m.type, m.object) for m in garment.modifiers], garment.matrix_world.copy(), garment.data.name,
                [b.use_deform for b in arm.data.bones], len(bpy.data.objects), len(bpy.data.meshes),
                len(bpy.data.armatures), len(bpy.data.collections))
    # another character's rig, with a modifier on the garment that is off in the viewport and in renders
    other = bpy.data.objects.new("OtherRig", bpy.data.armatures.new("OtherRig"))
    other["mfb_role"] = "combined"            # assembled, live rig off (no mfb_rig)
    sc.collection.objects.link(other)
    off = garment.modifiers.new("Off", "ARMATURE")
    off.object = other
    off.show_viewport = off.show_render = False
    check("a modifier that is off doesn't put a mesh in another rig's export, or make the selection ambiguous",
          garment not in export_ue.export_meshes(other, sc)[0] and export_ue._rigs_of(garment) == {arm},
          f"{sorted(o.name for o in export_ue._rigs_of(garment))}")
    check("an assembled armature without the live rig is a character rig", export_ue.is_character_rig(other))
    other["mfb_dna_path"] = arm[rig.PROP_BODY_DNA]
    check("the body DNA falls back to the one the skeleton was assembled from",
          export_ue.body_dna_path(other) == arm[rig.PROP_BODY_DNA])
    other[rig.PROP_BODY_DNA] = str(out / "moved_away.dna")
    try:
        export_ue.body_joints(other)
        unread = ""
    except ValueError as exc:
        unread = str(exc)
    check("Body Only with a body DNA that has moved: a ValueError naming the file", "moved_away.dna" in unread, unread)
    garment.modifiers.remove(off)
    other_data = other.data
    bpy.data.objects.remove(other)
    bpy.data.armatures.remove(other_data)
    check("joints asked for keep the weights of the bones above them",
          export_ue.lost_weights(garment, arm, ["spine_04"]) == 2,   # spine_03 is above spine_04; 6 and 7 aren't
          str(export_ue.lost_weights(garment, arm, ["spine_04"])))
    before = snapshot()
    found, skipped = export_ue.export_meshes(arm, sc)
    check("the meshes the rig deforms are exported, parented or not", garment in found and prop not in found
          and all(o in found for o in arm.children if o.type == "MESH") and not skipped,
          f"{len(found)} meshes")
    found, skipped = export_ue.export_meshes(arm, sc, [garment, prop, arm])
    check("selected only: the selected meshes the rig deforms, and those it doesn't named apart",
          found == [garment] and skipped == [prop], f"{[o.name for o in found]} / {[o.name for o in skipped]}")
    joints = export_ue.body_joints(arm)
    check("Body Only keeps the body DNA's joints", joints == body_names, f"{len(joints)} joints")
    check("a vertex weighted only to face joints is counted as losing its weights",
          export_ue.lost_weights(garment, arm, joints) == 1)
    dummy = bpy.data.objects.new("NoBody", bpy.data.armatures.new("NoBody"))
    try:
        export_ue.body_joints(dummy)
        no_body = ""
    except ValueError as exc:
        no_body = str(exc)
    dummy_data = dummy.data
    bpy.data.objects.remove(dummy)
    bpy.data.armatures.remove(dummy_data)
    check("Body Only refused for a rig without body DNA", "no body DNA" in no_body, no_body)

    import contextlib
    import io

    def export(directory, **kw):
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                r = bpy.ops.mfb.export_unreal(directory=str(directory), **kw)
            return r, buf.getvalue()
        except RuntimeError as exc:
            return {"CANCELLED"}, buf.getvalue() + str(exc)
    cloth = exp / "cloth"
    r, msg = export(cloth, selected_only=True, skeleton="BODY")      # the rig is found from the selection
    files = sorted(p.name for p in cloth.iterdir()) if cloth.exists() else []
    check("clothes only: the FBX and the body DNA, no head DNA, no face curves",
          r == {"FINISHED"} and files == ["UE.fbx", "UE_body.dna"], ", ".join(files))
    check("the export names the selected mesh it left out", "Left out" in msg and "Prop" in msg, msg.strip())
    check("the export reports the vertices left without weights", "Garment (1)" in msg, msg.strip())
    clothes = next((ln for ln in sc.mfb_unreal_check.lines if ln.check == "CLOTHES"), None)
    check("... and so does its Ready for Unreal Check, with this export's skeleton and selection",
          clothes is not None and clothes.level == "WARNING" and "Garment (1)" in clothes.text
          and "body skeleton" in clothes.text and "Prop" in clothes.text and sc.mfb_unreal_check.skeleton == "BODY",
          clothes.text if clothes else "no Clothes line")
    after = snapshot()
    check("the scene is unchanged: the garment's groups, weights, parent and modifier, the rig, no leftovers",
          after == before, "" if after == before else
          str([i for i, (a, b) in enumerate(zip(before, after)) if a != b]))
    garment.select_set(False)
    none = exp / "none"
    r, msg = export(none, selected_only=True)
    check("selected only, with no mesh the rig deforms selected: refused, nothing written",
          r == {"CANCELLED"} and "No selected mesh" in msg and not none.exists(), msg.strip())
    alone = exp / "alone"
    r, msg = export(alone, armature=arm.name, selected_only=True, character=False)
    files = sorted(p.name for p in alone.iterdir()) if alone.exists() else []
    check("DNA files and face curves without the character FBX: still written, no word about meshes",
          r == {"FINISHED"} and files == ["UE_body.dna", "UE_face_curves.json", "UE_head.dna",
                                          "mfb_import_face_curves.py"] and "Left out" not in msg,
          ", ".join(files) + " " + msg.strip())
    # the operator reads the context's selection: a script passes its own, whatever the viewport has selected
    env = bpy.data.objects.new("Envelope", bpy.data.meshes.new("Envelope"))
    env.data.from_pydata([tuple(chest), tuple(chest + Vector((.05, 0, 0))), tuple(chest + Vector((0, .05, 0)))],
                         [], [(0, 1, 2)])
    sc.collection.objects.link(env)
    emod = env.modifiers.new("Armature", "ARMATURE")
    emod.object = arm
    emod.use_vertex_groups, emod.use_bone_envelopes = False, True
    head_mesh = next(o for o in arm.children if o.type == "MESH" and o.get("mfb_role") == "head")
    both = bpy.data.objects.new("Both", env.data.copy())      # envelopes and vertex groups, but no bone group
    sc.collection.objects.link(both)
    bmod = both.modifiers.new("Armature", "ARMATURE")
    bmod.object = arm
    bmod.use_vertex_groups = bmod.use_bone_envelopes = True
    head_mesh.select_set(True)                # selected in the viewport, not in the script's override
    envd = exp / "envelope"
    with bpy.context.temp_override(selected_objects=[env, both]):
        r, msg = export(envd, selected_only=True, skeleton="BODY")
    files = sorted(p.name for p in envd.iterdir()) if envd.exists() else []
    check("a script's selection override is the selection: no head mesh, so no head DNA or face curves",
          r == {"FINISHED"} and files == ["UE.fbx", "UE_body.dna"] and "Prop" not in msg, ", ".join(files))
    unskinned = next((ln for ln in msg.splitlines() if "Written without skin weights" in ln), "")
    enveloped = next((ln for ln in msg.splitlines() if "envelopes" in ln), "")
    check("meshes the FBX can't skin are named: envelopes only, or no weight on a bone",
          "Envelope" in unskinned and "Both" in unskinned, msg.strip())
    check("envelope deformation is named as left out of the FBX", "Envelope" in enveloped and "Both" in enveloped,
          msg.strip())
    head_mesh.select_set(False)
    # a garment fitted to a scaled rig stays on its bones
    arm.scale = (1.1, 1.1, 1.1)
    bpy.context.view_layer.update()
    to_rig = arm.matrix_world.inverted() @ garment.matrix_world
    # where the vertex sits from spine_03, in the rig's space turned to the world, without the rig's scale
    fitted = arm.matrix_world.to_quaternion() @ (to_rig @ garment.data.vertices[0].co
                                                 - arm.data.bones["spine_03"].head_local)
    scaled = exp / "scaled"
    with bpy.context.temp_override(selected_objects=[garment]):
        r, msg = export(scaled, selected_only=True, skeleton="BODY", dna=False)
    arm.scale = (1, 1, 1)
    bpy.context.view_layer.update()
    check("scaled rig: exported", r == {"FINISHED"} and (scaled / "UE.fbx").exists(), msg.strip())
    bare = exp / "bare"
    nomesh = arm.copy()                          # a skeleton with no mesh, not a live rig
    for k in list(nomesh.keys()):
        del nomesh[k]
    sc.collection.objects.link(nomesh)
    r, msg = export(bare, armature=nomesh.name, dna=False, animation=False)
    bpy.data.objects.remove(nomesh)
    check("a full export of a skeleton without meshes still writes its FBX",
          r == {"FINISHED"} and bare.exists() and any(p.suffix == ".fbx" for p in bare.iterdir()), msg.strip())
    # a child whose Armature modifier is off: the FBX holds it unskinned, as the warning says
    loose = bpy.data.objects.new("Loose", garment.data.copy())
    sc.collection.objects.link(loose)
    loose.parent = arm
    loose.matrix_parent_inverse = arm.matrix_world.inverted()
    for vg in garment.vertex_groups:
        loose.vertex_groups.new(name=vg.name)
    loose.vertex_groups["spine_03"].add([0, 1, 2, 3, 4, 5], 1.0, "REPLACE")
    lmod = loose.modifiers.new("Armature", "ARMATURE")
    lmod.object = arm
    lmod.show_viewport = lmod.show_render = False
    # children of the rig that Blender doesn't deform with it: a modifier on another rig, or on no object
    elsewhere_rig = bpy.data.objects.new("ElsewhereRig", bpy.data.armatures.new("ElsewhereRig"))
    sc.collection.objects.link(elsewhere_rig)
    kids = {}
    for kname, kobj in (("OnOther", elsewhere_rig), ("OnNothing", None)):
        k = bpy.data.objects.new(kname, loose.data)
        sc.collection.objects.link(k)
        k.parent = arm
        k.matrix_parent_inverse = arm.matrix_world.inverted()
        k.vertex_groups.new(name="spine_03").add([0, 1, 2, 3, 4, 5], 1.0, "REPLACE")
        k.modifiers.new("Armature", "ARMATURE").object = kobj
        kids[kname] = k
    loosed = exp / "loose"
    with bpy.context.temp_override(selected_objects=[loose, *kids.values()]):
        r, msg = export(loosed, selected_only=True, dna=False)
    unskinned = next((ln for ln in msg.splitlines() if "Written without skin weights" in ln), "")
    check("children the rig doesn't deform (modifier off, on another rig, on nothing) are named as unskinned",
          r == {"FINISHED"} and all(n in unskinned for n in ("Loose", "OnOther", "OnNothing")), msg.strip())
    for k in (loose, *kids.values()):
        bpy.data.objects.remove(k)
    er_data = elsewhere_rig.data
    bpy.data.objects.remove(elsewhere_rig)
    bpy.data.armatures.remove(er_data)
    # an object constraint moves the garment: baked once, not twice
    target = bpy.data.objects.new("Target", None)
    sc.collection.objects.link(target)
    target.location = chest + Vector((0, 0, .3))
    held = bpy.data.objects.new("Held", garment.data.copy())
    sc.collection.objects.link(held)
    for vg in garment.vertex_groups:
        held.vertex_groups.new(name=vg.name)
    held.vertex_groups["spine_03"].add(list(range(8)), 1.0, "REPLACE")
    hmod = held.modifiers.new("Armature", "ARMATURE")
    hmod.object = arm
    con = held.constraints.new("COPY_LOCATION")
    con.target = target
    bpy.context.view_layer.update()
    held_rel = (held.matrix_world @ held.data.vertices[0].co) - (arm.matrix_world @ arm.data.bones["spine_03"].head_local)
    heldd = exp / "held"
    with bpy.context.temp_override(selected_objects=[held]):
        r, msg = export(heldd, selected_only=True, dna=False)
    check("constrained garment: exported", r == {"FINISHED"}, msg.strip())
    lone = bpy.data.objects.new("Lone", garment.data.copy())   # face-joint weights, but no Armature modifier
    sc.collection.objects.link(lone)
    lone.vertex_groups.new(name=facial).add([0], 1.0, "REPLACE")
    lone_lost = export_ue.export_character_fbx(exp / "lone.fbx", arm, [lone], export_ue.body_joints(arm), strict=True)
    lone_data = lone.data
    bpy.data.objects.remove(lone)
    bpy.data.meshes.remove(lone_data)
    check("an unskinned mesh isn't counted as losing weights to Body Only", lone_lost == {}, str(lone_lost))
    # a script: a prepared copy of the rig, meshes still bound to the original, and one-shot iterators
    prep = arm.copy()
    prep.data = arm.data.copy()
    for k in list(prep.keys()):
        del prep[k]
    sc.collection.objects.link(prep)
    scripted = exp / "scripted.fbx"
    lost = export_ue.export_character_fbx(scripted, prep, iter([garment]), iter(export_ue.body_joints(arm)))
    prep_data = prep.data
    bpy.data.objects.remove(prep)
    bpy.data.armatures.remove(prep_data)
    check("export_character_fbx with iterators counts the lost vertices", lost == {"Garment": 1}, str(lost))
    rest_before = {b.name: (arm.matrix_world @ b.matrix_local).copy() for b in arm.data.bones if b.name in body_parents}

    reset_scene()
    bpy.ops.import_scene.fbx(filepath=str(exp / "UE.fbx"))
    arms = [o for o in bpy.data.objects if o.type == "ARMATURE"]
    meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    check("character FBX reads back", len(arms) == 1 and len(arms[0].data.bones) > 1000 and len(meshes) >= 9,
          f"{len(arms[0].data.bones) if arms else 0} bones, {len(meshes)} meshes")
    full_rest = {b.name: (arms[0].matrix_world @ b.matrix_local).copy() for b in arms[0].data.bones
                 if b.name in body_parents} if arms else {}
    reset_scene()
    bpy.ops.import_scene.fbx(filepath=str(cloth / "UE.fbx"))
    arms = [o for o in bpy.data.objects if o.type == "ARMATURE"]
    meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    bones = arms[0].data.bones if arms else []
    check("clothes FBX: the body DNA's joints and hierarchy, nothing else",
          len(arms) == 1 and {b.name for b in bones} == set(body_names)
          and all((b.parent.name if b.parent else None) == body_parents[b.name] for b in bones),
          f"{len(bones)} bones, body DNA {len(body_names)}")
    worst = max((max(abs(x - y) for ra, rb in zip(full_rest[b.name], b_rest) for x, y in zip(ra, rb))
                 for b in bones for b_rest in [arms[0].matrix_world @ b.matrix_local] if b.name in full_rest),
                default=1.0)
    check("clothes FBX: the reference pose is the full export's", len(full_rest) == len(body_names) and worst < 1e-4,
          f"largest difference {worst:.2e}")
    head_m = full_rest.get("spine_03")
    check("the rest pose matches the rig in Blender", head_m is not None
          and (head_m.translation - rest_before["spine_03"].translation).length < 1e-4)
    g = meshes[0] if len(meshes) == 1 else None
    groups = {vg.name for vg in g.vertex_groups} if g else set()
    unweighted = [v.index for v in g.data.vertices if not v.groups] if g else None
    check("clothes FBX: the garment alone, skinned to the body joints",
          g is not None and groups and groups <= set(body_names)
          and any(m.type == "ARMATURE" and m.object == arms[0] for m in g.modifiers) and len(unweighted) == 1,
          f"{[o.name for o in meshes]}, groups {sorted(groups)}, {unweighted} unweighted")
    reset_scene()
    bpy.ops.import_scene.fbx(filepath=str(scaled / "UE.fbx"))
    sarm = next((o for o in bpy.data.objects if o.type == "ARMATURE"), None)
    sg = next((o for o in bpy.data.objects if o.type == "MESH"), None)
    if sarm and sg:
        rel = (sg.matrix_world @ sg.data.vertices[0].co) - (sarm.matrix_world @ sarm.data.bones["spine_03"].head_local)
        check("scaled rig: the garment keeps its place on the bones", (rel - fitted).length < 1e-4,
              f"{(rel - fitted).length:.2e} m off")
    else:
        check("scaled rig: the garment keeps its place on the bones", False, "nothing read back")

    def read_back(path):
        reset_scene()
        bpy.ops.import_scene.fbx(filepath=str(path))
        a = next((o for o in bpy.data.objects if o.type == "ARMATURE"), None)
        return a, [o for o in bpy.data.objects if o.type == "MESH"]
    la, lm = read_back(loosed / "UE.fbx")
    check("the FBX holds those children unskinned, as reported",
          len(lm) == 3 and not any(m.type == "ARMATURE" for o in lm for m in o.modifiers)
          and not any(o.vertex_groups for o in lm),
          f"{[(o.name, [m.type for m in o.modifiers], len(o.vertex_groups)) for o in lm]}")
    ha, hm = read_back(heldd / "UE.fbx")
    if ha and len(hm) == 1:
        rel = (hm[0].matrix_world @ hm[0].data.vertices[0].co) - (ha.matrix_world @ ha.data.bones["spine_03"].head_local)
        check("constrained garment: where it stands in Blender, from its bone", (rel - held_rel).length < 1e-4,
              f"{(rel - held_rel).length:.2e} m off")
    else:
        check("constrained garment: where it stands in Blender, from its bone", False, "nothing read back")
    pa, pm = read_back(scripted)
    check("a prepared rig copy: the garment bound to the original is skinned to the copy, body joints only",
          pa is not None and len(pm) == 1 and {vg.name for vg in pm[0].vertex_groups} == {"head", "spine_03"}
          and any(m.type == "ARMATURE" and m.object == pa for m in pm[0].modifiers)
          and {b.name for b in pa.data.bones} == set(body_names),
          f"{len(pa.data.bones) if pa else 0} bones, {[o.name for o in pm]}")
    if template and Path(template).exists():
        # morph target names, on a head with blend shapes (the archetype face has none)
        from mfb.core.fbx_names import object_names
        reset_scene()
        res = assemble(AssembleOptions(head_dna=template, name="MT", materials=False))
        tout = out / "morph_names"
        tout.mkdir(exist_ok=True)
        r = bpy.ops.mfb.export_unreal(directory=str(tout), armature=res["armatures"]["head"].name,
                                      animation=False, dna=False)
        head_dna = read_dna(template)
        hd = head_dna.definition
        want = {f"{hd.mesh_names[mi]}__{hd.blend_shape_channel_names[t.channel]}"
                for mi in hd.lod_meshes.for_lod(0).tolist() for t in head_dna.meshes[mi].blend_shapes}
        channels = {n for n, c in object_names(tout / "MT.fbx") if c == "SubDeformer" and "__" in n}
        long = [n for n in want if len(n.encode()) > 63]
        check("FBX morph targets carry RigLogic's <mesh>__<channel> names, full length",
              r == {"FINISHED"} and want and channels == want,
              f"{len(channels)}/{len(want)} names, {len(long)} longer than Blender's 63 bytes, "
              f"missing {sorted(want - channels)[:2]}, extra {sorted(channels - want)[:2]}")
        keys = [k.name for o in bpy.data.objects if o.type == "MESH" and o.data.shape_keys
                for k in o.data.shape_keys.key_blocks]
        check("the scene's shape keys keep their names", keys and not any(k.startswith("mfbmorph") for k in keys))
except Exception:
    traceback.print_exc(); results.append(False)
finally:
    if "exp_dir" in globals():
        exp_dir.cleanup()
print(f"RESULT {sum(results)}/{len(results)} passed")
