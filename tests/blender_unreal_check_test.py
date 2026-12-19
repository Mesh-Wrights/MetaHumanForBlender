"""Headless test of the Ready for Unreal Check (blender/unreal_check.py):
blender -b --factory-startup --python tests/blender_unreal_check_test.py -- <archetype folder> <out> <template head .dna>

A character fresh from the Character Assembler passes every check; each problem then makes its own line an error or
a warning, Select and Fix do what they say, and Export to Unreal runs the check without stopping for it.
"""
import sys
import traceback
from pathlib import Path
from types import SimpleNamespace as NS

import bmesh
import bpy
import numpy as np
from mathutils import Vector

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "addon"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _testutil import reset_scene  # noqa: E402
import mfb  # noqa: E402
from mfb.blender import export_ue, game_lod, pose_ui, rig, unreal_check  # noqa: E402
from mfb.blender.assemble import AssembleOptions, assemble, scan_folder  # noqa: E402
from mfb.blender.build import PROP_DNA_PATH, SHAPE_CHANNELS  # noqa: E402
from mfb.blender.ctx import set_mode  # noqa: E402
from mfb.core import expression as X  # noqa: E402
from mfb.core import unreal_check as U  # noqa: E402
from mfb.dna.reader import read_dna  # noqa: E402
from mfb.dna.writer import write_dna  # noqa: E402

folder, out, template = sys.argv[sys.argv.index("--") + 1:][:3]
out = Path(out)
out.mkdir(parents=True, exist_ok=True)
reset_scene()
mfb.register()
results = []


def check(label, cond, detail=""):
    results.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{' - ' + detail if detail else ''}")


def line(lines, cid):
    return next(ln for ln in lines if ln.check == cid)


def stored(cid):
    return next(ln for ln in bpy.context.scene.mfb_unreal_check.lines if ln.check == cid)


def index(cid):
    return [ln.check for ln in bpy.context.scene.mfb_unreal_check.lines].index(cid)


def show(ln):
    return f"{ln.level}: {ln.text}"


def panel_check():
    return unreal_check.check(bpy.context)


def mesh_box(name, centre, size=0.1):
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(centre + Vector(d) * size) for d in
                    ((-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0), (-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1))],
                   [], [(0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4), (2, 3, 7, 6)])
    obj = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(obj)
    return obj


class Layout:
    """Records what a panel draws, in background mode, where Blender gives no layout."""

    def __init__(self, calls=None):
        self.calls = [] if calls is None else calls
        self.alert = False

    def label(self, text="", icon="NONE"):
        self.calls.append(("label", text, icon))

    def prop(self, data, attr, **kw):
        self.calls.append(("prop", attr, kw.get("text")))

    def operator(self, idname, text="", icon="NONE", **kw):
        op = NS()
        self.calls.append(("op", idname, text, op))
        return op

    def box(self):
        return Layout(self.calls)

    row = column = lambda self, align=False: Layout(self.calls)


def draw_panel():
    rec = Layout()
    export_ue.MFB_PT_export.draw(NS(layout=rec), bpy.context)
    return rec.calls


try:
    sc = bpy.context.scene
    scan = scan_folder(folder)
    res = assemble(AssembleOptions(head_dna=scan.head, body_dna=scan.body, name="UE", materials=False))
    arm = res["armatures"]["head"]
    layer = bpy.context.view_layer
    head = next(o for o in arm.children if o.data.name.split(".")[0] == "head_lod0_mesh")

    # --- a character fresh from the assembler: every line fine (the negative case of each check)
    calls = draw_panel()
    check("the panel: Character, Export to Unreal (the rig as the export finds it), Check, no result yet",
          [c[1] for c in calls if c[0] in ("prop", "op")] == ["armature", "mfb.export_unreal", "mfb.unreal_check"]
          and next(c[3] for c in calls if c[0] == "op" and c[1] == "mfb.export_unreal").armature == "",
          str([c[:2] for c in calls]))
    before = (sc.frame_current, sc.frame_start, sc.frame_end, bpy.context.mode, len(bpy.data.objects),
              [o.name for o in bpy.context.selected_objects], layer.objects.active)
    r = bpy.ops.mfb.unreal_check()
    lines = [U.Line(ln.check, ln.level, ln.text) for ln in sc.mfb_unreal_check.lines]
    check("Check: one line per check, in order", r == {"FINISHED"} and [ln.check for ln in lines]
          == [c for c, _ in U.CHECKS], str([ln.check for ln in lines]))
    check("a fresh character is ready for Unreal: every line fine", all(ln.level == U.OK for ln in lines),
          "; ".join(show(ln) for ln in lines if ln.level != U.OK))
    check("Check changes nothing in the scene: frames, mode, objects, selection",
          before == (sc.frame_current, sc.frame_start, sc.frame_end, bpy.context.mode, len(bpy.data.objects),
                     [o.name for o in bpy.context.selected_objects], layer.objects.active))
    check("the result is kept, for the character checked", sc.mfb_unreal_check.checked == arm
          and not sc.mfb_unreal_check.at_export)
    check("fine lines say what they found", "One character" in line(lines, "CHARACTERS").text
          and "share one skeleton" in line(lines, "SKELETONS").text and "No face keys" in line(lines, "ANIMATION").text
          and "Game LOD 0" in line(lines, "LOD").text, "; ".join(ln.text for ln in lines))
    calls = draw_panel()
    check("the panel draws the result: no Select or Fix on fine lines", sum(c[0] == "label" and c[2] == "CHECKMARK"
          for c in calls) == 7 and not any(c[0] == "op" and c[1] != "mfb.export_unreal" and c[1] != "mfb.unreal_check"
                                           for c in calls))

    # --- Characters: a second one, first by name
    other = bpy.data.objects.new("AAA_rig", bpy.data.armatures.new("AAA_rig"))
    other["mfb_role"] = "combined"
    sc.collection.objects.link(other)
    for o in bpy.context.selected_objects:
        o.select_set(False)
    layer.objects.active = head
    lines = panel_check()
    ln = line(lines, "CHARACTERS")
    check("two characters, the export takes the first by name: a warning", ln.level == U.WARNING
          and "AAA_rig" in ln.text and sc.mfb_unreal_check.checked == other, show(ln))
    check("... its Fix picks the active object's character", ln.fix == "PICK" and ln.fix_arg == arm.name, show(ln))
    check("... the Fix button tells what it does", arm.name in unreal_check.MFB_OT_unreal_check_fix.description(
        bpy.context, NS(index=index("CHARACTERS"))))
    r = bpy.ops.mfb.unreal_check_select(index=index("CHARACTERS"))
    check("Select selects the rig the export takes", r == {"FINISHED"} and other.select_get()
          and layer.objects.active == other)
    layer.objects.active = head
    r = bpy.ops.mfb.unreal_check_fix(index=index("CHARACTERS"))
    check("Fix: Character is the active object's, and the check runs again: fine", r == {"FINISHED"}
          and sc.mfb_unreal_check.armature == arm and stored("CHARACTERS").level == U.OK
          and sc.mfb_unreal_check.checked == arm, show(stored("CHARACTERS")))
    rig_of = export_ue.MFB_OT_export_unreal._rig
    check("with Character picked, Export to Unreal exports it", rig_of(
        NS(armature="", selected_only=False, character=True), []) == (arm, ""))
    prop = mesh_box("AAA_prop", Vector((0, 0, 0)))
    prop.parent = other
    check("... but with Selected Meshes Only, the selection's character comes first", rig_of(
        NS(armature="", selected_only=True, character=True), [prop]) == (other, ""))
    bpy.data.objects.remove(prop)
    sc.mfb_unreal_check.armature = None
    layer.objects.active = None
    ln = line(panel_check(), "CHARACTERS")
    check("no active character: no Fix", ln.level == U.WARNING and not ln.fix, show(ln))
    bpy.data.objects.remove(other)
    check("one character again: fine", line(panel_check(), "CHARACTERS").level == U.OK)

    # --- Clothes
    chest = arm.matrix_world @ arm.data.bones["spine_03"].head_local
    garment = mesh_box("Garment", chest)
    garment.vertex_groups.new(name="spine_03").add(list(range(7)), 1.0, "REPLACE")    # vertex 7: no weight
    garment.vertex_groups.new(name="not_a_bone").add([7], 1.0, "REPLACE")
    garment.modifiers.new("Armature", "ARMATURE").object = arm
    ln = line(panel_check(), "CLOTHES")
    check("a vertex without weights: a warning naming the mesh and the count", ln.level == U.WARNING
          and "Garment (1)" in ln.text and ln.vertices and not ln.fix, show(ln))
    r = bpy.ops.mfb.unreal_check_select(index=index("CLOTHES"))
    sel = []
    if bpy.context.mode == "EDIT_MESH":
        bm = bmesh.from_edit_mesh(garment.data)
        sel = [v.index for v in bm.verts if v.select]
    check("Select shows that vertex, in Edit Mode", r == {"FINISHED"} and bpy.context.mode == "EDIT_MESH"
          and sel == [7], f"{bpy.context.mode} {sel}")
    set_mode(garment, "OBJECT")
    garment.vertex_groups["spine_03"].add([7], 1.0, "REPLACE")
    check("weighted: fine", line(panel_check(), "CLOTHES").level == U.OK, show(line(panel_check(), "CLOTHES")))
    hat = mesh_box("Hat", chest + Vector((0, 0, 0.5)))
    hat.parent = arm                                     # the rig's child, no Armature modifier: not skinned
    scarf = mesh_box("Scarf", chest + Vector((0, 0, 0.3)))
    scarf[rig.PROP_BOUND] = True                         # bound once with Bind to Body, its modifier gone since
    ln = line(panel_check(), "CLOTHES")
    check("not skinned, and bound but left out: one warning naming both", ln.level == U.WARNING and "Hat" in ln.text
          and "Scarf" in ln.text and "left out" in ln.text, show(ln))
    r = bpy.ops.mfb.unreal_check_select(index=index("CLOTHES"))
    check("Select: the vertices that won't follow, those of the unskinned mesh all; not a mesh the export leaves "
          "out", r == {"FINISHED"} and bpy.context.mode == "EDIT_MESH" and hat in bpy.context.objects_in_mode
          and garment not in bpy.context.objects_in_mode and scarf not in bpy.context.objects_in_mode,
          str([o.name for o in bpy.context.objects_in_mode]))
    set_mode(hat, "OBJECT")
    check("... and in object data, every vertex of the unskinned mesh is selected",
          all(v.select for v in hat.data.vertices))

    # Export runs the check, warns, and doesn't stop
    exp = out / "export_clothes"
    r = bpy.ops.mfb.export_unreal(directory=str(exp), armature=arm.name, dna=False, animation=False)
    st = sc.mfb_unreal_check
    check("export with a warning: written all the same, the check kept for the panel", r == {"FINISHED"}
          and (exp / "UE.fbx").is_file() and st.at_export and stored("CLOTHES").level == U.WARNING,
          show(stored("CLOTHES")))
    check("at export, the check uses its settings: no face curves written", "Face Animation Curves is off"
          in stored("ANIMATION").text, stored("ANIMATION").text)
    found = unreal_check.at_export(NS(armature=arm.name, character=True, animation=False, frame_start=-1,
                                      frame_end=-1), bpy.context, arm, None)
    check("what the export reports: the count and the lines, and where to look",
          found.startswith("Ready for Unreal Check: 1 warning (Clothes)") and "panel" in found, found)
    first = bpy.data.objects.new("AAA_rig", bpy.data.armatures.new("AAA_rig"))   # a character before UE by name
    first["mfb_role"] = "combined"
    sc.collection.objects.link(first)
    unreal_check.at_export(NS(armature="", character=True, animation=False, frame_start=-1, frame_end=-1),
                           bpy.context, arm, None)
    check("at export, a rig neither named, picked nor selected: Characters warns", stored("CHARACTERS").level
          == U.WARNING, show(stored("CHARACTERS")))
    hat.select_set(True)
    found = unreal_check.at_export(NS(armature="", character=True, animation=False, frame_start=-1,
                                      frame_end=-1), bpy.context, arm, [hat])
    check("Selected Meshes Only: bound meshes outside the selection aren't named, the selection's rig counts as "
          "picked", "Scarf" not in stored("CLOTHES").text and "Hat" in stored("CLOTHES").text
          and stored("CHARACTERS").level == U.OK and "2 characters" in stored("CHARACTERS").text,
          show(stored("CHARACTERS")))
    bpy.data.objects.remove(first)
    for o in (hat, scarf, garment):
        bpy.data.objects.remove(o)

    # --- Meshes: a vertex added
    eye = next(o for o in arm.children if o.data.name.split(".")[0] == "eyeLeft_lod0_mesh")
    own = eye.data
    eye.data = own.copy()
    bm = bmesh.new()
    bm.from_mesh(eye.data)
    bm.verts.new((0, 0, 0))
    bm.to_mesh(eye.data)
    bm.free()
    ln = line(panel_check(), "MESHES")
    check("a vertex added: an error with both counts, Select shows the mesh", ln.level == U.ERROR
          and eye.name in ln.text and str(len(own.vertices)) in ln.text and ln.objects == [eye.name]
          and not ln.fix, show(ln))
    exp = out / "export_meshes"
    r = bpy.ops.mfb.export_unreal(directory=str(exp), armature=arm.name, dna=False, animation=False)
    check("export with an error: written all the same", r == {"FINISHED"} and (exp / "UE.fbx").is_file()
          and stored("MESHES").level == U.ERROR)
    bpy.ops.mfb.unreal_check()
    r = bpy.ops.mfb.unreal_check_select(index=index("MESHES"))
    check("Select selects the mesh, in Object Mode", r == {"FINISHED"} and bpy.context.mode == "OBJECT"
          and eye.select_get() and layer.objects.active == eye)
    changed = eye.data
    eye.data = own
    bpy.data.meshes.remove(changed)
    check("as assembled: fine", line(panel_check(), "MESHES").level == U.OK)

    # --- DNA
    head_dna = arm["mfb_head_dna"]
    arm["mfb_head_dna"] = str(out / "gone_head.dna")
    ln = line(panel_check(), "DNA")
    check("a missing DNA file: an error naming it", ln.level == U.ERROR and "gone_head.dna" in ln.text, show(ln))
    bad = read_dna(head_dna)
    bad.definition.joint_names[1] = bad.definition.joint_names[0]
    write_dna(bad, out / "duplicate_joint.dna")
    arm["mfb_head_dna"] = str(out / "duplicate_joint.dna")
    ln = line(panel_check(), "DNA")
    check("a DNA RigLogic can't run: an error (Validate's RigLogic checks)", ln.level == U.ERROR
          and "not unique" in ln.text, show(ln))
    moved = read_dna(head_dna)
    parents = moved.definition.joint_parents
    leaf = next(j for j in range(len(parents) - 1, 0, -1) if j not in set(int(p) for p in parents))
    parents[leaf] = 0 if int(parents[leaf]) != 0 else 1
    write_dna(moved, out / "reparented.dna")
    arm["mfb_head_dna"] = str(out / "reparented.dna")
    arm[pose_ui.ORIGINAL_PROP.format(kind="head")] = head_dna
    ln = line(panel_check(), "DNA")
    check("joints that differ from the original: a warning (Validate's MetaHuman Creator checks)",
          ln.level == U.WARNING and "hierarchy" in ln.text, show(ln))
    arm["mfb_head_dna"] = head_dna
    del arm[pose_ui.ORIGINAL_PROP.format(kind="head")]
    check("the files as assembled: fine", line(panel_check(), "DNA").level == U.OK)

    # --- Animation
    board = bpy.data.objects[arm[rig.PROP_BOARD_NAME]]
    jaw = board.pose.bones["CTRL_C_jaw"]
    sc.frame_start, sc.frame_end = 1, 250
    jaw.keyframe_insert("location", index=1, frame=300)
    jaw.keyframe_insert("location", index=1, frame=320)
    ln = line(panel_check(), "ANIMATION")
    check("face keys only after the range: a warning, Fix sets the range to them", ln.level == U.WARNING
          and "300-320" in ln.text and ln.fix == "RANGE", show(ln))
    r = bpy.ops.mfb.unreal_check_fix(index=index("ANIMATION"))
    check("Fix: the scene's range is the keys', and the line is fine", r == {"FINISHED"}
          and (sc.frame_start, sc.frame_end) == (300, 320) and stored("ANIMATION").level == U.OK,
          f"{sc.frame_start}-{sc.frame_end} {show(stored('ANIMATION'))}")
    ln = line(unreal_check.run(bpy.context, arm, unreal_check.Options(frame_start=1, frame_end=10, chosen=True)),
              "ANIMATION")
    check("the export's own frames: a warning without a Fix", ln.level == U.WARNING and not ln.fix, show(ln))
    ln = line(unreal_check.run(bpy.context, arm, unreal_check.Options(frame_start=10, frame_end=5, chosen=True)),
              "ANIMATION")
    check("End before Start: an error (the export stops there)", ln.level == U.ERROR and "before Start" in ln.text,
          show(ln))
    arm[rig.PROP_BAKE] = {"frames": [1, 2]}
    ln = line(panel_check(), "ANIMATION")
    check("baked: an error (the export stops there)", ln.level == U.ERROR and "Un-bake" in ln.text, show(ln))
    del arm[rig.PROP_BAKE]
    arm[rig.PROP_DRIVE] = "RAW"
    root = arm.pose.bones[rig.FACE_ROOT]
    attr = next(k for k in root.keys() if isinstance(root[k], float))
    root.keyframe_insert(f'["{attr}"]', frame=400)
    root.keyframe_insert(f'["{attr}"]', frame=410)
    ln = line(panel_check(), "ANIMATION")
    check("Raw Attributes: the face root's keys count, not the board's", ln.level == U.WARNING
          and "400-410" in ln.text, show(ln))
    arm[rig.PROP_DRIVE] = "BOARD"
    board.animation_data_clear()
    check("no face keys: fine", "No face keys" in line(panel_check(), "ANIMATION").text)
    sc.frame_start, sc.frame_end = 1, 250

    # --- Level of detail, on a head with its blend shapes (the template)
    tres = assemble(AssembleOptions(head_dna=template, name="T", materials=False, lods={0, 1}))
    tarm = tres["armatures"]["head"]
    opts = unreal_check.Options(chosen=True)
    lines = unreal_check.run(bpy.context, tarm, opts)
    check("the template head is ready too", all(ln.level == U.OK for ln in lines),
          "; ".join(show(ln) for ln in lines if ln.level != U.OK))
    tarm[game_lod.PROP_GAME_LOD] = 1
    ln = line(unreal_check.run(bpy.context, tarm, opts), "LOD")
    check("game LOD 1, nothing changed: fine", ln.level == U.OK and "no shape was changed" in ln.text, show(ln))
    dna = pose_ui.working_dna(tarm, "head")
    check("LOD channels count what lod_reach counts", len(X.lod_channels(dna, 0)) == X.lod_reach(dna, 0).shapes_total
          and len(X.lod_channels(dna, 1)) == X.lod_reach(dna, 1).shapes_total)
    mesh0 = int(dna.definition.lod_meshes.for_lod(0)[0])
    shown = set(X.lod_channels(dna, 0).tolist())
    t = next(t for t in dna.meshes[mesh0].blend_shapes if t.channel in shown)
    t.deltas = t.deltas + np.float32(0.5)
    pose_ui._write_working_copies([(tarm, "head")])
    sculpted = dna.definition.blend_shape_channel_names[t.channel]
    ln = line(unreal_check.run(bpy.context, tarm, opts), "LOD")
    check("a shape changed that game LOD 1 doesn't show: a warning naming it", ln.level == U.WARNING
          and sculpted in ln.text and "1 of the 1" in ln.text, show(ln))
    pose_ui.forget_dna(tarm, "head")                         # read from the file, as after reopening the .blend
    ln = line(unreal_check.run(bpy.context, tarm, opts), "LOD")
    check("... the same read from the working copy's file", ln.level == U.WARNING and sculpted in ln.text, show(ln))
    check("... and the DNA line: shapes changed, joints and meshes as the original: fine",
          line(unreal_check.run(bpy.context, tarm, opts), "DNA").level == U.OK,
          show(line(unreal_check.run(bpy.context, tarm, opts), "DNA")))
    tarm[game_lod.PROP_GAME_LOD] = 0
    check("game LOD 0 shows it: fine", line(unreal_check.run(bpy.context, tarm, opts), "LOD").level == U.OK)
    thead = next(o for o in tarm.children if o.get(SHAPE_CHANNELS))
    named_by = thead[PROP_DNA_PATH]
    thead[PROP_DNA_PATH] = str(out / "moved_template.dna")
    ln = line(unreal_check.run(bpy.context, tarm, opts), "DNA")
    check("the DNA that names the morph targets is missing: an error, Select shows the mesh", ln.level == U.ERROR
          and "morph targets" in ln.text and thead.name in ln.objects, show(ln))
    thead[PROP_DNA_PATH] = named_by

    # --- Separate skeletons, assembled for real (Combine Skeletons off)
    sc.mfb_unreal_check.armature = None
    split = assemble(AssembleOptions(head_dna=scan.head, body_dna=scan.body, name="Split", materials=False,
                                     combine_skeletons=False, blend_shapes=False, face_board=False, body_rig=False))
    body_rig, head_rig = split["armatures"]["body"], split["armatures"]["head"]
    groups = unreal_check.character_groups()
    check("a character's two skeletons count as one character", len(groups) == 3
          and [body_rig, head_rig] in groups, str([[r.name for r in g] for g in groups]))
    lines = panel_check()
    ln = line(lines, "SKELETONS")
    check("separate skeletons, the export takes the body's: an error, Fix turns on Combine Skeletons",
          sc.mfb_unreal_check.checked == body_rig and ln.level == U.ERROR and "no head DNA" in ln.text
          and ln.fix == "COMBINE" and set(ln.objects) == {body_rig.name, head_rig.name}, show(ln))
    sc.mfb_assembler.combine_skeletons = False
    r = bpy.ops.mfb.unreal_check_fix(index=index("SKELETONS"))
    check("Fix: Combine Skeletons is on for the next assembly", r == {"FINISHED"}
          and sc.mfb_assembler.combine_skeletons)
    ln = line(unreal_check.run(bpy.context, head_rig, unreal_check.Options(chosen=True)), "SKELETONS")
    check("the head's skeleton: an error, the body left out", ln.level == U.ERROR and "body" in ln.text, show(ln))
    check("the combined character beside it: fine",
          line(unreal_check.run(bpy.context, arm, unreal_check.Options(chosen=True)), "SKELETONS").level == U.OK)
    calls = draw_panel()
    check("the panel shows Select and Fix where a line has them", any(
        c[0] == "op" and c[1] == "mfb.unreal_check_fix" for c in calls) and any(
        c[0] == "op" and c[1] == "mfb.unreal_check_select" for c in calls)
        and any(c[0] == "label" and c[2] == "CANCEL" for c in calls))
except Exception:
    traceback.print_exc()
    check("no exception", False)

print(f"{sum(results)} passed, {len(results) - sum(results)} failed")
