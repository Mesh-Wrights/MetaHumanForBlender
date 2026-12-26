"""Headless test of the Ready for Unreal Check (blender/unreal_check.py):
blender -b --factory-startup --python tests/blender_unreal_check_test.py -- <archetype folder> <out> <template head .dna>

A character fresh from the Character Assembler passes every check; each problem then makes its own line an error or
a warning, Select and Fix do what they say, and Export to Unreal runs the check without stopping for it.

The archetype's own head and body don't put the joints they share at the same place (#122), which the check says: the
character is assembled with a copy of the body whose joints are the head's there.
"""
import copy
import json
import shutil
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
from mfb.blender.build import PROP_DNA_PATH, PROP_ROLE, SHAPE_CHANNELS  # noqa: E402
from mfb.blender.ctx import set_mode  # noqa: E402
from mfb.core import expression as X  # noqa: E402
from mfb.core import unreal_check as U  # noqa: E402
from mfb.core.skeleton import local_matrices, world_matrices  # noqa: E402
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


def rest(dna):
    d = dna.definition
    return world_matrices(local_matrices(d.neutral_translations, d.neutral_rotations), d.joint_parents)


def lined_up(body, head):
    """The body DNA with each joint it shares with the head at the head's place, the others where they were."""
    d, w, places = body.definition, rest(body), dict(zip(head.definition.joint_names, rest(head)[:, :3, 3]))
    at = np.array([places.get(n, w[j, :3, 3]) for j, n in enumerate(d.joint_names)])
    for j, p in enumerate(int(p) for p in d.joint_parents):
        if p != j:
            d.neutral_translations[j] = w[p, :3, :3].T @ (at[j] - at[p])
    return body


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


EXPORT_OPS = ("mfb.export_unreal", "mfb.import_animation", "mfb.save_unreal_scripts")   # the panel's own, over Check


def draw_panel():
    rec = Layout()
    export_ue.MFB_PT_export.draw(NS(layout=rec), bpy.context)
    return rec.calls


try:
    sc = bpy.context.scene
    scan = scan_folder(folder)
    archetype_body, scan.body = scan.body, str(out / "lined_up_body.dna")
    write_dna(lined_up(read_dna(archetype_body), read_dna(scan.head, blend_shapes=False)), scan.body)
    res = assemble(AssembleOptions(head_dna=scan.head, body_dna=scan.body, name="UE", materials=False))
    arm = res["armatures"]["head"]
    layer = bpy.context.view_layer
    head = next(o for o in arm.children if o.data.name.split(".")[0] == "head_lod0_mesh")

    # --- a character fresh from the assembler: every line fine (the negative case of each check)
    calls = draw_panel()
    check("the panel: Character, Export to Unreal (the rig as the export finds it), Check, no result yet",
          [c[1] for c in calls if c[0] in ("prop", "op")] == ["armature", *EXPORT_OPS, "mfb.unreal_check"]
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
          for c in calls) == 7 and not any(c[0] == "op" and c[1] not in (*EXPORT_OPS, "mfb.unreal_check") for c in calls))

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

    # --- Character: a rig of this scene only (the export writes this scene's meshes and frames)
    s2 = bpy.data.scenes.new("Elsewhere")
    away = bpy.data.objects.new("AAA_away_rig", bpy.data.armatures.new("AAA_away_rig"))   # first by name in the file
    away["mfb_role"] = "combined"
    s2.collection.objects.link(away)
    coat = mesh_box("AwayCoat", Vector((0, 0, 0)))       # bound by modifier, parented to nothing, in that scene
    sc.collection.objects.unlink(coat)
    s2.collection.objects.link(coat)
    coat.modifiers.new("Armature", "ARMATURE").object = away
    check("Character offers this scene's rigs only", unreal_check._rig_poll(sc.mfb_unreal_check, arm)
          and not unreal_check._rig_poll(sc.mfb_unreal_check, away))
    try:
        sc.mfb_unreal_check.armature = away              # as a script might, or a file saved with it
    except (TypeError, ValueError):
        pass
    check("... a rig of another scene in Character isn't taken: Check and the export fall back to this scene's",
          unreal_check.picked(bpy.context) is None and unreal_check.panel_rig(bpy.context) == (arm, False)
          and rig_of(NS(armature="", selected_only=False, character=True), []) == (arm, ""))
    lines = panel_check()
    check("... Check is about this scene's character, which is the only one here", sc.mfb_unreal_check.checked == arm
          and line(lines, "CHARACTERS").level == U.OK and "AwayCoat" not in line(lines, "CLOTHES").text,
          show(line(lines, "CHARACTERS")))
    sc.mfb_unreal_check.armature = None
    bpy.data.objects.remove(coat)
    bpy.data.objects.remove(away)
    bpy.data.scenes.remove(s2)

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
    facial = next(b.name for b in arm.data.bones if b.name.startswith("FACIAL_"))
    garment.vertex_groups["spine_03"].remove([5])
    garment.vertex_groups.new(name=facial).add([5], 1.0, "REPLACE")   # 5: a face joint only, lost on the body
    prop = mesh_box("Prop", chest + Vector((0, 0, 1)))                 # selected, but no rig deforms it
    at = NS(armature=arm.name, character=True, animation=False, dna=False, frame_start=-1, frame_end=-1)
    unreal_check.at_export(NS(**vars(at), skeleton="FULL"), bpy.context, arm, [garment, prop])
    check("Full skeleton: a vertex on a face joint is weighted, the selected mesh the rig doesn't deform is named",
          "Garment" not in stored("CLOTHES").text and "Prop" in stored("CLOTHES").text
          and "leaves them out" in stored("CLOTHES").text, show(stored("CLOTHES")))
    unreal_check.at_export(NS(**vars(at), skeleton="BODY"), bpy.context, arm, [garment, prop])
    check("Body Only: that vertex loses its weights in the FBX, and the line says so",
          stored("CLOTHES").level == U.WARNING and "Garment (1)" in stored("CLOTHES").text
          and "body skeleton" in stored("CLOTHES").text and "Prop" in stored("CLOTHES").text,
          show(stored("CLOTHES")))
    r = bpy.ops.mfb.unreal_check_select(index=index("CLOTHES"))
    sel = []
    if bpy.context.mode == "EDIT_MESH":
        sel = [v.index for v in bmesh.from_edit_mesh(garment.data).verts if v.select]
    check("... Select shows that vertex, for the Body Only export the line is about", r == {"FINISHED"}
          and sel == [5], f"{bpy.context.mode} {sel}")
    set_mode(garment, "OBJECT")
    for o in (hat, scarf, garment, prop):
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
    write_dna(read_dna(head_dna), out / "edited_copy.dna")
    arm["mfb_head_dna"] = str(out / "edited_copy.dna")
    arm[pose_ui.ORIGINAL_PROP.format(kind="head")] = str(out / "gone_original.dna")
    ln = line(panel_check(), "DNA")
    check("the original is gone: a warning that it wasn't compared, not 'the original's joints'",
          ln.level == U.WARNING and "Not compared" in ln.text and "gone_original.dna" in ln.text
          and "original's joints" not in ln.text, show(ln))
    arm["mfb_head_dna"] = head_dna
    del arm[pose_ui.ORIGINAL_PROP.format(kind="head")]
    check("the files as assembled: fine", line(panel_check(), "DNA").level == U.OK)

    # a head and a body that don't line up (#122): the archetype's own
    body_dna = arm[rig.PROP_BODY_DNA]
    arm[rig.PROP_BODY_DNA] = archetype_body
    ln = line(panel_check(), "DNA")
    check("Epic's archetype head and body: a warning, 17 of the 27 joints they share are up to 3.5 cm apart",
          ln.level == U.WARNING and "17 of the 27 joints" in ln.text and "3.5 cm (spine_05)" in ln.text, show(ln))
    metres = read_dna(archetype_body, blend_shapes=False)
    metres.descriptor.translation_unit_id = 1               # ("cm", "m")
    metres.definition.neutral_translations = metres.definition.neutral_translations / 100
    head_read = read_dna(head_dna, blend_shapes=False)
    check("... the same for a body in metres", unreal_check._joints_apart(head_read, metres) == ln.text,
          unreal_check._joints_apart(head_read, metres))

    def cycle(d):
        d.joint_parents[1], d.joint_parents[2] = 2, 1

    def cut(d):
        d.neutral_translations = d.neutral_translations[:-1]

    def no_number(d):
        d.neutral_translations[d.joint_names.index("spine_05")] = np.nan
    for what, spoil in (("joints in a cycle", cycle), ("a joint without a place", cut),
                        ("a place that isn't a number", no_number)):
        spoilt = copy.deepcopy(metres)
        spoil(spoilt.definition)
        said = unreal_check._joints_apart(head_read, spoilt)
        check(f"... {what}: said, not passed over", said.startswith("Can't compare"), said)
    no_dna = unreal_check.run(bpy.context, arm, unreal_check.Options(dna=False, chosen=True))
    check("... an export without DNA Files doesn't say it: neither file goes to Unreal",
          line(no_dna, "DNA").level == U.OK, show(line(no_dna, "DNA")))
    r = bpy.ops.mfb.export_unreal(directory=str(out / "apart"), character=False, animation=False)
    check("... the export says it, and writes the files", r == {"FINISHED"} and stored("DNA").level == U.WARNING
          and "27 joints" in stored("DNA").text and len(list((out / "apart").glob("*.dna"))) == 2,
          f"{show(stored('DNA'))} {[p.name for p in (out / 'apart').iterdir()]}")
    body0 = next(o for o in arm.children if o.type == "MESH" and o.get("mfb_role") == "body")
    head_name, head.data.name = head.data.name, "head_lod1_mesh"       # a head of a lower level: not in the main FBX
    held = [(c, head) for c in head.users_collection]
    for c, o in held:
        c.objects.unlink(o)
    sc.collection.objects.link(head)
    for o in bpy.context.selected_objects:
        o.select_set(False)
    for o in (body0, head):
        o.hide_set(False)
        o.select_set(True)
    r = bpy.ops.mfb.export_unreal(directory=str(out / "body_only"), armature=arm.name, animation=False,
                                  selected_only=True, lod_files=True)
    wrote = sorted(p.name for p in (out / "body_only").glob("*.dna"))
    check("... LOD Files with a head of LOD 1 only: the head DNA isn't written, so nothing is said of it",
          r == {"FINISHED"} and wrote == ["UE_body.dna"] and "joints they share" not in stored("DNA").text,
          f"{wrote} {show(stored('DNA'))}")
    sc.collection.objects.unlink(head)
    for c, o in held:
        c.objects.link(o)
    head.data.name = head_name
    for o in (body0, head):
        o.select_set(False)
    arm[rig.PROP_BODY_DNA] = body_dna
    check("a head and a body that line up: fine", line(panel_check(), "DNA").level == U.OK)
    layerless = read_dna(head_dna)
    layerless.layer_order = [(lid, v) for lid, v in layerless.layer_order if lid != "bhvr"]
    layerless.behavior = None
    write_dna(layerless, out / "no_behaviour.dna")
    arm["mfb_head_dna"] = str(out / "no_behaviour.dna")
    r = bpy.ops.mfb.unreal_check()
    ln = stored("DNA")
    check("a DNA that reads but lacks a layer RigLogic needs: a DNA error, and the other lines still there",
          r == {"FINISHED"} and ln.level == U.ERROR and "behaviour" in ln.text
          and len(sc.mfb_unreal_check.lines) == len(U.CHECKS), show(ln))
    swap = out / "swap_head.dna"
    write_dna(read_dna(head_dna), swap)
    arm["mfb_head_dna"] = str(swap)
    pose_ui.working_dna(arm, "head")                     # the editors hold it in memory
    write_dna(bad, swap)                                 # and the file is replaced, at the same path
    ln = line(panel_check(), "DNA")
    check("a DNA file replaced since the editors read it: the check reads the file, as the export does",
          ln.level == U.ERROR and "not unique" in ln.text, show(ln))
    pose_ui.forget_dna(arm, "head")
    arm["mfb_head_dna"] = str(out / "gone_head.dna")
    body_mesh = next(o for o in arm.children if o.type == "MESH" and o.get("mfb_role") == "body")
    lines = unreal_check.run(bpy.context, arm, unreal_check.Options(
        animation=False, dna=False, skeleton="BODY", selected=[body_mesh], chosen=True))
    check("a clothes-only export (Body Only, no DNA files, no curves) doesn't need the head DNA: no error for it, "
          "and no LOD line for a head it doesn't write", line(lines, "DNA").level == U.OK
          and "gone_head" not in line(lines, "DNA").text and "No head written" in line(lines, "LOD").text,
          f"{show(line(lines, 'DNA'))}; {show(line(lines, 'LOD'))}")
    arm["mfb_head_dna"] = head_dna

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
    root.keyframe_insert("location", frame=5)          # not a raw control: doesn't count
    ln = line(panel_check(), "ANIMATION")
    check("... only the raw controls: a key on the face root's location doesn't hide that",
          ln.level == U.WARNING and "400-410" in ln.text, show(ln))
    arm[rig.PROP_DRIVE] = "BOARD"
    sc.frame_start, sc.frame_end = 1, 250              # the jaw's keys, 300-320, after the range again
    board.keyframe_insert("scale", frame=1)            # the board object itself: not a face control
    jaw.keyframe_insert("rotation_quaternion", frame=2)          # a knob's rotation: the board reads its location
    ln = line(panel_check(), "ANIMATION")
    check("unrelated keys on the board don't hide the jaw's keys outside the range", ln.level == U.WARNING
          and "300-320" in ln.text, show(ln))
    board.animation_data_clear()
    arm.animation_data_clear()
    check("no face keys: fine", "No face keys" in line(panel_check(), "ANIMATION").text)
    sc.frame_start, sc.frame_end = 1, 250

    # ... a head pose being edited holds the face still: the face curves would be one face on every frame
    sc.frame_start, sc.frame_end = 1, 10
    for f, down in ((1, 0.0), (10, 1.0)):
        jaw.location[1] = down * board["mfb_board_unit"]
        jaw.keyframe_insert("location", index=1, frame=f)
    ps = sc.mfb_pose
    ps.armature, ps.kind = arm, "head"
    bpy.ops.mfb.pose_unpack()
    r = bpy.ops.mfb.pose_edit()
    check("the Pose Editor edits a head pose", r == {"FINISHED"} and arm.get(rig.PROP_EDITING) == "head", str(r))
    ln = line(panel_check(), "ANIMATION")
    check("... an error (the export stops there), naming Finish editing", ln.level == U.ERROR
          and "Finish editing the pose in the Pose Editor first" in ln.text and "the export stops" in ln.text, show(ln))
    exp = out / "export_editing"
    shutil.rmtree(exp, ignore_errors=True)
    try:
        r = bpy.ops.mfb.export_unreal(directory=str(exp), armature=arm.name, character=False, dna=False)
    except RuntimeError as exc:
        r = str(exc)
    check("... the export refuses, and writes nothing", "Finish editing the pose in the Pose Editor first" in str(r)
          and not exp.exists(), str(r))
    ln = line(unreal_check.run(bpy.context, arm, unreal_check.Options(animation=False, chosen=True)), "ANIMATION")
    check("... without the face curves: fine", ln.level == U.OK, show(ln))
    bpy.ops.mfb.pose_finish()
    r = bpy.ops.mfb.export_unreal(directory=str(exp), armature=arm.name, character=False, dna=False)
    values = json.loads((exp / "UE_face_curves.json").read_text(encoding="utf-8"))["curves"]["CTRL_expressions_jawOpen"]
    check("after Finish Editing the curve follows the keys", r == {"FINISHED"} and values[0] < 0.01 and values[-1] > 0.9
          and len({round(v, 3) for v in values}) > 5 and line(panel_check(), "ANIMATION").level == U.OK, str(values))
    board.animation_data_clear()
    arm.animation_data_clear()
    jaw.location[1] = 0.0

    # ... controls that move the joints over their keys: Body Animation would write what is under them
    layer.objects.active = arm
    for add, remove, says in ((bpy.ops.mfb.fingers_add, bpy.ops.mfb.fingers_remove, "Bake to Bones"),
                              (bpy.ops.mfb.body_controls_add, bpy.ops.mfb.body_controls_remove,
                               "Bake and Remove Controls")):
        layer.objects.active = arm
        add()
        ln = line(panel_check(), "ANIMATION")
        check(f"controls on the body: a warning before an export with Body Animation, naming {says}",
              ln.level == U.WARNING and says in ln.text and "Body Animation on" in ln.text, show(ln))
        for asked, level in ((True, U.ERROR), (False, U.OK)):
            ln = line(unreal_check.run(bpy.context, arm, unreal_check.Options(body_animation=asked, chosen=True)),
                      "ANIMATION")
            check(f"... {'an error with' if asked else 'fine without'} Body Animation", ln.level == level
                  and (says in ln.text) == asked, show(ln))
        layer.objects.active = arm
        remove()
        check("... gone with the controls", line(panel_check(), "ANIMATION").level == U.OK)
    set_mode(arm, "OBJECT")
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
    # the export names a head mesh's morph targets from the head DNA in use (export_ue.shape_dna_path): the file the
    # mesh was assembled from can be gone
    ln = line(unreal_check.run(bpy.context, tarm, opts), "DNA")
    check("the file a head mesh was assembled from is gone, the head DNA in use is there: fine, as the export reads "
          "that one", ln.level == U.OK, show(ln))
    role = thead[PROP_ROLE]
    del thead[PROP_ROLE]                                     # a mesh of no part is named by the file it came from
    ln = line(unreal_check.run(bpy.context, tarm, opts), "DNA")
    check("the DNA that names the morph targets is missing: an error, Select shows the mesh", ln.level == U.ERROR
          and "morph targets" in ln.text and thead.name in ln.objects, show(ln))
    thead[PROP_ROLE] = role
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
