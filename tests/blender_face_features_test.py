"""Headless test: face-root attributes, keys, raw drive mode, eye aim and follow head.

blender -b --factory-startup --python tests/blender_face_features_test.py -- <head.dna>
"""
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "addon"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _testutil import reset_scene  # noqa: E402
import mfb  # noqa: E402
from mfb.blender import rig  # noqa: E402
from mfb.blender.assemble import AssembleOptions, assemble  # noqa: E402

head = sys.argv[sys.argv.index("--") + 1]
reset_scene()
mfb.register()
res = assemble(AssembleOptions(head_dna=head, name="T"))
arm = res["armatures"]["head"]
root = arm.pose.bones[rig.FACE_ROOT]
floats = [k for k in root.keys() if isinstance(root[k], float)]
assembled = {k: float(root[k]) for k in floats}     # what assembly before 1.1.1 keyed at frame 0
def fcurves_of(obj):
    ad = obj.animation_data
    if not ad or not ad.action:
        return []
    from bpy_extras import anim_utils
    bag = anim_utils.action_get_channelbag_for_slot(ad.action, ad.action_slot)
    return list(bag.fcurves) if bag else []


fcurves = fcurves_of(arm)
print(f"face root attributes: {len(floats)} (e.g. {floats[:3]}), keyed curves: {len(fcurves)}")


def check(label, cond):
    print(f"[{'PASS' if cond else 'FAIL'}] {label}")


board = bpy.data.objects[arm[rig.PROP_BOARD_NAME]]
unit = board["mfb_board_unit"]

# face board: a knob for every board control, each with the board's own knob shape, one drawing object
from mfb.dna.reader import read_dna as _read  # noqa: E402
_gui = _read(rig.head_dna_path(arm), geometry=False).definition.gui_control_names
_controls = {g.rpartition(".")[0] for g in _gui}
_switches = set(board["mfb_switches"])
_aim_bones = {"CTRL_C_eyesAim", "CTRL_L_eyeAim", "CTRL_R_eyeAim", "MFB_L_eyeAim_offset", "MFB_R_eyeAim_offset"}
check(f"face board has a knob for each of the {len(_controls)} board controls, plus the switches and the eye aim",
      {pb.name for pb in board.pose.bones} == _controls | _switches | _aim_bones | {"MFB_board_root"}
      and _switches == {"CTRL_faceGUIfollowHead", "CTRL_eyesAimFollowHead", "CTRL_lookAtSwitch",
                        "CTRL_convergenceSwitch"})
check("every GUI control is on a knob", min(list(board["mfb_gui_map"])[0::2]) >= 0)
_shaped = sum(1 for pb in board.pose.bones if pb.custom_shape and pb.custom_shape.name.startswith("WGT_" + board.name))
check(f"knobs have the board's knob shapes ({_shaped} of {len(board.pose.bones) - 3})", _shaped == len(board.pose.bones) - 3)
_children = [o for o in bpy.data.objects if o.parent == board and not o.name.endswith("_convergence")]
check("the board's drawing and labels are one object (one parent line)", [o.type for o in _children] == ["MESH"])

board.pose.bones["CTRL_C_jaw"].location.y = unit
rig._on_update()
check("board -> raw attribute jawOpen = 1", abs(root["jawOpen"] - 1.0) < 1e-5)
check("wrinkle attribute on face root", root.get("head_cm1_color_head_wm1_jawOpen", 0) > 0.99
      or any(v > 0.99 for k, v in root.items() if "jawOpen" in k and k != "jawOpen"))
jaw = arm.pose.bones["FACIAL_C_Jaw"]
jaw_rot_board = tuple(jaw.rotation_euler)

# raw drive mode: animate the attribute directly
board.pose.bones["CTRL_C_jaw"].location.y = 0
arm[rig.PROP_DRIVE] = "RAW"
root["jawOpen"] = 1.0
rig._on_update()
check("raw mode reproduces the board pose", np.allclose(tuple(jaw.rotation_euler), jaw_rot_board, atol=1e-5))
arm[rig.PROP_DRIVE] = "BOARD"
rig._on_update()
check("back to board mode resets jaw", abs(jaw.rotation_euler.x) < 1e-6)

# eye aim: bones of the board, shown while the look at switch is on; target 10 cm to the side and 6 cm up
check("look at switch knob on the board, starting off", rig.look_switch(arm) is not None and rig.look_at(arm) == 0.0)
_aim = board.pose.bones["CTRL_C_eyesAim"]
_shown = ["CTRL_C_eyesAim", "CTRL_L_eyeAim", "CTRL_R_eyeAim", "CTRL_convergenceSwitch"]
_conv_drawing = bpy.data.objects[f"{board.name}_convergence"]
def _hidden(n):
    pb = board.pose.bones[n]
    return pb.hide if hasattr(pb, "hide") else pb.bone.hide
bpy.context.view_layer.update()
check("eye aim and look lines hidden while the switch is off", all(_hidden(n) for n in _shown) and _conv_drawing.hide_viewport
      and all(bpy.data.objects[f"MFB_{s}_lookDirection"].hide_viewport for s in "LR"))
rig.look_switch(arm).mfb_switch = 1.0
check("panel slider moves the look at knob", abs(rig.look_at(arm) - 1.0) < 1e-6)
bpy.context.view_layer.update()
check("eye aim (frame, rings, convergence) shown while the switch is on",
      not any(_hidden(n) for n in _shown) and not _conv_drawing.hide_viewport)
_aim.location.x += 0.10          # bone X: world X; bone Y: world Z
_aim.location.y += 0.06
bpy.context.view_layer.update()
rig._on_update()
bpy.context.view_layer.update()
def _eye_errors():
    out = {}
    for side, bone in (("L", "FACIAL_L_Eye"), ("R", "FACIAL_R_Eye")):
        pb = arm.pose.bones[bone]
        rest = pb.bone.matrix_local.to_3x3()
        fwd = (pb.matrix.to_3x3() @ rest.inverted() @ Vector((0, -1, 0))).normalized()
        want = (rig.aim_points(arm)[side] - arm.matrix_world @ pb.head).normalized()
        out[side] = math.degrees(fwd.angle(want))
    return out
for side, err in _eye_errors().items():
    print(f"  {side} eye: error to target {err:.1f}°")
    check(f"{side} eye looks at its aim ring (within 6°)", err < 6.0)
# the look lines: from each eye to its ring, shown with the eye aim
_dg = bpy.context.evaluated_depsgraph_get()
for side, eye in (("L", "FACIAL_L_Eye"), ("R", "FACIAL_R_Eye")):
    line = bpy.data.objects[f"MFB_{side}_lookDirection"]
    me = line.evaluated_get(_dg).data
    a, b = (line.matrix_world @ v.co for v in me.vertices)
    eye_pos = arm.matrix_world @ arm.pose.bones[eye].head
    check(f"{side} look line runs from the eye to its ring, shown",
          (a - eye_pos).length < 1e-4 and (b - rig.aim_points(arm)[side]).length < 1e-4 and not line.hide_viewport)
# the rings stay inside the red frame: pushed far out, a ring stops with its edge at the frame's line
_ring = board.pose.bones["CTRL_L_eyeAim"]
_ring.location = (1.0, 1.0, 0.0)
bpy.context.view_layer.update()
_in_frame = (board.matrix_world @ _aim.matrix).inverted() @ (board.matrix_world @ _ring.head)
_lim = _ring.constraints["mfb_inside_frame"]
check(f"a ring pushed out stays inside the frame ({_in_frame.x * 100:.1f}, {_in_frame.y * 100:.1f} cm from its centre)",
      abs(_in_frame.x - _lim.max_x) < 1e-4 and abs(_in_frame.y - _lim.max_y) < 1e-4)
_ring.location = (-1.0, -1.0, 0.0)
bpy.context.view_layer.update()
_in_frame = (board.matrix_world @ _aim.matrix).inverted() @ (board.matrix_world @ _ring.head)
check("... on the other side too", abs(_in_frame.x - _lim.min_x) < 1e-4 and abs(_in_frame.y - _lim.min_y) < 1e-4)
_ring.location = (0.0, 0.0, 0.0)
bpy.context.view_layer.update()
rig._on_update()
# convergence: at 1 both rings move to the frame's centre and the eyes turn in to it
_ring_l0 = rig.aim_points(arm)["L"].copy()
_conv = board.pose.bones["CTRL_convergenceSwitch"]
_conv.mfb_switch = 1.0
bpy.context.view_layer.update()
rig._on_update()
bpy.context.view_layer.update()
_centre = board.matrix_world @ _aim.head
_pts = rig.aim_points(arm)
check("convergence at 1 brings both rings to the frame's centre",
      (_pts["L"] - _centre).length < 1e-4 and (_pts["R"] - _centre).length < 1e-4 and (_ring_l0 - _centre).length > 0.02)
for side, err in _eye_errors().items():
    check(f"... and the {side} eye looks at the centre (within 6°)", err < 6.0)
_conv.mfb_switch = 0.0
bpy.context.view_layer.update()
check("convergence back at 0 puts the rings back", (rig.aim_points(arm)["L"] - _ring_l0).length < 1e-4)

# follow head: rotate the head bone, board and aim should move with it
_drawing = _children[0]
board_before = _drawing.matrix_world.translation.copy()
knob_before = (board.matrix_world @ board.pose.bones["CTRL_C_jaw"].head).copy()
def _on_drawing():          # the jaw knob in the drawing's space: the same while the board moves as one
    return _drawing.matrix_world.inverted() @ board.matrix_world @ board.pose.bones["CTRL_C_jaw"].head
knob_on_drawing = _on_drawing()
arm.pose.bones["head"].rotation_euler = (0.0, 0.0, math.radians(30)) if "head" in arm.pose.bones else (0, 0, 0)
bpy.context.view_layer.update()
moved = (_drawing.matrix_world.translation - board_before).length
drift = (_on_drawing() - knob_on_drawing).length
check(f"face board follows head ({moved * 100:.1f} cm moved, knobs stay on the drawing: {drift * 1000:.3f} mm off)",
      moved > 0.02 and drift < 1e-4)
def _aim_world():
    return board.matrix_world @ _aim.head
arm.pose.bones["head"].rotation_euler = (0, 0, 0)
bpy.context.view_layer.update()
aim_rest = _aim_world().copy()
arm.pose.bones["head"].rotation_euler = (0.0, 0.0, math.radians(30))
bpy.context.view_layer.update()
check(f"eye aim follows head ({(_aim_world() - aim_rest).length * 100:.1f} cm moved)",
      (_aim_world() - aim_rest).length > 0.02)
# the board's switch knobs: slid to 0, the board and the aim stay where they are in the world
sw_board = rig.follow_switch(arm, "board")
sw_aim = rig.follow_switch(arm, "aim")
check("switch knobs start on (1)", abs(sw_board.mfb_switch - 1) < 1e-6 and abs(sw_aim.mfb_switch - 1) < 1e-6)
sw_board.location.y = 0.0
bpy.context.view_layer.update()
print("  influence now", rig.follow_constraint(board).influence)
check("face GUI follow head switch at 0 leaves the board in place",
      (_drawing.matrix_world.translation - board_before).length < 1e-4
      and (board.matrix_world @ board.pose.bones["CTRL_C_jaw"].head - knob_before).length < 1e-4)
check("... and leaves the aim following", (_aim_world() - aim_rest).length > 0.02)
sw_aim.mfb_switch = 0.0
bpy.context.view_layer.update()
check("eyes aim follow head switch at 0 leaves the aim in place",
      (_aim_world() - aim_rest).length < 1e-4)
sw_board.mfb_switch = 0.5
bpy.context.view_layer.update()
check("switch half way: influence 0.5", abs(rig.follow_constraint(board).influence - 0.5) < 1e-5)
bpy.ops.mfb.reset_face()
check("Reset Face keeps the switches", abs(sw_board.mfb_switch - 0.5) < 1e-6 and abs(sw_aim.mfb_switch) < 1e-6
      and abs(rig.look_at(arm) - 1.0) < 1e-6)

print("key board:", rig.key_face_board(arm, frame=10), "channels keyed")

# Raw Attributes: a value set without a key stays through a frame change and a render; keys still play (#105)
sc = bpy.context.scene
blink = rig.raw_attr_name("CTRL_expressions.eyeBlinkL")
check("assembly keys no face root attribute", not [fc for fc in fcurves if rig.FACE_ROOT in fc.data_path])
lid = arm.pose.bones["FACIAL_L_EyelidUpperA"]


def lid_z():
    bpy.context.view_layer.update()
    return (arm.matrix_world @ lid.matrix).translation.z


def render():
    sc.render.engine = "BLENDER_WORKBENCH"
    sc.render.resolution_x = sc.render.resolution_y = 32
    if sc.camera is None:
        cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
        sc.collection.objects.link(cam)
        sc.camera = cam
    bpy.ops.render.render()


def face_root_curves():
    return [fc for fc in fcurves_of(arm) if fc.data_path.startswith(f'pose.bones["{rig.FACE_ROOT}"]')]


st = sc.mfb_expr
st.armature = arm
bpy.ops.mfb.expr_refresh()
st.expr_index = [e.name for e in st.expressions].index("eyeBlinkL")
open_z = lid_z()
bpy.ops.mfb.expr_preview()
closed_z = lid_z()
sc.frame_set(sc.frame_current + 1)
after_frame = float(root[blink]), lid_z()
render()
after_render = float(root[blink]), lid_z()
print(f"  lid z open {open_z:.5f}, previewed {closed_z:.5f}, next frame {after_frame}, rendered {after_render}")
check("Preview Selected in Raw Attributes mode stays through a frame change", after_frame[0] == 1.0
      and abs(after_frame[1] - closed_z) < 1e-6 and abs(closed_z - open_z) > 1e-4)
check("... and a render", after_render[0] == 1.0 and abs(after_render[1] - closed_z) < 1e-6)

# a character assembled before 1.1.1: every face root attribute keyed at frame 0, as assembly left it, and the rig not
# marked as done (rig.PROP_SEEDS_DONE)
def seed(done=False):
    bpy.ops.mfb.set_drive(armature=arm.name, mode="BOARD")
    for fc in face_root_curves():
        fcurves_bag().remove(fc)
    for k, v in assembled.items():
        root[k] = v
    if done:
        arm[rig.PROP_SEEDS_DONE] = True
    else:
        arm.pop(rig.PROP_SEEDS_DONE, None)
    return rig.key_face_root(arm, frame=0)


def fcurves_bag():
    from bpy_extras import anim_utils
    ad = arm.animation_data
    return anim_utils.action_get_channelbag_for_slot(ad.action, ad.action_slot).fcurves


check("assembly marks the rig as having no seed keys", bool(arm.get(rig.PROP_SEEDS_DONE)))
print(f"  assembly left the face root attributes at up to {max(map(abs, assembled.values()))}")
seeded = seed()
check("Raw Attributes drops the keys assembly used to put on the face root", len(face_root_curves()) == seeded > 300
      and bpy.ops.mfb.set_drive(armature=arm.name, mode="RAW") == {"FINISHED"} and not face_root_curves()
      and arm.get(rig.PROP_SEEDS_DONE))
root[blink] = 1.0
sc.frame_set(sc.frame_current + 1)
check("... so a value set by hand stays", float(root[blink]) == 1.0)

# keys of the user's own stay and play; the seed keys of the other attributes go
seed()
root[blink] = 1.0
root.keyframe_insert(f'["{blink}"]', frame=5, group=rig.FACE_ROOT)
bpy.ops.mfb.set_drive(armature=arm.name, mode="RAW")
left = face_root_curves()
sc.frame_set(5)
at5 = float(root[blink])
sc.frame_set(0)
check("but not keys of the user's: they stay and play, and only they stay", len(left) == 1
      and left[0].data_path.endswith(f'["{blink}"]') and len(left[0].keyframe_points) == 2 and at5 == 1.0
      and float(root[blink]) == 0.0)

# a rig assembled from 1.1.1 (marked): Key Face at frame 0, at the neutral face, is the user's and stays
seed(done=True)
bpy.ops.mfb.set_drive(armature=arm.name, mode="RAW")
check("Key Face at frame 0 on a rig assembled from 1.1.1 stays", len(face_root_curves()) == seeded)

# an old rig with one neutral key at frame 0 only: not every attribute keyed, so not assembly's
seed()
for fc in face_root_curves():
    if not fc.data_path.endswith(f'["{blink}"]'):
        fcurves_bag().remove(fc)
bpy.ops.mfb.set_drive(armature=arm.name, mode="RAW")
check("a single neutral key at frame 0 stays", len(face_root_curves()) == 1)

# poses the Expression Editor makes only to measure (Sculpt Expression, Apply Collection) leave the keys
from mfb.blender import expression_ui  # noqa: E402
seed()
expression_ui._set_raw(arm, {})
measured = len(face_root_curves()), arm.get(rig.PROP_SEEDS_DONE)
bpy.ops.mfb.expr_neutral()
check("measuring in Raw Attributes leaves the seed keys; Neutral drops them", measured == (seeded, None)
      and not face_root_curves())

# an action that plays elsewhere too keeps its keys: another object's action, an NLA strip
seed()
act, slot = arm.animation_data.action, arm.animation_data.action_slot
other = bpy.data.objects.new("seed_sharer", None)
sc.collection.objects.link(other)
other.animation_data_create()
other.animation_data.action = act
if hasattr(other.animation_data, "action_slot"):
    other.animation_data.action_slot = slot
shared_action = rig.drop_seed_keys(arm), len(face_root_curves()), arm.get(rig.PROP_SEEDS_DONE)
other.animation_data.action = None
strip = other.animation_data.nla_tracks.new().strips.new("seed", 1, act)
if hasattr(strip, "action_slot"):
    strip.action_slot = slot
shared_strip = rig.drop_seed_keys(arm), len(face_root_curves())
bpy.data.objects.remove(other)
check("seed keys another object's action or an NLA strip plays stay", shared_action == (0, seeded, None)
      and shared_strip == (0, seeded) and rig.drop_seed_keys(arm) == seeded and not face_root_curves())

# Blender 4.4 and later: a slot of the action with no curves of its own doesn't reach another slot's
if hasattr(act, "slots"):
    seed()
    act = arm.animation_data.action
    first = arm.animation_data.action_slot
    arm.animation_data.action_slot = act.slots.new(id_type="OBJECT", name="seed_empty")
    dropped = rig.drop_seed_keys(arm)
    arm.animation_data.action_slot = first
    check("an empty slot leaves the first slot's curves", dropped == 0 and len(face_root_curves()) == seeded)

# opening a file: a face in Raw Attributes mode loses the seed keys, one on the Face Board keeps them
out = ROOT / "tests" / "out" / "face_features"
out.mkdir(parents=True, exist_ok=True)


def reopen():
    global arm, root
    name = arm.name
    bpy.ops.wm.save_as_mainfile(filepath=str(out / "seed_keys.blend"))
    bpy.ops.wm.open_mainfile(filepath=str(out / "seed_keys.blend"))
    arm = bpy.data.objects[name]
    root = arm.pose.bones[rig.FACE_ROOT]


seed()
reopen()
check("opening a file keeps the seed keys of a face on the Face Board", len(face_root_curves()) == seeded
      and not arm.get(rig.PROP_SEEDS_DONE))
arm[rig.PROP_DRIVE] = "RAW"
reopen()
check("... and drops those of a face in Raw Attributes mode", not face_root_curves()
      and arm.get(rig.PROP_SEEDS_DONE))
seed(done=True)
arm[rig.PROP_DRIVE] = "RAW"
reopen()
check("... but not Key Face at frame 0 on a rig assembled from 1.1.1", len(face_root_curves()) == seeded)
