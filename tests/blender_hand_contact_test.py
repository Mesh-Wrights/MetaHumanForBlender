"""Headless test of the Hand Contact Check (blender/hand_contact.py) on an assembled character.

blender -b --factory-startup --python tests/blender_hand_contact_test.py -- <ArchetypeDNA folder> <out folder>

Epic's archetype, head and body, posed by keys on the hands: the left index tip into the skull at frame 6, the right
index tip into the belly at frame 14, the left index tip into the right palm at frame 20, at rest in between. At rest
no part of the hands goes in anything (its own wrist and forearm aren't counted). Over frames 1-25 the three contacts
are found at their frames and no other, with the frame, the pose and the skin's visibility given back. A prop on a
fingertip, the sculpt copies that aren't props, the targets turned off, Min Depth, the panel's list, a click on a
contact (its frame, its colours on the body), the next check removing those colours, Clear, Export to Unreal leaving
them out, and the refusals (no rig, no target, End before Start, a body whose modifiers change its vertices).
"""
import os
import sys
import time
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "addon"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _testutil import reset_scene  # noqa: E402
from _character import shirt  # noqa: E402
import mfb  # noqa: E402
from mfb.blender import bind, clothing_correctives, export_ue, hand_detail, rig  # noqa: E402
from mfb.blender import hand_contact as HC  # noqa: E402
from mfb.blender import penetration as PB  # noqa: E402
from mfb.core import hand_contact as H  # noqa: E402
from mfb.blender.assemble import AssembleOptions, assemble, scan_folder  # noqa: E402

folder, out = sys.argv[sys.argv.index("--") + 1:][:2]
out = Path(out)
out.mkdir(parents=True, exist_ok=True)
fails = 0


def check(label, cond, detail=""):
    global fails
    fails += not cond
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{' - ' + str(detail) if str(detail) else ''}")


reset_scene()
mfb.register()
scan = scan_folder(folder)
res = assemble(AssembleOptions(head_dna=scan.head, body_dna=scan.body, name="HC", blend_shapes=False,
                               materials=False))
arm = res["armatures"]["body"]
body = bind.character_mesh(arm, "body")
head = bind.character_mesh(arm, "head")
scene = bpy.context.scene
last_error = [""]


def run(selected=(), active=None, **kw):
    """Run the check; the stored report is dropped first, so a report read after a failed run fails too."""
    last_error[0] = ""
    arm.pop(HC.PROP_REPORT, None)
    sel = list(selected) or [arm]
    with bpy.context.temp_override(selected_objects=sel, active_object=active or arm):
        try:
            return bpy.ops.mfb.hand_contact_check(**kw)
        except RuntimeError as e:
            last_error[0] = str(e).strip().splitlines()[-1]
            print("   refused:", last_error[0])
            return {"CANCELLED"}


def contacts():
    return HC.stored_contacts(arm)


def lines():
    return [c.line() for c in contacts()]


def world(obj):
    return PB.evaluated(bpy.context, obj)[0]


hands = HC.hands_of(arm, body)
check("the hands on the body: some 4,800 vertices each, with every finger",
      all(4000 < len(hands.vertices(s)) < 6000 and len(set(hands.part[hands.vertices(s)])) == 6 for s in (0, 1)),
      [len(hands.vertices(s)) for s in (0, 1)])

# --- at rest: nothing
scene.frame_set(1)
t0 = time.perf_counter()
check("at rest: the check runs", run() == {"FINISHED"}, last_error[0])
one = time.perf_counter() - t0
check("at rest: no part of the hands goes into the face, the body or the other hand (their own wrist and forearm "
      "aren't counted)", contacts() == [], lines())
check("at rest: no vertex is said to be unsure (those by its own forearm's cut aren't)",
      HC.stored(arm)["unsure"] == 0, HC.stored(arm)["unsure"])
check("at rest: the report says what it was checked against", HC.stored(arm)["against"] ==
      "the face, the body and the other hand", HC.stored(arm).get("against"))
print(f"   one frame: {one:.2f} s")


# --- the poses: keys on the hands
def rest_points():
    co = world(body)
    return co


rest = rest_points()
idx = H.PARTS.index("index")


def tip(side):
    """The body vertex of a hand's index finger furthest from its hand joint, at rest."""
    v = hands.vertices(side)
    v = v[hands.part[v] == idx]
    hand = arm.matrix_world @ arm.data.bones[f"hand{H.SUFFIX[side]}"].head_local
    return v[np.argmax(np.linalg.norm(rest[v] - np.array(hand), axis=1))]


def location_for(bone, delta_world):
    """The pose location that moves a bone (from rest) by delta_world."""
    pb = arm.pose.bones[bone]
    pb.location = (0, 0, 0)
    bpy.context.view_layer.update()
    inv = arm.matrix_world.inverted()
    m = pb.matrix.copy()
    m.translation = inv @ (arm.matrix_world @ m.translation + Vector(delta_world))
    pb.matrix = m
    bpy.context.view_layer.update()
    loc = pb.location.copy()
    pb.location = (0, 0, 0)
    return loc


hco = world(head)
skull = hco[hco[:, 2] > (arm.matrix_world @ arm.data.bones["head"].head_local).z + 0.03].mean(axis=0)
belly = np.array(arm.matrix_world @ arm.data.bones["spine_03"].head_local)
palm_r = hands.vertices(1)
palm_r = rest[palm_r[hands.part[palm_r] == H.PALM]].mean(axis=0)
tl, tr = tip(0), tip(1)
moves = {"hand_l": [(6, skull - rest[tl]), (20, palm_r - rest[tl])], "hand_r": [(14, belly - rest[tr])]}
for bone, keys in moves.items():
    pb = arm.pose.bones[bone]
    for f, d in keys:
        loc = location_for(bone, d)
        for g, value in ((f - 2, (0, 0, 0)), (f, loc), (f + 2, (0, 0, 0))):
            pb.location = value
            pb.keyframe_insert("location", frame=g)
    pb.location = (0, 0, 0)
scene.frame_set(1)
pose_before = {b: tuple(arm.pose.bones[b].location) for b in moves}
body.hide_viewport = True                                  # the skin is measured hidden too, and hidden again after

t0 = time.perf_counter()
check("frames 1-25: the check runs", run(use_range=True, frame_start=1, frame_end=25) == {"FINISHED"}, last_error[0])
many = time.perf_counter() - t0
print(f"   25 frames: {many:.1f} s")
for line in lines():
    print("   ", line)
cs = contacts()
face = [c for c in cs if (c.side, c.kind) == (0, H.FACE)]
belly_c = [c for c in cs if (c.side, c.kind) == (1, H.BODY)]
other = [c for c in cs if c.kind == H.OTHER_HAND]
check("frames 1-25: the left index in the face, deepest at frame 6",
      any(c.part == idx and c.frame == 6 and c.depth > 10 for c in face), [c.line() for c in face])
check("frames 1-25: the right index in the body, deepest at frame 14",
      any(c.part == idx and c.frame == 14 and c.depth > 10 for c in belly_c), [c.line() for c in belly_c])
check("frames 1-25: the left hand in the right hand at frame 20, and the right in the left",
      any(c.side == 0 and c.frame == 20 for c in other) and any(c.side == 1 and c.frame == 20 for c in other),
      [c.line() for c in other])
check("frames 1-25: every contact is within two frames of a pose's key, none at rest",
      all(c.first > k - 2 and c.last < k + 2 for c in cs for k in [min((6, 14, 20), key=lambda k: abs(k - c.frame))]),
      [c.line() for c in cs])
check("frames 1-25: the deepest first", [c.depth for c in cs] == sorted((c.depth for c in cs), reverse=True))
check("frames 1-25: the frame, the pose and the body's Disable in Viewports are given back",
      scene.frame_current == 1 and body.hide_viewport
      and {b: tuple(arm.pose.bones[b].location) for b in moves} == pose_before)
body.hide_viewport = False

# --- targets off, Min Depth
scene.frame_set(6)
run(face=False)
check("frame 6, Face off: the left index isn't in the face", not [c for c in contacts() if c.kind == H.FACE],
      lines())
run(min_depth=1000.0)
check("frame 6, Min Depth 1 m: nothing", contacts() == [], lines())
run()
check("frame 6, current frame: the left index in the face", any((c.side, c.part, c.kind) == (0, idx, H.FACE)
                                                                and c.frame == 6 for c in contacts()), lines())

# --- a prop on the right index tip at rest
scene.frame_set(1)
bpy.ops.mesh.primitive_cube_add(size=0.03, location=tuple(rest[tr]))
cup = bpy.context.active_object
cup.name = "Cup"
run([arm, cup])
pc = [c for c in contacts() if c.kind == H.PROP]
check("a prop on the right index tip: the right index in Cup", any((c.side, c.part, c.name) == (1, idx, "Cup")
                                                                    for c in pc) and len(contacts()) == len(pc), lines())
check("a prop: Cup in the line", any(c.line().startswith("Right index in Cup") for c in pc), lines())
run([arm, cup], props=False)
check("Props off: nothing", contacts() == [], lines())
run([arm], face=False, body=False, other_hand=False)
check("Props only, none selected: refused, saying so", "Nothing to check the hands against" in last_error[0]
      and "no prop is selected" in last_error[0], last_error[0])

# --- the copies the tools make to sculpt lie on the hands: selected with the character, they aren't props
skin = bpy.data.materials.new("Skin")                      # Hand Detail works on a skin with a normal map
skin.use_nodes = True
tree = skin.node_tree
bsdf = next(n for n in tree.nodes if n.type == "BSDF_PRINCIPLED")
tex, bump = tree.nodes.new("ShaderNodeTexImage"), tree.nodes.new("ShaderNodeNormalMap")
tex.image = bpy.data.images.new("Body_Normal", 8, 8)
tree.links.new(tex.outputs["Color"], bump.inputs["Color"])
tree.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
body.data.materials.append(skin)
body.active_material = skin
scene.mfb_body.armature = arm
scene.mfb_hands.levels = 1
with bpy.context.temp_override(selected_objects=[arm], active_object=arm):
    bpy.ops.mfb.hands_sculpt()
copy = next(o for o in bpy.data.objects if hand_detail.PROP_SCULPT in o)
run([arm, copy])
check("Hand Detail's sculpt copy isn't a prop", contacts() == [] and HC.stored(arm)["against"] ==
      "the face, the body and the other hand", (lines()[:3], HC.stored(arm)["against"]))
bpy.data.objects.remove(copy)
body.hide_set(False)
glove = shirt(arm, "Glove")
arm.pose.bones["lowerarm_l"].rotation_mode = "XYZ"
arm.pose.bones["lowerarm_l"].rotation_euler.z = 1.2
bpy.context.view_layer.update()
rig.update_rig(arm, force=True)
with bpy.context.temp_override(selected_objects=[glove], active_object=glove):
    r = bpy.ops.mfb.corrective_sculpt()
copy = next(o for o in bpy.data.objects if clothing_correctives.PROP_COPY in o)
run([arm, copy])
check("nor is a garment's sculpt copy", not [c for c in contacts() if c.kind == H.PROP], lines()[:3])
for o in (copy, glove):
    bpy.data.objects.remove(o)
arm.pose.bones["lowerarm_l"].rotation_euler.z = 0.0
bpy.context.view_layer.update()
rig.update_rig(arm, force=True)

# --- the panel lists the contacts; a click goes to the frame and colours the body
run([arm, cup], use_range=True, frame_start=1, frame_end=25)
cs = contacts()
ops, labels = [], []


class Recorder:
    """Stands in for a UILayout: records the operators and the label texts a draw function adds."""

    def __getattr__(self, name):
        def call(*args, **kw):
            if name == "operator":
                ops.append((args[0], kw.get("text", "")))
            elif name == "label":
                labels.append(kw.get("text", ""))
            return self
        return call

    def __setattr__(self, name, value):
        pass


bpy.context.view_layer.objects.active = arm
HC.MFB_PT_hand_contact.draw(type("P", (), {"layout": Recorder()})(), bpy.context)
check("the panel: the check, Clear, then a row per contact", [o for o, _ in ops] == [
    "mfb.hand_contact_check", "mfb.hand_contact_clear"] + ["mfb.hand_contact_show"] * min(len(cs), HC.ROWS)
      and [t for _, t in ops[2:]] == [c.line() for c in cs[:HC.ROWS]], ops[:4])
i = next(k for k, c in enumerate(cs) if (c.side, c.kind) == (0, H.FACE))
scene.frame_set(1)
with bpy.context.temp_override(active_object=arm, selected_objects=[arm]):
    r = bpy.ops.mfb.hand_contact_show(armature=arm.name, index=i)
attr = H.owned_colours(body.data)
cols = np.zeros(len(body.data.vertices) * 4, np.float32)
if attr is not None:
    attr.data.foreach_get("color", cols)
cols = cols.reshape(-1, 4)
lit = np.flatnonzero(~np.all(np.isclose(cols[:, :3], (0.3, 0.4, 0.55)), axis=1))
check("a click: the frame is the contact's", r == {"FINISHED"} and scene.frame_current == int(cs[i].frame),
      scene.frame_current)
check("a click: its vertices coloured on the body, the active colour attribute, the rest grey-blue",
      attr is not None and attr.name == H.COLOUR_ATTR and sorted(lit.tolist()) == sorted(cs[i].vertices.tolist())
      and body.data.color_attributes.active_color.name == H.COLOUR_ATTR, (len(lit), len(cs[i].vertices)))

# --- Export to Unreal leaves those colours out; a colour attribute of the user's goes
mine = body.data.color_attributes.new("Mine", "FLOAT_COLOR", "POINT")
fbx = out / "hand_contact.fbx"
export_ue.export_character_fbx(fbx, arm, [body])
check("export: the check's colours are still on the body after the export", H.owned_colours(body.data) is not None)
before = set(bpy.data.objects)
bpy.ops.import_scene.fbx(filepath=str(fbx))
imported = [o for o in set(bpy.data.objects) - before if o.type == "MESH"]
names = [a.name for a in imported[0].data.color_attributes] if imported else []
check("export: the exported body carries the user's colours only", len(imported) == 1 and len(names) == 1, names)
for o in set(bpy.data.objects) - before:
    bpy.data.objects.remove(o)
body.data.color_attributes.remove(body.data.color_attributes["Mine"])

# --- the next check removes the colours; Clear removes the report
run([arm])
check("the next check removes the colours of the last click", H.owned_colours(body.data) is None
      and H.PROP_COLOURS not in body.data and H.COLOUR_ATTR not in body.data.color_attributes)
with bpy.context.temp_override(active_object=arm, selected_objects=[arm]):
    bpy.ops.mfb.hand_contact_show(armature=arm.name, index=0) if contacts() else None
    r = bpy.ops.mfb.hand_contact_clear(armature=arm.name)
check("Clear: the report and the colours are gone", r == {"FINISHED"} and HC.PROP_REPORT not in arm
      and H.owned_colours(body.data) is None)
with bpy.context.temp_override(active_object=arm, selected_objects=[arm]):
    try:
        bpy.ops.mfb.hand_contact_show(armature=arm.name, index=0)
        gone = False
    except RuntimeError as e:
        gone = "no longer there" in str(e)
check("a click on a contact cleared: refused, saying so", gone)

# --- refusals
scene.frame_set(1)
check("End before Start: refused", run(use_range=True, frame_start=5, frame_end=2) == {"CANCELLED"}
      and "before Start" in last_error[0], last_error[0])
check("nothing to check against: refused", run(face=False, body=False, other_hand=False, props=False)
      == {"CANCELLED"} and "Choose what to check" in last_error[0], last_error[0])
with bpy.context.temp_override(selected_objects=[cup], active_object=cup):
    try:
        bpy.ops.mfb.hand_contact_check(armature="Nope")
        ok = False
    except RuntimeError as e:
        ok = "Nope is not a rig" in str(e)
check("a rig that isn't one: refused", ok)
sub = body.modifiers.new("Sub", "SUBSURF")
check("a body whose modifiers change its vertices: refused", run() == {"CANCELLED"}
      and "change its vertices" in last_error[0], last_error[0])
body.modifiers.remove(sub)
check("the body active instead of the rig: its rig is used", run([body], active=body) == {"FINISHED"}, last_error[0])

print(f"\n{'ALL PASS' if not fails else f'{fails} FAILED'}")
sys.stdout.flush()
os._exit(1 if fails else 0)
