"""Headless test of Live Link Face Import, on synthetic recordings made here (no real take is needed):
blender -b --factory-startup --python tests/blender_livelink_test.py -- <archetype folder (SKM_Face.dna, SKM_Body.dna)>
    <out>

The expressions go on the face root's raw attributes, one key per scene frame, replacing the keys inside the take and
keeping the others; the face goes to Raw Attributes and moves; the head turn goes on the neck and head bones (on a
split skeleton, the body's); Neutral, Eyes, a mapping file of one's own; refusals change nothing; one undo takes the
import back; the result bakes.
"""
import json
import math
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
from mfb.blender import livelink, rig  # noqa: E402
from mfb.blender.assemble import AssembleOptions, assemble, scan_folder  # noqa: E402
from mfb.core import livelink as LL  # noqa: E402

folder, out = sys.argv[sys.argv.index("--") + 1:][:2]
out = Path(out)
out.mkdir(parents=True, exist_ok=True)
results = []


def check(label, cond, detail=""):
    results.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{' - ' + detail if detail else ''}")


def write_take(path: Path, seconds=2.0, rate=30, tc_rate=60, values=None, drop=(10,)) -> Path:
    """A recording as the app writes it: `rate` samples a second on a `tc_rate` fps timecode; samples `drop` left
    out. `values`: column -> function of the time in seconds."""
    values = values or {}
    lines = [",".join(("Timecode", "BlendShapeCount") + LL.COLUMNS)]
    for i in range(int(round(seconds * rate)) + 1):
        if i in drop:
            continue
        t = i / rate
        frames = 12 * 3600 * tc_rate + t * tc_rate
        whole = int(math.floor(frames + 1e-9))
        sec, ff = divmod(whole, tc_rate)
        tc = f"{sec // 3600:02d}:{sec // 60 % 60:02d}:{sec % 60:02d}:{ff:02d}.{int(round((frames - whole) * 1000)):03d}"
        lines.append(",".join([tc, "61"] + [f"{values[n](t) if n in values else 0.0:.8f}" for n in LL.COLUMNS]))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def fcurve(arm, path, index=0):
    ad = arm.animation_data
    fcs = rig.slot_fcurves(ad.action, getattr(ad, "action_slot", None)) if ad and ad.action else None
    return fcs.find(path, index=index) if fcs is not None else None


def raw_fc(arm, attr):
    return fcurve(arm, f'pose.bones["{rig.FACE_ROOT}"]["{attr}"]')


def run(undo=False, **kw):
    try:
        return bpy.ops.mfb.live_link_face_import("EXEC_DEFAULT", undo, **kw), ""
    except RuntimeError as exc:         # an operator that reports an error raises in background mode
        return {"CANCELLED"}, str(exc)


def turned_front(arm, bone="head"):
    """Where the bone's rest front (the face's, -y) points now, in the armature's axes."""
    pb = arm.pose.bones[bone]
    r = pb.matrix.to_3x3() @ pb.bone.matrix_local.to_3x3().inverted()
    return r @ Vector((0.0, -1.0, 0.0))


JAW = lambda t: t / 2                   # noqa: E731  0 -> 1 over the two seconds
YAW = lambda t: 0.2 * t                 # noqa: E731  0 -> 0.4 rad
take = write_take(out / "take_30.csv", values={"JawOpen": JAW, "MouthSmileLeft": lambda t: 0.5,
                                               "EyeLookInLeft": lambda t: 0.8, "HeadYaw": YAW})
take60 = write_take(out / "take_60.csv", rate=60, values={"JawOpen": JAW}, drop=())

try:
    reset_scene()
    mfb.register()
    scan = scan_folder(folder)
    res = assemble(AssembleOptions(head_dna=scan.head, body_dna=scan.body, name="LL", materials=False))
    arm = res["armatures"]["head"]
    name = arm.name
    sc = bpy.context.scene
    sc.render.fps, sc.render.fps_base = 24, 1.0

    known = set(rig.runtime(arm, "head").raw_attrs)
    targets = {r for t in LL.MAPPING.values() for r in t}
    check("every control of the table is a raw control of a MetaHuman face", targets <= known,
          f"{len(targets)} controls; not on the face: {sorted(targets - known)[:4]}")
    check("the Face Rig panel's operators are registered", hasattr(bpy.types, "MFB_OT_live_link_face_import")
          and hasattr(bpy.types, "MFB_OT_live_link_face_mapping"))

    # keys of the user's: one inside the take's frames (replaced), one after them (kept)
    root = arm.pose.bones[rig.FACE_ROOT]
    root["jawOpen"] = 0.9
    root.keyframe_insert('["jawOpen"]', frame=10, group=rig.FACE_ROOT)
    root["jawOpen"] = 0.3
    root.keyframe_insert('["jawOpen"]', frame=200, group=rig.FACE_ROOT)

    sc.frame_set(1)
    jaw_rest = arm.pose.bones["FACIAL_C_Jaw"].rotation_euler.copy()
    bpy.ops.ed.undo_push(message="before Live Link Face")
    r, msg = run(undo=True, filepath=str(take), armature=name, start_frame=5)
    arm = bpy.data.objects[name]
    root = arm.pose.bones[rig.FACE_ROOT]
    n = LL.frame_count(LL.read_take(take), 24)
    last = 5 + n - 1
    check("imported", r == {"FINISHED"} and n == 49, f"{r} {n} frames {msg}")
    check("the face is set to Raw Attributes", arm.get(rig.PROP_DRIVE) == "RAW")
    check("the scene's frame range is the take's", (sc.frame_start, sc.frame_end) == (5, last),
          f"{sc.frame_start}-{sc.frame_end}")
    fc = raw_fc(arm, "jawOpen")
    keys = sorted(round(k.co[0]) for k in fc.keyframe_points) if fc else []
    check("one key per frame, the user's key inside the take replaced, the one after it kept",
          keys == list(range(5, last + 1)) + [200], f"{len(keys)} keys, {keys[:3]} ... {keys[-2:]}")
    vals = [fc.evaluate(f) for f in (5, 10, 29, last)]
    check("the values are the take's at the scene's frame rate (24 fps, from 30 samples a second, a dropped one "
          "filled in)", all(abs(a - b) < 1e-4 for a, b in zip(vals, (0.0, 5 / 48, 0.5, 1.0))),
          ", ".join(f"{v:.4f}" for v in vals))
    check("linear between keys", all(k.interpolation == "LINEAR" for k in fc.keyframe_points if k.co[0] <= last))
    smile = raw_fc(arm, "mouthCornerPullL")
    cheek = raw_fc(arm, "eyeCheekRaiseL")
    check("a smile: a corner pull and a little cheek raise; a steady value has a key at each end",
          smile is not None and len(smile.keyframe_points) == 2 and abs(smile.evaluate(20) - 0.5) < 1e-5
          and cheek is not None and abs(cheek.evaluate(20) - 0.125) < 1e-5)
    look = raw_fc(arm, "eyeLookRightL")
    check("the left eye looking in looks to the face's right", look is not None and abs(look.evaluate(9) - 0.8) < 1e-5)

    sc.frame_set(last)
    check("the keys play: the raw attribute follows the frame", abs(root["jawOpen"] - 1.0) < 1e-4,
          f"{root['jawOpen']:.4f}")
    jaw = arm.pose.bones["FACIAL_C_Jaw"].rotation_euler
    check("the face moves: the jaw opens", (Vector(jaw) - Vector(jaw_rest)).length > 0.1,
          f"{tuple(round(a, 3) for a in jaw)}")
    front = turned_front(arm)
    check("the head turns to the face's right by the take's yaw", abs(front.x + math.sin(0.4)) < 0.01
          and abs(front.z) < 0.01, f"front {tuple(round(c, 3) for c in front)}")
    neck = turned_front(arm, "neck_02")
    check("the neck takes its share", abs(neck.x + math.sin(0.2)) < 0.01, f"{neck.x:.3f}")
    sc.frame_set(5)
    check("the head looks ahead where the take does", abs(turned_front(arm).x) < 1e-4)

    # one undo takes the import back
    bpy.ops.ed.undo()
    arm = bpy.data.objects[name]
    fc = raw_fc(arm, "jawOpen")
    check("one undo takes the import back: keys, drive and head", arm.get(rig.PROP_DRIVE) == "BOARD"
          and fc is not None and len(fc.keyframe_points) == 2 and raw_fc(arm, "mouthCornerPullL") is None
          and fcurve(arm, 'pose.bones["head"].rotation_euler', 2) is None)

    # again, with Neutral at the first frame, no head and no eyes, from a 60 samples/s take
    r, msg = run(filepath=str(take), armature=name, start_frame=5, use_neutral=True, neutral_frame=5, head=False,
                 eyes=False)
    fc = raw_fc(arm, "jawOpen")
    smile = raw_fc(arm, "mouthCornerPullL")
    check("Neutral: the face at rest is taken off the take", r == {"FINISHED"} and abs(smile.evaluate(20)) < 1e-6
          and abs(fc.evaluate(last) - 1.0) < 1e-4, msg)
    check("no head, no eyes: those aren't keyed", fcurve(arm, 'pose.bones["head"].rotation_euler', 2) is None
          and raw_fc(arm, "eyeLookRightL") is None)
    r, msg = run(filepath=str(take60), armature=name, start_frame=5, head=False)
    fc = raw_fc(arm, "jawOpen")
    check("a 60 samples/s take fills the same frames, keys replaced again, not added",
          r == {"FINISHED"} and len(fc.keyframe_points) == n + 1 and abs(fc.evaluate(29) - 0.5) < 1e-4, msg)

    # a table of one's own
    table = out / "mapping.json"
    r = bpy.ops.mfb.live_link_face_mapping(filepath=str(table))
    check("Save Mapping File writes the built-in table", r == {"FINISHED"}
          and LL.load_mapping(table) == LL.MAPPING)
    data = json.loads(table.read_text())
    data["mapping"] = {"JawOpen": {"jawOpen": 0.5}}
    table.write_text(json.dumps(data))
    r, msg = run(filepath=str(take), armature=name, start_frame=5, mapping_file=str(table), head=False)
    check("a mapping file of one's own is used", r == {"FINISHED"} and abs(raw_fc(arm, "jawOpen").evaluate(last)
                                                                          - 0.5) < 1e-4, msg)

    # refusals change nothing
    state = [(k.co[0], k.co[1]) for k in raw_fc(arm, "jawOpen").keyframe_points]
    junk = out / "junk.csv"
    junk.write_text("name,value\nfoo,1\n")
    long_line = out / "long_line.csv"
    long_line.write_text("x" * 200000 + "\n")
    for label, kw, why in (
            ("not a recording", dict(filepath=str(junk)), "Timecode"),
            ("a wrong file with one very long line", dict(filepath=str(long_line)), "Error: Not a Live Link Face"),
            ("a missing file", dict(filepath=str(out / "missing.csv")), "Can't read"),
            ("Neutral outside the take", dict(filepath=str(take), use_neutral=True, neutral_frame=400), "outside"),
            ("a broken mapping file", dict(filepath=str(take), mapping_file=str(junk)), "mapping file"),
            ("no such rig", dict(filepath=str(take), armature="no such rig"), "Choose")):
        r, msg = run(armature=kw.pop("armature", name), start_frame=5, **kw)
        check(f"refused: {label}, nothing changed", r == {"CANCELLED"} and why in msg
              and [(k.co[0], k.co[1]) for k in raw_fc(arm, "jawOpen").keyframe_points] == state, msg.strip())

    # the Face Rig panel: the button on the character's row, for that character
    ops = []

    class Layout:
        def __getattr__(self, attr):
            return lambda *args, **kw: self

        def operator(self, idname, **kw):
            op = type("Op", (), {})()
            ops.append((idname, op))
            return op

    from mfb.blender import ui
    ui.MFB_PT_face.draw(type("P", (), {"layout": Layout()})(), bpy.context)
    drawn = {i: getattr(op, "armature", None) for i, op in ops}
    props = []
    Layout.prop = lambda self, data, prop, **kw: props.append(prop) or self
    livelink.MFB_OT_live_link_face_import.draw(type("O", (), {"layout": Layout(), "use_neutral": True})(), bpy.context)
    check("the import's options draw", {"start_frame", "head", "eyes", "use_neutral", "neutral_frame", "smooth",
                                        "brows", "eyelids", "mouth", "jaw", "mirror", "fit_range", "timecode_rate",
                                        "mapping_file"} == set(props), str(props))
    check("the Face Rig panel draws Import Live Link Face and Save Mapping File on the character's row",
          drawn.get("mfb.live_link_face_import") == name and "mfb.live_link_face_mapping" in drawn, str(drawn))

    # the take bakes (the head bones' keys don't get in the bake's way), and a baked character refuses an import
    r, msg = run(filepath=str(take), armature=name, start_frame=5)
    r = bpy.ops.mfb.bake_rig(armature=name)
    check("the imported take bakes", r == {"FINISHED"} and rig.baked(arm))
    r, msg = run(filepath=str(take), armature=name, start_frame=5)
    check("a baked character refuses it", r == {"CANCELLED"} and "Un-bake" in msg, msg.strip())
    bpy.ops.mfb.unbake_rig(armature=name)

    # a take's file with a stray quote in it (edited by hand): its line is left out, the rest is keyed to the end
    quoted = write_take(out / "take_quote.csv", seconds=4.0, rate=60, values={"JawOpen": lambda t: t / 4}, drop=())
    rows = quoted.read_text(encoding="utf-8").splitlines()
    rows[6] = rows[6].replace(",61,", ',"61,', 1)
    quoted.write_text("\n".join(rows) + "\n", encoding="utf-8")
    r, msg = run(filepath=str(quoted), armature=name, start_frame=1)
    fc = raw_fc(bpy.data.objects[name], "jawOpen")
    check("a take with a stray quote in one line is keyed to its end (4 s: frames 1-97)", r == {"FINISHED"}
          and abs(fc.evaluate(97) - 1.0) < 1e-3 and abs(fc.evaluate(49) - 0.5) < 1e-3,
          msg.strip().splitlines()[-1] if msg.strip() else f"{fc.evaluate(97):.3f} at frame 97")
    # a take within one second, on Auto: 20 samples on the app's 60 fps timecode are a third of a second, 8 frames
    brief = write_take(out / "take_brief.csv", seconds=19 / 60, rate=60, values={"JawOpen": lambda t: 3 * t}, drop=())
    r, msg = run(filepath=str(brief), armature=name, start_frame=300)
    fc = raw_fc(bpy.data.objects[name], "jawOpen")
    at = [round(k.co[0]) for k in fc.keyframe_points if k.co[0] >= 300]
    check("a take within one second is keyed on a 60 fps timecode's frames (300-307 at 24 fps)", r == {"FINISHED"}
          and (at[0], at[-1]) == (300, 307) and abs(fc.evaluate(306) - 0.75) < 1e-3,
          msg.strip() or f"frames {at[0]}-{at[-1]}, {fc.evaluate(306):.3f} at frame 306")

    # a split skeleton: the head turn goes on the body's bones, which the head's follow
    reset_scene()
    res = assemble(AssembleOptions(head_dna=scan.head, body_dna=scan.body, name="LS", materials=False,
                                   combine_skeletons=False))
    head, body = res["armatures"]["head"], res["armatures"]["body"]
    sc = bpy.context.scene
    sc.render.fps, sc.render.fps_base = 24, 1.0
    r, msg = run(filepath=str(take), armature=head.name, start_frame=1)
    path = 'pose.bones["head"].rotation_' + ("quaternion" if body.pose.bones["head"].rotation_mode == "QUATERNION"
                                             else "euler")
    check("split skeleton: the head turn is keyed on the body", r == {"FINISHED"} and fcurve(body, path, 0) is not None
          and fcurve(head, path, 0) is None, msg)
    sc.frame_set(49)
    front = turned_front(head)
    check("split skeleton: the head's bones follow the turn", abs(front.x + math.sin(0.4)) < 0.01,
          f"{front.x:.3f}")
    r, msg = run(filepath=str(take), armature=body.name, start_frame=1)
    check("the body rig's row has no face: refused", r == {"CANCELLED"} and "no face rig" in msg, msg.strip())
except Exception:
    traceback.print_exc()
    results.append(False)
print(f"RESULT {sum(results)}/{len(results)} passed")
sys.exit(0 if results and all(results) else 1)
