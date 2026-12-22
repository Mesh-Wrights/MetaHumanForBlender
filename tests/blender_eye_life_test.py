"""Headless test of Blink and Eye Life on a real rig (needs Epic's ArchetypeDNA):
blender -b --factory-startup --python-exit-code 1 --python tests/blender_eye_life_test.py -- <ArchetypeDNA folder> <out>

A character whose face board is keyed with Key Face (every knob, the blink knobs too) and one blink of its own gets
Blink and Eye Life: the keys go on an NLA track of the armature, the face's own action is left as it was, the rig shuts
the eyes on each blink and turns them on each jump (the knobs don't move), its own blink is kept clear, and Mute and
Remove take it away. Ranges add one by one, a new seed replaces the keys in its range. In Raw Attributes mode the raw
blink and look controls carry it, the export's face curves too. A fast head turn on the body's keys sets off a blink.
Refusals change nothing.
"""
import sys
import traceback
from pathlib import Path

import bpy
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "addon"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _testutil import reset_scene  # noqa: E402
import mfb  # noqa: E402
from mfb.blender import expression_ui, eye_life, export_ue, faceboard, rig, unreal_check  # noqa: E402
from mfb.blender.assemble import AssembleOptions, assemble, scan_folder  # noqa: E402
from mfb.core import eye_life as EL  # noqa: E402

folder, out = sys.argv[sys.argv.index("--") + 1:][:2]
Path(out).mkdir(parents=True, exist_ok=True)
results = []
TOL = 1e-3


def check(label, cond, detail=""):
    results.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{' - ' + str(detail) if detail else ''}")


def run(op, **kw):
    """An operator's result, or {"ERROR": message} when it reports an error (which raises from Python)."""
    try:
        return op(**kw)
    except RuntimeError as exc:
        return {"ERROR": str(exc)}


def own_keys(obj):
    """(data path, index, keys) of every F-curve of the object's own action."""
    ad = obj.animation_data
    fcurves = rig.slot_fcurves(ad.action, getattr(ad, "action_slot", None)) if ad is not None else None
    return sorted((fc.data_path, fc.array_index, tuple(tuple(k.co) for k in fc.keyframe_points))
                  for fc in fcurves or ())


def life_keys(arm):
    """channel -> [(frame, value)] of the layer's action."""
    _, strip, act = eye_life.layer(arm)
    fcurves = rig.slot_fcurves(act, getattr(strip, "action_slot", None))
    out = {}
    for kind, prop in eye_life.CHANNELS.items():
        fc = fcurves.find(f'["{prop}"]')
        out[kind] = [(int(round(k.co[0])), round(float(k.co[1]), 6)) for k in fc.keyframe_points] if fc else []
    return out


def controls(arm, sc, frame):
    """The raw controls the face rig evaluates at a frame, by short name (eyeBlinkL ...)."""
    sc.frame_set(frame)
    rig.update_rig(arm, force=True)
    rt, res = rig.face_result(arm)
    return {rig.raw_attr_name(n): float(v) for n, v in zip(rt.dna.definition.raw_control_names, res.controls)}


def settings(sc, **kw):
    s = sc.mfb_eye_life
    for k, v in {"use_scene_range": True, "blinks_per_minute": 15.0, "eyes": "SUBTLE", "seed": 3, "doubles": True,
                 "head_turns": False, **kw}.items():
        setattr(s, k, v)
    return s


try:
    reset_scene()
    mfb.register()
    sc = bpy.context.scene
    sc.render.fps, sc.render.fps_base = 24, 1.0
    sc.frame_start, sc.frame_end = 1, 240
    scan = scan_folder(folder)
    res = assemble(AssembleOptions(head_dna=scan.head, body_dna=scan.body, name="Life", materials=False))
    arm, body = res["armatures"]["head"], res["armatures"]["body"]
    board = bpy.data.objects[arm[rig.PROP_BOARD_NAME]]
    rt = rig.runtime(arm, "head")
    check("the archetype face has both blink knobs and both eye knobs",
          min(rt.blink_gui) >= 0 and min(i for pair in rt.eye_gui for i in pair) >= 0)

    # ------------------------------------------------------------------ the user's animation: Key Face, one blink
    sc.frame_set(1)
    check("Key Face keys the board (the blink knobs too)", bpy.ops.mfb.key_face() == {"FINISHED"})
    blink_knob = board.pose.bones["CTRL_L_eye_blink"]
    unit = board[faceboard.PROP_GUI_UNITS][rt.blink_gui[0]]
    for f, v in ((100, 0.0), (103, 1.0), (107, 0.0)):
        blink_knob.location[1] = v * unit
        blink_knob.keyframe_insert("location", index=1, frame=f)
    blink_knob.location[1] = 0.0
    before = own_keys(board)
    arm_before = own_keys(arm)
    check("the board's own action keys the blink knob (it would play over a track of keys on the knobs)",
          any(p == blink_knob.path_from_id("location") and i == 1 for p, i, _ in before))

    # ------------------------------------------------------------------ refusals change nothing
    settings(sc, use_scene_range=False, frame_start=10, frame_end=12)
    r = run(bpy.ops.mfb.eye_life_add, armature=arm.name)
    check("a range of 3 frames is refused", "ERROR" in r and "too short" in r["ERROR"], r)
    arm[rig.PROP_BAKE] = {"start": 1, "end": 2, "strips": []}
    settings(sc)
    r = run(bpy.ops.mfb.eye_life_add, armature=arm.name)
    check("a baked character is refused", "ERROR" in r and "Un-bake" in r["ERROR"], r)
    del arm[rig.PROP_BAKE]
    ad = arm.animation_data_create()
    ad.use_nla = False
    r = run(bpy.ops.mfb.eye_life_add, armature=arm.name)
    check("an armature with its NLA off is refused", "ERROR" in r and "NLA turned off" in r["ERROR"], r)
    ad.use_nla = True
    check("refusals made no track, action or property", eye_life.layer(arm) is None
          and not [a for a in bpy.data.actions if a.get(eye_life.PROP_LIFE)]
          and not any(p in arm for p in rig.LIFE_PROPS))

    # ------------------------------------------------------------------ Add
    settings(sc)
    r = run(bpy.ops.mfb.eye_life_add, armature=arm.name)
    check("Add finishes", r == {"FINISHED"}, r)
    lay = eye_life.layer(arm)
    check("the keys are on the NLA track 'MFB Blink and Eye Life' of the armature, one strip, its own action",
          lay is not None and len(lay[0].strips) == 1 and lay[2] is not None
          and lay[2].get(eye_life.PROP_LIFE) == arm and lay[1].blend_type == "REPLACE", lay)
    check("the board's own action is as it was", own_keys(board) == before)
    check("the armature's own action is as it was", own_keys(arm) == arm_before)
    check("Ready for Unreal counts the track as face animation (frames 1-240, the board's keys end at 107)",
          unreal_check.face_keys(arm) == (1, 240), unreal_check.face_keys(arm))
    keys = life_keys(arm)
    busy = EL.busy_frames(eye_life.own_blinks(arm, 1, 240), 1)
    check("the user's blink counts as busy (frames around 103)", busy and min(busy) >= 100 and max(busy) <= 107, busy)
    expect = EL.add(1, 240, 24.0, 15.0, "SUBTLE", 3, True, busy)
    check("the keys are the core's for that seed and range",
          keys["blink"] == [(f, round(v, 6)) for f, v in expect.keys["blink"]]
          and keys["look_x"] == [(f, round(v, 6)) for f, v in expect.keys["look_x"]], len(keys["blink"]))
    check("some blinks and eye jumps were made", len(expect.blinks) >= 2 and len(expect.fixations) >= 3,
          f"{len(expect.blinks)} blinks, {len(expect.fixations)} fixations")
    margin = EL.AVOID * 24
    check("no blink near the user's own", all(b.end + margin < min(busy) or b.start - margin > max(busy)
                                              for b in expect.blinks))

    # the rig puts it on top
    shut = next(b for b in expect.blinks if b.depth == 1.0)
    c = controls(arm, sc, shut.start + shut.close)
    check("on a blink's shut frame the rig shuts both eyes", c["eyeBlinkL"] > 1 - TOL and c["eyeBlinkR"] > 1 - TOL,
          f"{c['eyeBlinkL']:.3f} {c['eyeBlinkR']:.3f}")
    check("the blink knobs didn't move", abs(blink_knob.location[1]) < 1e-9)
    root = arm.pose.bones[rig.FACE_ROOT]
    check("Face Board mode: the face root's eyeBlinkL (what Unreal reads) shows it", root["eyeBlinkL"] > 1 - TOL)
    c = controls(arm, sc, 103)
    check("the user's own blink still plays", c["eyeBlinkL"] > 1 - TOL)
    fx = next(f for f in expect.fixations[1:] if abs(f.x) > 0.3)
    c = controls(arm, sc, fx.frame)
    look = c["eyeLookLeftL"] - c["eyeLookRightL"]
    check("on an eye jump the rig turns the eyes by its degrees (40 degrees a full knob)",
          abs(look - fx.x / rig.EYE_YAW) < TOL, f"{look:.4f} vs {fx.x / rig.EYE_YAW:.4f}")
    open_frame = next(f for f in range(2, 240) if all(not (b.start <= f <= b.end) for b in expect.blinks)
                      and abs(f - 103) > 10)
    c = controls(arm, sc, open_frame)
    check("between blinks the eyes are open", c["eyeBlinkL"] < TOL, open_frame)

    # mute and unmute
    track = eye_life.layer(arm)[0]
    track.mute = True
    c = controls(arm, sc, shut.start + shut.close)
    check("muted: no blink, the eyes as animated", c["eyeBlinkL"] < TOL and rig.life(arm) is None)
    track.mute = False
    c = controls(arm, sc, shut.start + shut.close)
    check("unmuted: the blink is back", c["eyeBlinkL"] > 1 - TOL)

    # with the eyes on the aim: the jumps still turn them
    rig.set_look_at(arm, 1.0)
    c_on = controls(arm, sc, fx.frame)
    track.mute = True
    c_off = controls(arm, sc, fx.frame)
    track.mute = False
    d = (c_on["eyeLookLeftL"] - c_on["eyeLookRightL"]) - (c_off["eyeLookLeftL"] - c_off["eyeLookRightL"])
    check("Eyes Look at Aim on: the jumps turn the eyes from where the aim points", abs(d - fx.x / rig.EYE_YAW) < TOL,
          f"{d:.4f}")
    rig.set_look_at(arm, 0.0)

    # ------------------------------------------------------------------ another range, another seed
    first = life_keys(arm)
    settings(sc, use_scene_range=False, frame_start=241, frame_end=480)
    r = run(bpy.ops.mfb.eye_life_add, armature=arm.name)
    second = life_keys(arm)
    check("a second range adds to the first: the first's keys stay", r == {"FINISHED"}
          and all([k for k in second[ch] if k[0] <= 240] == first[ch] for ch in first))
    lay = eye_life.layer(arm)
    check("one strip plays every key (frames 1-480)", len(lay[0].strips) == 1
          and tuple(int(v) for v in lay[2].frame_range) == (1, 480), tuple(lay[2].frame_range))
    settings(sc, seed=4)
    run(bpy.ops.mfb.eye_life_add, armature=arm.name)
    third = life_keys(arm)
    expect4 = EL.add(1, 240, 24.0, 15.0, "SUBTLE", 4, True, busy)
    check("Add again with another seed replaces the keys in its range, and only there",
          [k for k in third["blink"] if k[0] <= 240] == [(f, round(v, 6)) for f, v in expect4.keys["blink"]]
          and [k for k in third["blink"] if k[0] > 240] == [k for k in second["blink"] if k[0] > 240])
    check("still one track and one action", len([t for t in arm.animation_data.nla_tracks if t.name == eye_life.TRACK])
          == 1 and len([a for a in bpy.data.actions if a.get(eye_life.PROP_LIFE) == arm]) == 1)

    # ------------------------------------------------------------------ Raw Attributes mode
    shut4 = next(b for b in expect4.blinks if b.depth == 1.0)
    c = controls(arm, sc, shut4.start + shut4.close)
    check("Face Board: the face root shows the blink on its shut frame", root["eyeBlinkL"] > 1 - TOL)
    settings(sc, seed=3)
    check("Raw Attributes mode set (on that frame)",
          bpy.ops.mfb.set_drive(armature=arm.name, mode="RAW") == {"FINISHED"})
    check("going to Raw Attributes mid-blink doesn't leave the blink on the face root for good",
          root["eyeBlinkL"] < TOL and abs(root["eyeLookLeftL"]) + abs(root["eyeLookRightL"]) < TOL,
          f"{root['eyeBlinkL']:.3f}")
    root["eyeWidenL"] = 0.5                     # the user's, unkeyed
    for f, v in ((150, 0.0), (153, 1.0), (157, 0.0)):
        root["eyeBlinkR"] = v
        root.keyframe_insert('["eyeBlinkR"]', frame=f, group=rig.FACE_ROOT)
    run(bpy.ops.mfb.eye_life_add, armature=arm.name)
    busy_raw = EL.busy_frames(eye_life.own_blinks(arm, 1, 240), 1)
    check("Raw Attributes: the raw eyeBlinkR keys count as the animation's own blink",
          busy_raw and min(busy_raw) >= 150 and max(busy_raw) <= 157, busy_raw)
    raw_life = EL.add(1, 240, 24.0, 15.0, "SUBTLE", 3, True, busy_raw)
    shut = next(b for b in raw_life.blinks if b.depth == 1.0)
    f_shut = shut.start + shut.close
    c = controls(arm, sc, f_shut)
    check("Raw Attributes: on a shut frame the rig reads eyeBlinkL 1 and eyeWidenL 0 (the blink wins over widen)",
          c["eyeBlinkL"] > 1 - TOL and c["eyeWidenL"] < TOL, f"{c['eyeBlinkL']:.3f} {c['eyeWidenL']:.3f}")
    check("Raw Attributes: the face root keeps the user's values", abs(root["eyeWidenL"] - 0.5) < 1e-6
          and abs(root.get("eyeBlinkL", 0.0)) < 1e-6)
    c = controls(arm, sc, open_frame if all(not (b.start <= open_frame <= b.end) for b in raw_life.blinks) else 1)
    check("Raw Attributes: between blinks the user's widen stays", abs(c["eyeWidenL"] - 0.5) < TOL,
          f"{c['eyeWidenL']:.3f}")
    fx = next(f for f in raw_life.fixations[1:] if abs(f.x) > 0.3)
    c = controls(arm, sc, fx.frame)
    look = c["eyeLookLeftL"] - c["eyeLookRightL"]
    check("Raw Attributes: an eye jump turns the raw look controls", abs(look - fx.x / rig.EYE_YAW) < TOL,
          f"{look:.4f}")
    curves = export_ue.bake_face_curves(arm, f_shut, f_shut)
    check("Raw Attributes: Export to Unreal's face curves carry the blink",
          curves["curves"]["CTRL_expressions_eyeBlinkL"][0] > 1 - TOL
          and curves["curves"]["CTRL_expressions_eyeWidenL"][0] < TOL)
    sc.frame_set(f_shut)
    expression_ui._set_raw(arm, {"eyeWidenL": 1.0})      # the Expression Editor shows an expression
    rt, res = rig.face_result(arm)
    c = {rig.raw_attr_name(n): float(v) for n, v in zip(rt.dna.definition.raw_control_names, res.controls)}
    check("the Expression Editor's pose gets no blink on top (it measures the face)",
          c["eyeBlinkL"] < TOL and c["eyeWidenL"] > 1 - TOL, f"{c['eyeBlinkL']:.3f} {c['eyeWidenL']:.3f}")
    root["eyeWidenL"] = 0.5
    rt, res = rig.face_result(arm)
    c = {rig.raw_attr_name(n): float(v) for n, v in zip(rt.dna.definition.raw_control_names, res.controls)}
    check("once the raw attributes change, the blink is back", c["eyeBlinkL"] > 1 - TOL)
    root["eyeWidenL"] = 0.0
    bpy.ops.mfb.set_drive(armature=arm.name, mode="BOARD")
    curves = export_ue.bake_face_curves(arm, f_shut, f_shut)
    check("Face Board: the face curves carry the blink", curves["curves"]["CTRL_expressions_eyeBlinkL"][0] > 1 - TOL)

    # ------------------------------------------------------------------ head turns
    head = body.pose.bones["head"]
    prop = "rotation_quaternion" if head.rotation_mode == "QUATERNION" else "rotation_euler"
    for f, angle in ((60, 0.0), (64, 1.0), (120, 1.0)):      # about 57 degrees in 4 frames: some 340 degrees a second
        if prop == "rotation_quaternion":
            head.rotation_quaternion = (np.cos(angle / 2), 0.0, 0.0, np.sin(angle / 2))
        else:
            head.rotation_euler = (0.0, 0.0, angle)
        head.keyframe_insert(prop, frame=f)
    speeds = eye_life.head_speeds(arm, 1, 240, 24.0)
    check("head turn speed is read from the body's keys (split skeleton)", max(speeds[59:63]) > 200
          and max(speeds[70:110]) < 1, f"{max(speeds):.0f} degrees/s")
    settings(sc, head_turns=True, blinks_per_minute=0.0, eyes="NONE")
    run(bpy.ops.mfb.eye_life_add, armature=arm.name)
    blinks = [k for k in life_keys(arm)["blink"] if k[0] <= 240 and k[1] > 0.5]
    check("Blink on Head Turns: a blink as the turn starts (and no other at 0 a minute)",
          blinks and all(58 <= f <= 70 for f, _ in blinks), blinks)

    # ------------------------------------------------------------------ Bake Rig Animation bakes it
    f = next(k[0] for k in life_keys(arm)["blink"] if k[0] <= 240 and k[1] == 1.0)
    lids = [pb for pb in arm.pose.bones if "Eyelid" in pb.name]

    def lid_pose():
        return np.array([[*pb.location, *pb.rotation_euler] for pb in lids])

    r = run(bpy.ops.mfb.bake_rig, armature=arm.name, frame_start=f - 1, frame_end=f + 1)
    sc.frame_set(f)
    baked_pose = lid_pose()
    run(bpy.ops.mfb.unbake_rig, armature=arm.name)
    eye_life.layer(arm)[0].mute = True
    controls(arm, sc, f)
    open_pose = lid_pose()
    eye_life.layer(arm)[0].mute = False
    controls(arm, sc, f)
    live_pose = lid_pose()
    check("Bake Rig Animation bakes the blink (the baked lids are the live rig's, not the open eyes')",
          r == {"FINISHED"} and len(lids) > 0 and np.abs(baked_pose - live_pose).max() < 1e-4
          and np.abs(baked_pose - open_pose).max() > 1e-3,
          f"{r}, {len(lids)} lid bones, {np.abs(baked_pose - open_pose).max():.4f}")

    # ------------------------------------------------------------------ Remove
    r = run(bpy.ops.mfb.eye_life_remove, armature=arm.name)
    check("Remove finishes", r == {"FINISHED"}, r)
    check("Remove takes the track, the action and the properties", eye_life.layer(arm) is None
          and not [a for a in bpy.data.actions if a.get(eye_life.PROP_LIFE) == arm]
          and not any(p in arm for p in rig.LIFE_PROPS))
    c = controls(arm, sc, f_shut)
    check("after Remove, no blink", c["eyeBlinkL"] < TOL)
    check("the board's own action is still as it was", own_keys(board) == before)
    r = run(bpy.ops.mfb.eye_life_remove, armature=arm.name)
    check("Remove with nothing to remove changes nothing", r == {"CANCELLED"}, r)
    check("the panel is registered under the Face Rig panel",
          getattr(bpy.types, "MFB_PT_face_life", None) is not None
          and bpy.types.MFB_PT_face_life.bl_parent_id == "MFB_PT_face")
except Exception:
    traceback.print_exc()
    check("no exception", False)

print(f"\n{sum(results)}/{len(results)} passed")
sys.exit(0 if all(results) else 1)
