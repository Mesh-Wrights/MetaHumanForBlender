"""Headless test of the Hand Pose Library (blender/hand_pose_ui.py) on Epic's archetype body:

blender -b --factory-startup --python tests/blender_hand_pose_test.py -- <archetype folder> <out>

Applies the built-in poses to the left, right and both hands, at a strength, with and without keys; checks that only
the segment joints turn, that the body rig moves the helper joints from them, that the right hand is the mirror image
of the left, and that the user's poses are saved, loaded, removed, exported and imported through the JSON pose file.
Refusals change nothing.
"""
import json
import sys
import traceback
from pathlib import Path

import bpy
import numpy as np
from mathutils import Quaternion

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "addon"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _testutil import reset_scene  # noqa: E402
import mfb  # noqa: E402
from mfb.blender import fingers as FB  # noqa: E402
from mfb.blender import hand_pose_ui as HU  # noqa: E402
from mfb.blender import menu, rig  # noqa: E402
from mfb.blender.assemble import AssembleOptions, assemble, scan_folder  # noqa: E402
from mfb.core import hand_pose as H  # noqa: E402

folder, out = sys.argv[sys.argv.index("--") + 1:][:2]
out = Path(out)
out.mkdir(parents=True, exist_ok=True)
reset_scene()
mfb.register()
results = []


def check(label, cond, detail=""):
    results.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{' - ' + str(detail) if detail != '' else ''}")


SEG = {s: [H.joint_name(j, s) for j in H.JOINTS] for s in H.SIDES}


def rot(name):
    return HU.rotation(arm.pose.bones[name])


def rest_all():
    for pb in arm.pose.bones:
        pb.rotation_quaternion = (1, 0, 0, 0)
        pb.rotation_euler = (0, 0, 0)
        pb.rotation_axis_angle = (0, 0, 1, 0)
        pb.location = (0, 0, 0)
    rig.update_rig(arm, force=True)
    bpy.context.view_layer.update()


def run(op, **kwargs):
    """An operator's result; a refusal (an error report, which a background run raises) gives {"CANCELLED"}."""
    try:
        return op(**kwargs)
    except RuntimeError as exc:
        print("  refused:", exc)
        return {"CANCELLED"}


def pose_snapshot():
    """Every pose bone's location, rotation (as a quaternion) and scale."""
    return {pb.name: (tuple(pb.location), tuple(HU.rotation(pb)), tuple(pb.scale)) for pb in arm.pose.bones}


def changed(before, after, tol=1e-6):
    return sorted(n for n in before if np.abs(np.subtract(before[n][0], after[n][0])).max() > tol
                  or H.angle(before[n][1], after[n][1]) > 1e-3
                  or np.abs(np.subtract(before[n][2], after[n][2])).max() > tol)


def apply(pose, side="BOTH", strength=1.0, key=False):
    st.pose, st.side, st.strength = HU.BUILTIN + pose if ":" not in pose else pose, side, strength
    r = run(bpy.ops.mfb.hand_pose_apply, key=key)
    bpy.context.view_layer.update()
    return r


def world_heads(names):
    return np.array([tuple(arm.pose.bones[n].head) for n in names])


class Layout:
    """Stands in for a UILayout: takes any call, records the operators and labels drawn."""

    def __init__(self, log):
        self.log = log

    def __getattr__(self, name):
        def call(*args, **kwargs):
            if name in ("operator", "label"):
                self.log.append((name, args[0] if args else kwargs.get("text", "")))
            if name == "operator":
                return type("Props", (), {})()
            return Layout(self.log)
        return call


try:
    scan = scan_folder(folder)
    res = assemble(AssembleOptions(body_dna=scan.body, name="H", materials=False))
    arm = res["armatures"]["body"]
    arm_units = 1.0 if rig.assembled_in_metres(arm) else 100.0
    sc = bpy.context.scene
    st = sc.mfb_hand
    st.file = str(out / "my_hand_poses.json")
    for f in out.glob("*.json"):
        f.unlink()
    bpy.context.view_layer.objects.active = arm
    rt = rig.runtime(arm, "body")
    names = rt.dna.definition.joint_names

    # --- registered, found, listed
    check("the Hand Poses panel is in the MetaHuman sidebar tab and the MetaHuman menu opens it",
          getattr(bpy.types, "MFB_PT_hand_pose", None) is not None
          and bpy.types.MFB_PT_hand_pose.bl_category == "MetaHuman"
          and any(p == "MFB_PT_hand_pose" for p, _, _ in menu.TOOLS))
    check("the body DNA has every segment joint the poses turn, and no thumb metacarpal",
          all(n in names for s in H.SIDES for n in SEG[s]) and "thumb_metacarpal_l" not in names)
    check("the segment joints are inputs of the body rig, which drives none of them",
          all(n in {j for j, _ in rt.rig.quat_inputs} for s in H.SIDES for n in SEG[s])
          and not any(rt.driven[list(rt.joint_idx).index(names.index(n))] for s in H.SIDES for n in SEG[s]))
    check("the character is found from its armature", HU.hand_rig(bpy.context) == arm)
    body_mesh = next(o for o in arm.children if o.type == "MESH")
    bpy.context.view_layer.objects.active = body_mesh
    check("and from one of its meshes", HU.hand_rig(bpy.context) == arm)
    bpy.context.view_layer.objects.active = arm
    items = [i[0] for i in HU._pose_items(st, bpy.context)]
    check("the list has the 10 built-in poses, each with its icon",
          items == [HU.BUILTIN + p.name for p in H.builtin_poses()], len(items))
    log = []
    bpy.types.MFB_PT_hand_pose.draw(type("P", (), {"layout": Layout(log)})(), bpy.context)
    ops = [a for k, a in log if k == "operator"]
    check("the panel draws Apply, Apply and Key, Save Pose, Remove, Import and Export",
          ops.count("mfb.hand_pose_apply") == 2 and {"mfb.hand_pose_save", "mfb.hand_pose_remove",
                                                     "mfb.hand_pose_import", "mfb.hand_pose_export"} <= set(ops), ops)

    # --- apply: only the segment joints turn, the body rig moves the helpers
    rest_all()
    before = pose_snapshot()
    r = apply("Fist", "LEFT")
    after = pose_snapshot()
    moved = changed(before, after)
    segments_moved = [n for n in moved if n in SEG["l"]]
    helpers = [n for n in moved if n not in SEG["l"]]
    check("Apply (Fist, Left) turns the 15 segment joints of the left hand", r == {"FINISHED"}
          and sorted(segments_moved) == sorted(SEG["l"]), len(segments_moved))
    check("and nothing of the right hand", not any(n.endswith("_r") for n in moved))
    fist = next(p for p in H.builtin_poses() if p.name == "Fist")
    check("each segment joint has the pose's rotation", max(H.angle(rot(H.joint_name(j, "l")), fist.rotations[j])
                                                             for j in H.JOINTS) < 0.01)
    driven = {names[j] for j in np.flatnonzero(rt.rig.driven_joints())}
    check("the body rig moved the hand's helper joints (knuckles, finger halves) and only joints it drives",
          len(helpers) > 20 and set(helpers) <= driven, f"{len(helpers)} helpers, e.g. {helpers[:4]}")
    si = next(i for i, s in enumerate(rt.dna.rbf.solvers) if s.name == "index_l_02_UERBFSolver")
    weights = rt.rig.rbf.last_weights[si]
    pose_names = [rt.dna.rbf.poses[p].name for p in rt.dna.rbf.solvers[si].pose_indices]
    check("the index finger's curl corrective is on, the strongest of its solver",
          int(np.argmax(weights)) == pose_names.index("index_l_02_curl_080")
          and weights[pose_names.index("index_l_02_curl_080")] > 0.5,
          f"weight {weights[pose_names.index('index_l_02_curl_080')]:.2f}")
    check("Apply says what it did", "Fist on the left hand of H" in st.status, st.status)

    # --- strength
    rest_all()
    apply("Fist", "LEFT", 0.5)
    half = [H.angle(rot(H.joint_name(j, "l")), H.IDENTITY) / H.angle(fist.rotations[j], H.IDENTITY)
            for j in H.JOINTS if H.angle(fist.rotations[j], H.IDENTITY) > 1]
    check("Strength 0.5 from rest turns each joint half of the way", np.allclose(half, 0.5, atol=1e-3),
          f"{min(half):.3f} to {max(half):.3f}")
    check("the status gives the strength", "at 50%" in st.status, st.status)
    apply("Fist", "LEFT", 0.5)
    quarter = [H.angle(rot(H.joint_name(j, "l")), fist.rotations[j]) / H.angle(fist.rotations[j], H.IDENTITY)
               for j in H.JOINTS if H.angle(fist.rotations[j], H.IDENTITY) > 1]
    check("it blends from the hand's current pose: twice at 0.5 leaves a quarter to go",
          np.allclose(quarter, 0.25, atol=2e-3), f"{min(quarter):.3f} to {max(quarter):.3f}")
    apply("Point", "LEFT", 0.0)
    check("Strength 0 changes nothing", np.allclose(
        [H.angle(rot(H.joint_name(j, "l")), H.slerp(H.IDENTITY, fist.rotations[j], 0.75)) for j in H.JOINTS], 0,
        atol=0.01))

    # --- mirror: the right hand is the mirror image of the left. Each joint's turn in the character's space mirrors
    # (to float precision); where the fingers go, as nearly as the archetype's hands are mirror images at rest
    rest_all()
    M = np.diag([-1.0, 1.0, 1.0])

    def frames(names):
        return np.array([np.array(arm.pose.bones[n].matrix.to_3x3()) for n in names])

    rest_l, rest_r = world_heads(SEG["l"]), world_heads(SEG["r"]) * [-1, 1, 1]
    frest_l, frest_r = frames(SEG["l"]), frames(SEG["r"])
    rest_off = np.abs(rest_l - rest_r).max()
    for pose in ("Fist", "Point", "Pinch", "Open", "Cylinder Grip"):
        apply(pose, "BOTH")
        rig.update_rig(arm, force=True)
        bpy.context.view_layer.update()
        left, right = world_heads(SEG["l"]), world_heads(SEG["r"]) * [-1, 1, 1]
        turn_l = frames(SEG["l"]) @ np.transpose(frest_l, (0, 2, 1))
        turn_r = frames(SEG["r"]) @ np.transpose(frest_r, (0, 2, 1))
        turn_off = np.abs(M @ turn_l @ M - turn_r).max()
        moved_by = np.linalg.norm(left - rest_l, axis=1).max()
        off = np.abs((left - rest_l) - (right - rest_r)).max()
        check(f"{pose} on both hands: each right joint turns as the mirror image of the left, and the fingers follow",
              moved_by > 0.005 and turn_off < 1e-4 and off < 0.001,
              f"turns off by {turn_off:.1e}, fingers moved up to {moved_by * 100:.2f} cm and differ by up to "
              f"{off * 100:.3f} cm (the hands differ by {rest_off * 100:.3f} cm at rest)")
    rest_all()
    before = pose_snapshot()
    apply("Fist", "RIGHT")
    moved = changed(before, pose_snapshot())
    sr = next(i for i, s in enumerate(rt.dna.rbf.solvers) if s.name == "index_r_02_UERBFSolver")
    wr = rt.rig.rbf.last_weights[sr]
    names_r = [rt.dna.rbf.poses[p].name for p in rt.dna.rbf.solvers[sr].pose_indices]
    curl_r = next(n for n in names_r if "curl" in n)
    check("Fist on the right hand turns its fingers the way its own curl corrective is made for",
          int(np.argmax(wr)) == names_r.index(curl_r) and wr[names_r.index(curl_r)] > 0.5
          and not any(n.endswith("_l") for n in moved),
          f"{curl_r} weight {wr[names_r.index(curl_r)]:.2f}")

    # --- rotation modes
    rest_all()
    arm.pose.bones["index_01_l"].rotation_mode = "XYZ"
    arm.pose.bones["index_02_l"].rotation_mode = "AXIS_ANGLE"
    arm.pose.bones["index_03_l"].rotation_mode = "ZXY"
    apply("Fist", "LEFT")
    check("a joint in Euler (XYZ, ZXY) or axis-angle rotation mode gets the pose in its own mode",
          max(H.angle(rot(f"index_{s}_l"), fist.rotations[f"index_{s}"]) for s in H.SEGMENTS) < 0.01
          and arm.pose.bones["index_01_l"].rotation_mode == "XYZ")

    # --- keys
    rest_all()
    sc.frame_set(10)
    apply("Point", "BOTH", key=True)
    ad = arm.animation_data
    fcurves = rig.slot_fcurves(ad.action, getattr(ad, "action_slot", None)) if ad and ad.action else []
    keyed = {fc.data_path.split('"')[1] for fc in fcurves if fc.data_path.startswith("pose.bones")}
    frames = {kp.co[0] for fc in fcurves for kp in fc.keyframe_points}
    check("Apply and Key keys the rotations of the 30 segment joints, and nothing else, at the current frame",
          keyed == set(SEG["l"] + SEG["r"]) and frames == {10.0}
          and all(".rotation_" in fc.data_path for fc in fcurves), f"{len(keyed)} bones, frames {sorted(frames)}")
    check("the status says it keyed", "keyed at frame 10" in st.status, st.status)
    sc.frame_set(30)
    apply("Fist", "BOTH", key=True)
    sc.frame_set(10)
    rig.update_rig(arm, force=True)
    point = next(p for p in H.builtin_poses() if p.name == "Point")
    check("the keyed poses play back: frame 10 is Point again",
          max(H.angle(rot(H.joint_name(j, "l")), point.rotations[j]) for j in H.JOINTS) < 0.05)
    st.pose, st.side, st.strength = HU.BUILTIN + "Open", "LEFT", 1.0
    _, warnings = HU.apply_pose(bpy.context, arm, next(p for p in H.builtin_poses() if p.name == "Open"), ("l",),
                                1.0, False)
    check("Apply without a key on keyed joints warns that a frame change puts their keys back",
          any("keys" in w for w in warnings), warnings)
    arm.animation_data_clear()

    # --- refusals change nothing
    rest_all()
    before = pose_snapshot()
    arm[rig.PROP_EDITING] = "body"
    r1 = apply("Fist")
    del arm[rig.PROP_EDITING]
    arm[rig.PROP_BAKE] = {"x": 1}
    r2 = apply("Fist")
    del arm[rig.PROP_BAKE]
    check("refused while the Pose Editor edits the body, or while the character plays its bake; nothing changes",
          r1 == r2 == {"CANCELLED"} and not changed(before, pose_snapshot()))

    # --- your own poses: save, list, apply mirrored, remove
    rest_all()
    custom = {f"{j}_r": H.rotation(*t) for j, t in (("index_01", (20, 5, 0)), ("middle_02", (60, 0, 0)),
                                                     ("thumb_01", (10, 20, 15)))}
    for n, q in custom.items():
        arm.pose.bones[n].rotation_quaternion = Quaternion(tuple(q))
    r = run(bpy.ops.mfb.hand_pose_save, name=" Wave ", hand="RIGHT")
    path = Path(st.file)
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    saved = data.get("poses", [{}])[0]
    check("Save Pose writes the right hand's pose to the pose file, with its side and every segment joint",
          r == {"FINISHED"} and saved.get("name") == "Wave" and saved.get("side") == "r"
          and len(saved.get("rotations", {})) == 15, saved.get("name"))
    check("and picks it in the list", st.pose == HU.MINE + "Wave", st.pose)
    check("the list shows it after the built-in poses",
          [i[0] for i in HU._pose_items(st, bpy.context)][-1] == HU.MINE + "Wave")
    rest_all()
    apply(HU.MINE + "Wave", "LEFT")
    rest = HU.rest_frames(arm)
    want = {n.replace("_r", "_l"): H.mirror_rotation(q, rest[n], rest[n.replace("_r", "_l")])
            for n, q in custom.items()}
    check("applied to the left hand, it comes mirrored",
          max(H.angle(rot(n), q) for n, q in want.items()) < 0.01
          and all(H.angle(rot(n), H.IDENTITY) < 1e-3 for n in SEG["l"] if n not in want))
    rest_all()
    apply(HU.MINE + "Wave", "RIGHT")
    check("applied to the right hand, as saved", max(H.angle(rot(n), q) for n, q in custom.items()) < 0.01)
    r = run(bpy.ops.mfb.hand_pose_save, name="wave", hand="LEFT")
    data = json.loads(path.read_text(encoding="utf-8"))
    check("saving again under the same name (any case) replaces it", r == {"FINISHED"}
          and [p["name"] for p in data["poses"]] == ["wave"] and data["poses"][0]["side"] == "l")
    text = path.read_text(encoding="utf-8")
    for label, kwargs in (("a built-in pose's name", {"name": "fist"}), ("no name", {"name": "  "})):
        r = run(bpy.ops.mfb.hand_pose_save, hand="LEFT", **kwargs)
        check(f"Save Pose with {label} is refused, the file unchanged",
              r == {"CANCELLED"} and path.read_text(encoding="utf-8") == text)

    # --- export and import
    exported = out / "shared.json"
    r = run(bpy.ops.mfb.hand_pose_export, filepath=str(exported))
    check("Export Poses writes your poses to another file", r == {"FINISHED"} and [
        p.name for p in H.from_json(exported.read_text(encoding="utf-8"))] == ["wave"])
    friend = out / "friend.json"
    friend.write_text(H.to_json([H.HandPose("Salute", "r", {"index_01": tuple(H.rotation(-10))}),
                                 H.HandPose("WAVE", "r", {})]), encoding="utf-8")
    r = run(bpy.ops.mfb.hand_pose_import, filepath=str(friend))
    mine = [p.name for p in H.from_json(path.read_text(encoding="utf-8"))]
    check("Import Poses adds the file's poses to yours, replacing one of the same name", r == {"FINISHED"}
          and mine == ["WAVE", "Salute"], mine)
    check("and says how many", "1 new, 1 replaced" in st.status, st.status)
    clash = out / "clash.json"
    clash.write_text(H.to_json([H.HandPose("Point", "l", {})]), encoding="utf-8")
    broken = out / "broken.json"
    broken.write_text("{not json", encoding="utf-8")
    text = path.read_text(encoding="utf-8")
    r1 = run(bpy.ops.mfb.hand_pose_import, filepath=str(clash))
    r2 = run(bpy.ops.mfb.hand_pose_import, filepath=str(broken))
    check("importing a broken file, or poses named as built-in ones, is refused, your file unchanged",
          r1 == r2 == {"CANCELLED"} and path.read_text(encoding="utf-8") == text)

    # --- remove
    st.pose = HU.MINE + "Salute"
    r = run(bpy.ops.mfb.hand_pose_remove)
    check("Remove Pose takes the picked pose out of the file", r == {"FINISHED"} and [
        p.name for p in H.from_json(path.read_text(encoding="utf-8"))] == ["WAVE"])
    st.pose = HU.BUILTIN + "Fist"
    check("a built-in pose can't be removed", not bpy.types.MFB_OT_hand_pose_remove.poll(bpy.context))

    # --- a hand the Finger Controls' sliders shape is saved as it shows: the joints' own rotation holds none of it
    rest_all()
    tips = [f"{f}_03_l" for f in ("thumb", "index", "middle", "ring", "pinky")]
    at_rest = world_heads(tips)
    FB.add(arm)
    arm.pose.bones["hand_l"]["fist"] = 1.0
    arm.update_tag()
    bpy.context.view_layer.update()
    shown = world_heads(tips)
    r = run(bpy.ops.mfb.hand_pose_save, name="Slider Fist", hand="LEFT")
    FB.remove(arm)
    rest_all()
    back = float(np.abs(world_heads(tips) - at_rest).max())
    apply(HU.MINE + "Slider Fist", "LEFT")
    off = float(np.abs(world_heads(tips) - shown).max())
    check("a hand shaped with the Finger Controls' Fist slider, saved, then applied without the sliders: the hand "
          "that was saved", r == {"FINISHED"} and float(np.abs(shown - at_rest).max()) > 0.03 * arm_units
          and back < 1e-6 * arm_units and off < 1e-4 * arm_units,
          f"the fingertips moved {float(np.abs(shown - at_rest).max()) / arm_units:.4f} m with the slider; the "
          f"saved pose leaves them {off / arm_units:.4f} m from there")
    rest_all()

    # --- a pose file that can't be read
    path.write_text('{"format": "something else"}', encoding="utf-8")
    text = path.read_text(encoding="utf-8")
    r = run(bpy.ops.mfb.hand_pose_save, name="New", hand="LEFT")
    _, error = HU.my_poses(path)
    check("with a pose file that isn't one, Save Pose is refused and the file left as it is",
          r == {"CANCELLED"} and path.read_text(encoding="utf-8") == text and "isn't a hand pose file" in error, error)
    check("the list still has the built-in poses", len(HU._pose_items(st, bpy.context)) == 10)
    log = []
    bpy.types.MFB_PT_hand_pose.draw(type("P", (), {"layout": Layout(log)})(), bpy.context)
    check("the panel shows the file's problem", any("isn't a hand pose file" in str(a) for k, a in log if k == "label"))
    path.unlink()
    check("with no pose file yet, there are no poses of yours and no error", HU.my_poses(path) == ([], ""))
    st.file = ""
    check("an empty Pose File means hand_poses.json in Blender's config folder",
          HU.pose_file(bpy.context) == HU.default_file() and HU.default_file().name == "hand_poses.json"
          and "config" in str(HU.default_file()).lower())

    # --- a combined skeleton (head and body): the face rig sets every bone to Euler rotation
    res2 = assemble(AssembleOptions(head_dna=scan.head, body_dna=scan.body, name="C", materials=False,
                                    blend_shapes=False))
    arm2 = res2["armatures"]["head"]
    check("with two characters, none is picked until one is selected",
          (setattr(bpy.context.view_layer.objects, "active", None) or HU.hand_rig(bpy.context)) is None)
    bpy.context.view_layer.objects.active = arm2
    st.file = str(out / "my_hand_poses.json")
    arm, keep = arm2, arm
    kept = {n: HU.rotation(keep.pose.bones[n]) for s in H.SIDES for n in SEG[s]}
    r = apply("Fist", "BOTH")
    modes = {arm2.pose.bones[n].rotation_mode for s in H.SIDES for n in SEG[s]}
    check("on a combined skeleton (Euler bones), Fist on both hands gives every joint its rotation",
          r == {"FINISHED"} and modes == {"XYZ"}
          and max(H.angle(rot(H.joint_name(j, "l")), fist.rotations[j]) for j in H.JOINTS) < 0.01
          and all(H.angle(rot(H.joint_name(j, "r")), H.IDENTITY) > 1 for j in ("index_02", "pinky_02")), modes)
    check("and the other character's hands stay as they were",
          all(H.angle(HU.rotation(keep.pose.bones[n]), q) < 1e-6 for n, q in kept.items()))
except Exception:
    traceback.print_exc()
    results.append(False)
print(f"RESULT {sum(results)}/{len(results)} passed")
sys.exit(0 if results and all(results) else 1)
