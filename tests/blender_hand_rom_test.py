"""Headless test of Hand Range of Motion (Body Shape > Hand Range of Motion).

blender -b --factory-startup --python tests/blender_hand_rom_test.py -- <ArchetypeDNA folder> <out_dir>

On the archetype body (SKM_Body.dna), assembled alone at LOD 0 with an action of the user's on the armature:
- Make Animation for both hands keys the poses on a new action and sets the user's aside; at each pose's frame the
  body's RigLogic gives every hand corrective of the DNA its full weight (1), and at the frames between, none;
- the poses made from the rest frames go the right way on the real hands: the spread opens the fingers, the thumb
  crosses the palm toward the little finger, the fist closes, the wrist turns toward the thumb and the little finger;
- the file saved and opened again keeps the user's action; Remove deletes the animation and gives back the user's
  action, the joints' rotations and the end frame;
- one hand only, a bone in Euler rotation mode, Make again (one action, the user's still set aside);
- what is refused changes nothing: no section on, a baked character, the Pose Editor editing the body.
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
from mfb.blender import hand_rom as HR, rig  # noqa: E402
from mfb.blender.assemble import AssembleOptions, assemble  # noqa: E402
from mfb.core import hand_rom as H  # noqa: E402

arch, out = (Path(a) for a in sys.argv[sys.argv.index("--") + 1:][:2])
out.mkdir(parents=True, exist_ok=True)
out = Path(__import__("tempfile").mkdtemp(dir=out, prefix="run_"))
ctx = bpy.context
results = []


def check(label, cond, detail=""):
    results.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{f' - {detail}' if str(detail) else ''}")


def build():
    reset_scene()
    mfb.register()
    bpy.ops.wm.save_as_mainfile(filepath=str(out / "hand_rom.blend"))
    arm = assemble(AssembleOptions(head_dna="", body_dna=str(arch / "SKM_Body.dna"), name="Hands", lods={0},
                                   materials=False, blend_shapes=False))["armatures"]["body"]
    ctx.view_layer.objects.active = arm
    return arm


def user_action(arm):
    """An action of the user's: the spine and the left index keyed over frames 1-30."""
    for f, deg in ((1, 0.0), (30, 20.0)):
        for name in ("spine_01", "index_01_l"):
            pb = arm.pose.bones[name]
            pb.rotation_mode = "QUATERNION"
            pb.rotation_quaternion = (np.cos(np.radians(deg) / 2), 0, 0, np.sin(np.radians(deg) / 2))
            pb.keyframe_insert("rotation_quaternion", frame=f)
    act = arm.animation_data.action
    act.name = "UserAnim"
    ctx.scene.frame_end = 30
    ctx.scene.frame_set(1)
    return act


def weights(arm):
    """{corrective pose name: weight} of every hand corrective now."""
    rig.update_rig(arm, force=True)
    rt = rig.runtime(arm, "body")
    dna = rt.dna
    out_w = {}
    for c in H.correctives(dna):
        si = rt.solver_names.index(c.solver)
        s = dna.rbf.solvers[si]
        k = [dna.rbf.poses[int(p)].name for p in s.pose_indices].index(c.pose)
        out_w[c.pose] = float(rt.rig.rbf.last_weights.get(si, np.zeros(k + 1))[k])
    return out_w


def heads(arm):
    """{bone: posed head, armature space} of the hand joints, and each finger's tip (past 03 by 02-03)."""
    pos = {pb.name: np.array(pb.head) for pb in arm.pose.bones if H.parse_joint(pb.name)}
    for s in H.SIDES:
        for f in H.FINGERS:
            a, b = pos[f"{f}_02_{s}"], pos[f"{f}_03_{s}"]
            pos[f"{f}_tip_{s}"] = b + (b - a)
    return pos


class Layout:
    """Stands in for a panel's layout: records the properties and operators drawn (with their text)."""

    def __init__(self, drawn):
        self.drawn = drawn

    def __getattr__(self, name):
        def record(*args, **kwargs):
            if name in ("prop", "operator"):
                self.drawn.append((name, args[-1], kwargs.get("text")))
            return self if name not in ("prop", "operator") else type("Props", (), {})()
        return record


def drawn_panel():
    drawn = []
    HR.MFB_PT_hand_rom.draw(type("P", (), {"layout": Layout(drawn)})(), ctx)
    return drawn


def call(op):
    """Run an operator: (its result, the error it reported); in background mode Blender raises on an error report."""
    try:
        return op(), ""
    except RuntimeError as exc:
        return {"CANCELLED"}, str(exc)


def peak_of(poses, label, start, step):
    i = [p.label for p in poses].index(label)
    return H.timing(len(poses), start, step)[i]


def run():
    arm = build()
    check("the panel is a sub-panel of Body Shape, and the operators are registered",
          getattr(bpy.types, "MFB_PT_hand_rom", None) is not None and HR.MFB_PT_hand_rom.bl_parent_id == "MFB_PT_body"
          and hasattr(bpy.ops.mfb, "hand_rom") and hasattr(bpy.ops.mfb, "hand_rom_remove"))
    check("Remove has nothing to remove yet", not bpy.ops.mfb.hand_rom_remove.poll())
    user = user_action(arm)
    rest_rot = {pb.name: tuple(pb.rotation_quaternion) for pb in arm.pose.bones if H.parse_joint(pb.name)}
    rest = heads(arm)
    ctx.scene.frame_set(1)
    st = ctx.scene.mfb_hand_rom
    st.step = 20

    # ---------------------------------------------------------------- refusals change nothing
    actions = len(bpy.data.actions)
    for name in ("fingers", "spread", "fist", "thumb", "wrist"):
        setattr(st, name, False)
    r, said = call(bpy.ops.mfb.hand_rom)
    check("no section on: refused, saying so, nothing made", r == {"CANCELLED"} and "Turn on" in said and len(bpy.data.actions) == actions
          and arm.animation_data.action == user and not arm.get(HR.PROP))
    for name in ("fingers", "spread", "fist", "thumb", "wrist"):
        setattr(st, name, True)
    arm[rig.PROP_BAKE] = {"start": 1, "end": 2, "strips": []}
    r, said = call(bpy.ops.mfb.hand_rom)
    check("a baked character: refused, nothing made", r == {"CANCELLED"} and "baked" in said.lower() and len(bpy.data.actions) == actions
          and arm.animation_data.action == user)
    del arm[rig.PROP_BAKE]
    arm[rig.PROP_EDITING] = "body"
    r, said = call(bpy.ops.mfb.hand_rom)
    check("the Pose Editor editing the body: refused, nothing made",
          r == {"CANCELLED"} and "Pose Editor" in said and len(bpy.data.actions) == actions)
    del arm[rig.PROP_EDITING]

    # ---------------------------------------------------------------- both hands
    r, said = call(bpy.ops.mfb.hand_rom)
    ad = arm.animation_data
    rom = ad.action
    check("Make Animation: done, on a new action; the user's action set aside and kept",
          r == {"FINISHED"} and rom is not None and rom != user and rom.name.endswith("Hand ROM")
          and arm[HR.PROP]["previous"] == user and user.name in bpy.data.actions, st.status)
    cors = H.correctives(rig.runtime(arm, "body").dna)
    poses = H.plan(cors, HR.rest_frames(arm), ("l", "r"), H.SECTIONS)
    times = H.timing(len(poses), 1, 20)
    check("17 poses over frames 1-341, the scene's end frame set", len(poses) == 17 and ctx.scene.frame_end == 341
          and arm[HR.PROP]["end"] == 341, (len(poses), ctx.scene.frame_end))
    check("the DNA has 44 hand correctives, and every one is reached", len(cors) == 44
          and H.unreached(cors, poses, ("l", "r")) == [] and "44 hand correctives" in st.status, st.status)
    keyed = {fc.data_path.split('"')[1] for fc in rig.slot_fcurves(rom, getattr(ad, "action_slot", None))}
    check("the action keys the 32 joints of the poses, nothing else", keyed == set(H.joints(poses)), len(keyed))
    full, between, worst = [], [], []
    for p, (before, peak, after) in zip(poses, times):
        if not p.reaches:
            continue
        ctx.scene.frame_set(peak)
        w = weights(arm)
        full += [w[n] for n in p.reaches]
        worst += [(n, round(w[n], 4)) for n in p.reaches if w[n] < 0.999]
        ctx.scene.frame_set(after)
        w = weights(arm)
        between += [w[n] for n in p.reaches]
    check("at each pose's frame, every corrective it reaches has its full weight", len(full) == 44
          and min(full) > 0.999, worst[:4])
    check("at the frames between the poses, none", max(between) < 1e-3, max(between))

    ctx.scene.frame_set(peak_of(poses, "Spread", 1, 20)[1])
    sp = heads(arm)
    ok = []
    for s in H.SIDES:
        gap = lambda pos, a, b: np.linalg.norm(pos[f"{a}_tip_{s}"] - pos[f"{b}_tip_{s}"])  # noqa: E731
        ok += [gap(sp, "index", "middle") > gap(rest, "index", "middle") + 0.01,
               gap(sp, "ring", "middle") > gap(rest, "ring", "middle") + 0.005,
               gap(sp, "pinky", "middle") > gap(rest, "pinky", "middle") + 0.01,
               gap(sp, "thumb", "index") > gap(rest, "thumb", "index") + 0.005]
    check("Spread opens the fingers and the thumb, on both hands", all(ok), ok)
    ctx.scene.frame_set(peak_of(poses, "Thumb across the palm", 1, 20)[1])
    th = heads(arm)
    ok = [np.linalg.norm(th[f"thumb_tip_{s}"] - th[f"pinky_01_{s}"])
          < 0.6 * np.linalg.norm(rest[f"thumb_tip_{s}"] - rest[f"pinky_01_{s}"]) for s in H.SIDES]
    check("Thumb across the palm takes the thumb toward the little finger's knuckle", all(ok), ok)
    ctx.scene.frame_set(peak_of(poses, "Fist", 1, 20)[1])
    fi = heads(arm)
    ok = [np.linalg.norm(fi[f"{f}_tip_{s}"] - fi[f"hand_{s}"]) < 0.8 * np.linalg.norm(rest[f"{f}_tip_{s}"]
                                                                                      - rest[f"hand_{s}"])
          for s in H.SIDES for f in H.FINGERS[1:]]
    check("Fist brings every fingertip toward the wrist", all(ok), ok)
    for label, sign in (("Wrist toward the thumb", 1), ("Wrist toward the little finger", -1)):
        ctx.scene.frame_set(peak_of(poses, label, 1, 20)[1])
        wr = heads(arm)
        ok = []
        for s in H.SIDES:
            across = rest[f"index_01_{s}"] - rest[f"pinky_01_{s}"]
            ok.append(sign * float((wr[f"middle_tip_{s}"] - rest[f"middle_tip_{s}"]) @ across) > 0)
        check(f"{label}: the hand turns that way", all(ok), ok)

    drawn = drawn_panel()
    check("the panel draws the hand, Frames per Pose, the five sections, Make Again and Remove",
          [d[1] for d in drawn] == ["hand", "step", "fingers", "spread", "fist", "thumb", "wrist", "mfb.hand_rom",
                                    "mfb.hand_rom_remove"] and ("operator", "mfb.hand_rom", "Make Again") in drawn
          and HR.MFB_PT_hand_rom.poll(ctx), drawn)

    # ---------------------------------------------------------------- saved, opened, removed
    name = arm.name
    bpy.ops.wm.save_mainfile()
    bpy.ops.wm.open_mainfile(filepath=str(out / "hand_rom.blend"))
    arm = bpy.data.objects[name]
    ctx.view_layer.objects.active = arm
    user = bpy.data.actions.get("UserAnim")
    check("saved and opened again: the user's action is still there, held by the record",
          user is not None and arm[HR.PROP]["previous"] == user and arm.animation_data.action.name.endswith("Hand ROM"))
    ctx.scene.frame_set(200)
    r, said = call(bpy.ops.mfb.hand_rom_remove)
    ad = arm.animation_data
    check("Remove: the user's action plays again, the animation is gone, the end frame back",
          r == {"FINISHED"} and ad.action == user and not any(a.name.endswith("Hand ROM") for a in bpy.data.actions)
          and ctx.scene.frame_end == 30 and not arm.get(HR.PROP), (ad.action, ctx.scene.frame_end))
    ctx.scene.frame_set(1)
    back = {pb.name: tuple(pb.rotation_quaternion) for pb in arm.pose.bones if H.parse_joint(pb.name)}
    check("... and the hand joints' rotations as they were",
          all(np.allclose(back[n], rest_rot[n], atol=1e-6) for n in rest_rot))
    check("... and the user's own keys still play", abs(arm.pose.bones["index_01_l"].rotation_quaternion[0] - 1) < 1e-6
          and (ctx.scene.frame_set(30) or True)
          and arm.pose.bones["index_01_l"].rotation_quaternion[0] < 0.99)
    ctx.scene.frame_set(1)

    # ---------------------------------------------------------------- one hand, Euler, again
    st = ctx.scene.mfb_hand_rom
    st.hand = "LEFT"
    st.fingers = st.wrist = True
    st.step = 10
    euler = arm.pose.bones["index_02_l"]
    euler.rotation_mode = "XYZ"
    r, said = call(bpy.ops.mfb.hand_rom)
    ad = arm.animation_data
    rom = ad.action
    keyed = {fc.data_path.split('"')[1] for fc in rig.slot_fcurves(rom, getattr(ad, "action_slot", None))}
    paths = {fc.data_path.split(".")[-1] for fc in rig.slot_fcurves(rom, getattr(ad, "action_slot", None))
             if '"index_02_l"' in fc.data_path}
    check("the left hand only: only its joints are keyed", r == {"FINISHED"} and keyed
          and all(n.endswith("_l") for n in keyed), sorted(keyed)[:3])
    check("a bone in Euler mode is keyed in Euler", paths == {"rotation_euler"}, paths)
    poses = H.plan(H.correctives(rig.runtime(arm, "body").dna), HR.rest_frames(arm), ("l",), H.SECTIONS)
    ctx.scene.frame_set(peak_of(poses, "Index curl", 1, 10)[1])
    w = weights(arm)
    check("... and its corrective is still reached", w["index_l_02_curl_080"] > 0.999, w["index_l_02_curl_080"])
    r, said = call(bpy.ops.mfb.hand_rom)
    check("Make again: one animation action, the user's still set aside",
          r == {"FINISHED"} and sum(a.name.startswith(f"{arm.name} Hand ROM") for a in bpy.data.actions) == 1
          and arm[HR.PROP]["previous"] == user)
    r, said = call(bpy.ops.mfb.hand_rom_remove)
    check("Remove after Make again: the user's action back, the Euler bone back at rest",
          r == {"FINISHED"} and arm.animation_data.action == user
          and tuple(arm.pose.bones["index_02_l"].rotation_euler) == (0.0, 0.0, 0.0))

    # ---------------------------------------------------------------- keys added to it, another action, none
    def hand_actions():
        return sorted(a.name for a in bpy.data.actions if "Hand ROM" in a.name)

    call(bpy.ops.mfb.hand_rom)
    arm.pose.bones["spine_02"].keyframe_insert("location", frame=5)
    r, said = call(bpy.ops.mfb.hand_rom)
    kept = [n for n in hand_actions() if n != ad.action.name]
    check("Make again keeps the action that got a key of another bone, and says so", r == {"FINISHED"}
          and len(kept) == 1 and bpy.data.actions[kept[0]].use_fake_user and arm[HR.PROP]["previous"] == user, kept)
    bpy.data.actions.remove(bpy.data.actions[kept[0]])
    fc = next(iter(rig.slot_fcurves(ad.action, getattr(ad, "action_slot", None))))
    fc.keyframe_points[1].co[1] += 0.1
    name = ad.action.name
    r, said = call(bpy.ops.mfb.hand_rom_remove)
    check("Remove keeps the action when one of its keys was changed, and the user's plays again", r == {"FINISHED"}
          and ad.action == user and hand_actions() == [name] and name in st.status and "kept" in st.status, st.status)
    bpy.data.actions.remove(bpy.data.actions[name])

    call(bpy.ops.mfb.hand_rom)
    ad.action = None
    r, said = call(bpy.ops.mfb.hand_rom_remove)
    check("its action unlinked, then Remove: the user's action plays again", r == {"FINISHED"} and ad.action == user
          and not hand_actions(), (ad.action, hand_actions()))
    call(bpy.ops.mfb.hand_rom)
    ad.action = None
    call(bpy.ops.mfb.hand_rom)
    held = arm[HR.PROP].get("previous")
    r, said = call(bpy.ops.mfb.hand_rom_remove)
    check("unlinked, then Make again and Remove: the same", r == {"FINISHED"} and held == user and ad.action == user
          and not hand_actions(), (held, ad.action))
    call(bpy.ops.mfb.hand_rom)
    ad.action = bpy.data.actions.new("Other")
    r, said = call(bpy.ops.mfb.hand_rom_remove)
    check("another action given to the character, then Remove: that one stays, the user's is kept and named",
          r == {"FINISHED"} and ad.action.name == "Other" and user.use_fake_user and "UserAnim" in st.status
          and not hand_actions(), st.status)
    ad.action = user
    user.use_fake_user = False

    call(bpy.ops.mfb.hand_rom)
    r, said = call(lambda: bpy.ops.mfb.bake_rig(armature=arm.name))
    baked = rig.baked(arm)
    r, said = call(bpy.ops.mfb.hand_rom_remove)
    check("on a baked character Remove is refused: Un-bake gives its action back first", baked
          and r == {"CANCELLED"} and "Un-bake" in said and arm.get(HR.PROP), said)
    call(lambda: bpy.ops.mfb.unbake_rig(armature=arm.name))
    r, said = call(bpy.ops.mfb.hand_rom_remove)
    check("... and works after it", r == {"FINISHED"} and ad.action == user and not hand_actions(), said)


try:
    run()
except Exception:
    traceback.print_exc()
    results.append(False)
print(f"\n{sum(results)} passed, {len(results) - sum(results)} failed")
sys.exit(0 if all(results) else 1)
