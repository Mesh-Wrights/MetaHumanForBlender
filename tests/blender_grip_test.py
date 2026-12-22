"""Headless test of Grip a Prop (Body Shape > Grip a Prop) on the archetype body.

blender -b --factory-startup --python tests/blender_grip_test.py -- <ArchetypeDNA folder> <out_dir>

Props whose surface is known in closed form, placed under the fingers of the archetype's hand (which is a little
bent at rest): a bar (a mug's body), a ring (a mug's handle: the fingers curl around its tube, into its hole), a plate
1 mm thin with its edge to the fingers (a blade). Each grip is measured on the whole body as Blender shows it, with
the body rig run, against the closed form, not the add-on's own distance: every finger touches at the Gap, no vertex
of the body is closer. Then: only the fingers picked move, and nothing but the fingers; Release gives the pose
before back; a second Grip starts from that pose; undo; Parent Prop to Hand (the prop stays where it is, moves with
the hand, gets its parent back on Release); Key (the grip plays after a frame change); a larger Gap; a prop out of
reach (the fingers close all the way); a finger in the prop opens out of it first; a hand deep in a prop is left as
it is and said so; the right hand found as the nearer one; a character assembled in centimetres; what is refused
changes nothing.
"""
import math
import os
import sys
import time
import traceback
from pathlib import Path
from types import SimpleNamespace as NS

import bpy
import numpy as np
from mathutils import Matrix, Vector

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "addon"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _testutil import reset_scene  # noqa: E402
import mfb  # noqa: E402
from mfb.blender import grip as GR, penetration, rig  # noqa: E402
from mfb.blender.assemble import AssembleOptions, assemble  # noqa: E402
from mfb.core import grip as C  # noqa: E402

arch, out = (str(Path(a)) for a in sys.argv[sys.argv.index("--") + 1:][:2])
Path(out).mkdir(parents=True, exist_ok=True)
ctx = bpy.context
fails = 0
TOL = 0.15                  # mm: the measured gap against the closed form (the props' facets are within 0.02 mm)


def check(label, cond, detail=""):
    global fails
    fails += not cond
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{f' - {detail}' if str(detail) else ''}")


def build(name, metres=True):
    if hasattr(bpy.types.Scene, "mfb_grip"):
        mfb.unregister()
    reset_scene()
    mfb.register()
    bpy.ops.wm.save_as_mainfile(filepath=str(Path(out) / f"{name}.blend"))
    arm = assemble(AssembleOptions(body_dna=str(Path(arch) / "SKM_Body.dna"), name=name, materials=False,
                                   blend_shapes=False, metres=metres))["armatures"]["body"]
    ctx.view_layer.update()
    return arm


def unit(v):
    v = np.asarray(v, np.float64)
    return v / np.linalg.norm(v)


def hand_frame(arm, side="l"):
    """(base, along, palm, across) of a hand, in world space: the middle of the fingers' 01 joints, the way the
    middle finger points, the side its fingers curl to, from the index toward the pinky."""
    aw = arm.matrix_world
    head = {b.name: np.array(aw @ b.head_local) for b in arm.data.bones}
    bend = C.bend_axes({b.name: np.array(b.head_local) for b in arm.data.bones}, side)
    along = unit(head[f"middle_02_{side}"] - head[f"middle_01_{side}"])
    b = unit(np.array(aw.to_3x3() @ Vector(bend["middle"])))
    palm = unit(np.cross(b, along))
    across = unit(head[f"pinky_01_{side}"] - head[f"index_01_{side}"])
    base = np.mean([head[f"{f}_01_{side}"] for f in ("index", "middle", "ring", "pinky")], axis=0)
    return base, along, palm, across


def frame_matrix(origin, z, x_hint):
    z = unit(z)
    x = unit(np.asarray(x_hint) - z * float(np.dot(x_hint, z)))
    y = np.cross(z, x)
    m = Matrix.Identity(4)
    for i in range(3):
        m[i][0], m[i][1], m[i][2], m[i][3] = x[i], y[i], z[i], origin[i]
    return m


def local(obj, pts):
    """World points in an object's space. The object is found again by name: undo gives a new one."""
    m = np.linalg.inv(np.array(bpy.data.objects[obj.name if isinstance(obj, bpy.types.Object) else obj].matrix_world,
                               np.float64))
    return pts @ m[:3, :3].T + m[:3, 3]


def add(obj_name, mesh_op, matrix, **kw):
    mesh_op(**kw)
    obj = ctx.active_object
    obj.name = obj_name
    obj.matrix_world = matrix
    ctx.view_layer.update()
    return obj


def bar(arm, side="l", radius=0.02, clearance=0.018, forward=0.03, name="Bar", unit_scale=1.0):
    """A bar (a mug's body) across the fingers, under them: (object, signed distance of world points in mm)."""
    base, along, palm, across = hand_frame(arm, side)
    r, depth = radius * unit_scale, 0.14 * unit_scale
    centre = base + palm * (r + clearance * unit_scale) + along * forward * unit_scale
    obj = add(name, bpy.ops.mesh.primitive_cylinder_add, frame_matrix(centre, across, along), vertices=128,
              radius=r, depth=depth)
    name_ = obj.name

    def signed(pts):
        p = local(name_, pts)
        dr, dz = np.hypot(p[:, 0], p[:, 1]) - r, np.abs(p[:, 2]) - depth / 2
        inside = np.minimum(np.maximum(dr, dz), 0.0)
        return (np.hypot(np.maximum(dr, 0), np.maximum(dz, 0)) + inside) * 1000.0 / unit_scale
    return obj, signed


def ring(arm, side="l", major=0.03, minor=0.007, clearance=0.012, forward=0.035):
    """A ring (a mug's handle) whose tube runs across the fingers under them, its hole beyond."""
    base, along, palm, across = hand_frame(arm, side)
    top = base + palm * (minor + clearance) + along * forward
    centre = top + palm * major
    obj = add("Handle", bpy.ops.mesh.primitive_torus_add, frame_matrix(centre, along, across), major_segments=192,
              minor_segments=48, major_radius=major, minor_radius=minor)
    name_ = obj.name

    def signed(pts):
        p = local(name_, pts)
        return (np.hypot(np.hypot(p[:, 0], p[:, 1]) - major, p[:, 2]) - minor) * 1000.0
    return obj, signed


def plate(arm, side="l", thickness=0.001, clearance=0.018, forward=0.03):
    """A plate 1 mm thin, 14 cm across the fingers, its edge to them (a blade), reaching 4 cm away from them."""
    base, along, palm, across = hand_frame(arm, side)
    half = np.array([0.07, 0.02, thickness / 2])          # across, toward the palm, its thickness (along)
    centre = base + palm * (clearance + half[1]) + along * forward
    m = Matrix.Identity(4)
    for i in range(3):
        m[i][0], m[i][1], m[i][2], m[i][3] = across[i], palm[i], along[i], centre[i]
    obj = add("Blade", bpy.ops.mesh.primitive_cube_add, m, size=2.0)
    obj.data.transform(Matrix.Diagonal((*half, 1.0)))
    obj.data.update()
    ctx.view_layer.update()
    name_ = obj.name

    def signed(pts):
        q = np.abs(local(name_, pts)) - half
        return (np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(1), 0)) * 1000.0
    return obj, signed


def select(*objs):
    for o in ctx.selected_objects:
        o.select_set(False)
    for o in objs:
        o.select_set(True)
    ctx.view_layer.objects.active = objs[0]


def settings(**kw):
    st = ctx.scene.mfb_grip
    for f in C.FINGERS:
        setattr(st, f, True)
    st.hand, st.gap, st.parent, st.key = "AUTO", 0.5, False, False
    for k, v in kw.items():
        setattr(st, k, v)
    return st


def grip():
    """Grip (the function the operator runs): ({"FINISHED"}, or why not; [(kind, text)] reported)."""
    said = []
    ctx.view_layer.update()
    try:
        done = GR.grip(NS(report=lambda kind, text: said.append((next(iter(kind)), text))), ctx)
    except GR.Refused as exc:
        return str(exc), said
    return done, said


def run(name):
    """An operator of the add-on: what it gives, {"CANCELLED"} when it reports an error."""
    try:
        return getattr(bpy.ops.mfb, name)()
    except RuntimeError as exc:
        print(f"    ({name}: {exc})")
        return {"CANCELLED"}


def body_of(arm):
    return penetration._lod0([arm], "body")[0]


def shown(arm):
    ctx.view_layer.update()
    return GR._world_points(ctx, body_of(arm))


def finger_rows(arm, side="l"):
    """{finger: the body's vertices whose heaviest bone hangs from that finger's 01 joint}"""
    body = body_of(arm)
    under = {f: GR._under(arm, C.chain(f, side)[0]) for f in C.FINGERS}
    names = [g.name for g in body.vertex_groups]
    out = {f: [] for f in C.FINGERS}
    for v in body.data.vertices:
        if len(v.groups):
            g = max(v.groups, key=lambda g: g.weight)
            for f in C.FINGERS:
                if names[g.group] in under[f]:
                    out[f].append(v.index)
    return {f: np.array(r) for f, r in out.items()}


def pose(arm, names=None):
    return {pb.name: np.array(pb.matrix_basis) for pb in arm.pose.bones if names is None or pb.name in names}


def same_pose(a, b, tol=1e-6):
    return max(np.abs(a[k] - b[k]).max() for k in a) < tol


def finger_joints(side="l", fingers=C.FINGERS):
    return [j for f in fingers for j in C.chain(f, side)]


def gaps(arm, signed, rows):
    pts = shown(arm)
    return {f: float(signed(pts[r]).min()) for f, r in rows.items() if len(r)}


def main():
    t0 = time.time()
    arm = build("Grip")
    rows = finger_rows(arm)
    check("the archetype's left hand: a few hundred vertices on each finger", all(len(r) > 200 for r in rows.values()),
          {f: len(r) for f, r in rows.items()})
    check("the panel sits under Body Shape", GR.MFB_PT_grip.bl_parent_id == "MFB_PT_body"
          and hasattr(bpy.types, "MFB_PT_grip"))

    # --- a bar under the fingers
    rest = pose(arm)
    prop, signed = bar(arm)
    start = shown(arm)
    clear = min(signed(start[rows[f]]).min() for f in C.FINGERS[:4])
    check("(the bar is clear of the four fingers at the start, not of the thumb)", clear > 0.5
          and signed(start[rows["thumb"]]).min() < 0.0, clear)
    select(prop, arm)
    settings()
    t = time.time()
    done, said = grip()
    took = time.time() - t
    info = " | ".join(text for _, text in said)
    check("Grip: done, the left hand found as the nearer one", done == {"FINISHED"} and "left hand" in info, info)
    check(f"... in a few seconds ({took:.1f} s)", took < 15.0, f"{took:.1f} s")
    g = gaps(arm, signed, rows)
    check("every finger touches the bar at the Gap (0.5 mm), measured on the body as it shows",
          all(abs(v - 0.5) < TOL for v in g.values()), {f: round(v, 3) for f, v in g.items()})
    check("... as the report says, the thumb (in the bar at the start) opened out of it first",
          all(f"{f} " in info for f in C.FINGERS) and "touching" in info and "first: thumb" in info, info)
    pts = shown(arm)
    check("no vertex of the body is closer to the bar than the Gap", signed(pts).min() > 0.5 - TOL,
          signed(pts).min())
    now = pose(arm)
    moved = sorted(k for k in now if np.abs(now[k] - rest[k]).max() > 1e-6)
    check("the finger joints turned, and nothing but the left hand's joints and helpers",
          set(finger_joints()) <= set(moved) and all(k.endswith("_l") for k in moved)
          and all(any(k.startswith(f) for f in C.FINGERS) for k in moved), moved[:8])
    check("the four fingers curled: each of their joints turned",
          all(math.degrees(Matrix(now[j]).to_quaternion().angle) > 1.0 for j in finger_joints(fingers=C.FINGERS[:4])))
    rec = arm.get(GR.PROP_GRIP)
    check("the pose before is recorded on the armature, for the left hand",
          rec is not None and list(rec.keys()) == ["l"])
    gripped = pose(arm)

    # --- Release
    r = run("grip_release")
    check("Release: the pose before, every joint (the helpers too, the body rig run)",
          r == {"FINISHED"} and same_pose(rest, pose(arm), 1e-5) and GR.PROP_GRIP not in arm)
    r = run("grip_release")
    check("Release again: nothing to release, refused", r == {"CANCELLED"})

    # --- undo
    if bpy.app.background:
        name = arm.name
        bpy.ops.ed.undo_push(message="Before")
        r = run("grip")
        after = pose(arm, finger_joints())
        bpy.ops.ed.undo_push(message="Grip")
        bpy.ops.ed.undo()
        arm = bpy.data.objects[name]
        check("undo: the hand as before the grip, nothing recorded", r == {"FINISHED"}
              and same_pose(pose(arm, finger_joints()), {k: rest[k] for k in finger_joints()})
              and GR.PROP_GRIP not in arm)
        bpy.ops.ed.redo()
        arm = bpy.data.objects[name]
        check("redo: gripped again", same_pose(pose(arm, finger_joints()), after) and GR.PROP_GRIP in arm)
        run("grip_release")
        prop = bpy.data.objects["Bar"]
        rows = finger_rows(arm)

    # --- a second Grip starts from the pose before the first
    select(prop, arm)
    grip()
    prop.location = Vector(prop.location) + Vector(hand_frame(arm)[2]) * 0.004      # 4 mm further from the hand
    ctx.view_layer.update()                     # (its distance is measured where it is)
    select(prop, arm)
    done, said = grip()
    g = gaps(arm, signed, rows)
    check("Grip again, the bar moved: touches it where it is now", done == {"FINISHED"}
          and all(abs(v - 0.5) < TOL for v in g.values()), {f: round(v, 3) for f, v in g.items()})
    run("grip_release")
    check("... and Release gives the pose before the first grip", same_pose(rest, pose(arm), 1e-5))
    prop.location = Vector(prop.location) - Vector(hand_frame(arm)[2]) * 0.004
    ctx.view_layer.update()

    # --- some fingers only, a larger gap
    select(prop, arm)
    settings(thumb=False, ring=False, pinky=False, gap=2.0)
    done, said = grip()
    g = gaps(arm, signed, rows)
    now = pose(arm)
    check("index and middle only, Gap 2 mm: they touch at 2 mm", done == {"FINISHED"}
          and all(abs(g[f] - 2.0) < TOL for f in ("index", "middle")), {f: round(v, 3) for f, v in g.items()})
    check("... the other fingers stay as they were", all(np.abs(now[j] - rest[j]).max() < 1e-6
                                                         for j in finger_joints(fingers=("thumb", "ring", "pinky"))))
    run("grip_release")

    # --- Parent Prop to Hand, Key
    settings(parent=True, key=True)
    world = prop.matrix_world.copy()
    select(prop, arm)
    done, said = grip()
    check("Parent Prop to Hand: the prop's parent is the hand bone, and it stayed where it was",
          prop.parent == arm and prop.parent_type == "BONE" and prop.parent_bone == "hand_l"
          and np.abs(np.array(prop.matrix_world) - np.array(world)).max() < 1e-6)
    fcurves = rig.slot_fcurves(arm.animation_data.action, getattr(arm.animation_data, "action_slot", None))
    keyed = {fc.data_path for fc in fcurves}
    check("Key: each finger joint's rotation keyed at the current frame",
          all(f'pose.bones["{j}"].rotation_quaternion' in keyed for j in finger_joints()), len(keyed))
    gripped = pose(arm, finger_joints())
    ctx.scene.frame_set(20)
    ctx.scene.frame_set(1)
    check("... the grip plays after a frame change", same_pose(gripped, pose(arm, finger_joints())))
    hand = arm.pose.bones["hand_l"]
    before = prop.matrix_world.copy()
    hand.rotation_quaternion = Matrix.Rotation(0.3, 3, "X").to_quaternion()
    ctx.view_layer.update()
    check("... and the prop moves with the hand", np.abs(np.array(prop.matrix_world) - np.array(before)).max() > 1e-3)
    hand.rotation_quaternion = (1, 0, 0, 0)
    ctx.view_layer.update()
    ctx.scene.frame_set(30)
    held = prop.matrix_world.copy()
    r = run("grip_release")
    check("Release: the prop gets its parent back (none), where it is", r == {"FINISHED"} and prop.parent is None
          and np.abs(np.array(prop.matrix_world) - np.array(held)).max() < 1e-6)
    check("... the release keyed at its frame: the hand opens there",
          same_pose(pose(arm, finger_joints()), {k: rest[k] for k in finger_joints()}, 1e-5))
    ctx.scene.frame_set(1)
    check("... and is still gripped at the grip's frame", same_pose(gripped, pose(arm, finger_joints()), 1e-5))
    arm.animation_data_clear()
    for pb in arm.pose.bones:
        pb.matrix_basis = Matrix(rest[pb.name])
    rig.update_rig(arm, force=True)
    ctx.view_layer.update()

    # --- a finger keyed, Key off: warned the grip lasts until the frame changes
    arm.pose.bones["index_02_l"].keyframe_insert("rotation_quaternion", frame=1)
    settings()
    select(prop, arm)
    done, said = grip()
    check("a finger keyed and Key off: warned the grip won't last", any(
        k == "WARNING" and "keyed" in t and "index_02_l" in t for k, t in said), said)
    run("grip_release")
    arm.animation_data_clear()
    bpy.data.objects.remove(prop)

    # --- a ring: the fingers curl around its tube, into its hole
    prop, signed = ring(arm)
    select(prop, arm)
    done, said = grip()
    g = gaps(arm, signed, rows)
    pts = shown(arm)
    touching = [f for f, v in g.items() if abs(v - 0.5) < TOL]
    check("a ring (a mug's handle): the fingers over its tube touch it at the Gap, none is in it",
          done == {"FINISHED"} and len(touching) >= 3 and signed(pts).min() > 0.5 - TOL,
          ({f: round(v, 3) for f, v in g.items()}, said))
    run("grip_release")
    bpy.data.objects.remove(prop)

    # --- a plate 1 mm thin, its edge to the fingers
    prop, signed = plate(arm)
    select(prop, arm)
    done, said = grip()
    g = gaps(arm, signed, rows)
    pts = shown(arm)
    check("a plate 1 mm thin (a blade's edge): the fingers stop on it, none goes through",
          done == {"FINISHED"} and signed(pts).min() > 0.5 - TOL and sum(abs(v - 0.5) < TOL for v in g.values()) >= 2,
          ({f: round(v, 3) for f, v in g.items()}, signed(pts).min()))
    run("grip_release")
    bpy.data.objects.remove(prop)

    # --- out of reach: the fingers close all the way
    prop, signed = bar(arm, clearance=0.15)
    select(prop, arm)
    done, said = grip()
    info = " | ".join(t for _, t in said)
    limit = all(abs(C.twist(tuple(arm.pose.bones[j].matrix_basis.to_quaternion()),
                            C.local_axis(np.array(arm.data.bones[j].matrix_local),
                                         C.bend_axes({b.name: np.array(b.head_local) for b in arm.data.bones},
                                                     "l")["index"])) - math.radians(d)) < 0.02
                for j, d in zip(C.chain("index", "l"), C.LIMIT_DEGREES["index"]))
    check("a prop out of reach: the fingers close all the way, as the report says", done == {"FINISHED"}
          and "closed all the way" in info and limit, info)
    run("grip_release")
    bpy.data.objects.remove(prop)

    # --- the bar into the fingers a little: they open out of it first
    prop, signed = bar(arm, clearance=0.008)
    select(prop, arm)
    before = min(signed(shown(arm)[r]).min() for r in rows.values())
    done, said = grip()
    info = " | ".join(t for _, t in said)
    g = gaps(arm, signed, rows)
    check("(the bar is in the fingers at the start)", before < 0.0, before)
    check("a bar in the fingers: they open out of it, then touch it at the Gap, none left in it",
          done == {"FINISHED"} and "opened out of it first" in info and min(g.values()) > 0.5 - TOL,
          (info, {f: round(v, 3) for f, v in g.items()}))
    run("grip_release")
    bpy.data.objects.remove(prop)

    # --- the hand deep in a prop: left as it is, said so
    base, along, palm, across = hand_frame(arm)
    prop = add("Ball", bpy.ops.mesh.primitive_uv_sphere_add, Matrix.Translation(Vector(base + along * 0.03)),
               radius=0.06, segments=64, ring_count=32)
    select(prop, arm)
    done, said = grip()
    check("a hand deep in a ball: nothing moves, the fingers named as too deep to open out of",
          done == {"FINISHED"} and same_pose(rest, pose(arm), 1e-5)
          and any(k == "WARNING" and "too deep" in t for k, t in said), said)
    run("grip_release")
    bpy.data.objects.remove(prop)

    # --- the right hand, found as the nearer one
    prop, signed = bar(arm, side="r", name="Right")
    rrows = finger_rows(arm, "r")
    select(prop, arm)
    done, said = grip()
    g = gaps(arm, signed, rrows)
    check("a bar at the right hand: the right hand grips it, at the Gap", done == {"FINISHED"}
          and any("right hand" in t for _, t in said) and all(abs(v - 0.5) < TOL for v in g.values())
          and list(arm[GR.PROP_GRIP].keys()) == ["r"], ({f: round(v, 3) for f, v in g.items()}, said))
    settings(hand="l")
    r = run("grip_release")
    check("Release with the left hand picked: nothing to release", r == {"CANCELLED"} and GR.PROP_GRIP in arm)
    settings(hand="r")
    run("grip_release")
    check("Release with the right hand picked: released", GR.PROP_GRIP not in arm and same_pose(rest, pose(arm), 1e-5))

    # --- refused: changes nothing
    settings()
    select(arm)
    check("only the character selected: refused, asks for a prop", "prop" in str(grip()[0])
          and same_pose(rest, pose(arm), 1e-6))
    select(prop, arm)
    settings(thumb=False, index=False, middle=False, ring=False, pinky=False)
    check("no finger picked: refused", "fingers" in str(grip()[0]) and same_pose(rest, pose(arm), 1e-6))
    settings()
    arm[rig.PROP_EDITING] = "body"
    check("the Pose Editor editing the body: refused", "Pose Editor" in str(grip()[0]) and same_pose(rest, pose(arm)))
    del arm[rig.PROP_EDITING]
    body = body_of(arm)
    body.hide_viewport = True
    check("the body hidden from the viewport: refused, says how to show it", "Disable in Viewports" in str(grip()[0])
          and same_pose(rest, pose(arm)))
    body.hide_viewport = False
    print(f"main part took {time.time() - t0:.1f} s")

    # --- centimetres
    arm = build("Cm", metres=False)
    rows = finger_rows(arm)
    check("(assembled in centimetres)", abs(ctx.scene.unit_settings.scale_length - 0.01) < 1e-9)
    prop, signed = bar(arm, unit_scale=100.0)
    select(prop, arm)
    settings()
    done, said = grip()
    g = gaps(arm, signed, rows)
    check("centimetres: every finger touches at 0.5 mm", done == {"FINISHED"}
          and all(abs(v - 0.5) < TOL for v in g.values()), {f: round(v, 3) for f, v in g.items()})


try:
    main()
except Exception:
    traceback.print_exc()
    fails += 1
print(f"\n{'ALL PASS' if not fails else f'{fails} FAILED'}")
sys.stdout.flush()
os._exit(1 if fails else 0)
