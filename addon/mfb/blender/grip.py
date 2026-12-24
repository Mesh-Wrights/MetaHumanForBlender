"""Grip a Prop (Body Shape > Grip a Prop): close a hand around a selected object until each finger touches it.

Select the prop and the character, place the hand on the prop, then Grip: each finger picked closes (core.grip says
how) until its skin is the Gap from the prop's surface, the thumb last. The skin is the character's LOD 0 body mesh as
it shows, the prop's surface as it shows (modifiers included), both in world space; only each finger's own vertices
are measured. Once the fingers are set, the body rig runs (its helper joints follow the fingers) and each finger is
measured again on the body as Blender shows it: what the report gives is that.

Grip records the hand's pose before (`mfb_grip` on the armature, per hand), so Release gives it back, and a second
Grip on the same hand starts from it. Parent Prop to Hand makes the prop a child of the hand bone, where it is;
Release gives it its parent back, where it is then. Key keys the finger joints at the current frame (Grip and
Release), so the grip plays in an animation. A parent can't be keyed: with Key, the prop follows the hand by a Child
Of constraint instead, whose influence is keyed from the Grip's frame to the Release's (_hold and _let_go).
"""
from __future__ import annotations

import bpy
import numpy as np
from bpy.props import BoolProperty, EnumProperty, FloatProperty, PointerProperty, StringProperty
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

from ..core import grip as C
from ..core import penetration as P
from . import fit_report, keying, penetration, rig
from . import meshio as MIO
from .build import PROP_ROLE

PROP_GRIP = "mfb_grip"      # armature: {side: {"pose": {joint: 16 floats}, "prop", "parented", "parent", ...}}
#                             held with keys: "hold" (its constraint), "start" (frame), "placed" (_key_place)
HOLD = "MFB Grip"           # name of the Child Of constraint a prop held with keys follows the hand by
FAR_MM = 200.0              # a vertex further than this from the prop is this far, as far as closing goes
SETTLE_MM = 0.1             # a finger the body rig takes further than this past the gap opens back to it
SETTLE_STEPS = 12           # ... halving the turn back that many times
LABELS = {"l": "left", "r": "right"}


class Refused(Exception):
    """Why the grip can't be made; nothing is changed."""


def _is_body(obj) -> bool:
    return obj is not None and obj.type == "ARMATURE" and bool(obj.get(rig.PROP_BODY_DNA))


def _is_character_mesh(obj) -> bool:
    return PROP_ROLE in obj or rig.PROP_BOUND in obj or rig.PROP_PREVIEW_MESH in obj


class MFB_GripState(bpy.types.PropertyGroup):
    hand: EnumProperty(name="Hand", default="AUTO",
                       items=(("AUTO", "Nearest", "The hand nearer to the prop"),
                              ("l", "Left", "The character's left hand"),
                              ("r", "Right", "The character's right hand")),
                       description="The hand that grips (Release: the hand to open; Nearest: every gripping hand)")
    thumb: BoolProperty(name="Thumb", default=True, description="Close the thumb (it closes last)")
    index: BoolProperty(name="Index", default=True, description="Close the index finger")
    middle: BoolProperty(name="Middle", default=True, description="Close the middle finger")
    ring: BoolProperty(name="Ring", default=True, description="Close the ring finger")
    pinky: BoolProperty(name="Pinky", default=True, description="Close the little finger")
    gap: FloatProperty(name="Gap", default=0.5, min=0.0, soft_max=5.0, max=50.0, precision=2,
                       description="How far the skin stops from the prop's surface, in millimetres")
    parent: BoolProperty(name="Parent Prop to Hand", default=False,
                         description="Make the prop a child of the hand bone, where it is, so it moves with the hand. "
                                     "Release gives it its parent back. With Key on, a keyed constraint holds it "
                                     "instead, from the Grip's frame to the Release's")
    key: BoolProperty(name="Key", default=False,
                      description="Key the finger joints at the current frame, on Grip and on Release")
    status: StringProperty()


def _st(context) -> MFB_GripState:
    return context.scene.mfb_grip


def pick(context):
    """(character's body armature, prop) from the selection. Raises Refused."""
    sel = list(context.selected_objects)
    active = context.active_object
    rigs = {o for o in sel if _is_body(o)}
    rigs |= {o.parent for o in sel if o.type == "MESH" and _is_character_mesh(o) and _is_body(o.parent)}
    if not rigs:
        found = [o for o in context.scene.objects if _is_body(o)]
        rigs = set(found) if len(found) == 1 else set()
    if len(rigs) != 1:
        raise Refused("Select the character (its armature or its body) and the prop: "
                      + ("several characters are selected" if rigs else "no character is selected"))
    arm = rigs.pop()
    from .hand_contact import is_working_copy
    props = [o for o in sel if o.type == "MESH" and not _is_character_mesh(o) and not is_working_copy(o)]
    if active in props:
        props = [active]
    if len(props) != 1:
        raise Refused("Select one prop (a mesh) with the character" + (f": {len(props)} are selected, make the "
                                                                       f"prop the active one" if props else ""))
    return arm, props[0]


def _check_keys(arm, prop=None) -> None:
    """Raise Refused when the fingers, or the prop when it is held with keys, can't be keyed now."""
    why = keying.action_problem(arm, strips=False) or (keying.action_problem(prop, strips=False) if prop else "")
    if why:
        raise Refused(why)


def _check(context, arm, prop) -> None:
    """Raise Refused when the grip can't be made now."""
    if rig.baked(arm):
        raise Refused(rig.baked_message(arm))
    if arm.get(rig.PROP_EDITING) == "body":
        raise Refused(f"Finish editing the pose of {arm.name} in the Pose Editor first")
    if context.mode not in ("OBJECT", "POSE"):
        raise Refused("Go back to Object Mode or Pose Mode first")
    if _st(context).key:
        _check_keys(arm, prop if _st(context).parent else None)
    for obj in (arm, prop):
        hidden = fit_report.not_shown(context, obj)
        if hidden:
            raise Refused(hidden)


def _body(context, arm):
    """The character's LOD 0 body mesh, shown, with the armature's skinning only. Raises Refused."""
    body, why = penetration._lod0([arm], "body")
    if body is None:
        raise Refused(why or f"{arm.name} holds no LOD 0 body mesh: the grip needs the skin of the fingers")
    hidden = fit_report.not_shown(context, body)
    if hidden:
        raise Refused(hidden)
    mods = [m for m in body.modifiers if m.show_viewport]
    if not any(m.type == "ARMATURE" and m.object == arm for m in mods) or any(
            m.type not in penetration.DEFORM_ONLY for m in mods):
        raise Refused(f"{body.name} isn't skinned to {arm.name} by its Armature modifier alone (or keeps other "
                      f"modifiers that change its vertices): the grip can't follow its fingers")
    if any(m.type == "ARMATURE" and m.use_deform_preserve_volume for m in mods):
        raise Refused(f"{body.name}'s Armature modifier has Preserve Volume on: turn it off to grip")
    return body


# ------------------------------------------------------------------------------------------------ the prop


class Surface:
    """The prop's surface as it shows, in world space: its BVH tree and its sides (core.penetration.Skin). Signed
    distances of world points: negative inside, the distance itself where the inside can't be told (an open edge),
    FAR beyond FAR."""

    def __init__(self, context, prop, mm: float):
        co, tris, _ = penetration.evaluated(context, prop)
        if not len(tris):
            raise Refused(f"{prop.name} shows no faces: nothing to grip")
        self.tree = BVHTree.FromPolygons(co.tolist(), tris.tolist(), all_triangles=True)
        self.skin = P.Skin(co, tris, None, 0.0)          # one mesh: nothing to weld
        self.far = FAR_MM / mm
        self.mm = mm

    def nearest(self, point):
        loc, _, idx, dist = self.tree.find_nearest(Vector(point))
        return loc, idx, dist

    def signed(self, points) -> np.ndarray:
        pts = np.asarray(points, np.float64).reshape(-1, 3)
        out = np.full(len(pts), self.far)
        near, idx, rows = [], [], []
        for i, p in enumerate(pts):
            loc, _, k, _ = self.tree.find_nearest(Vector(p), self.far)
            if loc is not None:
                near.append(loc)
                idx.append(k)
                rows.append(i)
        if rows:
            s, amb = self.skin.classify(pts[rows], np.array(near), np.array(idx), 1.0)
            out[rows] = np.where(amb, np.abs(s), s)
        return out


# ------------------------------------------------------------------------------------------------ the hand


def _weights(body) -> tuple[dict, list]:
    """({vertex: {group index: weight}} of every vertex, the group names)."""
    out = {}
    for v in body.data.vertices:
        if len(v.groups):
            out[v.index] = {g.group: g.weight for g in v.groups if g.weight > 0.0}
    return out, [g.name for g in body.vertex_groups]


def _under(arm, name: str) -> set[str]:
    """A bone's name and those of every bone under it."""
    bone = arm.data.bones.get(name)
    return {name} | {b.name for b in bone.children_recursive} if bone is not None else set()


def _world_points(context, body) -> np.ndarray:
    ev = body.evaluated_get(context.evaluated_depsgraph_get())
    me = ev.to_mesh()
    try:
        m = np.array(ev.matrix_world, np.float64)
        return MIO.positions(me, np.float64) @ m[:3, :3].T + m[:3, 3]
    finally:
        ev.to_mesh_clear()


def _skinning(arm) -> dict:
    """{bone: its skinning matrix now, in world space (4x4)}: deform bones only."""
    aw = np.array(arm.matrix_world, np.float64)
    inv = np.linalg.inv(aw)
    out = {}
    for pb in arm.pose.bones:
        if pb.bone.use_deform:
            out[pb.name] = aw @ np.array(pb.matrix, np.float64) @ np.linalg.inv(np.array(pb.bone.matrix_local)) @ inv
    return out


class Hand:
    """One hand of the character as it shows now: its fingers' chains, their curl axes and their skins."""

    def __init__(self, context, arm, body, side: str):
        self.arm, self.side = arm, side
        heads = {b.name: np.array(b.head_local) for b in arm.data.bones}
        try:
            bend = C.bend_axes(heads, side)
        except C.GripError as exc:
            raise Refused(f"{arm.name}'s {LABELS[side]} hand can't grip: {exc}") from exc
        self.bend = bend
        self.points = _world_points(context, body)
        if len(self.points) != len(body.data.vertices):
            raise Refused(f"{body.name} shows {len(self.points)} vertices and has {len(body.data.vertices)}: its "
                          f"modifiers change its vertices, so the grip can't follow its fingers")
        self.weights, self.groups = _weights(body)
        self.skinning = _skinning(arm)
        self.aw = np.array(arm.matrix_world, np.float64)

    def finger(self, finger: str) -> tuple:
        """(core.grip.Finger, its vertex numbers, its joints, the axis to turn() each joint about) of a finger now.
        Raises Refused."""
        joints = C.chain(finger, self.side)
        pbs = [self.arm.pose.bones[j] for j in joints]
        under = [_under(self.arm, j) for j in joints]
        group_of = {}
        for k in range(len(joints)):            # the deepest chain joint each bone hangs from
            for b in under[k]:
                group_of[b] = k + 1
        mine = {gi for gi, name in enumerate(self.groups) if name in group_of and name in self.skinning}
        rows = np.array(sorted(v for v, w in self.weights.items() if mine & set(w)), np.int64)
        if not len(rows):
            raise Refused(f"{self.arm.name}'s body has no skin weighted to its {finger} ({joints[0]})")
        bones = sorted({gi for v in rows for gi in self.weights[int(v)] if self.groups[gi] in self.skinning})
        col = {gi: c for c, gi in enumerate(bones)}
        w = np.zeros((len(rows), len(bones)))
        for r, v in enumerate(rows):
            for gi, x in self.weights[int(v)].items():
                if gi in col:
                    w[r, col[gi]] = x
        mats = np.array([self.skinning[self.groups[gi]] for gi in bones])
        groups = [group_of.get(self.groups[gi], 0) for gi in bones]
        wp = C.weighted_points(self.points[rows], w, mats, groups, len(joints))
        frames = np.array([self.aw @ np.array(pb.matrix, np.float64) for pb in pbs])
        axes = np.array([C.local_axis(np.array(pb.bone.matrix_local), self.bend[finger]) for pb in pbs])
        limits, opens = [], []
        for pb, axis, most, back in zip(pbs, axes, C.LIMIT_DEGREES[finger], C.OPEN_DEGREES[finger]):
            done = C.twist(tuple(rig.joint_rotation(self.arm, pb)), axis)
            limits.append(max(np.radians(most) - done, 0.0))
            opens.append(min(-np.radians(back) - done, 0.0))
        fg = C.Finger(frames, axes, wp, limits, opens)
        keep = fg.moved[:, 0] >= C.FINGER_SHARE
        fg.points, fg.segment, fg.moved = fg.points[keep], fg.segment[keep], fg.moved[keep]
        # Finger Controls turn the joint after its own rotation: its own axis is the one that comes out as `axis`
        own = [axis if (add := rig.added_turn(pb)) is None else np.array(add) @ axis for pb, axis in zip(pbs, axes)]
        return fg, rows[keep], joints, own


def turn(pb, axis, radians: float) -> None:
    """Turn a pose bone by `radians` about `axis` of its own frame, after its own rotation (Hand.finger's axis)."""
    pb.matrix_basis = pb.matrix_basis @ Matrix.Rotation(float(radians), 4, Vector(axis))


def _hand_side(context, arm, surface) -> str:
    st = _st(context)
    if st.hand != "AUTO":
        return st.hand
    far = {}
    for side in C.SIDES:
        pb = arm.pose.bones.get(C.hand(side))
        if pb is not None:
            _, _, d = surface.nearest(arm.matrix_world @ pb.head)
            far[side] = d
    if not far:
        raise Refused(f"{arm.name} has no hand_l nor hand_r joint")
    return min(far, key=far.get)


def _pose_of(arm, side) -> dict:
    """{joint: its pose (matrix_basis, 16 floats)} of every finger joint of a hand."""
    return {j: [x for row in arm.pose.bones[j].matrix_basis for x in row]
            for f in C.FINGERS for j in C.chain(f, side) if j in arm.pose.bones}


def _set_pose(arm, pose) -> None:
    for j, values in pose.items():
        pb = arm.pose.bones.get(j)
        if pb is not None:
            pb.matrix_basis = Matrix([values[0:4], values[4:8], values[8:12], values[12:16]])


def _key(arm, joints, frame) -> int:
    count = 0
    for j in joints:
        pb = arm.pose.bones.get(j)
        if pb is None:
            continue
        path = {"QUATERNION": "rotation_quaternion", "AXIS_ANGLE": "rotation_axis_angle"}.get(pb.rotation_mode,
                                                                                            "rotation_euler")
        pb.keyframe_insert(path, frame=frame, group=pb.name)
        count += 1
    return count


def _keyed(arm, joints) -> list[str]:
    """The joints whose rotation the armature's action keys: a change without a key lasts until the frame changes."""
    ad = arm.animation_data
    fcurves = rig.slot_fcurves(ad.action, getattr(ad, "action_slot", None)) if ad is not None else None
    paths = {fc.data_path for fc in fcurves} if fcurves is not None else set()
    return [j for j in joints if any(p.startswith(f'pose.bones["{j}"].rotation') for p in paths)]


def _update(context, arm) -> None:
    """Run the character's rigs and the view layer: the body as Blender shows it with the fingers set."""
    try:
        rig.update_rig(arm, force=True)
    except rig.RigUpdateError as exc:
        print(f"[mfb] grip: {exc}")
    context.view_layer.update()


def _parent(context, prop, arm, side) -> dict:
    """Make the prop a child of the hand bone, where it is; what it had before, to give it back."""
    was = {"parent": prop.parent, "parent_type": prop.parent_type, "parent_bone": prop.parent_bone}
    world = prop.matrix_world.copy()
    prop.parent = arm
    prop.parent_type = "BONE"
    prop.parent_bone = C.hand(side)
    prop.matrix_parent_inverse = Matrix.Identity(4)
    context.view_layer.update()
    prop.matrix_world = world
    return was


def _unparent(context, prop, was) -> None:
    world = prop.matrix_world.copy()
    prop.parent = was.get("parent")
    prop.parent_type = was.get("parent_type") or "OBJECT"
    prop.parent_bone = was.get("parent_bone") or ""
    prop.matrix_parent_inverse = Matrix.Identity(4)
    context.view_layer.update()
    prop.matrix_world = world


def _put_key(owner, path: str, frame: int, constant: bool = False) -> list[tuple]:
    """Key a property of an object or of its constraint. Returns the (data path, index) that had no key there."""
    obj = owner.id_data
    full = owner.path_from_id(path)

    def there():
        ad = obj.animation_data
        curves = rig.slot_fcurves(ad.action, getattr(ad, "action_slot", None)) if ad is not None else None
        return {(fc.data_path, fc.array_index): k for fc in curves or () if fc.data_path == full
                for k in fc.keyframe_points if abs(k.co[0] - frame) < 0.5}
    before = set(there())
    owner.keyframe_insert(path, frame=frame)
    keys = there()
    if constant:
        for k in keys.values():
            k.interpolation = "CONSTANT"
    return [k for k in keys if k not in before]


def _drop_keys(obj, keys, frame=None) -> None:
    """Remove the keys at `frame` (all of them by default) of an object's curves `keys` ((data path, index)), and a
    curve left without any."""
    ad = obj.animation_data
    curves = rig.slot_fcurves(ad.action, getattr(ad, "action_slot", None)) if ad is not None else None
    for fc in [fc for fc in curves or () if (fc.data_path, fc.array_index) in keys]:
        for k in [k for k in fc.keyframe_points if frame is not None and abs(k.co[0] - frame) < 0.5]:
            fc.keyframe_points.remove(k)
        if frame is None or not len(fc.keyframe_points):
            curves.remove(fc)


def _key_place(prop, frame: int, constant: bool = False) -> list[tuple]:
    """Key where the prop is by itself. Returns the curves that had no key there."""
    rotation = {"QUATERNION": "rotation_quaternion", "AXIS_ANGLE": "rotation_axis_angle"}.get(prop.rotation_mode,
                                                                                            "rotation_euler")
    return [k for path in ("location", rotation, "scale") for k in _put_key(prop, path, frame, constant)]


def _moves_itself(prop, frame: int) -> str:
    """What moves the prop after `frame` besides a hand: a parent (or the parent's own) that is animated or
    constrained, or its own later keys; or ""."""
    up = prop.parent
    while up is not None:
        if up.animation_data is not None or len(up.constraints) or up.type == "ARMATURE":
            return f"its parent {prop.parent.name}"
        up = up.parent
    ad = prop.animation_data
    curves = rig.slot_fcurves(ad.action, getattr(ad, "action_slot", None)) if ad is not None else None
    later = any(fc.data_path.startswith(("location", "rotation", "scale")) and fc.range()[1] > frame + 0.5
                for fc in curves or ())
    return "its own later keys" if later else ""


def _hold(context, prop, arm, side, frame: int) -> dict:
    """Make the prop follow the hand bone from `frame` on, where it is: a Child Of constraint, its influence keyed 0
    the frame before and 1 here. Its own place is keyed too, and stays until its next key: it is where the prop goes
    on from. What to record."""
    con = prop.constraints.new("CHILD_OF")
    con.name = f"{HOLD} {LABELS[side]} hand"
    con.target, con.subtarget = arm, C.hand(side)
    con.inverse_matrix = (arm.matrix_world @ arm.pose.bones[C.hand(side)].matrix).inverted()
    placed = _key_place(prop, frame, constant=True)
    for f, value in ((frame - 1, 0.0), (frame, 1.0)):
        con.influence = value
        _put_key(con, "influence", f, constant=True)
    context.view_layer.update()
    return {"hold": con.name, "start": frame, "placed": "\n".join(f"{i} {path}" for path, i in placed)}


def _let_go(context, prop, rec, frame: int) -> None:
    """End a hold (_hold's record) at `frame`: the prop stays where the hand has it then. At or before the frame it
    began, the hold goes as if it never was."""
    con = prop.constraints.get(rec["hold"])
    if con is None:                             # removed by hand
        return
    world = prop.matrix_world.copy()
    ended = frame > rec["start"]
    if ended:
        con.influence = 0.0
        _put_key(con, "influence", frame, constant=True)
    else:
        _drop_keys(prop, {(con.path_from_id("influence"), 0)})
        prop.constraints.remove(con)
        placed = (row.partition(" ") for row in rec.get("placed", "").splitlines())
        _drop_keys(prop, {(path, int(i)) for i, _, path in placed}, rec["start"])
    context.view_layer.update()
    prop.matrix_world = world
    if ended:
        _key_place(prop, frame)
    context.view_layer.update()


def _free(context, arm, side, rec, frame: int) -> bool:
    """Take the prop of a hand's record off the hand, by keys when it is held with them. Whether it was on it."""
    prop = rec.get("prop")
    if prop is None:
        return False
    if rec.get("hold"):
        _let_go(context, prop, rec, frame)
    elif rec.get("parented") and prop.parent == arm and prop.parent_bone == C.hand(side):
        _unparent(context, prop, rec)
    else:
        return False
    return True


def release(context, arm, side) -> list[str]:
    """Give a hand the pose it had before its grip, and the prop its parent: what was done, for the report. Nothing
    without a grip on that hand."""
    record = arm.get(PROP_GRIP)
    if record is None or side not in record.keys():
        return []
    rec = record[side].to_dict()
    _set_pose(arm, {j: list(v) for j, v in rec["pose"].items()})
    done = [f"opened the {LABELS[side]} hand"]
    prop = rec.get("prop")
    if _free(context, arm, side, rec, context.scene.frame_current):
        done.append(f"{prop.name} let go")
    del record[side]
    if not record.keys():
        del arm[PROP_GRIP]
    return done


class _Settle:
    """A finger measured on the body as Blender shows it (the body rig run, its helper joints set): the bulges of
    its knuckles can take its skin a little past where core.grip, which moves them with their joints, put it."""

    def __init__(self, context, arm, body, surface, gap_mm, rows, segment):
        self.context, self.arm, self.body, self.surface = context, arm, body, surface
        self.gap_mm, self.rows, self.segment = gap_mm, rows, segment

    def clearance(self) -> np.ndarray:
        """(V,) each of the finger's vertices' distance to the prop past the gap, in mm, as the body shows now."""
        _update(self.context, self.arm)
        shown = _world_points(self.context, self.body)[self.rows]
        return self.surface.signed(shown) * self.surface.mm - self.gap_mm

    def run(self, joints, axes, angles, opens) -> np.ndarray:
        """Open the joint of the segment that went past the gap (then the one before it, if that isn't enough), as
        little as takes the finger back to the gap: at most what it closed and what it may open (`opens`, 0 or
        less, from where it was before closing). Gives the clearance at the end."""
        c = self.clearance()
        k = int(self.segment[np.argmin(c)])
        while c.min() < -SETTLE_MM and k >= 0:
            pb, most = self.arm.pose.bones[joints[k]], float(angles[k] - opens[k])
            if most <= 0.0:
                k -= 1
                continue
            base = pb.matrix_basis.copy()

            def opened(t):
                pb.matrix_basis = base @ Matrix.Rotation(-t, 4, Vector(axes[k]))
                return self.clearance()

            c = opened(most)
            if c.min() < -SETTLE_MM:            # not enough: this joint opens all it may, the one before it too
                angles[k] = opens[k]
                k -= 1
                continue
            lo, hi = 0.0, most
            for _ in range(SETTLE_STEPS):
                mid = 0.5 * (lo + hi)
                if opened(mid).min() < 0.0:
                    lo = mid
                else:
                    hi = mid
            c = opened(hi)
            angles[k] = most - hi
        return c


def grip(op, context) -> set:
    """Close the hand around the prop (the panel's settings). Raises Refused, changing nothing."""
    st = _st(context)
    arm, prop = pick(context)
    _check(context, arm, prop)
    body = _body(context, arm)
    fingers = [f for f in C.FINGERS if getattr(st, f)]
    if not fingers:
        raise Refused("Pick the fingers to close")
    mm = penetration.mm_per_unit(context)
    context.view_layer.update()
    surface = Surface(context, prop, mm)
    side = _hand_side(context, arm, surface)
    if any(j not in arm.pose.bones for f in fingers for j in C.chain(f, side)):
        raise Refused(f"{arm.name} hasn't the finger joints of a MetaHuman {LABELS[side]} hand")

    record = arm.get(PROP_GRIP)
    held = record[side].to_dict() if record is not None and side in record.keys() else None
    before = {j: list(v) for j, v in held["pose"].items()} if held is not None else _pose_of(arm, side)
    now = _pose_of(arm, side)
    wm = context.window_manager
    results = {}
    wm.progress_begin(0, 2 * len(fingers))
    try:
        if held is not None:                    # a hand gripped before closes again from its pose before
            _set_pose(arm, before)
            _update(context, arm)
        hand = Hand(context, arm, body, side)
        for i, f in enumerate(fingers):
            fg, rows, joints, axes = hand.finger(f)
            closed = C.close(fg, surface.signed, st.gap / mm, mm)
            results[f] = (closed, rows[fg.segment >= 0], fg.segment[fg.segment >= 0], joints, axes, fg.opens)
            for j, axis, a in zip(joints, axes, closed.angles):
                if a:
                    turn(arm.pose.bones[j], axis, a)
            wm.progress_update(i + 1)
        shown = {}
        for i, (f, (closed, rows, segment, joints, axes, opens)) in enumerate(results.items()):
            settle = _Settle(context, arm, body, surface, st.gap, rows, segment)
            shown[f] = settle.clearance() if closed.inside else settle.run(joints, axes, closed.angles, opens)
            wm.progress_update(len(fingers) + i + 1)
    except BaseException:
        _set_pose(arm, now)
        _update(context, arm)
        raise
    finally:
        wm.progress_end()

    rec = {"pose": before, "prop": prop, "parented": False}
    frame, by_key = context.scene.frame_current, st.parent and st.key
    other = {s: record[s].to_dict() for s in (record.keys() if record is not None else ()) if s != side}
    if held is not None:
        if held.get("prop") != prop or by_key:  # another prop, or held anew from here: the one before is let go
            _free(context, arm, side, held, frame)
        else:
            rec.update({k: held.get(k) for k in ("parented", "parent", "parent_type", "parent_bone", "hold", "start",
                                                 "placed")})
    # The prop goes from another hand to this one: that hand lets it go, by keys or as its child, and the prop has
    # the parent it had before that hand again. This hand's record then holds that parent, not the other hand's bone,
    # which a Release would give the prop back to. The other hand can be another character's.
    for s, r in other.items():
        if st.parent and r.get("prop") == prop and _free(context, arm, s, r, frame):
            other[s] = {"pose": r["pose"], "prop": prop, "parented": False}
    for o in context.scene.objects if st.parent else ():
        theirs = o.get(PROP_GRIP) if o != arm and _is_body(o) else None
        for s in list(theirs.keys()) if theirs is not None else ():
            r = theirs[s].to_dict()
            if r.get("prop") == prop and _free(context, o, s, r, frame):
                theirs[s] = {"pose": r["pose"], "prop": prop, "parented": False}
    on_hand = prop.parent == arm and prop.parent_bone == C.hand(side)
    if by_key and not on_hand:
        moving = _moves_itself(prop, frame)     # before the hold keys its place
        rec.update(_hold(context, prop, arm, side, frame))
        if moving:
            op.report({"WARNING"}, f"{prop.name} also moves by {moving}, which adds to the hand's while it holds it")
    elif st.parent and not on_hand and not rec.get("hold"):
        rec.update(_parent(context, prop, arm, side), parented=True)
    arm[PROP_GRIP] = {**other, side: {k: v for k, v in rec.items() if v is not None}}
    joints = [j for f in fingers for j in C.chain(f, side)]
    keyed = _key(arm, joints, context.scene.frame_current) if st.key else 0

    touching, free, inside, opened = [], [], [], []
    for f, (closed, *_rest) in results.items():
        at = f"{f} {float(shown[f].min()) + st.gap:.2f} mm"
        if closed.inside:
            inside.append(f)
        else:
            (touching if closed.touched else free).append(at)
            if closed.opened:
                opened.append(f)
    lines = []
    if touching:
        lines.append("touching: " + ", ".join(touching))
    if free:
        lines.append("closed all the way without touching: " + ", ".join(free))
    if opened:
        lines.append("opened out of it first: " + ", ".join(opened))
    st.status = (f"{prop.name} gripped with the {LABELS[side]} hand" + (" (" + "; ".join(lines) + ")" if lines else "")
                 if touching or free else f"{prop.name} not gripped: the fingers stayed as they were")
    op.report({"INFO"}, st.status)
    if inside:
        op.report({"WARNING"}, f"The {', '.join(inside)} {'is' if len(inside) == 1 else 'are'} in {prop.name} too deep "
                               f"to open out of, and stayed as before: move the hand out of it a little and grip again")
    deep = [(f, float(-shown[f].min())) for f in results if f not in inside and shown[f].min() < -SETTLE_MM]
    if deep:
        op.report({"WARNING"}, "Still past the gap, opened as far as they may: " + ", ".join(
            f"{f} {d:.2f} mm" for f, d in deep) + ". Move the hand out of the prop a little and grip again")
    if not st.key:
        moving = _keyed(arm, joints)
        if moving:
            op.report({"WARNING"}, f"{len(moving)} of these finger joints are keyed ({', '.join(moving[:3])}...): the "
                                   f"grip lasts until the frame changes. Turn Key on to keep it")
    elif keyed:
        op.report({"INFO"}, f"Keyed {keyed} finger joints at frame {context.scene.frame_current}")
    return {"FINISHED"}


class MFB_OT_grip(bpy.types.Operator):
    """Close the hand around the selected prop until each finger touches it, the thumb last. Select the prop and the
    character, with the hand placed on the prop"""
    bl_idname = "mfb.grip"
    bl_label = "Grip"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        try:
            return grip(self, context)
        except Refused as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}


class MFB_OT_grip_release(bpy.types.Operator):
    """Open the hand to the pose it had before Grip, and give the prop its parent back. A prop gripped with Key on is
    let go from the current frame on"""
    bl_idname = "mfb.grip_release"
    bl_label = "Release"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        st = _st(context)
        try:
            arm, _ = pick(context)
        except Refused:
            sel = [o for o in context.selected_objects if _is_body(o) or _is_body(o.parent)]
            arm = next((o if _is_body(o) else o.parent for o in sel), None)
            if arm is None:
                found = [o for o in context.scene.objects if _is_body(o) and PROP_GRIP in o]
                arm = found[0] if len(found) == 1 else None
        if arm is None:
            self.report({"ERROR"}, "Select the character whose hand to open")
            return {"CANCELLED"}
        if rig.baked(arm):
            self.report({"ERROR"}, rig.baked_message(arm))
            return {"CANCELLED"}
        record = arm.get(PROP_GRIP)
        sides = [s for s in C.SIDES if record is not None and s in record.keys()
                 and st.hand in ("AUTO", s)]
        if not sides:
            which = arm.name if st.hand == "AUTO" else f"{arm.name}'s {LABELS[st.hand]} hand"
            self.report({"ERROR"}, f"{which} has no grip to release")
            return {"CANCELLED"}
        keyed = {s for s in sides if st.key or record[s].get("hold")}      # what is held with keys is let go with them
        try:
            for side in keyed:
                _check_keys(arm, record[side].get("prop") if record[side].get("hold") else None)
        except Refused as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        done = []
        for side in sides:
            joints = [j for f in C.FINGERS for j in C.chain(f, side)]
            done += release(context, arm, side)
            if side in keyed:
                _key(arm, joints, context.scene.frame_current)
        _update(context, arm)
        st.status = "Released: " + ", ".join(done)
        self.report({"INFO"}, st.status)
        return {"FINISHED"}


class MFB_PT_grip(bpy.types.Panel):
    bl_label = "Grip a Prop"
    bl_idname = "MFB_PT_grip"
    bl_parent_id = "MFB_PT_body"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "MetaHuman"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        st, layout = _st(context), self.layout
        try:
            arm, prop = pick(context)
            layout.label(text=f"{prop.name} in {arm.name}'s hand", icon="VIEW_PAN")
        except Refused:
            layout.label(text="Select the prop and the character", icon="INFO")
        layout.prop(st, "hand")
        row = layout.row(align=True)
        for f in ("thumb", "index", "middle", "ring", "pinky"):
            row.prop(st, f, toggle=True)
        layout.prop(st, "gap")
        col = layout.column(align=True)
        col.prop(st, "parent")
        col.prop(st, "key")
        row = layout.row(align=True)
        row.operator("mfb.grip", icon="VIEW_PAN")
        row.operator("mfb.grip_release", icon="LOOP_BACK")
        if st.status:
            layout.label(text=st.status, icon="INFO")


CLASSES = (MFB_GripState, MFB_OT_grip, MFB_OT_grip_release, MFB_PT_grip)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.mfb_grip = PointerProperty(type=MFB_GripState)


def unregister():
    del bpy.types.Scene.mfb_grip
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
