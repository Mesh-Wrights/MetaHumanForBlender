"""Hand Shape: sliders that reshape the hands of the body's LOD 0 mesh, for Apply Body to give the DNA.

A slider writes the body mesh's Basis at once (core.hand_shape says how the skin follows the hand's joints); Apply Body
(Body Shape) then stores it in the body DNA, moves the finger joints with it and updates the lower LODs, as for any
sculpt. The values are kept on the character's armature, one set per hand; Both sets the two hands alike.

The sliders say how the hands differ from the ones the body had when they were first moved. That shape (the rest: its
hand vertices and the hand joints) is kept on the body mesh (PROP_REST), with what the sliders showed last, so a
slider always gives the same hands, before Apply Body and after it:
- a sculpt made since is kept: what the mesh has beyond what the sliders showed is added again on top;
- once the body DNA changed (a new working copy), its hand joints are where the hands showed take them (Apply Body
  with Match Joints), where they were (an edit that left the hands alone, Match Joints off) or anywhere else. Then the
  rest isn't the hands' any more: the sliders start again from the body as it is (they go back to 1, nothing else
  changes), and the panel says so. A hand moved as a whole (a longer forearm) takes its rest along.
"""
from __future__ import annotations

import bpy
import numpy as np
from bpy.props import EnumProperty, FloatProperty, PointerProperty, StringProperty

from ..core import body as B
from ..core import hand_shape as H
from ..core.skeleton import local_matrices, world_matrices
from . import body_ui as BU
from . import expression_ui as XU
from . import pose_ui, rig

PROP_REST = "mfb_hand_rest"     # body LOD 0 mesh object: the hands the sliders start from (module docstring)
MATCH_CM = 0.25                 # hand joints this close to where a shape takes them have that shape
_busy = False                   # a slider is being set by this module: its update does nothing
_cache: dict = {}               # the vertices and skin weights of the hands, for the working DNA they were read from


# ------------------------------------------------------------------------------------------------ the shape


def _values(group) -> H.Shape:
    return H.Shape(**{f: float(getattr(group, f)) for f in H.FIELDS})


def _set_values(group, shape: H.Shape) -> None:
    global _busy
    was, _busy = _busy, True
    try:
        for f in H.FIELDS:
            if abs(getattr(group, f) - getattr(shape, f)) > 1e-9:
                setattr(group, f, getattr(shape, f))
    finally:
        _busy = was


def _frames(dna) -> tuple[np.ndarray, np.ndarray]:
    """((J, 3) where the joints are, (J, 3) their X axes), in DNA space."""
    d = dna.definition
    local = local_matrices(np.asarray(d.neutral_translations, np.float64), d.neutral_rotations,
                           degrees=dna.descriptor.rotation_unit == "degrees")
    world = world_matrices(local, d.joint_parents)
    return world[:, :3, 3], world[:, :3, 0]


def _skin(arm):
    """(working body DNA, index of its LOD 0 skin, the body's LOD 0 mesh object). Raises XU._Refused when the mesh
    can't take a new Basis now (body_ui._body_mesh)."""
    dna = pose_ui.working_dna(arm, "body")
    mi = (BU._skins(dna) or [-1])[0]
    obj = BU._body_mesh(arm, dna, mi, skin=True) if mi >= 0 else None
    if obj is None:
        raise XU._Refused(f"{arm.name} has no assembled LOD 0 body mesh")
    return dna, mi, obj


def _hand_vertices(dna, mi, hands) -> dict[str, np.ndarray]:
    """{side: the LOD 0 vertices skinned to that hand}, read once per working DNA."""
    if _cache.get("dna") is not dna or _cache.get("mesh") != mi:
        mesh = dna.meshes[mi]
        _cache.clear()
        _cache.update(dna=dna, mesh=mi, verts={s: H.hand_vertices(h, mesh.skin_joints) for s, h in hands.items()})
    return _cache["verts"]


def _hand_skin(dna, mi, hand, verts) -> tuple[np.ndarray, np.ndarray]:
    """(skin weights (V, C), edges (E, 2)) of a hand's vertices `verts` (core.hand_shape.weights, edges_among)."""
    key = ("skin", hand.side, np.asarray(verts, np.int64).tobytes())
    if key not in _cache:
        mesh = dna.meshes[mi]
        if "tris" not in _cache:
            _cache["tris"] = B.triangles(mesh)[0]
        _cache[key] = (H.weights(hand, mesh.skin_joints, mesh.skin_weights, verts),
                       H.edges_among(_cache["tris"], verts))
    return _cache[key]


class _Rest:
    """The hands the sliders start from, as kept on the body mesh (PROP_REST)."""

    def __init__(self, verts, co, joints, shown, base, dna_path):
        self.verts = np.asarray(verts, np.intp)                 # the hands' vertices
        self.co = np.asarray(co, np.float64).reshape(-1, 3)    # their Basis positions (the mesh's own space)
        self.joints = joints                                    # {joint name: (3,) in DNA space}
        self.shown = shown                                      # {side: Shape the mesh shows}
        self.base = base                                        # {side: Shape the DNA's hand joints have}
        self.dna = dna_path                                     # the body DNA file when the mesh was last written

    @classmethod
    def read(cls, obj, count: int):
        """The rest kept on `obj`, or None when there is none or it doesn't fit a mesh of `count` vertices."""
        kept = obj.get(PROP_REST)
        try:
            verts = np.array(kept["verts"], np.intp)
            co = np.array(kept["co"], np.float64)
            joints = {str(k): np.array(v, np.float64) for k, v in kept["joints"].items()}
            shown = {s: H.Shape.of(kept["shown"][s]) for s in H.SIDES}
            base = {s: H.Shape.of(kept["base"][s]) for s in H.SIDES}
            path = str(kept["dna"])
        except (KeyError, TypeError, ValueError):
            return None
        if co.size != 3 * len(verts) or (len(verts) and (verts.min() < 0 or verts.max() >= count)):
            return None
        if any(j.shape != (3,) for j in joints.values()):
            return None
        return cls(verts, co, joints, shown, base, path)

    def write(self, obj) -> None:
        obj[PROP_REST] = {"verts": [int(v) for v in self.verts], "co": [float(x) for x in self.co.ravel()],
                          "joints": {k: [float(x) for x in v] for k, v in self.joints.items()},
                          "shown": {s: {f: getattr(v, f) for f in H.FIELDS} for s, v in self.shown.items()},
                          "base": {s: {f: getattr(v, f) for f in H.FIELDS} for s, v in self.base.items()},
                          "dna": self.dna}

    def remember(self, obj) -> None:
        """Write only what the sliders showed and the DNA file (the rest's positions are kept as they are)."""
        kept = obj[PROP_REST]
        kept["shown"] = {s: {f: getattr(v, f) for f in H.FIELDS} for s, v in self.shown.items()}
        kept["base"] = {s: {f: getattr(v, f) for f in H.FIELDS} for s, v in self.base.items()}
        kept["dna"] = self.dna


def _new_rest(names, at, verts, basis, path) -> _Rest:
    index = {n: j for j, n in enumerate(names)}
    joints = {n: at[index[n]].copy() for s in H.SIDES for n in H.hand_joint_names(s) if n in index}
    return _Rest(verts, basis[verts], joints, {s: H.Shape() for s in H.SIDES}, {s: H.Shape() for s in H.SIDES}, path)


def show(context, arm) -> str:
    """Give the body's LOD 0 mesh the hands the sliders say. Returns what to tell the user ("" when all is well).
    Raises XU._Refused, changing nothing, when the mesh can't take it or the body has no MetaHuman hands."""
    dna, mi, obj = _skin(arm)
    d = dna.definition
    names, parents = d.joint_names, d.joint_parents
    now, x_axes = _frames(dna)
    if not H.find_hands(names, parents, now, x_axes):
        raise XU._Refused(f"The body of {arm.name} has no hands with a MetaHuman's joint names")
    space, cm_per_unit = rig.character_space(arm, dna), XU._cm_per_unit(dna)
    path = str(arm[rig.PROP_BODY_DNA])
    basis = XU._basis_coords(obj).astype(np.float64)
    group = arm.mfb_hand_shape
    wanted = {"l": _values(group.left), "r": _values(group.right)}
    rest = _Rest.read(obj, len(basis))
    note = ""

    if rest is not None and rest.dna != path:            # the DNA changed: where are the hand joints now?
        hands = _rest_hands(rest, names, parents, now, x_axes)
        shifts = {}
        for side, hand in hands.items():
            shift = H.matches(hand, rest.shown[side], now, MATCH_CM / cm_per_unit)
            if shift is not None:
                rest.base[side] = rest.shown[side]
            else:
                shift = H.matches(hand, rest.base[side], now, MATCH_CM / cm_per_unit)
            if shift is None:
                rest = None
                break
            shifts[side] = shift
        if rest is None:                                # the sliders start again from the body as it is
            note = (f"The hand joints of {arm.name} moved since the hands were shaped: Hand Shape starts again from "
                    f"the body as it is now, with every slider at 1")
            for g in (group.left, group.right):
                _set_values(g, H.Shape())
            wanted = {s: H.Shape() for s in H.SIDES}
        else:
            index = {n: j for j, n in enumerate(names)}
            verts = _hand_vertices(dna, mi, hands)
            for side, shift in shifts.items():          # a hand moved as a whole takes its rest along
                if np.linalg.norm(shift) * cm_per_unit < XU.NEUTRAL_TOL_CM:
                    continue
                for n in H.hand_joint_names(side):
                    if n in index:
                        rest.joints[n] = rest.joints[n] + shift
                rows = np.isin(rest.verts, verts[side])
                rest.co[rows] += XU._to_blender(space, shift[None])[0]
            rest.write(obj)
    if rest is None:
        hands = H.find_hands(names, parents, now, x_axes)
        verts = _hand_vertices(dna, mi, hands)
        rest = _new_rest(names, now, np.union1d(*[verts[s] for s in hands]) if len(hands) > 1
                         else next(iter(verts.values())), basis, path)
        rest.write(obj)
        if note:
            group.status = note
            return note

    hands = _rest_hands(rest, names, parents, now, x_axes)
    verts = _hand_vertices(dna, mi, H.find_hands(names, parents, now, x_axes))
    rows = {s: np.flatnonzero(np.isin(rest.verts, verts[s])) for s in hands}
    skin = {s: _hand_skin(dna, mi, hands[s], rest.verts[rows[s]]) for s in hands}
    still = XU.NEUTRAL_TOL_CM / cm_per_unit * space.s

    def hands_as(shapes):
        out = rest.co.copy()
        for side, hand in hands.items():
            if not shapes[side].neutral():
                r = rows[side]
                out[r] = XU._to_blender(space, H.reshape(hand, shapes[side], XU._to_dna(space, rest.co[r]),
                                                         *skin[side]))
        return out

    sculpt = basis[rest.verts] - hands_as(rest.shown)    # what the mesh has beyond what the sliders showed
    sculpt[np.linalg.norm(sculpt, axis=1) < still] = 0.0
    co = basis.copy()
    co[rest.verts] = hands_as(wanted) + sculpt
    if np.abs(co - basis).max() > 0:
        XU._set_basis(obj, co)
    rest.shown, rest.dna = wanted, path
    rest.remember(obj)
    group.status = note
    return note


def start_again(arm, obj) -> None:
    """Forget the hands' rest kept on the body mesh `obj`: the sliders start from the body as it is, at 1."""
    if PROP_REST in obj:
        del obj[PROP_REST]
    group = arm.mfb_hand_shape
    for g in (group.left, group.right):
        _set_values(g, H.Shape())
    group.status = ""


def _rest_hands(rest: _Rest, names, parents, now, x_axes) -> dict[str, H.Hand]:
    """The hands as they were at rest: the joints the rest keeps, the others (and the X axes) as the DNA has them."""
    at = np.array(now, np.float64)
    for j, n in enumerate(names):
        if n in rest.joints:
            at[j] = rest.joints[n]
    return H.find_hands(names, parents, at, x_axes)


# ------------------------------------------------------------------------------------------------ properties


def _changed(field: str):
    def update(self, context):
        global _busy
        if _busy:
            return
        arm = self.id_data
        if not (isinstance(arm, bpy.types.Object) and BU._is_body(arm)):
            return
        group = arm.mfb_hand_shape
        if group.hands == "BOTH":                       # the other hand takes the same value
            other = group.right if self.path_from_id().endswith("left") else group.left
            if abs(getattr(other, field) - getattr(self, field)) > 1e-9:
                _busy = True
                try:
                    setattr(other, field, getattr(self, field))
                finally:
                    _busy = False
        try:
            show(context, arm)
        except XU._Refused as exc:
            group.status = f"Not shown: {exc}"
    return update


def _factor(name, description, low=0.5, high=1.6, soft=(0.7, 1.4), field=""):
    return FloatProperty(name=name, description=description, default=1.0, min=low, max=high, soft_min=soft[0],
                         soft_max=soft[1], step=1, precision=2, update=_changed(field))


class MFB_HandValues(bpy.types.PropertyGroup):
    finger_length: _factor("Finger Length", "How long the four fingers are: each segment scales along its own axis, "
                           "from its knuckle", field="finger_length")
    index_length: _factor("Index", "How long the index finger is, on top of Finger Length", field="index_length")
    middle_length: _factor("Middle", "How long the middle finger is, on top of Finger Length", field="middle_length")
    ring_length: _factor("Ring", "How long the ring finger is, on top of Finger Length", field="ring_length")
    pinky_length: _factor("Pinky", "How long the little finger is, on top of Finger Length", field="pinky_length")
    thumb_length: _factor("Thumb Length", "How long the thumb's two outer segments are", field="thumb_length")
    knuckle_size: _factor("Knuckle Size", "How much the knuckles swell (above 1) or slim (below 1)", low=0.5,
                          high=1.8, soft=(0.6, 1.5), field="knuckle_size")
    finger_thickness: _factor("Finger Thickness", "How thick the fingers and the thumb are, around their axes",
                              low=0.6, high=1.4, soft=(0.7, 1.3), field="finger_thickness")
    palm_width: _factor("Palm Width", "How wide the palm is across the knuckles; the wrist stays", low=0.6,
                        high=1.5, field="palm_width")
    palm_length: _factor("Palm Length", "How long the palm is, from the wrist to the knuckles", low=0.6, high=1.5,
                         field="palm_length")


class MFB_HandShape(bpy.types.PropertyGroup):
    left: PointerProperty(type=MFB_HandValues)
    right: PointerProperty(type=MFB_HandValues)
    hands: EnumProperty(name="Hands", default="BOTH", items=(
        ("BOTH", "Both", "A slider changes both hands alike"),
        ("LEFT", "Left Only", "The sliders change the character's left hand; the right one keeps its shape"),
        ("RIGHT", "Right Only", "The sliders change the character's right hand; the left one keeps its shape")))
    status: StringProperty()


def _shown_group(group):
    return group.right if group.hands == "RIGHT" else group.left


class MFB_OT_hand_shape_reset(bpy.types.Operator):
    """Put the sliders of the hands picked back to 1: the hands get back the shape they started from (a sculpt made
    since is kept). Apply Body stores it in the DNA"""
    bl_idname = "mfb.hand_shape_reset"
    bl_label = "Reset Hands"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return BU.body_rig(context) is not None

    def execute(self, context):
        arm = BU.body_rig(context)
        group = arm.mfb_hand_shape
        picked = {"BOTH": (group.left, group.right), "LEFT": (group.left,), "RIGHT": (group.right,)}[group.hands]
        was = [_values(g) for g in picked]
        for g in picked:
            _set_values(g, H.Shape())
        try:
            note = show(context, arm)
        except XU._Refused as exc:
            for g, v in zip(picked, was):
                _set_values(g, v)
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        self.report({"WARNING"} if note else {"INFO"}, note or "The hands are back to the shape they started from: "
                    "click Apply Body to store it")
        return {"FINISHED"}


class MFB_PT_hand_shape(bpy.types.Panel):
    bl_label = "Hand Shape"
    bl_idname = "MFB_PT_hand_shape"
    bl_parent_id = "MFB_PT_body"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "MetaHuman"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        layout = self.layout
        arm = BU.body_rig(context)
        if arm is None:
            layout.label(text="Pick a character in Body Shape")
            return
        group = arm.mfb_hand_shape
        layout.row().prop(group, "hands", expand=True)
        v = _shown_group(group)
        col = layout.column(align=True)
        col.prop(v, "finger_length")
        box = col.box().column(align=True)
        row = box.row(align=True)
        row.prop(v, "index_length")
        row.prop(v, "middle_length")
        row = box.row(align=True)
        row.prop(v, "ring_length")
        row.prop(v, "pinky_length")
        col.prop(v, "thumb_length")
        col = layout.column(align=True)
        col.prop(v, "knuckle_size")
        col.prop(v, "finger_thickness")
        col = layout.column(align=True)
        col.prop(v, "palm_width")
        col.prop(v, "palm_length")
        if group.hands == "BOTH" and _values(group.left) != _values(group.right):
            layout.label(text="The hands differ: a slider sets both to its value", icon="INFO")
        layout.operator("mfb.hand_shape_reset", icon="LOOP_BACK")
        layout.label(text="Then click Apply Body, above")
        if group.status:
            layout.label(text=group.status, icon="ERROR" if group.status.startswith("Not shown") else "INFO")


CLASSES = (MFB_HandValues, MFB_HandShape, MFB_OT_hand_shape_reset, MFB_PT_hand_shape)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Object.mfb_hand_shape = PointerProperty(type=MFB_HandShape)


def unregister():
    del bpy.types.Object.mfb_hand_shape
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
