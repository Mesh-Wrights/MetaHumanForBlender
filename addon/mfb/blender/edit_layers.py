"""Edit Layers: every expression edit of the Expression Editor kept as a layer you can switch off, fade or remove.

Apply Sculpt, Apply From Mesh, Mirror and Apply Collection each add a layer to the head rig: what that edit changed
in the expressions' blend shapes, as a difference per mesh and channel (matched by name). The list on the armature
says, per layer, how much of it you want (on, strength) and how much the working DNA holds (applied); Apply Layers
adds the difference to the working DNA and writes it, as one undo step. Expression shapes are stored as differences
from the neutral, so these add up: the character is what it was before the layers, plus each layer that is on.

The layers are stored in the .blend file: undo gives back the layers with the working copy they belong to. The list is
on the armature; what each layer adds (megabytes, for a sculpt that reaches many correctives) is on a Text datablock
the layer points at, as Blender copies an object's own properties each time one of its bones moves.
"""
from __future__ import annotations

import json
import time
import uuid

import bpy
import numpy as np
from bpy.props import BoolProperty, CollectionProperty, FloatProperty, IntProperty, PointerProperty, StringProperty

from ..core import dna_edit as E
from ..core import expression as X
from . import pose_ui, rig

EPS = 1e-9          # a vertex a layer moves less than this isn't kept
JOINTS = "*joints"  # an entry's "mesh" when it holds how an expression moves the joints: its channel is the
                    # expression's name, and joint j's translation, rotation and scale are the points 3j, 3j+1, 3j+2
DATA_NAME = ".mfb_layer"        # the Text datablocks' name: the dot keeps them out of Blender's menus


def _effect(use: bool, strength: float) -> float:
    return float(strength) if use else 0.0


class MFB_EditLayer(bpy.types.PropertyGroup):
    """One expression edit. Its data (data["entries"]: [{mesh, channel, i, d}]) is what it added, at strength 1. The
    layers of a duplicated armature share it: it is replaced, never changed in place. uid names the layer in the
    versions of DNA History; made_of is what a merged layer was made of ({uid: how much}, JSON)."""
    name: StringProperty(name="Name")
    date: StringProperty(name="Date")
    use: BoolProperty(name="On", default=True, description="Use this layer (click Apply Layers to change the face)")
    strength: FloatProperty(name="Strength", default=1.0, min=0.0, max=2.0, soft_max=1.5,
                            description="How much of the layer the face gets: 0.5 half, 1 as it was applied, more "
                                        "makes it stronger (click Apply Layers to change the face)")
    applied_use: BoolProperty(default=True, options={"HIDDEN"})
    applied_strength: FloatProperty(default=1.0, options={"HIDDEN"})
    data: PointerProperty(type=bpy.types.Text, options={"HIDDEN"})
    uid: StringProperty(options={"HIDDEN"})
    made_of: StringProperty(options={"HIDDEN"})

    @property
    def wanted(self) -> float:
        return _effect(self.use, self.strength)

    @property
    def applied(self) -> float:
        return _effect(self.applied_use, self.applied_strength)

    @property
    def pending(self) -> bool:
        return abs(self.wanted - self.applied) > 1e-6


def layers(arm):
    return arm.mfb_layers


def pending(arm) -> list:
    return [la for la in arm.mfb_layers if la.pending]


def _uid(la) -> str:
    if not la.uid:
        la.uid = uuid.uuid4().hex[:16]
    return la.uid


def held(arm) -> dict[str, float]:
    """{layer uid: how much of it the working DNA holds}: what DNA History saves with a version."""
    return {_uid(la): la.applied for la in arm.mfb_layers}


def restored(arm, held_then: dict[str, float] | None, when: str) -> int:
    """The working DNA is now a version's, saved at `when` ("YYYY-MM-DD HH:MM:SS") with the layers `held_then` (None:
    a version from before they were saved with it). Make the list say how much of each layer that DNA holds; one it
    doesn't hold is switched off, and can be put back with Apply Layers. Returns how many are off for it."""
    off = 0
    for la in arm.mfb_layers:
        if held_then is None:
            much = la.applied if la.date <= when[:16] else 0.0
        else:
            much = held_then.get(la.uid, 0.0) if la.uid else 0.0
            if la.uid not in held_then and la.made_of:      # merged since: it is there when all it is made of is
                parts = json.loads(la.made_of)
                if all(abs(held_then.get(k, 0.0) - v) < 1e-6 for k, v in parts.items()):
                    much = 1.0
        on = abs(much) > 1e-9
        off += not on and abs(la.applied) > 1e-9
        la.use = la.applied_use = on
        if on:
            la.strength = la.applied_strength = much
    return off


# --------------------------------------------------------------------------- capture


def _channel_targets(dna) -> list[set[int]]:
    return [{int(t.channel) for t in m.blend_shapes} for m in dna.meshes]


def capture(before, after, controls) -> list[dict]:
    """What the edit from `before` to `after` changed in the blend shapes of `controls`' channels, on every mesh:
    [{mesh, channel (names), i (vertex indices), d (deltas, flat)}], sparse; and in the joints they move (JOINTS):
    Expression Transfer copies those too. A channel or target the edit made counts as zero before it."""
    names = after.definition.blend_shape_channel_names
    old_names = list(before.definition.blend_shape_channel_names)
    old_mesh = {n: k for k, n in enumerate(before.definition.mesh_names)}
    channels = sorted({ch for c in controls for ch in X.channels_for(after, c)})
    have, had = _channel_targets(after), _channel_targets(before)
    out = []
    for mi, mname in enumerate(after.definition.mesh_names):
        bmi = old_mesh.get(mname)
        for ch in channels:
            bch = old_names.index(names[ch]) if names[ch] in old_names else -1
            was = bmi is not None and bch >= 0 and bch in had[bmi]
            if ch not in have[mi] and not was:
                continue
            delta = X.target_delta(after, mi, ch)
            if was and len(before.meshes[bmi].positions) == len(delta):
                delta = delta - X.target_delta(before, bmi, bch)
            idx = np.nonzero(np.abs(delta).max(axis=1) > EPS)[0]
            if len(idx):
                out.append({"mesh": mname, "channel": names[ch], "i": idx.astype(np.int32),
                            "d": delta[idx].astype(np.float32).ravel()})
    graph, was = X.expression_graph(after), _controls(before)
    for c in sorted(set(controls)):
        if c not in graph:
            continue
        new = E.joint_column(after, c)
        old = E.joint_column(before, was[graph[c].name]) if graph[c].name in was else {}
        joints = sorted(set(new) | set(old))
        if not joints:
            continue
        zero = np.zeros(E.ATTRS, np.float32)
        delta = np.array([new.get(j, zero) - old.get(j, zero) for j in joints], np.float32).reshape(-1, 3)
        at = (np.array(joints)[:, None] * 3 + np.arange(3)).ravel()
        keep = np.abs(delta).max(axis=1) > EPS
        if keep.any():
            out.append({"mesh": JOINTS, "channel": graph[c].name, "i": at[keep].astype(np.int32),
                        "d": delta[keep].ravel()})
    return out


def _controls(dna) -> dict[str, int]:
    return {e.name: c for c, e in X.expression_graph(dna).items()}


def _name(graph, controls) -> str:
    names = [graph[c].name for c in controls if c in graph]
    if not names:
        return "Expression edit"
    return names[0] if len(names) == 1 else f"{names[0]} and {len(names) - 1} more"


def add_layer(arm, name: str, entries: list[dict]):
    """A new layer, on, at strength 1 (what the working DNA holds now). None when the edit changed nothing."""
    if not entries:
        return None
    la = arm.mfb_layers.add()
    try:
        la.uid = uuid.uuid4().hex[:16]
        la.name, la.date = name, time.strftime("%Y-%m-%d %H:%M")
        _put(la, entries)
    except BaseException:
        arm.mfb_layers.remove(len(arm.mfb_layers) - 1)      # no layer without what it adds
        raise
    arm.mfb_layer_index = len(arm.mfb_layers) - 1
    return la


def record(arm, before, after, applied, propagated=()) -> None:
    """Add the layer of an expression edit (expression_ui._apply_and_commit, once the working copy is written):
    named after the expressions `applied`, holding their channels' change and that of the correctives propagation
    changed."""
    graph = X.expression_graph(after)
    add_layer(arm, _name(graph, applied), capture(before, after, [*applied, *propagated]))


def _put(la, entries: list[dict]) -> None:
    text = bpy.data.texts.new(DATA_NAME)
    try:
        text.use_fake_user = False              # it goes with the last layer that points at it
        text["entries"] = [{"mesh": e["mesh"], "channel": e["channel"], "i": np.asarray(e["i"], np.int32),
                            "d": np.asarray(e["d"], np.float32)} for e in entries]
    except BaseException:
        bpy.data.texts.remove(text)
        raise
    old, la.data = la.data, text
    _drop(old)


def _drop(text) -> None:
    """Delete a layer's data once no layer points at it (a duplicated armature's may)."""
    if text is not None and text.users == 0:
        bpy.data.texts.remove(text)


def _remove(arm, index: int) -> None:
    """Take a layer out of the list, with its data."""
    text = arm.mfb_layers[index].data
    arm.mfb_layers.remove(index)
    _drop(text)


def entries(la) -> list[dict]:
    out = [{"mesh": str(e["mesh"]), "channel": str(e["channel"]), "i": np.array(e["i"], np.int64),
            "d": np.array(e["d"], np.float32).reshape(-1, 3)} for e in (la.data.get("entries", []) if la.data else [])]
    if any(len(e["i"]) != len(e["d"]) or (e["i"] < 0).any() for e in out):     # numpy would move other vertices
        raise ValueError(f"the data of {la.name} is damaged")
    return out


def _lost(las) -> str:
    """Why these layers can't be used: the data of one was deleted from the file; or ""."""
    names = [la.name for la in las if la.data is None]
    return f"what {', '.join(names)} adds was deleted from this .blend file" if names else ""


# --------------------------------------------------------------------------- change the working DNA


def _sum(parts) -> tuple[dict[tuple[str, str], tuple[np.ndarray, np.ndarray]], int]:
    """{(mesh, channel): (vertex indices, deltas)} of factor x each layer's entries, summed; and how many keys."""
    acc: dict[tuple[str, str], tuple[list, list]] = {}
    for la, factor in parts:
        if abs(factor) < 1e-9:
            continue
        for e in entries(la):
            idx, ds = acc.setdefault((e["mesh"], e["channel"]), ([], []))
            idx.append(e["i"])
            ds.append(e["d"] * np.float32(factor))
    out = {}
    for key, (idx, ds) in acc.items():
        verts, where = np.unique(np.concatenate(idx), return_inverse=True)
        total = np.zeros((len(verts), 3), np.float32)
        np.add.at(total, where, np.concatenate(ds))
        out[key] = (verts, total)
    return out, len(out)


def _add_joints(dna, control: int, idx, d) -> bool:
    """Add the points `d` (`idx`: 3 per joint, see JOINTS) to what a control does to the joints. False when they
    aren't this DNA's."""
    if len(idx) and idx.max() >= 3 * len(dna.definition.joint_names):
        return False
    column = {j: v.copy() for j, v in E.joint_column(dna, control).items()}
    for i, v in zip(idx, d):
        j, k = divmod(int(i), 3)
        column.setdefault(j, np.zeros(E.ATTRS, np.float32))[3 * k:3 * k + 3] += v
    E.set_joint_column(dna, control, column)
    return True


def add_to_dna(dna, parts) -> tuple[dict[int, set[int]], int]:
    """Add factor x each (layer, factor) of `parts` to the expressions' blend shapes of `dna`, and to the joints they
    move. Returns {mesh index: channels changed} (-1: the controls whose joints changed), and how many parts didn't fit (their mesh or channel is gone, or the mesh has fewer
    vertices)."""
    summed, _n = _sum(parts)
    meshes = {n: k for k, n in enumerate(dna.definition.mesh_names)}
    channels = {n: k for k, n in enumerate(dna.definition.blend_shape_channel_names)}
    changed: dict[int, set[int]] = {}
    missed = 0
    controls = _controls(dna) if any(m == JOINTS for m, _c in summed) else {}
    for (mname, cname), (idx, d) in summed.items():
        if mname == JOINTS:
            if cname in controls and _add_joints(dna, controls[cname], idx, d):
                changed.setdefault(-1, set()).add(controls[cname])
            else:
                missed += 1
            continue
        mi, ch = meshes.get(mname), channels.get(cname)
        if mi is None or ch is None or (len(idx) and idx.max() >= len(dna.meshes[mi].positions)):
            missed += 1
            continue
        dense = X.target_delta(dna, mi, ch)
        np.add.at(dense, idx, d)
        # all of it is kept, not only what is over set_target_delta's own 1e-5: a layer faded, in one step or many,
        # then put back at its strength, gives back the small moves too
        X.set_target_delta(dna, mi, ch, dense, eps=0.0)
        changed.setdefault(mi, set()).add(ch)
    return changed, missed


def change(op, context, arm, parts, message: str) -> tuple[int, str]:
    """Add factor x each (layer, factor) to the head's working DNA, show it on the head's shape keys and the live rig,
    and write the working copy (one commit). All or nothing: if anything fails before the working copy is written, the
    working DNA and the shape keys are given back, and the error raised. Returns how many parts didn't fit, and what
    failed once it was written ("" when nothing did): the face has the change then, and so must the list."""
    from . import expression_ui as XU
    import copy
    why = _lost([la for la, _factor in parts])
    if why:
        raise XU._Refused(why)
    dna, head, bare = XU._dna(arm), None, set()
    if XU._head_meshes(arm):                        # without one, only the DNA has the shapes
        head, _mi, why = XU._target_head(arm, bare=bare, joints=False)
        if head is None:
            raise XU._Refused(why)
    backup, journal = copy.deepcopy(dna), XU._KeyJournal(head) if head is not None else None
    saved, failed = pose_ui.commits, ""
    try:
        changed, missed = add_to_dna(dna, parts)
        if not changed:
            return missed, ""
        if head is not None:
            mi = int(head["mfb_mesh_index"])
            space, basis = XU._space(arm, dna), XU._basis_coords(head)
            names = dna.definition.blend_shape_channel_names
            for ch in sorted(changed.get(mi, ())):
                XU._update_shape_key(head, names[ch], basis, XU._to_blender(space, X.target_delta(dna, mi, ch)), ch,
                                     journal)
        rig.forget(arm, "head")
        context.scene.mfb_expr.armature = arm
        XU.ex_commit(context, message)
    except BaseException as exc:
        if pose_ui.commits == saved:
            XU._undo([lambda: pose_ui.replace_dna(arm, "head", backup),
                      journal and journal.restore,
                      lambda: rig.forget(arm, "head")])
            raise
        failed = repr(exc)                          # the working copy has the change: keep it everywhere
    XU._warn_unchecked(op, bare)
    return missed, failed


def _tell(op, context, done: str, missed: int, failed: str, warn: bool = False) -> None:
    """Say what a change did, in the editor and in the status bar."""
    text = done + _missed_note(missed)
    if failed:
        text += f". It was saved to the working copy, then this failed: {failed}"
    context.scene.mfb_expr.status = text
    op.report({"ERROR"} if failed else {"WARNING"} if missed or warn else {"INFO"}, text)


def _missed_note(missed: int) -> str:
    return (f"; {missed} part{'s' if missed != 1 else ''} no longer fit the head (its shape or mesh is gone) and "
            f"{'were' if missed != 1 else 'was'} left out") if missed else ""


# --------------------------------------------------------------------------- operators


def _arm(context):
    from . import expression_ui as XU
    return XU._arm(context)


def _active(arm):
    i = arm.mfb_layer_index
    return arm.mfb_layers[i] if 0 <= i < len(arm.mfb_layers) else None


class _LayerOp(bpy.types.Operator):
    bl_options = {"REGISTER", "UNDO"}

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        rig.refuse_baked(cls, _arm, ("mfb.layers_revert",))     # as the Expression Editor's; Revert only sets the list

    @classmethod
    def poll(cls, context):
        arm = _arm(context)
        return arm is not None and len(arm.mfb_layers) > 0


class MFB_OT_layers_apply(_LayerOp):
    """Change the face to the layers as the list has them: on or off, at their strength. One undo step"""
    bl_idname = "mfb.layers_apply"
    bl_label = "Apply Layers"

    @classmethod
    def poll(cls, context):
        arm = _arm(context)
        return arm is not None and bool(pending(arm))

    def execute(self, context):
        arm = _arm(context)
        todo = pending(arm)
        parts = [(la, la.wanted - la.applied) for la in todo]
        done = f"Applied {len(todo)} edit layer{'s' if len(todo) != 1 else ''}"
        try:
            missed, failed = change(self, context, arm, parts, done)
        except Exception as exc:
            self.report({"ERROR"}, f"The layers couldn't be applied, nothing changed: {exc}")
            return {"CANCELLED"}
        for la in todo:
            la.applied_use, la.applied_strength = la.use, la.strength
        _tell(self, context, done, missed, failed)
        return {"FINISHED"}


class MFB_OT_layers_revert(_LayerOp):
    """Put the list back as the face has it: undo the ticks and strengths not applied yet"""
    bl_idname = "mfb.layers_revert"
    bl_label = "Revert"

    @classmethod
    def poll(cls, context):
        arm = _arm(context)
        return arm is not None and bool(pending(arm))

    def execute(self, context):
        for la in pending(_arm(context)):
            la.use, la.strength = la.applied_use, la.applied_strength
        return {"FINISHED"}


class MFB_OT_layers_delete(_LayerOp):
    """Remove the selected layer: what it adds to the face is taken out, and the layer leaves the list"""
    bl_idname = "mfb.layers_delete"
    bl_label = "Remove Layer"

    def execute(self, context):
        arm = _arm(context)
        la = _active(arm)
        if la is None:
            self.report({"ERROR"}, "Select a layer in the list")
            return {"CANCELLED"}
        done, name, missed, failed = f"Removed edit layer {la.name}", la.name, 0, ""
        in_face = abs(la.applied) > 1e-9
        lost = in_face and la.data is None
        if lost:                                    # it can't be taken out: the layer only leaves the list
            done += f": the face keeps its shape, as {_lost([la])}"
        elif in_face:
            try:
                missed, failed = change(self, context, arm, [(la, -la.applied)], done)
            except Exception as exc:
                self.report({"ERROR"}, f"{name} couldn't be removed, nothing changed: {exc}")
                return {"CANCELLED"}
        _remove(arm, arm.mfb_layer_index)
        arm.mfb_layer_index = min(arm.mfb_layer_index, len(arm.mfb_layers) - 1)
        _tell(self, context, done, missed, failed, warn=lost)
        return {"FINISHED"}


class MFB_OT_layers_merge(_LayerOp):
    """Merge the selected layer with the one below it into one layer, as the face has them now (the face doesn't
    change)"""
    bl_idname = "mfb.layers_merge"
    bl_label = "Merge Down"

    @classmethod
    def poll(cls, context):
        arm = _arm(context)
        return arm is not None and 0 <= arm.mfb_layer_index < len(arm.mfb_layers) - 1

    def execute(self, context):
        arm = _arm(context)
        i = arm.mfb_layer_index
        a, b = arm.mfb_layers[i], arm.mfb_layers[i + 1]
        if a.pending or b.pending:
            self.report({"ERROR"}, f"{a.name if a.pending else b.name} has changes not applied: click Apply Layers "
                                   f"or Revert first")
            return {"CANCELLED"}
        none = [la.name for la in (a, b) if abs(la.applied) < 1e-9]
        them = "them" if len(none) > 1 else "it"
        why = _lost([a, b]) or (f"{' and '.join(none)} {'are' if len(none) > 1 else 'is'} off or at strength 0, and "
                                f"merging would lose {them}: switch {them} on, with a strength above 0, and click "
                                f"Apply Layers first" if none else "")
        if why:
            self.report({"ERROR"}, f"Can't merge: {why}")
            return {"CANCELLED"}
        summed, _n = _sum([(a, a.applied), (b, b.applied)])
        merged = [{"mesh": m, "channel": c, "i": idx, "d": d.ravel()} for (m, c), (idx, d) in summed.items()
                  if len(idx)]
        name = f"{a.name} + {b.name}"
        made_of = json.dumps({_uid(a): a.applied, _uid(b): b.applied})
        _put(a, merged)
        a.uid, a.made_of = uuid.uuid4().hex[:16], made_of
        a.name, a.date = name, max(a.date, b.date)
        a.use = a.applied_use = True
        a.strength = a.applied_strength = 1.0
        _remove(arm, i + 1)
        context.scene.mfb_expr.status = f"Merged into {name}"
        return {"FINISHED"}


class MFB_UL_edit_layers(bpy.types.UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        row = layout.row(align=True)
        row.prop(item, "use", text="")
        row.prop(item, "name", text="", emboss=False, icon="ERROR" if item.pending else "MOD_SMOOTH")
        sub = row.row(align=True)
        sub.active = item.use
        sub.prop(item, "strength", text="", slider=True)
        row.label(text=item.date[5:] if item.date else "")


def draw(layout, context) -> None:
    """The Edit Layers box of the Expression Editor."""
    arm = _arm(context)
    if arm is None:
        return
    box = layout.box()
    box.label(text="Edit Layers", icon="RENDERLAYERS")
    if not arm.mfb_layers:
        box.label(text="Each Apply Sculpt, Apply From Mesh, Mirror or Apply Collection adds a layer", icon="INFO")
        return
    row = box.row()
    row.template_list("MFB_UL_edit_layers", "", arm, "mfb_layers", arm, "mfb_layer_index", rows=4)
    col = row.column(align=True)
    col.operator("mfb.layers_merge", text="", icon="TRIA_DOWN_BAR")
    col.operator("mfb.layers_delete", text="", icon="X")
    waiting = len(pending(arm))
    if waiting:
        box.label(text=f"{waiting} change{'s' if waiting != 1 else ''} not applied: the face, the working copy "
                       f"and Export to Unreal have the layers as last applied", icon="ERROR")
    row = box.row(align=True)
    row.scale_y = 1.2 if waiting else 1.0
    row.operator("mfb.layers_apply", icon="CHECKMARK")
    row.operator("mfb.layers_revert", icon="LOOP_BACK")


def export_warning(arm) -> str:
    """Export to Unreal: a warning when the character's layers have changes not applied, else ""."""
    waiting = pending(arm) if arm is not None and hasattr(arm, "mfb_layers") else []
    if not waiting:
        return ""
    names = ", ".join(la.name for la in waiting[:3]) + (" ..." if len(waiting) > 3 else "")
    return (f"Edit Layers of {arm.name} have changes not applied ({names}): the export has them as last applied. "
            f"Click Apply Layers in the Expression Editor, then export again")


CLASSES = (MFB_EditLayer, MFB_OT_layers_apply, MFB_OT_layers_revert, MFB_OT_layers_delete, MFB_OT_layers_merge,
           MFB_UL_edit_layers)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Object.mfb_layers = CollectionProperty(type=MFB_EditLayer)
    bpy.types.Object.mfb_layer_index = IntProperty(default=-1)


def unregister():
    del bpy.types.Object.mfb_layer_index
    del bpy.types.Object.mfb_layers
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
