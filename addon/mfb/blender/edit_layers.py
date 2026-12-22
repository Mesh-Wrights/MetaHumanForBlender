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

import copy
import hashlib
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
KEPT = ("name", "date", "use", "strength", "applied_use", "applied_strength", "made_of")     # DNA History saves these
SAME = 1e-4         # DNA units: two DNAs whose shapes are this near hold the same edit
DATA_NAME = ".mfb_layer"        # the Text datablocks' name: the dot keeps them out of Blender's menus


def _effect(use: bool, strength: float) -> float:
    return float(strength) if use else 0.0


class MFB_EditLayer(bpy.types.PropertyGroup):
    """One expression edit. Its data (data["entries"]: [{mesh, channel, i, d}]) is what it added, at strength 1. The
    layers of a duplicated armature share it: it is replaced, never changed in place. uid names the layer in the
    versions of DNA History; made_of is what a merged layer was made of, and what that was ({uid: how much}, JSON)."""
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
    """A layer's uid. One made by an older add-on gets it from what it adds, so that it is the same one again after an
    undo took it away."""
    if not la.uid:
        digest = hashlib.sha256(la.date.encode())
        for e in (la.data.get("entries", []) if la.data else []):
            digest.update(np.array(e["i"], np.int64).tobytes() + np.array(e["d"], np.float32).tobytes())
        la.uid = digest.hexdigest()[:16] if la.data else uuid.uuid4().hex[:16]
    return la.uid


def _parts(made_of: str) -> dict[str, float]:
    return json.loads(made_of) if made_of else {}


def saved(arm) -> list[dict]:
    """The list as DNA History saves it with a version: each layer's settings and what it adds ("entries", None when
    that was deleted from the file or is damaged)."""
    out = []
    for la in arm.mfb_layers:
        try:
            add = entries(la) if la.data is not None else None
        except ValueError:
            add = None
        out.append({"uid": _uid(la), **{k: getattr(la, k) for k in KEPT}, "entries": add})
    return out


def _items(arm) -> list[dict]:
    """The list as _fill takes it: each layer's settings and its data."""
    return [{"uid": _uid(la), **{k: getattr(la, k) for k in KEPT}, "data": la.data} for la in arm.mfb_layers]


def _fill(arm, items) -> list:
    """Make the list `items`: each a layer's settings with its "data", or the "entries" to make that from. Returns the
    data the list had."""
    had = [la.data for la in arm.mfb_layers if la.data is not None]
    arm.mfb_layers.clear()
    for item in items:
        la = arm.mfb_layers.add()
        la.uid = item["uid"]
        for k in KEPT:
            setattr(la, k, item[k])
        if item.get("data") is not None:
            la.data = item["data"]
        elif item.get("entries") is not None:
            _put(la, item["entries"])
    return had


def drop(texts) -> None:
    """Delete the data of layers that left the list, if no other list has it."""
    for text in set(texts):
        _drop(text)


def _count(n: int) -> str:
    return f"{n} edit layer{'s' if n != 1 else ''}"


def restore(arm, journal, version: list[dict] | None, when: str, now, then) -> tuple[list, str]:
    """DNA History puts a version back, saved at `when` ("YYYY-MM-DD HH:MM:SS"): give the list the layers it had then
    (`version`, as saved() made it), each as it was. A layer made since stays in the list, switched off: the DNA
    doesn't hold it, and Apply Layers puts it back. `version` None: not known (a version of an older add-on), so the
    DNA is asked: `now()`, the working DNA until now, and `then`, the version's. `journal.add` takes what undoes it.
    Returns (the data the list had, for drop() once all has gone through, a note for the status line)."""
    items = _items(arm)
    if not items and not version:
        return [], ""
    active = items[arm.mfb_layer_index]["uid"] if 0 <= arm.mfb_layer_index < len(items) else ""
    if version is None:
        new, off, gone = _as_dna(arm, items, when, now(), then)
        notes = [f"{_count(gone)} it may hold in part left the list, the face keeps what they add"] if gone else []
    else:
        new, off = _as_saved(arm, items, version)
        back = len({v["uid"] for v in version} - {i["uid"] for i in items})
        notes = [f"{_count(back)} {'are' if back != 1 else 'is'} back"] if back else []
    if off:
        notes.insert(0, f"{_count(off)} it doesn't have {'are' if off != 1 else 'is'} off now")
    index = arm.mfb_layer_index

    def undo():
        drop(_fill(arm, items))
        arm.mfb_layer_index = index
    journal.add(undo)
    had = _fill(arm, new)
    arm.mfb_layer_index = next((k for k, i in enumerate(new) if i["uid"] == active), min(max(index, 0), len(new) - 1))
    return had, "; ".join(notes)


def _as_saved(arm, items, version) -> tuple[list[dict], int]:
    """(the version's list, then the layers made since, off; how many of those the face loses)."""
    have = {i["uid"]: i for i in items}
    new = [{**v, "name": have[v["uid"]]["name"], "data": have[v["uid"]]["data"]} if v["uid"] in have else v
           for v in version]
    then = {v["uid"]: v for v in version if v["entries"] is not None}
    inside = {uid for v in version if v["entries"] is not None for uid in _parts(v["made_of"])}
    off = 0
    for la, item in zip(arm.mfb_layers, items):
        if any(item["uid"] == v["uid"] for v in version) or item["uid"] in inside:      # there, or part of one there
            continue
        parts = _parts(item["made_of"])
        shared = [then[uid] for uid in parts if uid in then]
        if shared and la.data is not None:      # merged since, from layers that are back: only what else it adds is new
            left = _without(la, [(v["entries"], parts[v["uid"]]) for v in shared])
            if not left:
                continue
            known = {uid for v in shared for uid in (v["uid"], *_parts(v["made_of"]))}
            item = {**item, "uid": uuid.uuid4().hex[:16], "data": None, "entries": left,
                    "name": f"{item['name']} without {', '.join(v['name'] for v in shared)}",
                    "made_of": json.dumps({uid: x for uid, x in parts.items() if uid not in known})}
        off += abs(la.applied) > 1e-9
        new.append({**item, "use": False, "applied_use": False})
    return new, off


def _without(la, taken) -> list[dict]:
    """What a merged layer adds besides factor x the entries of each (entries, factor) of `taken`."""
    summed, _low = _sum([(entries(la), 1.0), *((e, -factor) for e, factor in taken)])
    out = []
    for (mesh, channel), (idx, d) in summed.items():
        keep = np.abs(d).max(axis=1) > 1e-5                 # less is the rounding of the merge
        if keep.any():
            out.append({"mesh": mesh, "channel": channel, "i": idx[keep], "d": d[keep]})
    return out


def _as_dna(arm, items, when: str, now, then) -> tuple[list[dict], int, int]:
    """The list for a version saved without one: a layer from after it is off. One from before (or the same minute)
    stays as it is when the version's DNA `then` has, where it adds something, what the working DNA `now` has without
    the layers from after it. Else how much of it `then` holds can't be told, so it leaves the list: taking it out
    later would take out the wrong amount. Returns (the list, how many the face loses, how many left)."""
    minute = when[:16]
    since = [la for la in arm.mfb_layers if la.date >= minute]
    if len(since) < len(items) or any(la.date == minute for la in since):
        now = copy.deepcopy(now)
        add_to_dna(now, [(la, -la.applied) for la in since if la.data is not None])
    new, off, gone = [], 0, 0
    for la, item in zip(arm.mfb_layers, items):
        after = la.date >= minute
        if la.date <= minute and not _same_there(now, then, la):
            gone += 1
            continue
        off += after and abs(la.applied) > 1e-9
        new.append({**item, "use": False, "applied_use": False} if after else item)
    return new, off, gone


def _same_there(a, b, la) -> bool:
    """Whether two DNAs have the same shapes and joint movement in all a layer adds to."""
    if la.data is None:
        return False
    try:
        found = entries(la)
    except ValueError:
        return False

    def points(dna, controls, e):
        if e["mesh"] == JOINTS:
            c = controls.get(e["channel"])
            out = np.zeros((len(dna.definition.joint_names), E.ATTRS), np.float32)
            for j, v in (E.joint_column(dna, c) if c is not None else {}).items():
                out[j] = v
            out = out.reshape(-1, 3)
        else:
            names, meshes = dna.definition.blend_shape_channel_names, dna.definition.mesh_names
            if e["mesh"] not in meshes:
                return None
            ch = names.index(e["channel"]) if e["channel"] in names else -1     # a shape not made yet: zeros
            out = X.target_delta(dna, meshes.index(e["mesh"]), ch)
        return out[e["i"]] if e["i"].max(initial=-1) < len(out) else None
    ca, cb = _controls(a), _controls(b)
    for e in found:
        pa, pb = points(a, ca, e), points(b, cb, e)
        if pa is None or pb is None or np.abs(pa - pb).max(initial=0.0) > SAME:
            return False
    return True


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
        old = E.joint_column(before, was[graph[c].name]) if graph[c].name in was else {}
        change_ = X.joint_change(old, E.joint_column(after, c))
        if not change_:
            continue
        delta = np.array(list(change_.values()), np.float32).reshape(-1, 3)
        at = (np.array(list(change_))[:, None] * 3 + np.arange(3)).ravel()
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
                            "d": np.asarray(e["d"], np.float32).ravel()} for e in entries]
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


def _sum(parts) -> tuple[dict[tuple[str, str], tuple[np.ndarray, np.ndarray]], set[tuple[str, str]]]:
    """({(mesh, channel): (vertex indices, deltas)} of factor x the entries of each (entries, factor), summed; the
    keys something is taken out of: a factor below 0)."""
    acc: dict[tuple[str, str], tuple[list, list]] = {}
    lower = set()
    for found, factor in parts:
        if abs(factor) < 1e-9:
            continue
        for e in found:
            key = (e["mesh"], e["channel"])
            idx, ds = acc.setdefault(key, ([], []))
            idx.append(np.asarray(e["i"], np.int64))
            ds.append(np.asarray(e["d"], np.float32).reshape(-1, 3) * np.float32(factor))
            if factor < 0:
                lower.add(key)
    out = {}
    for key, (idx, ds) in acc.items():
        verts, where = np.unique(np.concatenate(idx), return_inverse=True)
        total = np.zeros((len(verts), 3), np.float32)
        np.add.at(total, where, np.concatenate(ds))
        out[key] = (verts, total)
    return out, lower


def _add_joints(dna, control: int, idx, d) -> bool:
    """Add the points `d` (`idx`: 3 per joint, see JOINTS) to what a control does to the joints. False when they
    aren't this DNA's."""
    if len(idx) and idx.max() >= 3 * len(dna.definition.joint_names):
        return False
    delta: dict[int, np.ndarray] = {}
    for i, v in zip(idx, d):
        j, k = divmod(int(i), 3)
        delta.setdefault(j, np.zeros(E.ATTRS, np.float32))[3 * k:3 * k + 3] = v
    X.add_joint_columns(dna, delta, {control: 1.0})
    return True


def add_to_dna(dna, parts) -> tuple[dict[int, set[int]], int]:
    """Add factor x each (layer, factor) of `parts` to the expressions' blend shapes of `dna`, and to the joints they
    move. An expression without a shape (one Restore took back from before its first sculpt) gets one again. Returns
    {mesh index: channels changed} (-1: the controls whose joints changed), and how many parts didn't fit (their mesh
    or channel is gone, or the mesh has fewer vertices)."""
    summed, lower = _sum([(entries(la), factor) for la, factor in parts if abs(factor) >= 1e-9])
    meshes = {n: k for k, n in enumerate(dna.definition.mesh_names)}
    channels = {n: k for k, n in enumerate(dna.definition.blend_shape_channel_names)}
    changed: dict[int, set[int]] = {}
    missed = 0
    controls = _controls(dna) if any(m == JOINTS or c not in channels for m, c in summed) else {}
    for (mname, cname), (idx, d) in summed.items():
        if mname == JOINTS:
            if cname in controls and _add_joints(dna, controls[cname], idx, d):
                changed.setdefault(-1, set()).add(controls[cname])
            else:
                missed += 1
            continue
        mi, ch = meshes.get(mname), channels.get(cname)
        if (ch is None and mi is not None and cname in controls and (mname, cname) not in lower
                and not X.channels_for(dna, controls[cname])):
            ch = channels[cname] = X.ensure_channel(dna, controls[cname], cname)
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
        summed, _low = _sum([(entries(a), a.applied), (entries(b), b.applied)])
        merged = [{"mesh": m, "channel": c, "i": idx, "d": d.ravel()} for (m, c), (idx, d) in summed.items()
                  if len(idx)]
        name = f"{a.name} + {b.name}"
        made_of = json.dumps({uid: x * la.applied for la in (a, b)
                              for uid, x in {_uid(la): 1.0, **_parts(la.made_of)}.items()})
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
