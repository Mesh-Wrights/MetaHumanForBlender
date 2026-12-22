"""Push Out (Character Assembler > Bind to Body): move the selected garments' vertices that go under the character's
skin back above it, by a gap, and the cloth around with them as one smooth bulge.

The skin, the measurement and what is given back (the frame, every animated value and unkeyed change, the skin's
visibility) are the Penetration Report's (blender/penetration.py); the maths is core/pushout.py. Over a frame range
each vertex under the skin is moved for its deepest frame: one best-effort pass, and what stays under is reported.

Supported garments, checked before anything changes and again at every sampled frame:
- bound: exactly one modifier on in the viewport, an Armature on the chosen rig that deforms through vertex groups
  only (no envelopes, Preserve Volume, multi-modifier or vertex group mask), none of the bones that deform the
  garment having B-Bone segments or Multiply Vertex Group by Envelope;
- unbound: no modifier on in the viewport, and Frame Range off;
and in both cases no shape keys, no animated or driven vertex positions or weights, no driver that reads its mesh, and
a mesh of its own (not shared with other objects, not linked from a library), shown where that skinning (or its
transform) puts it. Any other is left out, by name, and the rest are pushed.

With Crossing Faces on, a face that crosses the skin with all its vertices outside it moves out by its corners, along
its own normal (core/pushout.face_pushes): after each measurement the faces still crossing, as they were measured, ask
their corners free to move for more, up to FACE_ROUNDS times, and the cloth around follows them. A round that leaves
them neither fewer nor less deep is given back, and the rounds end (`_Garment.face_round`); so do they after
FACE_PASSES passes, those that drop pushes included, back to the last round that held. A push never undoes the vertex
pass: one that would leave a vertex lower at a frame than that pass left it (deeper, newly under the skin, or a seed
under the gap it reached), or that would turn a face over, its own corner or one its falloff reaches, is dropped, and
that corner isn't asked again.

The moves are worked out with that skinning, without touching the scene, then written and measured. What guards them
is the check after the write, made once more after the report is written: at every sampled frame the skin and the rigs
must show exactly as they were measured and each garment where its skinning puts it, or everything is given back. What
follows a garment's vertices (an object parented to them, another object's Shrinkwrap) follows the push, as it follows
any edit of the mesh.
"""
from __future__ import annotations

import re
import traceback

import bpy
import numpy as np
from bpy.props import BoolProperty, FloatProperty, IntProperty, StringProperty

from . import meshio as MIO
from ..core import penetration as P
from ..core import pushout as U
from . import bind
from . import penetration as PB

MODEL_MM = 0.01            # a garment must show within this of where linear skinning (or its transform) puts it,
MODEL_ULPS = 8             # or within this many float32 steps of the largest coordinate or offset involved
KEEP_BUILT = 32            # the skin stays ready to measure against at this many frames (some 35 MB each); at the
                           # others it is made again, from the points read, each time they are measured (0.15 s)
SHELLS = {"SOLIDIFY": "Solidify", "SUBSURF": "Subdivision", "MULTIRES": "Multires"}    # they show more than the mesh
# An animated path that can be a vertex's position or weight (an attribute named otherwise isn't one)
_VERTEX = re.compile(r'vertices\[|attributes(\.active\.|\[\d|\["position"\])')


class Refused(PB.Refused):
    """Why Push Out can't run, or leaves a garment out; nothing is changed there."""


def _animated_paths(me) -> list[str]:
    """The data paths an F-curve (action, NLA strips) or a driver writes on a mesh."""
    ad = me.animation_data
    if ad is None:
        return []
    actions = [(ad.action, getattr(ad, "action_slot", None))] if ad.action else []
    actions += [(st.action, getattr(st, "action_slot", None)) for t in ad.nla_tracks for st in PB._strips(t.strips)
                if st.action]
    return [d.data_path for d in ad.drivers] + [fc.data_path for a, slot in actions for fc in PB._fcurves(a, slot)]


def _drivers():
    """(the ID holding it, its F-curve) of every driver on in the file, those of embedded node trees (a material's, a
    world's...) included."""
    for prop in bpy.data.bl_rna.properties:
        for idb in getattr(bpy.data, prop.identifier, ()) if prop.type == "COLLECTION" else ():
            for owner in (idb, getattr(idb, "node_tree", None)) if isinstance(idb, bpy.types.ID) else ():
                ad = getattr(owner, "animation_data", None)
                for fc in ad.drivers if ad is not None else ():
                    if not fc.mute:
                        yield idb, fc


def _mesh_readers(obj) -> list[str]:
    """The drivers with a variable on a garment's mesh, or on its object's mesh, bound box, dimensions or original
    (another way to them); one that reads the object's transform or visibility is fine. They are
    refused up front: Blender doesn't always evaluate them again when the mesh is written, so the check after the
    write can't vouch for what they drive."""
    shape = ("data", "bound_box", "dimensions", "original")

    def reads(t) -> bool:
        return t.id == obj.data or t.id == obj and t.data_path.startswith(shape)
    return list(dict.fromkeys(f"a driver on {idb.name} ({fc.data_path})" for idb, fc in _drivers()
                              if any(reads(t) for v in fc.driver.variables for t in v.targets)))


def _invertible(m) -> bool:
    """Whether a 4x4 matrix's linear part can be inverted (however small its scale)."""
    lin = np.asarray(m, np.float64)[:3, :3]
    if np.linalg.svd(lin, compute_uv=False)[-1] <= 0.0:
        return False
    try:
        return bool(np.isfinite(np.linalg.inv(lin)).all())
    except np.linalg.LinAlgError:
        return False


def _read_weights(obj):
    """(groups (V, K) vertex group indices, -1 for none; weights (V, K)) of a mesh object, as they are now."""
    rows = [[(g.group, g.weight) for g in v.groups] for v in obj.data.vertices]
    k = max([len(r) for r in rows] + [1])
    groups = np.full((len(rows), k), -1, np.int64)
    weights = np.zeros((len(rows), k))
    for i, r in enumerate(rows):
        if r:
            groups[i, :len(r)], weights[i, :len(r)] = zip(*r)
    return groups, weights


class _Garment:
    """One garment: its mesh's points and edges, its vertex group weights, its protected vertices, and per sampled
    frame what was measured and the matrices its deformation uses."""

    def __init__(self, obj, protect: str, tool: str = "Push Out"):
        self.tool = tool                                         # what the messages call the push
        why = PB.write_refusal(obj)
        if why:
            raise Refused(f"{why}: {tool} can't write it")
        me = obj.data
        if me.shape_keys is not None:
            raise Refused(f"{obj.name} has shape keys: {tool} supports meshes without them (apply or remove them "
                          "first)")
        reads = _mesh_readers(obj)
        if reads:
            raise Refused(f"{obj.name}'s mesh is read by {', '.join(reads[:3])}: what reads it would change as {tool} "
                          "moves the vertices")
        if any(_VERTEX.match(p) for p in _animated_paths(me)):
            raise Refused(f"{obj.name}'s vertex positions or weights are animated or driven: {tool} supports meshes "
                          "that only the rig moves")
        self.obj, self.name = obj, obj.name
        n = len(me.vertices)
        self.co = MIO.positions(me, np.float64)
        self.edges = MIO.edges(me)
        self.push, self.push_frame = np.zeros((n, 3)), np.full(n, -1, np.int64)  # what crossing faces ask
        self.refused = np.zeros(n, bool)                         # those whose push was dropped: not asked again
        self.crossing_before: set[int] = set()
        self.groups, self.weights = _read_weights(obj)
        group = obj.vertex_groups.get(protect) if protect else None
        self.unprotected = bool(protect) and group is None       # it has no such group: nothing protected on it
        self.protected = (((self.groups == group.index) & (self.weights > 0.0)).any(1) if group is not None
                          else np.zeros(n, bool))
        self.frames: list[dict] = []
        self.bound = False

    def check(self, arm, head_rigs, use_range: bool, at: str = "") -> None:
        """Refuse a garment that isn't bound to `arm` the way Push Out supports, or unbound over a range."""
        obj = self.obj
        mods = [m for m in obj.modifiers if m.show_viewport]
        if not mods:
            if use_range:
                raise Refused(f"{obj.name} has no Armature modifier on{at}: over a frame range {self.tool} needs a "
                              "garment bound to the rig (Bind to Body); turn Frame Range off to push it as it shows")
            self.bound = False
            return
        if len(mods) > 1 or mods[0].type != "ARMATURE":
            names = ", ".join(f"{m.name} ({m.type.replace('_', ' ').title()})" for m in mods)
            shells = sorted({SHELLS[m.type] for m in mods if m.type in SHELLS})
            more = (f". With {' and '.join(shells)} off, {self.tool} moves the mesh itself: what is rendered around it "
                    "can still go under the skin" if shells else "")
            raise Refused(f"{obj.name} has {names} on in the viewport{at}: {self.tool} supports one Armature modifier "
                          f"on the rig and no other (turn the others off in the viewport, or apply them){more}")
        m = mods[0]
        if m.object != arm:
            if m.object is not None and m.object in head_rigs:
                raise Refused(f"{obj.name} is bound to the head rig {m.object.name} (separate skeletons): {self.tool} "
                              f"supports garments bound to the body rig {arm.name} only")
            raise Refused(f"{obj.name}'s Armature modifier deforms it by "
                          f"{m.object.name if m.object else 'no object'}, not {arm.name}")
        why = [label for on, label in ((m.use_deform_preserve_volume, "Preserve Volume"),
                                       (m.use_bone_envelopes, "Bone Envelopes"),
                                       (not m.use_vertex_groups, "Vertex Groups off"),
                                       (m.use_multi_modifier, "Multi Modifier"),
                                       (bool(m.vertex_group), f"vertex group {m.vertex_group}")) if on]
        if why:
            raise Refused(f"{obj.name}'s Armature modifier uses {', '.join(why)}{at}: {self.tool} supports plain "
                          "linear skinning by vertex groups")
        self.bound = True

    def bones(self, arm_ev, at: str = ""):
        """(bones (V, K): each weight's bone as an index into mats, -1 for none; mats (N, 4, 4): the deforming bones'
        pose x inverse rest matrices in armature space; the largest coordinate of those bones' rest and pose
        matrices). Refuses a bone with B-Bone segments or Multiply Vertex Group by Envelope that weighs a vertex."""
        used = set(self.groups[(self.groups >= 0) & (self.weights > 0.0)].tolist())
        vgs = self.obj.vertex_groups
        index = np.full(len(vgs) + 1, -1, np.int64)
        mats, odd, size = [], [], 0.0
        for gi in range(len(vgs)):
            name = vgs[gi].name
            pb, bone = arm_ev.pose.bones.get(name), arm_ev.data.bones.get(name)
            if pb is None or bone is None or not bone.use_deform:
                continue
            if gi in used and (bone.bbone_segments > 1 or bone.use_envelope_multiply):
                odd.append(name)
            index[gi] = len(mats)
            pose, rest = np.array(pb.matrix, np.float64), np.array(bone.matrix_local, np.float64)
            mats.append(pose @ np.linalg.inv(rest))
            size = max(size, float(np.abs(pose[:3, 3]).max()), float(np.abs(rest[:3, 3]).max()))
        if odd:
            raise Refused(f"{self.name} is deformed by bones with B-Bone segments or Multiply Vertex Group by "
                          f"Envelope{at} ({', '.join(odd[:5])}): {self.tool} supports plain linear skinning")
        return np.where(self.groups >= 0, index[self.groups], -1), np.array(mats).reshape(-1, 4, 4), size

    def capture(self, context, arm, surface, at: str = "", crossing: bool = False) -> None:
        """Measure the garment as it shows now and keep what its deformation uses, checking that linear skinning
        (or its transform alone, unbound) puts its vertices where they show. With `crossing`, also count the faces
        that cross the skin with no vertex under it."""
        dg = context.evaluated_depsgraph_get()
        co, tris, polys = PB.evaluated(context, self.obj)
        O = np.array(self.obj.evaluated_get(dg).matrix_world, np.float64)
        frame = {"co": co, "O": O, "A": None}
        size = float(np.abs(O[:3, 3]).max())
        if self.bound:
            arm_ev = arm.evaluated_get(dg)
            A = np.array(arm_ev.matrix_world, np.float64)
            if not _invertible(A):
                raise Refused(f"{arm.name} has a scale of zero{at}")
            frame["A"] = A
            frame["bones"], frame["mats"], pivots = self.bones(arm_ev, at)
            size = max(size, float(np.abs(A[:3, 3]).max()), pivots,
                       pivots * float(np.linalg.svd(A[:3, :3], compute_uv=False)[0]))
        frame["size"] = size
        off = self.off(frame, self.co, co, surface.mm)
        if off:
            raise Refused(f"{self.name} doesn't show where its {'skinning' if self.bound else 'transform'} puts it"
                          f"{at} ({off}): something else deforms it, which {self.tool} can't carry back")
        frame["signed"], frame["ambiguous"], normals = surface.signed(co, normals=True)
        frame["normals"] = normals.astype(np.float32)
        if crossing:
            self.crossing_before |= PB.crossing_hits(surface, co, tris, polys, frame["signed"], frame["ambiguous"])
        self.frames.append(frame)

    def off(self, frame, mesh_co, shown, mm: float) -> str:
        """How the points `shown` differ from where a sampled frame's skinning (or transform, unbound) puts the mesh
        coordinates `mesh_co`; empty if they agree within MODEL_MM, or MODEL_ULPS float32 steps of the largest
        coordinate or offset involved."""
        if len(shown) != len(mesh_co):
            return f"{len(shown)} vertices for {len(mesh_co)} in its mesh"
        O = frame["O"]
        if frame["A"] is None:
            at = mesh_co @ O[:3, :3].T + O[:3, 3]
        else:
            at = U.posed(U.blend(frame["bones"], self.weights, frame["mats"]), frame["A"], O, mesh_co)
        off = float(np.linalg.norm(at - shown, axis=1).max(initial=0.0)) * mm
        size = max(frame["size"], float(np.abs(mesh_co).max(initial=0.0)), float(np.abs(shown).max(initial=0.0)))
        tol = max(MODEL_MM, MODEL_ULPS * float(np.finfo(np.float32).eps) * size * mm)
        return "" if off <= tol else f"{off:.3f} mm off"

    def jacobians(self, frame, ids) -> np.ndarray:
        """(N, 3, 3): how a mesh move of the vertices `ids` shows in world space at a sampled frame."""
        if frame["A"] is None:
            return np.repeat(frame["O"][None, :3, :3], len(ids), axis=0)
        return U.jacobians(U.blend(frame["bones"][ids], self.weights[ids], frame["mats"]), frame["A"], frame["O"])

    def solve(self, skin, gap_mm: float, radius: float, mm: float) -> None:
        """Work out the moves, `fixed` vertices left alone."""
        shown = [U.Shown(f["co"], f["signed"], f["ambiguous"], f["normals"],
                         lambda points, fi=fi: skin[fi].signed(points, normals=True),
                         lambda ids, f=f: self.jacobians(f, ids), f["O"]) for fi, f in enumerate(self.frames)]
        pushes = (self.push, self.push_frame) if (self.push_frame >= 0).any() else None
        dropped = np.zeros(len(self.co), bool)
        self.moves = U.solve(self.co, self.edges, shown, self.seed, self.seed_frame, self.fixed, gap_mm, radius, mm,
                             pushes, dropped)
        self.refuse(dropped)
        self.moved = self.moves.any(1)

    def refuse(self, which) -> None:
        """Drop the pushes of those vertices (V,) bool, and ask them no more."""
        self.push[which], self.push_frame[which] = 0.0, -1
        self.refused |= which

    def face_round(self, skin, gap_mm: float, mm: float, ask: bool) -> bool:
        """One face round, after a measurement that holds (nothing in it to give back): the faces crossing the skin
        now, as measured, are weighed against the state kept at the last round. A round that left them neither fewer
        nor less deep (core/pushout.lower) is given back (`give_back`: True, that state is to be written again) and
        the rounds end. Otherwise this state is kept and, if `ask`, the corners are asked for more (`_asks`; True if
        anything was); if not, or if nothing was, the rounds end."""
        if self.faces_done:
            return False
        more, frame_of, score, left = self._asks(skin, gap_mm, mm)
        if self.kept is not None and not U.lower(score, self.kept["score"]):
            self.give_back()
            return True
        self.kept = {"score": score, "left": left, "moves": self.moves.copy(), "push": self.push.copy(),
                     "push_frame": self.push_frame.copy(), "refused": self.refused.copy(), "fixed": self.fixed.copy()}
        self.faces_left = left
        asked = more.any(1)
        if not ask or not asked.any():
            self.faces_done = True
            return False
        self.push[asked] = self.moves[asked] + more[asked]
        self.push_frame[asked] = frame_of[asked]
        return True

    def give_back(self) -> None:
        """Back to the state kept at the last face round, which held: written again without being worked out again
        (`restored`); the rounds end. What was held back since that state is kept for `explain`: what was held
        before has its reasons in that state's."""
        k = self.kept
        self.held_back = (self.refused & ~k["refused"]) | (self.fixed & ~k["fixed"] & ~self.protected & ~self.frozen)
        self.moves, self.push, self.push_frame = k["moves"].copy(), k["push"].copy(), k["push_frame"].copy()
        self.refused, self.fixed, self.faces_left = k["refused"].copy(), k["fixed"].copy(), k["left"]
        self.moved = self.moves.any(1)
        self.faces_done = self.restored = True

    def _asks(self, skin, gap_mm: float, mm: float):
        """What the faces that crossed the skin, at each sampled frame, as last measured, ask of their corners
        (core/pushout.face_pushes): a corner asked takes where it shows now plus that move as its whole move; asked at
        several frames, the longest. A corner that shares its place with a fixed vertex, or with one whose push was
        dropped, isn't free to move. The faces are the triangles of the last measurement at each frame (Blender may
        split a quad or an n-gon another way once it moves). Returns (the mesh moves asked (V, 3), the frame each was
        asked at (V,), how many faces cross and how deep, each counted once over the frames
        (core/pushout.crossing_score), {face: why it can't be pushed: "protected", "edge" (a corner by an open edge of
        the skin), "held" (a corner held back after a move of it took the cloth toward the skin or turned a face over)
        or "edgewise" (it crosses a thin part of the skin edgewise)})."""
        _, place = U.places(self.co)
        n = place.max() + 1 if len(place) else 0

        def at_place(which):
            out = np.zeros(n, bool)
            out[place[which]] = True
            return out[place]

        free = ~at_place(self.fixed | self.refused)
        protected, edge = at_place(self.protected), at_place(self.frozen)
        more, longest, frame_of = np.zeros_like(self.co), np.zeros(len(self.co)), np.zeros(len(self.co), np.int64)
        measured, why = [], {}
        for fi, (tris, of) in enumerate(self.crossing_at):
            if not len(tris):
                continue
            world, left, deep = U.face_pushes(tris, self.shown[fi], free,
                                              lambda points, fi=fi: skin[fi].signed(points, normals=True), gap_mm, mm)
            measured.append((of, deep))
            for k in np.flatnonzero(left):
                c = tris[k]
                reason = ("edgewise" if left[k] == U.LEFT_EDGEWISE else "protected" if protected[c].any() else
                          "edge" if edge[c].any() else "held")
                why.setdefault(int(of[k]), reason)
            ids = np.flatnonzero(world.any(1))
            if not len(ids):
                continue
            d, ok = U.mesh_moves(world[ids], self.jacobians(self.frames[fi], ids), self.frames[fi]["O"])
            ids, d = ids[ok], d[ok]
            length = np.linalg.norm(world[ids], axis=1)
            take = length > longest[ids]
            ids, d, length = ids[take], d[take], length[take]
            more[ids], longest[ids], frame_of[ids] = d, length, fi
        return more, frame_of, U.crossing_score(measured), why

    def explain(self) -> None:
        """Once the face rounds have ended on a state given back: a face that still crosses the skin, with no reason
        from that state, and a corner held back since that state (its push dropped, or fixed after a worse move) is
        said to be held (`faces_left`): pushing it again would meet the same."""
        if self.held_back is None:
            return
        _, place = U.places(self.co)
        held = np.zeros(place.max() + 1 if len(place) else 0, bool)
        held[place[self.held_back]] = True
        for tris, of in self.crossing_at:
            for k in np.flatnonzero(held[place[tris]].any(1)):
                self.faces_left.setdefault(int(of[k]), "held")

    def must_show(self, context, points, at: str = "", report: str = "the Penetration Report") -> None:
        """Refuse unless the garment shows exactly these points, once `report` is written."""
        if not np.array_equal(PB.evaluated(context, self.obj)[0], points):
            raise Refused(f"{self.name} moves{at} as {report} is written: something on it depends on the "
                          f"report, which {self.tool} can't measure")

    def write(self, co) -> None:
        MIO.set_positions(self.obj.data, co)
        self.obj.data.update()


class _Saved:
    """What Push Out gives back if it fails: the garments' vertex positions, the report on the armature, the
    report's colour layers on the garments."""

    def __init__(self, arm, garments):
        self.arm, self.garments = arm, list(garments)
        self.report = PB._plain(arm[PB.PROP_REPORT]) if PB.PROP_REPORT in arm else None
        self.colours = []
        for g in garments:
            attr = P.owned_colours(g.obj.data)
            if attr is not None:
                self.colours.append((g.obj.data, MIO.colours(attr)))

    def restore(self, context) -> None:
        for g in self.garments:
            g.write(g.co)
        self.put_report(context)

    def put_report(self, context) -> None:
        """Give the report and its colours back alone; what follows them follows them back."""
        for me, data in self.colours:
            MIO.set_colours(P.owned_colours(me), data)
            me.update()
        _store(context, self.arm, self.report)


def _refresh(obj, signed, ambiguous) -> None:
    """Refresh the report's colour layer on a garment, if it carries one, in place and with its own Red At; other
    layers are left alone."""
    me = obj.data
    attr = P.owned_colours(me)
    if attr is not None and len(attr.data) == len(signed):
        MIO.set_colours(attr, P.ramp(signed, ambiguous, me.get(P.PROP_RED, P.RED_MM)))
        me.update()


def _vertices(n: int) -> str:
    return f"{n} vert{'ex' if n == 1 else 'ices'}"


def _faces(n: int) -> str:
    return f"{n} face{'' if n == 1 else 's'}"


def _crossing_lines(on: bool, garments) -> tuple[str, str]:
    """What the status bar says of the faces that cross the skin with no vertex under it ("" with Crossing Faces off,
    or if none crossed it before nor once the vertices moved), and the Info log's line on those crossing now ("" if
    none). `on`: Crossing Faces; `garments` lists, for each, (the faces crossing before, those crossing once the
    vertices moved (as the face rounds began), those crossing now, {face: why the last face round couldn't push it}
    (`_Garment._asks`)), polygon numbers."""
    worked = cleared = since = still = others = now = 0
    why = {"protected": 0, "edge": 0, "held": 0, "edgewise": 0}
    for before, start, after, left in garments:
        aimed, after = set(before) | set(start), set(after)
        worked, cleared, since = worked + len(aimed), cleared + len(aimed - after), since + len(aimed - set(before))
        still, others, now = still + len(after & aimed), others + len(after - aimed), now + len(after)
        for face in after:
            if face in left:
                why[left[face]] += 1
    status = ""
    if on and worked:
        status = (f"pushed out {_faces(worked)} crossing the skin" if cleared == worked else
                  f"pushed out {cleared or 'none'} of {_faces(worked)} crossing the skin")
        status += f" ({since} of them once the vertices moved)" if since else ""
        status += ", none crosses it now" if not now else ""
        status += f", {still} still cross{'es' if still == 1 else ''} it" if still else ""
        status += (f", {others} other{'' if others == 1 else 's'} cross{'es' if others == 1 else ''} it now" if others
                   else "")
    if not now:
        return status, ""
    head = f"{'1 garment face crosses' if now == 1 else f'{now} garment faces cross'} the skin with no vertex under it"
    if not on:
        return status, (f"{head}: turn on Crossing Faces to push {'it' if now == 1 else 'them'} out by "
                        f"{'its' if now == 1 else 'their'} corners")
    parts, stuck, w = [], why["protected"] + why["edge"] + why["held"], why["edgewise"]
    who = lambda n: ("it" if n == 1 else "they") if n == now else str(n)     # noqa: E731
    if stuck:
        which = [f"{n} {what}" for n, what in ((why["protected"], "with a protected corner"),
                                               (why["edge"], "with a corner by an open edge of the skin"),
                                               (why["held"], "with a corner held back, as moving it took the cloth "
                                                             "toward the skin or turned a face over")) if n]
        parts.append(f"{who(stuck)} can't be moved out by {'its' if stuck == 1 else 'their'} corners free to move "
                     f"({', '.join(which)})")
    if w:
        parts.append(f"{who(w)} cross{'es' if w == 1 else ''} a thin part of the skin edgewise (an ear, the edge of a "
                     f"finger), which moving {'its' if w == 1 else 'their'} corners can't clear: move "
                     f"{'it' if w == 1 else 'them'} by hand")
    rest = now - stuck - w
    if rest:
        parts.append(f"subdivide {'it' if now == 1 else 'them'} and push again" if rest == now else
                     f"subdivide the other{'' if rest == 1 else 's'} and push again")
    return status, f"{head}: {'; '.join(parts)}"


def _store(context, arm, report) -> None:
    """Write the report on the armature (None: take it off); what reads it follows."""
    if report is None:
        arm.pop(PB.PROP_REPORT, None)
    else:
        arm[PB.PROP_REPORT] = report
    arm.update_tag()
    context.view_layer.update()


def _at(frames, fi: int) -> str:
    return f" at frame {frames[fi]}" if frames else ""


def _pose(context, rigs, skins) -> list:
    """The rigs as they show now (their transform and every bone's pose matrix), and what hides the skin meshes."""
    dg = context.evaluated_depsgraph_get()
    evs = [r.evaluated_get(dg) for r in rigs]
    return [np.array([m for ev in evs for m in (ev.matrix_world, *(pb.matrix for pb in ev.pose.bones))]).tolist(),
            [(o.hide_viewport, o.hide_render) for o in skins]]


class Against:
    """What a push moves the garments out of, and what it writes: by default (Push Out) the character's skin, read as
    a PB.SkinSurface, and the Penetration Report on the rig. Another tool gives its own surface (`surface(context,
    objects, frame)`, shaped like a PB.SkinSurface), and writes its own report once push_out is done (`writes`
    off: push_out then writes no report and no colours). `tool`, `what` and `report` name them in the messages."""

    def __init__(self, tool: str = "Push Out", what: str = "the skin", report: str = "the Penetration Report",
                 surface=None, writes: bool = True):
        self.tool, self.what, self.report, self.writes = tool, what, report, writes
        self.surface = surface or PB.SkinSurface


SKIN = Against()


class _Skin:
    """The skin at each sampled frame, read and built once for every measurement there, with the rigs' pose then.
    Past KEEP_BUILT frames it is built again, from the points read. `against` says what the skin is."""

    def __init__(self, context, kept, rigs, frames, against: Against = SKIN):
        self.context, self.kept, self.rigs, self.frames = context, kept, rigs, frames
        self.against = against
        self.surfaces, self.poses = [], []

    def read(self, fi: int):
        """The skin at sampled frame `fi`, next in order: the scene is taken there (over a range)."""
        frame = None
        if self.frames is not None:
            frame = self.frames[fi]
            self.context.scene.frame_set(frame)
            self.kept.enable_skin(self.context)
        s = self.against.surface(self.context, self.kept.skins, frame)
        if self.surfaces and np.array_equal(s.tris, self.surfaces[0].tris):
            s.tris, s.groups = self.surfaces[0].tris, self.surfaces[0].groups        # held once
        self.surfaces.append(s)
        self.poses.append(_pose(self.context, self.rigs, self.kept.skins))
        return self[fi]

    def __getitem__(self, fi: int):
        if fi >= KEEP_BUILT:
            for s in self.surfaces[KEEP_BUILT:fi] + self.surfaces[fi + 1:]:
                s.forget()
        return self.surfaces[fi]

    def again(self, fi: int):
        """The skin at sampled frame `fi`, the scene being there again. Refuses unless the skin and the rigs show
        exactly as they did."""
        a = self.against
        if (not self.surfaces[fi].same(a.surface(self.context, self.kept.skins))
                or self.poses[fi] != _pose(self.context, self.rigs, self.kept.skins)):
            raise Refused(f"{a.what} or the rig changes{_at(self.frames, fi)} as {a.tool} moves the garments and "
                          f"writes {a.report}: something on it depends on them, which {a.tool} can't measure")
        return self[fi]


def push_out(context, kept, arm, garments, frames, gap_mm: float, falloff_mm: float, faces: bool = False,
             against: Against = SKIN):
    """Measure the garments, move them, measure again, then write the report, with its colours, and check that nothing
    measured follows it. With `faces`, the faces that still cross the skin with their vertices outside it are then
    pushed out by their corners, round after round (`_Garment.face_round`). Returns (the garments pushed, {name: why}
    of those left out, the tally of the last measurement, {name: (signed_mm, ambiguous)} at its worst frame, the
    report). Raises Refused if none can be pushed or if a check after the write fails: the caller gives back the
    frame (`kept`) and the garments. `against`: what the skin is (kept.skins, read as its surface) and whether this
    writes the report and its colours (else the report returned is None)."""
    head_rigs = PB._head_rigs(context, arm)[1:]
    skin = _Skin(context, kept, [arm] + head_rigs, frames, against)
    garments, left = list(garments), {}
    for fi in range(len(frames) if frames else 1):
        surface = skin.read(fi)
        for g in list(garments):
            try:
                g.check(arm, head_rigs, frames is not None, _at(frames, fi))
                g.capture(context, arm, surface, _at(frames, fi), faces)
            except PB.Refused as e:
                left[g.name] = str(e)
                garments.remove(g)
        if not garments:
            raise Refused("; ".join(left.values()))
    mm = PB.mm_per_unit(context)
    by_obj = {g.obj: g for g in garments}
    for g in garments:
        signed = np.stack([f["signed"] for f in g.frames])
        g.seed, g.seed_frame, g.frozen, g.under_before = U.seeds(
            signed, np.stack([f["ambiguous"] for f in g.frames]), g.protected)
        g.fixed, g.lowest_before = g.protected | g.frozen, signed.min(0)

    def seen(obj, fi, co, signed, ambiguous, crossing, tris, polys):
        g = by_obj[obj]
        off = g.off(g.frames[fi], g.co + g.moves, co, mm)
        if off:
            raise Refused(f"{g.name} doesn't show where {against.tool} put it{_at(frames, fi)} ({off}): something "
                          f"that depends on its vertices moves it, which {against.tool} can't carry back")
        g.shown.append(co)
        if faces:                                                # the triangles of the faces crossing, as measured
            on = np.isin(polys, sorted(crossing))
            g.crossing_at.append((tris[on], polys[on]))
            if g.floors is None:                                 # where the vertex pass leaves it, so far
                g.last.append(U.base(signed, ambiguous, g.seed & (g.seed_frame == fi), gap_mm))
            else:                                                # lower than that, or a face turned over since
                g.undone |= U.below(signed, ambiguous, g.floors[fi]) | U.turned(g.start_shown[fi], co, tris)
        before, under = g.frames[fi], P.under(signed, ambiguous)
        if g.moved.any():
            g.largest = max(g.largest, float(np.linalg.norm((co - before["co"])[g.moved], axis=1).max()) * mm)
        g.deeper |= g.seed & g.moved & under & (signed < before["signed"] - P.UNDER_MM)
        reached = np.where(ambiguous, -np.inf, signed)
        here = g.seed & (g.seed_frame == fi)                     # each seed at its own frame
        g.after[here] = reached[here]
        g.lowest = np.minimum(g.lowest, reached)
        g.worse |= g.moved & under & ~g.under_before

    todo, rounds, passes = garments, 0, 0                        # passes: those of the face rounds
    for g in garments:
        g.faces_left, g.floors, g.kept, g.crossing_start, g.held_back = {}, None, None, set(), None
        g.faces_done, g.restored = not faces, False
    wm = context.window_manager
    if faces:
        wm.progress_begin(0, U.FACE_PASSES)                      # the passes of the face rounds, on the cursor
    try:
        while todo:
            for g in todo:
                if g.restored:                                   # a face round given back: written as it was
                    g.restored = False
                else:
                    g.solve(skin, gap_mm, falloff_mm / mm, mm)
            for g in todo:                                       # once all are worked out
                g.write(g.co + g.moves)
            for g in garments:
                n, g.shown, g.crossing_at, g.last = len(g.co), [], [], []
                g.after, g.lowest, g.largest = np.full(n, -np.inf), np.full(n, np.inf), 0.0
                g.deeper, g.worse, g.undone = np.zeros(n, bool), np.zeros(n, bool), np.zeros(n, bool)
            tally, at_worst, _ = PB.measure(context, kept, kept.skins, list(by_obj), frames, True, seen, skin.again)
            undone = []
            for g in garments:                                   # what `solve` promises, held to what is measured:
                g.worse |= g.moved & g.seed & ~(g.lowest > g.lowest_before)  # far from the origin, rounding can tell
                if g.undone.any():                               # a push never undoes the vertex pass
                    bad = U.undone([f["co"] for f in g.frames], g.undone, g.push_frame, falloff_mm / mm)
                    if bad.any():
                        g.refuse(bad)
                        g.worse &= ~g.undone                     # back where the vertex pass put them, not at rest
                        undone.append(g)
                g.fixed |= g.worse
            todo = [g for g in garments if g.worse.any() or g in undone]
            if rounds:                                           # a pass of the face rounds
                passes += 1
                wm.progress_update(min(passes, U.FACE_PASSES))
                if passes >= U.FACE_PASSES:                      # enough: back to the last round that held
                    for g in todo:
                        if not g.faces_done:
                            g.give_back()
            if not todo and faces:                               # then the faces that still cross, by their corners
                if not rounds:
                    for g in garments:                           # where the vertex pass left each vertex
                        g.floors, g.start_shown = g.last, list(g.shown)
                        g.crossing_start = set(tally.meshes[g.name]["crossing"])
                ask = rounds < U.FACE_ROUNDS and passes < U.FACE_PASSES
                rounds += 1
                todo = [g for g in garments if g.face_round(skin, gap_mm, mm, ask)]
    finally:
        if faces:
            wm.progress_end()
    for g in garments:
        g.explain()
        g.status = U.status_of(g.after[g.seed], gap_mm, g.moved[g.seed])
        if against.writes:
            _refresh(g.obj, *at_worst[g.name])
    if not against.writes:                                       # the caller writes its own, and checks after it
        return garments, left, tally, at_worst, None
    report = PB.summary(arm, kept.skins, list(by_obj), frames, kept, tally, True)
    _store(context, arm, report)
    for fi, f in enumerate(frames or [None]):
        if f is not None:
            context.scene.frame_set(f)
            kept.enable_skin(context)
        skin.again(fi)
        for g in garments:
            g.must_show(context, g.shown[fi], _at(frames, fi))
    return garments, left, tally, at_worst, report


# ---------------------------------------------------------------- the operator

class MFB_OT_push_out(bpy.types.Operator):
    """Move the selected garments' vertices that go under the character's skin back above it, by a gap, and the cloth
    around with them, at the current frame or each at its deepest frame of a range"""
    bl_idname = "mfb.push_out"
    bl_label = "Push Out"
    bl_options = {"REGISTER", "UNDO"}

    armature: StringProperty(name="Rig", description="The character's armature (it must hold an assembled body). "
                             "Choosing it sets the frame range to its action's", options={"SKIP_SAVE"},
                             update=PB._rig_changed)
    use_range: BoolProperty(name="Frame Range", default=False,
                            description="Push each vertex out at its deepest frame of a range (the rig's action's, "
                                        "by default) instead of at the current frame only")
    frame_start: IntProperty(name="Start", default=1)
    frame_end: IntProperty(name="End", default=1)
    frame_step: IntProperty(name="Step", default=1, min=1)
    gap_mm: FloatProperty(name="Gap (mm)", default=1.0, min=0.1, max=20.0, soft_max=5.0,
                          description="How far above the skin a vertex under it goes, at least")
    falloff_mm: FloatProperty(name="Falloff (mm)", default=20.0, min=0.0, max=500.0, soft_max=100.0,
                              description="How far around the vertices under the skin the cloth moves with them, less "
                                          "and less (0: only the vertices under the skin move)")
    protect: StringProperty(name="Protect", default="",
                            description="A vertex group whose vertices (weight above 0) never move. Blank: none")
    faces: BoolProperty(name="Crossing Faces", default=False,
                        description="Also push out the faces that cross the skin with all their vertices outside it, "
                                    "by moving their corners (and the cloth around with them)")

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT"

    def invoke(self, context, event):
        arm = PB.rig_for(context, self.armature, PB._selected_meshes(context))
        self.armature = arm.name if arm else ""
        self.frame_start, self.frame_end = PB.default_range(context, arm)
        return context.window_manager.invoke_props_dialog(self, width=360)

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        layout.prop_search(self, "armature", context.scene, "objects")
        layout.prop(self, "use_range")
        col = layout.column(align=True)
        col.active = self.use_range
        col.prop(self, "frame_start")
        col.prop(self, "frame_end")
        col.prop(self, "frame_step")
        layout.prop(self, "gap_mm")
        layout.prop(self, "falloff_mm")
        layout.prop(self, "faces")
        obj = context.active_object
        if obj is not None and obj.type == "MESH":
            layout.prop_search(self, "protect", obj, "vertex_groups")
        else:
            layout.prop(self, "protect")

    def execute(self, context):
        selected = [o for o in PB._selected_meshes(context) if len(o.data.vertices)]
        if not selected:
            self.report({"ERROR"}, "Select the garments to push out")
            return {"CANCELLED"}
        arm = PB.rig_for(context, self.armature, selected)
        if arm is None:
            self.report({"ERROR"}, f"{self.armature} is not a rig with an assembled body in this scene"
                        if self.armature else "Pick the character's rig: make it the active object, or set Rig")
            return {"CANCELLED"}
        if self.use_range and self.frame_end < self.frame_start:
            self.report({"ERROR"}, f"End frame {self.frame_end} is before Start frame {self.frame_start}")
            return {"CANCELLED"}
        try:
            skins = PB.skin_meshes(context, arm)
        except PB.Refused as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        left = {o.name: f"{o.name} is the character's skin, not a garment" if o in skins
                else f"{o.name} is a mesh of a character, left alone"
                for o in selected if o in skins or bind._is_character_mesh(o)}
        objs = [o for o in selected if o.name not in left]
        if not objs:
            self.report({"ERROR"}, "Select the garments to push out: " + "; ".join(left.values()))
            return {"CANCELLED"}
        out = [o.name for o in skins + objs if context.view_layer.objects.get(o.name) != o]
        if out:
            self.report({"ERROR"}, f"{', '.join(out)} isn't in the view layer: include its collection (its "
                                   "checkbox in the Outliner)")
            return {"CANCELLED"}
        if self.protect and not any(self.protect in o.vertex_groups for o in objs):
            self.report({"ERROR"}, f"{', '.join(o.name for o in objs)}: no {self.protect} vertex group to protect")
            return {"CANCELLED"}
        frames = list(range(self.frame_start, self.frame_end + 1, self.frame_step)) if self.use_range else None
        rigs = PB._head_rigs(context, arm)
        arm_ev = arm.evaluated_get(context.evaluated_depsgraph_get())
        garments, refused = [], {}
        for o in objs:                                           # one that can't be pushed doesn't stop the others
            try:
                g = _Garment(o, self.protect)
                g.check(arm, rigs[1:], frames is not None)
                if g.bound:
                    g.bones(arm_ev)
                garments.append(g)
            except PB.Refused as e:
                refused[o.name] = str(e)
        if not garments:
            self.report({"ERROR"}, "; ".join(refused.values()))
            return {"CANCELLED"}

        saved = _Saved(arm, garments)
        before = PB.SkinSurface(context, skins), _pose(context, rigs, skins)
        kept = PB._Kept(context, skins, frame_change=frames is not None)
        try:
            try:
                kept.enable_skin(context)
                garments, late, tally, at_worst, report = push_out(context, kept, arm, garments, frames, self.gap_mm,
                                                                   self.falloff_mm, self.faces)
            finally:
                kept.restore(context)
            saved.put_report(context)                            # at the frame shown too, nothing follows the report
            shown = [PB.evaluated(context, g.obj)[0] for g in garments]
            for g in garments:
                _refresh(g.obj, *at_worst[g.name])
            _store(context, arm, report)
            for g, points in zip(garments, shown):
                g.must_show(context, points)
            if not before[0].same(PB.SkinSurface(context, skins)) or before[1] != _pose(context, rigs, skins):
                raise Refused("the skin or the rig doesn't show as it did before, once the garments are pushed and the "
                              "Penetration Report is written: something on it depends on them")
            level, message, details = self._message(arm, garments, frames, kept, tally, {**left, **refused, **late},
                                                    len(skins))
        except PB.Refused as e:
            saved.restore(context)
            self.report({"ERROR"}, f"{e}. Nothing was changed")
            return {"CANCELLED"}
        except Exception as e:                                   # noqa: BLE001  (given back, then said)
            saved.restore(context)
            traceback.print_exc()
            self.report({"ERROR"}, f"Push Out failed ({type(e).__name__}: {e}). Nothing was changed")
            return {"CANCELLED"}
        for line in details:                                     # all in the Info log; the status bar shows the last
            self.report({"INFO"}, line)
        self.report(level, message)
        return {"FINISHED"}

    def _message(self, arm, garments, frames, kept, tally, left, n_skins):
        """(the level, the status bar's line, the details for the Info log). `left`: {name: why} of the meshes left
        out."""
        now = kept.frame[0] + kept.frame[1]
        span = f"frames {frames[0]}-{frames[-1]}" if frames else f"frame {now:g}"
        n_before, n_seeds, moved, frozen, deeper = (
            sum(int(x(g).sum()) for g in garments)
            for x in (lambda g: g.under_before, lambda g: g.seed, lambda g: g.moved,
                      lambda g: g.frozen & g.under_before, lambda g: g.deeper))
        short, skipped = (sum(int((g.status == s).sum()) for g in garments) for s in (U.SHORT, U.SKIPPED))
        out = sum(int(np.isin(g.status, (U.CLEARED, U.SHORT)).sum()) for g in garments)
        largest, totals, worst = max(g.largest for g in garments), tally.totals(), tally.worst
        still = (f"{totals['under']} still under it, by up to {worst['depth']:.2f} mm" if totals["under"]
                 else "none is under it now")
        faces, crossing_line = _crossing_lines(self.faces, [
            (g.crossing_before, g.crossing_start, tally.meshes[g.name]["crossing"], g.faces_left) for g in garments])
        corners = sum(int((g.moved & (g.push_frame >= 0)).sum()) for g in garments)     # moved for a face
        stays = "Left in place" if corners else "Nothing pushed"
        if not n_before and faces:
            message = f"No garment vertex goes under the skin ({span}); {faces}"
        elif not n_before:
            message = f"No garment vertex goes under the skin ({span}): nothing to push"
        elif not n_seeds:
            message = f"{stays}: {_vertices(n_before)} under the skin, protected or by an open edge of it"
        elif not moved or (corners and not out):
            message = f"{stays}: {_vertices(n_seeds)} under the skin, and no move brings them out"
        else:
            message = f"Pushed out {_vertices(out)} under the skin, {still}"
        if n_before and faces:
            message += f"; {faces}"
        warn = []
        if totals["under"]:
            split = {"seeds": 0, "new": 0, "fixed": 0}
            for g in garments:
                for k, v in U.after(g.under_before, tally.meshes[g.name]["under"], g.seed,
                                    g.protected | g.frozen).items():
                    split[k] += int(v.sum())
            warn.append(f"Under the skin after the push: {_vertices(totals['under'])}, the deepest "
                        f"{worst['depth']:.2f} mm ({worst['mesh']} vertex {worst['vertex']} at frame "
                        f"{worst['frame'] if worst['frame'] is not None else f'{now:g}'}): {split['seeds']} that Push "
                        f"Out may move, {split['new']} newly under, {split['fixed']} protected or by an open edge of "
                        "the skin")
        for n, what in ((deeper, "Pushed at their deepest frame, but deeper than before at another one"),
                        (short, f"Above the skin but short of the {self.gap_mm:g} mm gap"),
                        (skipped, "Left where they were, as no move brings them out at every frame, or as the pose "
                                  "can't carry it back to the mesh"),
                        (frozen, "Left in place, nearest an open edge of the skin at some frame")):
            if n:
                warn.append(f"{what}: {_vertices(n)}")
        if crossing_line:
            warn.append(crossing_line)
        if largest > U.WARN_MM:
            warn.append(f"A vertex moved {largest:.1f} mm: check the garment in other poses")
        for g in garments:
            shells = sorted({SHELLS[m.type] for m in g.obj.modifiers if m.type in SHELLS and m.show_render
                             and not m.show_viewport})
            if shells:
                warn.append(f"{g.name}'s {' and '.join(shells)}, off in the viewport, shows in renders: only the mesh "
                            "itself was pushed, and what is rendered around it can still go under the skin")
        bare = [g.name for g in garments if g.unprotected]
        if bare:
            warn.append(f"{', '.join(bare)}: no {self.protect} vertex group, nothing protected there")
        if n_skins == 1:
            warn.append(f"{arm.name} has no head mesh: only the body is checked")
        warn += left.values()
        if left:
            names = list(left)
            message += f". Left out: {', '.join(names[:2])}" + (f" and {len(names) - 2} more" if names[2:] else "")
        if warn:
            message += ". Details in the Info log"
        details = [f"Push Out ({span}): {_vertices(n_before)} under the skin before, {n_seeds} free to move; "
                   f"{moved} moved, the cloth around included, by up to {largest:.2f} mm"] if n_before else []
        return {"WARNING"} if warn else {"INFO"}, message, details + warn


CLASSES = (MFB_OT_push_out,)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
