"""Keep My Edits (numpy only, no bpy): find what you edited in a character's DNA, and put it on a newer export of the
same character from MetaHuman Creator.

Three DNA files of one kind (head or body):
- original: the DNA the character was assembled from (pose_ui records it with the first edit);
- edited: the working copy, which holds the edits;
- new: a newer export of the same character, with what was changed in MetaHuman Creator (the nose, say).

The edits are what differs between edited and original. Each one goes onto the new export as a difference:
result = new + (edited - original), so what MetaHuman Creator changed stays, and the edit is added on top. A vertex
or a joint that both changed gets both changes; find_edits counts those places, so the list can say so. Skin
weights are the exception: a vertex you weighted again takes your weights, whatever the new export gave it.

What counts as an edit, and how it is put back:
- NEUTRAL: the meshes' vertex positions (their stored normals follow, core/normals.follow_mesh) and the joints'
  neutral translations and rotations. Apply Neutral, Update Lower LODs and the neck seam write these. One edit.
- EXPRESSION, one per control: the blend shape targets of the channels it drives, and the joint deltas it makes
  (the joint matrix column). Apply Sculpt, Apply From Mesh, Mirror, Run Joints Matching and the Pose Editor's
  driven joints write these. A corrective and an RBF pose are controls too.
- SKIN: the skin weights, vertex by vertex: a vertex whose weights you changed takes yours, joints matched by name.

Everything is matched by name, never by index: meshes, joints, blend shape channels, and controls (raw controls by
name, correctives by the controls they multiply, ML controls by name, RBF poses by the pose's name; a pose renamed in
Blender by its old name, _renamed_poses). A mesh must have the same vertex count in all three files.

The tolerance is a micrometre and a ten-thousandth of a degree, in the DNA's own units (centimetres or metres,
degrees or radians), so a small edit counts the same in either.

Not carried, and named in the notes instead: what the original doesn't have (a channel, a joint, a control or a pose
you added, or removed), twist/swing setups you added, removed or changed, and the Pose Editor's solver and pose
settings. problems() says when the new export can't take the edits: other joints, hierarchy, meshes, LODs or vertex
counts (the MetaHuman Creator checks of Validate), or other axes or units. That is a check of the structure only:
another character with the same rig passes it.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..dna.reader import DNA
from . import dna_edit as E
from . import expression as X
from . import normals as Nrm

TOLERANCE = 1e-4                    # 1e-4 cm (a micrometre) for translations, 1e-4 degrees for rotations
NEUTRAL, EXPRESSION, SKIN = "NEUTRAL", "EXPRESSION", "SKIN"
PREFIX = "CTRL_expressions."


@dataclass
class Edit:
    kind: str                       # NEUTRAL, EXPRESSION or SKIN
    key: str                        # EXPRESSION: the control's key (control_keys); "" for the others
    label: str
    detail: str
    overlap: int = 0                # vertices or joints the new export changed too
    channels: list[str] = field(default_factory=list)      # EXPRESSION: the channels whose targets changed
    joints: bool = False                                    # EXPRESSION: its joint deltas changed

    @property
    def id(self) -> str:
        return f"{self.kind}:{self.key}"


# --------------------------------------------------------------------------- names


def control_keys(dna: DNA, renamed: dict[str, str] | None = None) -> dict[int, str]:
    """{control index: a name that means the same control in another export of the character}: a raw control's
    name, a corrective's inputs joined by '+', an ML control's name, 'pose <name>' for an RBF pose's control.
    `renamed` {pose name: the name to use} (_renamed_poses)."""
    renamed = renamed or {}
    d, b = dna.definition, dna.behavior
    keys = {i: n for i, n in enumerate(d.raw_control_names)}
    if dna.ml:
        keys.update({E.ml_base(dna) + k: n for k, n in enumerate(dna.ml.control_names)})
    if dna.rbf and dna.rbf_ext:
        for i, p in enumerate(dna.rbf_ext.poses):
            if i < len(dna.rbf.poses):
                name = renamed.get(dna.rbf.poses[i].name, dna.rbf.poses[i].name)
                keys.update({int(c): f"pose {name}" for c in p.output_control_indices})
    rows, cols = b.psd_rows.astype(int), b.psd_columns.astype(int)
    for r in np.unique(rows):
        keys[int(r)] = "+".join(sorted(keys.get(int(c), f"#{int(c)}") for c in cols[rows == r]))
    return keys


def _pose_ids(dna: DNA) -> dict[str, tuple]:
    """{pose name: (its solver's name, its driver target)} of the RBF poses whose name is used once. A rename keeps
    both (dna_edit.rename_pose); a pose made anew, by Mirror or by hand, has a target of its own."""
    if not dna.rbf:
        return {}
    out, seen = {}, {}
    for si, s in enumerate(dna.rbf.solvers):
        targets = E.solver_targets(dna, si)
        for row, pi in enumerate(int(p) for p in s.pose_indices):
            if pi < len(dna.rbf.poses) and row < len(targets):
                name = dna.rbf.poses[pi].name
                seen[name] = seen.get(name, 0) + 1
                out[name] = (s.name, tuple(np.round(np.asarray(targets[row], np.float64), 4).tolist()))
    return {n: i for n, i in out.items() if seen[n] == 1}


def _renamed_poses(original: DNA, edited: DNA) -> dict[str, str]:
    """{edited name: original name} of the RBF poses renamed in Blender. Poses are matched by name first: a pose
    whose name both have is that pose, wherever a removal or a Mirror moved it in the list. Of the rest, a pose is
    taken for a renamed one only when one pose of each has its solver and driver target, so a pose removed and
    another made never pass for one (_pose_ids)."""
    o, e = _pose_ids(original), _pose_ids(edited)
    gone = {n: i for n, i in o.items() if n not in e}
    made = {n: i for n, i in e.items() if n not in o}
    out = {}
    for en, ident in made.items():
        match = [on for on, oi in gone.items() if oi == ident]
        if len(match) == 1 and sum(ei == ident for ei in made.values()) == 1:
            out[en] = match[0]
    return out


def _twists(dna: DNA) -> dict[tuple, str]:
    """{a twist/swing setup, by names: what the notes call it}: its kind, driver, joints, axis and weights."""
    ts = dna.twist_swing
    if ts is None:
        return {}
    names, raw = dna.definition.joint_names, dna.definition.raw_control_names
    out = {}
    for kind, setups in (("twist", ts.twists), ("swing", ts.swings)):
        for t in setups:
            drivers = sorted({raw[int(c)].rsplit(".", 1)[0] for c in t.input_control_indices if int(c) < len(raw)})
            joints = tuple(names[int(j)] if int(j) < len(names) else f"#{int(j)}" for j in t.output_joint_indices)
            key = (kind, tuple(drivers), joints, int(t.twist_axis),
                   tuple(np.round(np.asarray(t.blend_weights, np.float64), 4).tolist()))
            out[key] = f"{kind} of {'+'.join(drivers) or '?'} on {', '.join(joints)}"
    return out


def tolerances(dna: DNA, tolerance: float = TOLERANCE) -> tuple[float, float]:
    """(translation, rotation) tolerances in the DNA's units, for `tolerance` in centimetres and degrees."""
    d = dna.descriptor
    t = tolerance * (0.01 if d.translation_unit == "m" else 1.0)
    r = tolerance * (np.pi / 180.0 if d.rotation_unit == "radians" else 1.0)
    return t, r


def _attr_tolerance(dna: DNA, tolerance: float) -> np.ndarray:
    """The tolerance of each of a joint's 9 attributes (tx ty tz rx ry rz sx sy sz), in the DNA's units."""
    t, r = tolerances(dna, tolerance)
    return np.array([t] * 3 + [r] * 3 + [tolerance] * 3, np.float64)


def label(key: str) -> str:
    """What the list shows for a control: 'jawOpen', 'jawOpen+mouthLeft', 'Pose: <name>'."""
    if key.startswith("pose "):
        return f"Pose: {key[5:]}"
    return "+".join(p.removeprefix(PREFIX) for p in key.split("+"))


def _index(names) -> dict[str, int]:
    return {n: i for i, n in enumerate(names)}


def _meshes(*dnas) -> dict[str, list[int]]:
    """{mesh name: its index in each DNA} for the meshes every DNA has, read whole, with the same vertex count."""
    out = {}
    first = dnas[0].definition.mesh_names
    for name in first:
        idx = [_index(d.definition.mesh_names).get(name) for d in dnas]
        if any(i is None or i >= len(d.meshes) or d.meshes[i] is None for i, d in zip(idx, dnas)):
            continue
        ms = [d.meshes[i] for i, d in zip(idx, dnas)]
        if len({len(m.positions) for m in ms}) == 1:
            out[name] = idx
    return out


def _targets(mesh) -> dict[int, object]:
    return {t.channel: t for t in mesh.blend_shapes} if mesh.complete else {}


def _dense(target, size: int) -> np.ndarray:
    out = np.zeros((size, 3), np.float64)
    if target is not None and len(target.vertex_indices):
        out[np.asarray(target.vertex_indices, np.int64)] = target.deltas
    return out


def _same(a, b) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return np.array_equal(a.vertex_indices, b.vertex_indices) and np.array_equal(a.deltas, b.deltas)


def _joint_deltas(dna: DNA, keys: dict[int, str]) -> dict[str, dict[str, np.ndarray]]:
    """{control key: {joint name: its 9 deltas at the control's value 1}}, every control that moves a joint."""
    names = dna.definition.joint_names
    out: dict[str, dict[str, np.ndarray]] = {}
    for g in dna.behavior.joint_groups:
        for col, c in enumerate(g.input_indices):
            key = keys.get(int(c))
            if key is None:
                continue
            per = out.setdefault(key, {})
            for row, attr in enumerate(g.output_indices):
                j, k = divmod(int(attr), E.ATTRS)
                if g.values[row, col] != 0 and j < len(names):
                    per.setdefault(names[j], np.zeros(E.ATTRS, np.float64))[k] = g.values[row, col]
    return out


def _differs(a: dict, b: dict, tol) -> list[str]:
    """The joints whose deltas differ between two {joint: 9 values}; `tol` one value or one per attribute."""
    zero = np.zeros(E.ATTRS)
    return [j for j in a.keys() | b.keys() if (np.abs(a.get(j, zero) - b.get(j, zero)) > tol).any()]


def _skin_changed(a, va: int, names_a, b, vb: int, names_b) -> bool:
    """Whether vertex va of mesh a has other skin weights than vertex vb of mesh b (joints by name)."""
    if names_a is names_b or names_a == names_b:
        if np.array_equal(a.skin_joints[va], b.skin_joints[vb]) and np.array_equal(a.skin_weights[va],
                                                                                    b.skin_weights[vb]):
            return False
    return _skin(a, va, names_a) != _skin(b, vb, names_b)


def _skin(mesh, v: int, names) -> tuple:
    return tuple(sorted((names[int(j)], round(float(w), 6)) for j, w in zip(mesh.skin_joints[v], mesh.skin_weights[v])
                        if w > 0))


# --------------------------------------------------------------------------- what can be carried


def problems(original: DNA, new: DNA) -> list[str]:
    """Why the new export can't take the edits: another structure (joints, hierarchy, meshes, LODs or vertex counts),
    or other axes or units, which the differences are in. Empty when it can: the structure matches, which another
    character with the same rig does too."""
    out = [m.text for m in E.validate_against_reference(new, original) if m.level == "ERROR"]
    o, n = original.descriptor, new.descriptor
    if tuple(o.coordinate_system) != tuple(n.coordinate_system):
        out.append(f"it uses other axes ({', '.join(n.coordinate_system)}) than the DNA the character was assembled "
                   f"from ({', '.join(o.coordinate_system)}): export it with the same axes")
    for what, a, b in (("translation", o.translation_unit, n.translation_unit),
                       ("rotation", o.rotation_unit, n.rotation_unit)):
        if a != b:
            out.append(f"it gives {what}s in {b}, the DNA the character was assembled from in {a}: export it "
                       f"with the same units")
    return out


def find_edits(original: DNA, edited: DNA, new: DNA | None = None,
               tolerance: float = TOLERANCE) -> tuple[list[Edit], list[str]]:
    """The edits in `edited` against `original`, and notes on what isn't carried. With `new`, each edit counts
    the places the new export changed too (overlap). `tolerance` in centimetres and degrees (tolerances)."""
    od, ed = original.definition, edited.definition
    tt, tr = tolerances(original, tolerance)
    ta = _attr_tolerance(original, tolerance)
    three = (original, edited) + ((new,) if new is not None else ())
    meshes = _meshes(*three)
    notes = []
    gone = [n for n in ed.mesh_names if n in od.mesh_names and n not in meshes]
    if gone:
        notes.append(f"Not carried, vertex counts differ or not read: {', '.join(gone)}")
    edits: list[Edit] = []

    # neutral: vertex positions and the joints' neutral transforms
    moved, overlap = {}, 0
    for name, idx in meshes.items():
        o, e = original.meshes[idx[0]], edited.meshes[idx[1]]
        d = np.abs(np.asarray(e.positions, np.float64) - o.positions).max(axis=1) > tt
        if d.any():
            moved[name] = int(d.sum())
            if new is not None:
                n = new.meshes[idx[2]]
                overlap += int((d & (np.abs(np.asarray(n.positions, np.float64) - o.positions).max(axis=1)
                                     > tt)).sum())
    jo, je = _index(od.joint_names), _index(ed.joint_names)
    jn = _index(new.definition.joint_names) if new is not None else je
    joints = [n for n in ed.joint_names if n in jo and n in jn]
    turned = []
    for n in joints:
        dt = np.abs(ed.neutral_translations[je[n]] - od.neutral_translations[jo[n]]).max()
        dr = np.abs(ed.neutral_rotations[je[n]] - od.neutral_rotations[jo[n]]).max()
        if dt > tt or dr > tr:
            turned.append(n)
            if new is not None:
                nd = new.definition
                if np.abs(nd.neutral_translations[jn[n]] - od.neutral_translations[jo[n]]).max() > tt \
                        or np.abs(nd.neutral_rotations[jn[n]] - od.neutral_rotations[jo[n]]).max() > tr:
                    overlap += 1
    if moved or turned:
        parts = [f"{n} ({c} vertices)" for n, c in moved.items()]
        if turned:
            parts.append(f"{len(turned)} joint{'s' if len(turned) != 1 else ''}")
        edits.append(Edit(NEUTRAL, "", "Neutral shape and joints", ", ".join(parts), overlap))

    # expressions: changed channel targets, and joint deltas, grouped by the control that drives them
    co, ce = _index(od.blend_shape_channel_names), _index(ed.blend_shape_channel_names)
    cn = _index(new.definition.blend_shape_channel_names) if new is not None else ce
    changed: dict[str, int] = {}                         # channel name -> vertices changed, over the meshes
    shared: dict[str, int] = {}                          # channel name -> of those, also changed in the new export
    for name, idx in meshes.items():
        o, e = original.meshes[idx[0]], edited.meshes[idx[1]]
        to, te = _targets(o), _targets(e)
        tn = _targets(new.meshes[idx[2]]) if new is not None else {}
        size = len(o.positions)
        for ch_name, c in ce.items():
            if ch_name not in co:
                continue
            a, b = te.get(c), to.get(co[ch_name])
            if _same(a, b):
                continue
            d = np.abs(_dense(a, size) - _dense(b, size)).max(axis=1) > tt
            if d.any():
                changed[ch_name] = changed.get(ch_name, 0) + int(d.sum())
                if new is not None and ch_name in cn:
                    nd = np.abs(_dense(tn.get(cn[ch_name]), size) - _dense(b, size)).max(axis=1) > tt
                    shared[ch_name] = shared.get(ch_name, 0) + int((d & nd).sum())
    added = [n for n in ed.blend_shape_channel_names if n not in co]
    if added:
        notes.append(f"Not carried, shape channels the original doesn't have: {', '.join(added[:5])}"
                     + (f" and {len(added) - 5} more" if len(added) > 5 else ""))
    if new is not None:
        missing = sorted(n for n in changed if n not in cn)
        if missing:
            notes.append(f"Not carried, shape channels the new export doesn't have: {', '.join(missing)}")

    renamed = _renamed_poses(original, edited)
    ko, ke = control_keys(original), control_keys(edited, renamed)
    if renamed:
        notes.append("Not carried, pose names: " + ", ".join(f"{e} is {o} in the new export"
                                                               for e, o in sorted(renamed.items())))
    by_key: dict[str, list[str]] = {}
    b = edited.behavior
    drives = {}
    for i, o in zip(b.blend_shape_inputs, b.blend_shape_outputs):
        drives.setdefault(ed.blend_shape_channel_names[int(o)], []).append(ke.get(int(i), f"#{int(i)}"))
    for ch_name in changed:
        for key in drives.get(ch_name, [f"channel {ch_name}"]):
            by_key.setdefault(key, []).append(ch_name)
    jd_o, jd_e = _joint_deltas(original, ko), _joint_deltas(edited, ke)
    jd_n = _joint_deltas(new, control_keys(new)) if new is not None else {}
    known, kept = set(ko.values()), set(ke.values())
    moving, removed = {}, []
    for key in jd_e.keys() | jd_o.keys():
        if key not in known:
            continue
        if key not in kept:                     # a control or pose you removed: not one whose joints you cleared
            removed.append(key)
            continue
        diff = _differs(jd_e.get(key, {}), jd_o.get(key, {}), ta)
        if diff:
            moving[key] = diff
    if removed:
        notes.append(f"Not carried, controls or poses you removed: {', '.join(label(k) for k in sorted(removed)[:5])}"
                     + (f" and {len(removed) - 5} more" if len(removed) > 5 else ""))
    new_controls = sorted({k for k in ke.values() if k not in known})
    if new_controls:
        notes.append(f"Not carried, controls or poses the original doesn't have: "
                     f"{', '.join(label(k) for k in new_controls[:5])}"
                     + (f" and {len(new_controls) - 5} more" if len(new_controls) > 5 else ""))
    for key in sorted(by_key.keys() | moving.keys(), key=lambda k: label(k).lower()):
        chans = sorted(set(by_key.get(key, [])))
        parts = [f"{len(chans)} shape{'s' if len(chans) != 1 else ''} ({sum(changed[c] for c in chans)} vertices)"] \
            if chans else []
        if key in moving:
            parts.append(f"{len(moving[key])} joint{'s' if len(moving[key]) != 1 else ''}")
        over = sum(shared.get(c, 0) for c in chans)
        if key in moving and new is not None:
            theirs = set(_differs(jd_n.get(key, {}), jd_o.get(key, {}), ta))
            over += sum(j in theirs for j in moving[key])
        name = label(key) if not key.startswith("channel ") else f"Shape: {key[8:]}"
        edits.append(Edit(EXPRESSION, key, name, ", ".join(parts), over, chans, key in moving))

    # skin weights
    skinned, over = {}, 0
    for name, idx in meshes.items():
        o, e = original.meshes[idx[0]], edited.meshes[idx[1]]
        n = new.meshes[idx[2]] if new is not None else None
        count = 0
        for v in range(len(o.positions)):
            if v < len(e.skin_weights) and v < len(o.skin_weights) \
                    and _skin_changed(e, v, ed.joint_names, o, v, od.joint_names):
                count += 1
                if n is not None and v < len(n.skin_weights) \
                        and _skin_changed(n, v, new.definition.joint_names, o, v, od.joint_names):
                    over += 1
        if count:
            skinned[name] = count
    if skinned:
        edits.append(Edit(SKIN, "", "Skin weights", ", ".join(f"{n} ({c} vertices)" for n, c in skinned.items()),
                          over))

    # the Pose Editor's settings
    if original.rbf and edited.rbf:
        so = {s.name: s for s in original.rbf.solvers}
        tuned = [s.name for s in edited.rbf.solvers if s.name in so and _solver(s) != _solver(so[s.name])]
        po = {p.name: p.scale for p in original.rbf.poses}
        tuned += [f"pose {p.name}" for p in edited.rbf.poses if p.name in po and abs(p.scale - po[p.name]) > 1e-6]
        if tuned:
            notes.append(f"Not carried, Pose Editor settings: {', '.join(tuned[:5])}"
                         + (f" and {len(tuned) - 5} more" if len(tuned) > 5 else "") + ". Set them again")
    tw_o, tw_e = _twists(original), _twists(edited)
    twists = [f"{tw_e[k]} (added or changed)" for k in tw_e if k not in tw_o] + \
             [f"{tw_o[k]} (removed or changed)" for k in tw_o if k not in tw_e]
    if twists:
        notes.append(f"Not carried, twist/swing setups: {', '.join(twists[:5])}"
                     + (f" and {len(twists) - 5} more" if len(twists) > 5 else "") + ". Make them again")
    added_joints = [n for n in ed.joint_names if n not in jo]
    if added_joints:
        notes.append(f"Not carried, joints the original doesn't have: {', '.join(added_joints[:5])}")
    return edits, notes


def _solver(s) -> tuple:
    return (round(float(s.radius), 6), round(float(s.weight_threshold), 6), int(s.solver_type),
            int(s.automatic_radius), int(s.distance_method), int(s.normalize_method), int(s.function_type),
            int(s.twist_axis), tuple(np.round(np.asarray(s.raw_control_values, np.float64), 6).ravel().tolist()))


# --------------------------------------------------------------------------- putting them back


def reapply(original: DNA, edited: DNA, new: DNA, chosen, tolerance: float = TOLERANCE) -> tuple[DNA, list[str]]:
    """A copy of `new` with the edits whose id (Edit.id) is in `chosen` added as differences, and notes on what
    couldn't be. The three DNAs are read whole (blend shapes included); `new` is left as it is."""
    edits, _ = find_edits(original, edited, new, tolerance)
    tt, _ = tolerances(original, tolerance)
    chosen = set(chosen)
    picked = [e for e in edits if e.id in chosen]
    out = E.clone(new)
    od, ed, nd = original.definition, edited.definition, out.definition
    meshes = _meshes(original, edited, new)
    notes: list[str] = []

    if any(e.kind == NEUTRAL for e in picked):
        for name, (io, ie, i_n) in meshes.items():
            d = np.asarray(edited.meshes[ie].positions, np.float64) - original.meshes[io].positions
            if np.abs(d).max(initial=0.0) > tt:
                d[np.abs(d).max(axis=1) <= tt] = 0.0                 # rounding elsewhere isn't an edit
                Nrm.follow_mesh(out.meshes[i_n], np.asarray(new.meshes[i_n].positions, np.float64) + d,
                                skin=Nrm.head_skin(name))
        jo, je, jn = _index(od.joint_names), _index(ed.joint_names), _index(nd.joint_names)
        for n in ed.joint_names:
            if n in jo and n in jn:
                nd.neutral_translations[jn[n]] += ed.neutral_translations[je[n]] - od.neutral_translations[jo[n]]
                nd.neutral_rotations[jn[n]] += ed.neutral_rotations[je[n]] - od.neutral_rotations[jo[n]]

    co, ce, cn = (_index(d.blend_shape_channel_names) for d in (od, ed, nd))
    done: set[str] = set()                    # a channel two controls drive is carried once
    ko, ke, kn = control_keys(original), control_keys(edited, _renamed_poses(original, edited)), control_keys(out)
    kn_index = {k: i for i, k in kn.items()}
    jd_o, jd_e, jd_n = _joint_deltas(original, ko), _joint_deltas(edited, ke), _joint_deltas(new, control_keys(new))
    jn = _index(nd.joint_names)
    for e in (e for e in picked if e.kind == EXPRESSION):
        for ch in e.channels:
            if ch in done or ch not in cn or ch not in co:
                continue
            done.add(ch)
            for name, (io, ie, i_n) in meshes.items():
                size = len(new.meshes[i_n].positions)
                d = _dense(_targets(edited.meshes[ie]).get(ce[ch]), size) - \
                    _dense(_targets(original.meshes[io]).get(co[ch]), size)
                if np.abs(d).max(initial=0.0) <= tt:
                    continue
                X.set_target_delta(out, i_n, cn[ch], _dense(_targets(new.meshes[i_n]).get(cn[ch]), size) + d)
            if not any(int(c) == cn[ch] for c in out.behavior.blend_shape_outputs):
                notes.append(f"{ch}: no control drives it in the new export, so its shape won't show")
        if e.joints:
            if e.key not in kn_index:
                notes.append(f"{e.label}: the new export has no such control, its joints aren't carried")
                continue
            a, b, c = jd_e.get(e.key, {}), jd_o.get(e.key, {}), jd_n.get(e.key, {})
            zero = np.zeros(E.ATTRS)
            result = {jn[j]: c.get(j, zero) + a.get(j, zero) - b.get(j, zero)
                      for j in a.keys() | b.keys() | c.keys() if j in jn}
            E.set_joint_column(out, kn_index[e.key], result)

    if any(e.kind == SKIN for e in picked):
        jn = _index(nd.joint_names)
        lost = 0
        for name, (io, ie, i_n) in meshes.items():
            o, ed_m, m = original.meshes[io], edited.meshes[ie], out.meshes[i_n]
            for v in range(min(len(o.skin_weights), len(ed_m.skin_weights), len(m.skin_weights))):
                if not _skin_changed(ed_m, v, ed.joint_names, o, v, od.joint_names):
                    continue
                names = [ed.joint_names[int(j)] for j in ed_m.skin_joints[v]]
                if any(n not in jn for n in names):
                    lost += 1
                    continue
                m.skin_joints[v] = np.array([jn[n] for n in names], np.uint16)
                m.skin_weights[v] = np.asarray(ed_m.skin_weights[v], np.float32).copy()
                m.max_influences = max(int(m.max_influences), len(names))
        if lost:
            notes.append(f"Skin weights: {lost} vertices left as the new export has them, their joints aren't in it")
    return out, notes
