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
name, correctives by the controls they multiply, ML controls by name, the control of an RBF pose by the pose's name,
one that poses share by its own; a pose renamed in Blender by its old name, _match). Two controls are never taken for
one: where a name stands for several, their joints aren't carried. A mesh must have the same vertex count in all
three files.

The tolerance is a micrometre and a ten-thousandth of a degree, in the DNA's own units (centimetres or metres,
degrees or radians), so a small edit counts the same in either.

A shape sculpted on an expression that had none is carried too: its channel is made in the new export. join_seam gives
the head and the body one normal along the neck again, once both have their edits.

Not carried, and named in the notes instead: what the original doesn't have (a joint, a control, a solver or a pose
you added, or removed), the names of poses and solvers, twist/swing setups you added, removed or changed, and the Pose
Editor's solver and pose settings. problems() says when the new export can't take the edits: other joints, hierarchy,
meshes, LODs or vertex counts (the MetaHuman Creator checks of Validate), or other axes or units. That is a check of
the structure only: another character with the same rig passes it.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..dna.reader import DNA
from . import dna_edit as E
from . import expression as X
from . import normals as Nrm
from .space import Space

TOLERANCE = 1e-4                    # 1e-4 cm (a micrometre) for translations, 1e-4 degrees for rotations
NEUTRAL, EXPRESSION, SKIN = "NEUTRAL", "EXPRESSION", "SKIN"
PREFIX = "CTRL_expressions."
POSE, SHARED = "pose ", "pose control "     # the keys of an RBF pose's own control, and of one poses share
SEAM_PAIR_M = 1e-3                  # a vertex of the head's neck edge this close to the body's meets it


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


def control_keys(dna: DNA, pose_keys: dict[int, str] | None = None) -> dict[int, str]:
    """{control index: a name that means the same control in another export of the character}: a raw control's
    name, a corrective's inputs joined by '+', an ML control's name, 'pose <name>' for the control of an RBF pose, and
    'pose control <name>' for one that poses share, or that is one of a pose's several (a MetaHuman head's neck
    poses). `pose_keys`: those of the RBF controls, when they aren't the file's own (_edited_keys). Two controls can
    still have one key (_repeated)."""
    d, b = dna.definition, dna.behavior
    keys = {i: n for i, n in enumerate(d.raw_control_names)}
    if dna.ml:
        keys.update({E.ml_base(dna) + k: n for k, n in enumerate(dna.ml.control_names)})
    keys.update(_pose_keys(dna) if pose_keys is None else pose_keys)
    rows, cols = b.psd_rows.astype(int), b.psd_columns.astype(int)
    for r in np.unique(rows):
        keys[int(r)] = "+".join(sorted(keys.get(int(c), f"#{int(c)}") for c in cols[rows == r]))
    return keys


def _pose_links(dna: DNA) -> dict[int, dict[int, float]]:
    """{RBF control: {the index of a pose that drives it: how much}}. A file without the RBF extension has a control
    per pose, in their order (as dna_edit.ensure_rbf_layers writes it)."""
    if not dna.rbf:
        return {}
    base, count = E.rbf_base(dna), len(dna.rbf.poses)
    if dna.rbf_ext is None or not dna.rbf_ext.poses:
        return {base + i: {i: 1.0} for i in range(count)}
    out: dict[int, dict[int, float]] = {}
    for i, p in enumerate(dna.rbf_ext.poses[:count]):
        for c, w in zip(p.output_control_indices, p.output_control_weights):
            out.setdefault(int(c), {})[i] = float(w)
    return out


def _pose_keys(dna: DNA, renamed: dict[int, str] | None = None) -> dict[int, str]:
    """The keys of the RBF controls (control_keys). `renamed` {pose index: the name to use}."""
    renamed = renamed or {}
    links = _pose_links(dna)
    outputs: dict[int, int] = {}
    for poses in links.values():
        for i in poses:
            outputs[i] = outputs.get(i, 0) + 1
    base, names = E.rbf_base(dna), dna.rbf_ext.pose_control_names if dna.rbf_ext and dna.rbf_ext.poses else []
    keys = {}
    for c, poses in links.items():
        i, own = next(iter(poses)), names[c - base] if c - base < len(names) else None
        pose = dna.rbf.poses[i].name
        if len(poses) == 1 and outputs[i] == 1 and own in (None, pose):
            keys[c] = POSE + renamed.get(i, pose)
        else:
            keys[c] = SHARED + (own if own is not None else f"#{c - base}")
    return keys


def _repeated(keys: dict[int, str]) -> set[str]:
    """The keys several controls have: which of them is which can't be told."""
    seen: set[str] = set()
    return {k for k in keys.values() if k in seen or seen.add(k)}


# --------------------------------------------------------------------------- which pose is which


def _rounded(values) -> tuple:
    return tuple((np.round(np.asarray(values, np.float64), 4) + 0.0).tolist())


def _targets_of(dna: DNA, si: int) -> list[tuple]:
    """The driver target of each pose of a solver."""
    return [_rounded(t) for t in E.solver_targets(dna, si)] if len(dna.rbf.solvers[si].raw_control_indices) else []


def _pairs(left_o: dict, left_e: dict) -> dict[int, int]:
    """{edited index: original index} of the {index: what it is known by} that one of each has."""
    def once(d):
        seen: dict = {}
        for i, k in d.items():
            seen.setdefault(k, []).append(i)
        return {k: v[0] for k, v in seen.items() if len(v) == 1 and k is not None}
    o, e = once(left_o), once(left_e)
    return {i: o[k] for k, i in e.items() if k in o}


def _match_solvers(original: DNA, edited: DNA) -> dict[int, int]:
    """{edited solver index: the original's}. A solver is told by its name and its driver joints. One that Replace
    Names gave another name is told by its driver controls and its poses' targets: all of them, or, with poses added
    or changed since, some besides the rest pose, which a new solver on the same joints has too."""
    def known(dna):
        raw = dna.definition.raw_control_names
        out = {}
        for i, s in enumerate(dna.rbf.solvers):
            drivers = tuple(raw[int(c)] for c in s.raw_control_indices if int(c) < len(raw))
            out[i] = (s.name, drivers, tuple(sorted(_targets_of(dna, i))))
        return out

    def rest(target):
        return all(target[k:k + 4] == (0.0, 0.0, 0.0, 1.0) for k in range(0, len(target), 4))

    o, e = known(original), known(edited)
    out: dict[int, int] = {}
    for by in ((0, 1, 2), (1, 2), (0, 1), (1,), (0,)):
        found = _pairs({i: tuple(k[n] for n in by) for i, k in o.items() if i not in out.values()},
                       {i: tuple(k[n] for n in by) for i, k in e.items() if i not in out})
        if 0 not in by:
            found = {i: j for i, j in found.items() if any(not rest(t) for t in set(e[i][2]) & set(o[j][2]))}
        out.update(found)
    return out


def _match_poses(original: DNA, edited: DNA, solvers: dict[int, int]) -> dict[int, int]:
    """{edited RBF pose index: the original's}. What a pose is: its solver and its driver target, which a rename
    keeps (dna_edit.rename_pose). One whose target changed (Set Driver Target, Mirror over it) is told by its name.
    Where the two disagree, and it can't be told whether a pose was renamed or its name given to another one, neither
    is matched, so no pose ever takes another's joints."""
    def places(dna, solver_of):
        out: dict[int, list] = {}
        for si, s in enumerate(dna.rbf.solvers):
            for pi, target in zip((int(p) for p in s.pose_indices), _targets_of(dna, si)):
                out.setdefault(pi, []).append((solver_of(si), target))
        return {i: tuple(sorted(out[i])) if i in out else None for i in range(len(dna.rbf.poses))}

    at_o = places(original, lambda si: si)
    at_e = places(edited, lambda si: solvers.get(si, -1 - si))          # an added solver: no place of the original's
    name_o, name_e = ({i: p.name for i, p in enumerate(d.rbf.poses)} for d in (original, edited))
    out = _pairs({i: (n, at_o[i]) for i, n in name_o.items() if at_o[i] is not None},
                 {i: (n, at_e[i]) for i, n in name_e.items() if at_e[i] is not None})

    def left():
        return ({i: n for i, n in name_o.items() if i not in out.values()},
                {i: n for i, n in name_e.items() if i not in out})

    lo, le = left()
    placed = _pairs({i: at_o[i] for i in lo}, {i: at_e[i] for i in le})
    named, unsure_o, unsure_e = _pairs(lo, le), set(), set()
    for i, j in placed.items():
        k = named.get(i)
        if k is not None and k != j and k not in placed.values():       # its own pose, put where another one was
            continue
        others = [m for m, n in le.items() if n == name_o[j] and m != i and m not in placed]
        if others:                              # renamed, and its name used again, or a new pose where it was
            unsure_o.add(j)
            unsure_e.update((i, *others))
            continue
        out[i] = j
    lo, le = left()
    out.update(_pairs({i: n for i, n in lo.items() if i not in unsure_o},
                      {i: n for i, n in le.items() if i not in unsure_e}))
    return out


def _match(original: DNA, edited: DNA) -> tuple[dict[int, int], dict[int, int]]:
    """({edited solver index: the original's}, {edited pose index: the original's}): which RBF solver and pose of the
    working copy is which of the original, whatever was renamed, added, removed or moved in the lists."""
    if not original.rbf or not edited.rbf:
        return {}, {}
    solvers = _match_solvers(original, edited)
    return solvers, _match_poses(original, edited, solvers)


def _renamed_poses(original: DNA, edited: DNA) -> dict[str, str]:
    """{edited name: original name} of the RBF poses renamed in Blender."""
    return {edited.rbf.poses[i].name: original.rbf.poses[j].name for i, j in _match(original, edited)[1].items()
            if edited.rbf.poses[i].name != original.rbf.poses[j].name}


def _edited_names(original: DNA, edited: DNA, poses: dict[int, int]) -> dict[int, str]:
    """{RBF pose index of the working copy: its name in the original}, or one the original doesn't use."""
    if not edited.rbf:
        return {}
    taken = {p.name for p in original.rbf.poses} if original.rbf else set()
    return {i: original.rbf.poses[poses[i]].name if i in poses else
            f"{p.name} (made in Blender)" if p.name in taken else p.name for i, p in enumerate(edited.rbf.poses)}


def _edited_keys(original: DNA, edited: DNA, poses: dict[int, int]) -> dict[int, str]:
    """control_keys of the working copy, in the original's names. A pose the original doesn't have never gets a key of
    one it has. Nor do the controls poses share, when their names moved along (the Pose Editor of 1.2.0 and before
    took a pose's place in the list for its control's when a head's pose was removed): they drive other poses then."""
    first, keys = _pose_keys(original), _pose_keys(edited, _edited_names(original, edited, poses))
    known = {k: c for c, k in first.items() if k.startswith(SHARED) and k not in _repeated(first) | _repeated(keys)}
    now, was = _pose_links(edited), _pose_links(original)
    if any(i in poses and abs(was[known[k]].get(poses[i], np.inf) - w) > 1e-5
           for c, k in keys.items() if k in known for i, w in now[c].items()):
        keys = {c: f"{k} (another one now)" if k.startswith(SHARED) else k for c, k in keys.items()}
    return control_keys(edited, keys)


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
    """What the list shows for a control: 'jawOpen', 'jawOpen+mouthLeft', 'Pose: <name>', 'Pose control: <name>'."""
    for start, name in ((SHARED, "Pose control: "), (POSE, "Pose: ")):
        if key.startswith(start):
            return name + key[len(start):]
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


def _joint_deltas(dna: DNA) -> dict[int, dict[str, np.ndarray]]:
    """{control: {joint name: its 9 deltas at the control's value 1}}, every control that moves a joint."""
    names = dna.definition.joint_names
    out: dict[int, dict[str, np.ndarray]] = {}
    for g in dna.behavior.joint_groups:
        for col, c in enumerate(g.input_indices):
            per = out.setdefault(int(c), {})
            for row, attr in enumerate(g.output_indices):
                j, k = divmod(int(attr), E.ATTRS)
                if g.values[row, col] != 0 and j < len(names):
                    per.setdefault(names[j], np.zeros(E.ATTRS, np.float64))[k] = g.values[row, col]
    return out


def _by_key(deltas: dict[int, dict], keys: dict[int, str], leave) -> dict[str, dict[str, np.ndarray]]:
    """_joint_deltas under each control's key, without the keys of `leave`."""
    return {keys[c]: d for c, d in deltas.items() if c in keys and keys[c] not in leave}


def _some(names, count: int = 5) -> str:
    """The first names of a list, and how many more there are."""
    names = list(names)
    return ", ".join(names[:count]) + (f" and {len(names) - count} more" if len(names) > count else "")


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
    if new is not None:
        missing = sorted(n for n in changed if n not in cn)
        if missing:
            notes.append(f"Not carried, shape channels the new export doesn't have: {', '.join(missing)}")

    solvers, poses = _match(original, edited)
    ko, ke = control_keys(original), _edited_keys(original, edited, poses)
    kn = control_keys(new) if new is not None else {}
    several = _repeated(ko) | _repeated(ke) | _repeated(kn)
    if original.rbf and edited.rbf:
        for what, pairs, was, now in (("solver", solvers, original.rbf.solvers, edited.rbf.solvers),
                                      ("pose", poses, original.rbf.poses, edited.rbf.poses)):
            renamed = sorted((now[i].name, was[j].name) for i, j in pairs.items() if now[i].name != was[j].name)
            if renamed:
                notes.append(f"Not carried, {what} names: {_some(f'{e} is {o} in the new export' for e, o in renamed)}")
        for why, names in (("you removed", [s.name for j, s in enumerate(original.rbf.solvers)
                                            if j not in solvers.values()]),
                           ("the original doesn't have", [s.name for i, s in enumerate(edited.rbf.solvers)
                                                          if i not in solvers])):
            if names:
                notes.append(f"Not carried, solvers {why}: {_some(names)}")
    by_key: dict[str, list[str]] = {}
    b = edited.behavior
    drives = {}
    for i, o in zip(b.blend_shape_inputs, b.blend_shape_outputs):
        drives.setdefault(ed.blend_shape_channel_names[int(o)], []).append(ke.get(int(i), f"#{int(i)}"))
    # a shape on an expression that had none (expression.ensure_channel): its channel can be made where its control is
    sculpted: dict[str, int] = {}
    for name, idx in meshes.items():
        for c, t in _targets(edited.meshes[idx[1]]).items():
            ch_name = ed.blend_shape_channel_names[c]
            if ch_name not in co and len(t.vertex_indices):
                sculpted[ch_name] = sculpted.get(ch_name, 0) + int((np.abs(t.deltas).max(axis=1) > tt).sum())
    lost = []
    for ch_name in (n for n in ed.blend_shape_channel_names if n not in co):
        keys = drives.get(ch_name, [])
        if keys and not sculpted.get(ch_name):
            continue                            # emptied again: nothing to carry
        if len(keys) == 1 and keys[0] in ko.values() and keys[0] not in several \
                and (new is None or keys[0] in kn.values()):
            changed[ch_name] = sculpted[ch_name]
        else:
            lost.append(ch_name)
    if lost:
        notes.append(f"Not carried, shape channels the original doesn't have: {_some(lost)}")
    for ch_name in changed:
        for key in drives.get(ch_name, [f"channel {ch_name}"]):
            by_key.setdefault(key, []).append(ch_name)
    all_o, all_e = _joint_deltas(original), _joint_deltas(edited)
    jd_o, jd_e = _by_key(all_o, ko, several), _by_key(all_e, ke, several)
    jd_n = _by_key(_joint_deltas(new), kn, several) if new is not None else {}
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
    if original.rbf and edited.rbf:             # those that share their controls (a head's) are no control by name
        removed += {POSE + p.name for j, p in enumerate(original.rbf.poses) if j not in poses.values()} - {*removed}
    if removed:
        notes.append(f"Not carried, controls or poses you removed: {_some(label(k) for k in sorted(removed))}")
    new_controls = sorted({k for k in ke.values() if k not in known}
                          | {POSE + n for i, n in _edited_names(original, edited, poses).items() if i not in poses})
    if new_controls:
        notes.append(f"Not carried, controls or poses the original doesn't have: "
                     f"{_some(label(k) for k in new_controls)}")
    unclear = []
    for key in sorted(several & known & kept):
        was, now = ([deltas.get(c, {}) for c in sorted(keys) if keys[c] == key]
                    for deltas, keys in ((all_o, ko), (all_e, ke)))
        if len(was) != len(now) or any(_differs(x, y, ta) for x, y in zip(now, was)):
            unclear.append(key)
    if unclear:
        notes.append(f"Not carried, the joints of controls that share a name: {_some(label(k) for k in unclear)}")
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
        rs, rp = edited.rbf.solvers, edited.rbf.poses
        tuned = [rs[i].name for i, j in sorted(solvers.items()) if _solver(rs[i]) != _solver(original.rbf.solvers[j])]
        tuned += [f"pose {rp[i].name}" for i, j in sorted(poses.items())
                  if abs(rp[i].scale - original.rbf.poses[j].scale) > 1e-6]
        if tuned:
            notes.append(f"Not carried, Pose Editor settings: {_some(tuned)}. Set them again")
    tw_o, tw_e = _twists(original), _twists(edited)
    twists = [f"{tw_e[k]} (added or changed)" for k in tw_e if k not in tw_o] + \
             [f"{tw_o[k]} (removed or changed)" for k in tw_o if k not in tw_e]
    if twists:
        notes.append(f"Not carried, twist/swing setups: {_some(twists)}. Make them again")
    added_joints = [n for n in ed.joint_names if n not in jo]
    if added_joints:
        notes.append(f"Not carried, joints the original doesn't have: {_some(added_joints)}")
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
    ko, ke, kn = control_keys(original), _edited_keys(original, edited, _match(original, edited)[1]), control_keys(new)
    several = _repeated(ko) | _repeated(ke) | _repeated(kn)
    kn_index = {k: i for i, k in kn.items() if k not in several}
    jd_o, jd_e, jd_n = (_by_key(_joint_deltas(d), k, several) for d, k in ((original, ko), (edited, ke), (new, kn)))
    smallest = tolerances(original, 1e-6)[0]            # what set_joint_column drops, in the DNA's units
    jn = _index(nd.joint_names)
    for e in (e for e in picked if e.kind == EXPRESSION):
        for ch in e.channels:
            if ch in done or (ch in co and ch not in cn):
                continue
            done.add(ch)
            at = cn[ch] if ch in co else X.ensure_channel(out, kn_index[e.key], ch)     # it had no shape: make one
            for name, (io, ie, i_n) in meshes.items():
                size = len(new.meshes[i_n].positions)
                d = _dense(_targets(edited.meshes[ie]).get(ce[ch]), size) - \
                    _dense(_targets(original.meshes[io]).get(co.get(ch)), size)
                if np.abs(d).max(initial=0.0) <= tt:
                    continue
                X.set_target_delta(out, i_n, at, _dense(_targets(new.meshes[i_n]).get(at), size) + d)
            if not any(int(c) == at for c in out.behavior.blend_shape_outputs):
                notes.append(f"{ch}: no control drives it in the new export, so its shape won't show")
        if e.joints:
            if e.key not in kn_index:
                notes.append(f"{e.label}: the new export has no such control, its joints aren't carried")
                continue
            a, b, c = jd_e.get(e.key, {}), jd_o.get(e.key, {}), jd_n.get(e.key, {})
            zero = np.zeros(E.ATTRS)
            result = {jn[j]: c.get(j, zero) + a.get(j, zero) - b.get(j, zero)
                      for j in a.keys() | b.keys() | c.keys() if j in jn}
            E.set_joint_column(out, kn_index[e.key], result, smallest)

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


def join_seam(new_head: DNA, new_body: DNA, head: DNA, body: DNA) -> None:
    """Give the head and the body one normal at each vertex of the neck seam again, after a neutral edit was carried
    onto one or both: each mesh's normals followed its own half of the surface, which would show as a line. As Apply
    Neutral joins them (normals.join), where the new export (`new_head`, `new_body`) gives both one normal and the
    two still meet. `head`, `body`: what reapply made of them; the new export's own DNA for a part that isn't
    written, which is left alone."""
    hs, bs = Space.for_dna(new_head), Space.for_dna(new_body)
    parts = [b for b, m in enumerate(new_body.meshes) if m is not None]
    bodies = [(bs.points(new_body.meshes[b].positions),
               X.boundary_loops(new_body.meshes[b].faces, new_body.meshes[b].layout_positions)) for b in parts]
    met: dict[int, list] = {}
    for k, name in enumerate(new_head.definition.mesh_names):
        m = new_head.meshes[k] if k < len(new_head.meshes) else None
        if m is None or not Nrm.head_skin(name):
            continue
        try:
            verts, which, partners = X.neck_seam(hs.points(m.positions), X.boundary_loops(m.faces, m.layout_positions),
                                                 bodies, SEAM_PAIR_M)
        except ValueError:                  # this LOD doesn't meet the body in the export either
            continue
        b = parts[which]
        gap = np.linalg.norm(hs.points(head.meshes[k].positions[verts])
                             - bs.points(body.meshes[b].positions[partners]), axis=1)
        rows = Nrm.agree(m, verts, hs.C, new_body.meshes[b], partners, bs.C) & (gap <= SEAM_PAIR_M)
        met.setdefault(b, []).append((k, verts, partners, rows))
    for b, seams in met.items():
        if head is new_head:                # only the body is written: it takes the head's
            k, verts, partners, rows = seams[0]
            Nrm.join(head.meshes[k], head.meshes[k], hs.C, [(body.meshes[b], partners, verts, bs.C, rows)])
        else:
            Nrm.join(new_body.meshes[b], body.meshes[b], bs.C,
                     [(head.meshes[k], verts, partners, hs.C, rows) for k, verts, partners, rows in seams])
