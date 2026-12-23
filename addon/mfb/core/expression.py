"""Expression Editor maths (numpy only, no bpy).

- Expression graph: raw expressions and the PSD correctives built from them.
- Corrective shapes: a sculpt made on the posed face is turned into a rest-space blend shape
  delta by undoing the skinning, per vertex: d_rest = (sum_i w_i A_i)^-1 d_posed, with A_i the
  linear part of joint i's pose-from-rest matrix.
- Blend shape targets: read, add to, create.
- Joint matching (least squares): after the neutral face changes, each joint moves by the
  skin-weighted mean of its vertices' displacement (minimises sum w^2 |dv - t|^2).
- LOD transfer: carry a LOD0 displacement to another LOD with inverse-distance weights.
- Neck seam: the head's open boundary paired with the body's, and holding it there through a neutral edit.
- LOD reach: what each expression still moves at a lower level of detail (shapes, joints, wrinkle maps).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..dna.reader import DNA, BlendShapeTarget
from . import dna_edit as E


# --------------------------------------------------------------------------- graph


@dataclass
class Expression:
    control: int
    name: str
    inputs: list[int] = field(default_factory=list)       # PSD: the controls it multiplies
    is_psd: bool = False


def expression_graph(dna: DNA) -> dict[int, Expression]:
    """Every raw CTRL_expressions control and every PSD corrective, keyed by control index."""
    d, b = dna.definition, dna.behavior
    graph: dict[int, Expression] = {}
    for i, n in enumerate(d.raw_control_names):
        obj, _, attr = n.partition(".")
        if obj == "CTRL_expressions":
            graph[i] = Expression(i, attr)
    rows, cols = b.psd_rows.astype(int), b.psd_columns.astype(int)
    for r in np.unique(rows):
        ins = [int(c) for c in cols[rows == r]]
        names = [graph[c].name if c in graph else (d.raw_control_names[c] if c < len(d.raw_control_names) else f"pose{c}")
                 for c in ins]
        graph[int(r)] = Expression(int(r), "+".join(names), ins, True)
    return graph


def upstream(graph: dict[int, Expression], control: int) -> list[int]:
    e = graph.get(control)
    return [c for c in (e.inputs if e else []) if c in graph]


def downstream(graph: dict[int, Expression], control: int) -> list[int]:
    return [c for c, e in graph.items() if control in e.inputs]


def pose_set(graph: dict[int, Expression], control: int) -> frozenset[int]:
    """The controls an expression's pose sets: its inputs for a corrective, itself otherwise."""
    e = graph.get(control)
    return frozenset(e.inputs) if e is not None and e.is_psd else frozenset((control,))


def raw_inputs(graph: dict[int, Expression], control: int, raw_count: int) -> set[int] | None:
    """The raw controls that pose an expression at full weight: itself for a raw control, the inputs of a corrective.
    None when an input of a corrective is no raw control: an RBF pose or ML control (driven by joints), or another
    corrective (RigLogic weighs every corrective from the controls before correctives, core/riglogic.py, so one
    that reads another never fires). Raw attributes can't pose it."""
    e = graph.get(control)
    if e is None or not e.is_psd:
        return {control} if control < raw_count else None
    if any(c >= raw_count for c in e.inputs):
        return None
    return set(e.inputs)


def apply_order(graph: dict[int, Expression], controls, raw_count: int) -> list[int]:
    """Controls in the order to apply new shapes to them. A corrective fires in the pose of every expression whose
    raw controls include its own, so it goes first: by how many raw controls pose each, then by name. Each shape is
    then taken against a head that already has the new shapes of everything firing in its pose."""
    def size(c: int) -> int:
        raw = raw_inputs(graph, c, raw_count)
        return len(raw) if raw is not None else raw_count + 1
    return sorted(controls, key=lambda c: (size(c), graph[c].name if c in graph else "", c))


def channels_for(dna: DNA, control: int) -> list[int]:
    b = dna.behavior
    return [int(o) for i, o in zip(b.blend_shape_inputs, b.blend_shape_outputs) if int(i) == control]


# --------------------------------------------------------------------------- blend shapes


def target_delta(dna: DNA, mesh_index: int, channel: int) -> np.ndarray:
    """Dense (P, 3) delta of a channel on a mesh (zeros if the mesh has no target for it)."""
    m = dna.meshes[mesh_index]
    out = np.zeros((len(m.positions), 3), np.float32)
    for t in m.blend_shapes:
        if t.channel == channel:
            out[t.vertex_indices] = t.deltas
    return out


def shapes_at_lod(dna: DNA, mesh_index: int, lod: int = 0) -> dict[int, np.ndarray]:
    """{control: dense (P, 3) what its blend shapes add to a mesh at `lod`}, as RigLogic reads them: the targets of
    the channels it drives in the rows read there (the last row of a channel counts). A control with no channel, or
    whose channels have no target on the mesh, isn't in it: a channel added and emptied again counts as none. Raises
    ValueError for a target whose deltas and vertices aren't paired one to one (a damaged file): read as they are,
    a single delta would move every vertex listed, and deltas with no vertex nothing."""
    b = dna.behavior
    n = _rows(b.blend_shape_lods, lod)
    driver = {int(o): int(i) for i, o in zip(b.blend_shape_inputs[:n], b.blend_shape_outputs[:n])}
    m = dna.meshes[mesh_index]
    out: dict[int, np.ndarray] = {}
    for t in m.blend_shapes:
        if len(t.deltas) != len(t.vertex_indices) or (len(t.deltas) and np.shape(t.deltas)[1:] != (3,)):
            raise ValueError(f"the blend shape of channel {int(t.channel)} on mesh {mesh_index} has "
                             f"{len(t.deltas)} deltas for {len(t.vertex_indices)} vertices")
        c = driver.get(int(t.channel))
        if c is None or not len(t.vertex_indices):
            continue
        if c not in out:
            out[c] = np.zeros((len(m.positions), 3), np.float64)
        out[c][np.asarray(t.vertex_indices, np.int64)] += t.deltas
    return out


def set_target_delta(dna: DNA, mesh_index: int, channel: int, dense: np.ndarray, eps: float | None = None) -> None:
    """Store a dense delta as a sparse target (creating or removing the target as needed). A vertex that moves `eps`
    or less, in the DNA's units, is left out: a ten-thousandth of a millimetre by default."""
    m = dna.meshes[mesh_index]
    if eps is None:
        eps = 1e-7 if dna.descriptor.translation_unit == "m" else 1e-5
    idx = np.nonzero(np.abs(dense).max(axis=1) > eps)[0].astype(np.uint32)
    for k, t in enumerate(m.blend_shapes):
        if t.channel == channel:
            if len(idx):
                t.vertex_indices, t.deltas = idx, dense[idx].astype(np.float32)
            else:
                del m.blend_shapes[k]
            return
    if len(idx):
        m.blend_shapes.append(BlendShapeTarget(channel, idx, dense[idx].astype(np.float32)))
        d = dna.definition
        pairs = set(zip(d.mesh_blend_shape_from.tolist(), d.mesh_blend_shape_to.tolist()))
        if (mesh_index, channel) not in pairs:
            d.mesh_blend_shape_from = np.append(d.mesh_blend_shape_from, mesh_index).astype(np.uint16)
            d.mesh_blend_shape_to = np.append(d.mesh_blend_shape_to, channel).astype(np.uint16)


def ensure_channel(dna: DNA, control: int, name: str) -> int:
    """Blend shape channel driven by `control`; created (on every LOD) if there is none."""
    have = channels_for(dna, control)
    if have:
        return have[0]
    d, b = dna.definition, dna.behavior
    d.blend_shape_channel_names.append(name)
    ch = len(d.blend_shape_channel_names) - 1
    # RigLogic reads the first blend_shape_lods[lod] rows at a LOD, none at a LOD without a count: a row every LOD
    # reads goes before the first row one of them leaves out
    lods = b.blend_shape_lods.astype(np.int64)
    lods = np.concatenate([lods, np.zeros(max(0, dna.descriptor.lod_count - len(lods)), np.int64)])
    at = int(lods.min()) if len(lods) else len(b.blend_shape_inputs)
    b.blend_shape_inputs = np.insert(b.blend_shape_inputs, at, control).astype(np.uint16)
    b.blend_shape_outputs = np.insert(b.blend_shape_outputs, at, ch).astype(np.uint16)
    b.blend_shape_lods = (lods + 1).astype(np.uint16) if len(lods) \
        else np.full(dna.descriptor.lod_count, len(b.blend_shape_inputs), np.uint16)
    lm = d.lod_blend_shapes
    if lm.indices:
        lm.indices = [np.append(row, ch).astype(np.uint16) for row in lm.indices]
    else:
        lm.lods, lm.indices = np.zeros(dna.descriptor.lod_count, np.uint16), [np.array([ch], np.uint16)]
    return ch


# --------------------------------------------------------------------------- corrective shapes


def skinning_linear(weights: list[np.ndarray], joints: list[np.ndarray], joint_linear: np.ndarray) -> np.ndarray:
    """(P, 3, 3): per-vertex blend of joint 3x3 pose-from-rest matrices (joint_linear[j]), by each vertex's share of
    its total weight, as an Armature modifier does. The identity for a vertex with no weight: no joint moves it."""
    P = len(weights)
    k = max((len(w) for w in weights), default=0)
    W = np.zeros((P, k), np.float64); J = np.zeros((P, k), np.intp)
    for v, (w, j) in enumerate(zip(weights, joints)):
        W[v, :len(w)] = w; J[v, :len(j)] = j
    total = W.sum(axis=1)
    skinned = total > 1e-9
    W[skinned] /= total[skinned, None]
    out = np.einsum("pk,pkij->pij", W, joint_linear[J])
    out[~skinned] = np.eye(3)
    return out


def corrective_delta(posed_delta: np.ndarray, skin_linear: np.ndarray) -> np.ndarray:
    """Rest-space delta that produces `posed_delta` once the skinning is applied."""
    inv = np.linalg.inv(skin_linear + np.eye(3) * 1e-9)
    return np.einsum("pij,pj->pi", inv, posed_delta)


def keep_shares(graph, control: int, strength: float = 1.0, locked: set[int] | None = None) -> dict[int, float]:
    """{corrective: the multiple of an edit of `control` that Keep Combinations adds to it}, for every corrective
    firing in a pose the edited expression fires in (its inputs contain the edited expression's controls). In a
    corrective's pose, the correctives whose inputs are a subset of its own fire too, so each takes the edit minus
    what those smaller ones already took back: a three-way corrective is not compensated once per two-way corrective
    inside it. A locked corrective takes nothing back (0), and the larger ones take back its part."""
    edited = pose_set(graph, control)
    down = sorted((c for c, e in graph.items() if e.is_psd and c != control and edited < pose_set(graph, c)),
                  key=lambda c: (len(pose_set(graph, c)), c))
    taken: dict[int, float] = {}
    for c in down:
        inside = pose_set(graph, c)
        share = -strength - sum(t for d, t in taken.items() if pose_set(graph, d) < inside)
        taken[c] = 0.0 if locked and c in locked else share
    return taken


def keep_left(graph, shares: dict[int, float], pose) -> float:
    """The multiple of the edit left in `pose` (a set of controls, each at 1, the edited expression's among them)
    after Keep Combinations: the edit itself, plus the share of every corrective firing there."""
    pose = frozenset(pose)
    return 1.0 + sum(t for d, t in shares.items() if pose_set(graph, d) <= pose)


def keep_overlaps(graph, control: int, raw_count: int, strength: float = 1.0,
                  locked: set[int] | None = None) -> list[tuple[frozenset[int], float]]:
    """[(pose, multiple of the edit left there, every control of the pose at 1)] for the poses Keep Combinations
    can't keep, worst first. Two kinds:
    - two correctives it changes fire together and no corrective has their combined inputs, so nothing balances
      what both take back: with only the two-way correctives, an edit of mouthCornerPullL is taken back twice (-1)
      in mouthCornerPullL+mouthCornerPullR+jawOpen;
    - a locked corrective's own pose, when the smaller correctives it would have balanced take the edit back more
      than once.
    A pose is listed when the edit is reversed there (less than 0 left) or more of it is left than in a corrective's
    own pose (1 - strength); a locked corrective's own pose only when reversed (a lock leaves the edit showing).
    Only combinations of two correctives are checked, and only correctives raw controls can pose (raw_inputs): with
    more of them at once, a pose can be further off."""
    shares = keep_shares(graph, control, strength, locked)
    bit = {c: 1 << i for i, c in enumerate(sorted({c for d in shares for c in pose_set(graph, d)}))}

    def mask(pose) -> int:
        return sum(bit[c] for c in pose)
    poseable = {c: mask(pose_set(graph, c)) for c in shares if raw_inputs(graph, c, raw_count) is not None}
    taken = [(mask(pose_set(graph, d)), t) for d, t in shares.items() if t]      # poses as bit masks, for speed
    held = {m for c, m in poseable.items() if not (locked and c in locked)}   # the poses Keep keeps
    stuck = {m for c, m in poseable.items() if locked and c in locked}        # locked correctives' own poses
    moving = [m for c, m in poseable.items() if abs(shares[c]) >= 1e-9]
    promise = 1.0 - strength

    def left(pose: int) -> float:
        return 1.0 + sum(t for m, t in taken if m & ~pose == 0)
    out: dict[int, float] = {}
    for pose in stuck - held:
        if (x := left(pose)) < -1e-6:
            out[pose] = x
    for i, a in enumerate(moving):
        for b in moving[i + 1:]:
            pose = a | b
            if pose in held or pose in out:
                continue
            x = left(pose)
            if (x < -1e-6 if pose in stuck else x < -1e-6 or x > promise + 1e-6):
                out[pose] = x
    controls = {m: c for c, m in bit.items()}
    found = [(frozenset(controls[1 << k] for k in range(pose.bit_length()) if pose >> k & 1), x)
             for pose, x in out.items()]
    return sorted(found, key=lambda kv: (-abs(kv[1]), sorted(kv[0])))


def pose_name(graph, pose) -> str:
    """A pose's controls by name, joined with '+'."""
    return "+".join(sorted(graph[c].name if c in graph else str(c) for c in pose))


def propagate(dna: DNA, graph, control: int, mesh_index: int, rest_delta: np.ndarray, *, mode: str = "KEEP",
              strength: float = 1.0, locked: set[int] | None = None,
              joint_delta: dict[int, np.ndarray] | None = None) -> list[int]:
    """Push an expression edit into its downstream correctives: its shape, and what it changed in the joints the
    expression moves (`joint_delta`, {joint: 9 values}). RigLogic adds up both, so a corrective that takes the same
    share of both back leaves its pose exactly as before.

    KEEP: change each corrective firing in a pose the edited expression fires in by its share (keep_shares), so each
    corrective's own pose looks as before. A pose where two of them fire with no corrective of their own can't be
    kept that way (keep_overlaps). CARRY: leave correctives alone, so the edit shows in every combination.
    """
    if mode != "KEEP" or strength == 0:
        return []
    changed = []
    shares = {c: s for c, s in keep_shares(graph, control, strength, locked).items() if abs(s) >= 1e-9}
    for c, share in shares.items():
        ch = ensure_channel(dna, c, graph[c].name)
        cur = target_delta(dna, mesh_index, ch)
        set_target_delta(dna, mesh_index, ch, cur + share * rest_delta)
        changed.append(c)
    add_joint_columns(dna, joint_delta or {}, shares)
    return changed


def joint_change(before: dict[int, np.ndarray], after: dict[int, np.ndarray]) -> dict[int, np.ndarray]:
    """What changed from one joint column (dna_edit.joint_column) to another: {joint: 9 values}, the changed only."""
    zero = np.zeros(E.ATTRS, np.float32)
    delta = {j: np.asarray(after.get(j, zero)) - np.asarray(before.get(j, zero)) for j in set(before) | set(after)}
    return {j: v for j, v in sorted(delta.items()) if np.any(v)}


def add_joint_columns(dna: DNA, delta: dict[int, np.ndarray], factors: dict[int, float],
                      tolerance: float = 1e-6) -> None:
    """Add to what each control of `factors` ({control: factor}) does to the joints its factor x `delta` ({joint: 9
    values}). As dna_edit.set_joint_column on each, but all at once: jawOpen moves 670 joints and has 157
    correctives."""
    if not delta or not factors:
        return
    joints = len(dna.definition.joint_names)
    todo = np.zeros(joints * E.ATTRS, np.float32)
    for j, v in delta.items():
        todo[j * E.ATTRS:(j + 1) * E.ATTRS] = v
    rows = {int(a) for g in dna.behavior.joint_groups for a in g.output_indices}
    if not rows.issuperset(np.flatnonzero(todo).tolist()):          # a joint attribute nothing moves yet needs a row
        for c, factor in factors.items():
            column = E.joint_column(dna, c)
            for j, v in delta.items():
                add = np.float32(factor) * np.asarray(v, np.float32)
                column[j] = column.get(j, np.zeros(E.ATTRS, np.float32)) + add
            E.set_joint_column(dna, c, column)
        return
    controls, share = np.array(list(factors), np.int64), np.array(list(factors.values()), np.float32)
    for g in reversed(dna.behavior.joint_groups):                   # of two rows for one attribute, the last counts
        out = g.output_indices.astype(np.int64)
        at = np.flatnonzero(todo[out])
        if not len(at):
            continue
        new = controls[~np.isin(controls, g.input_indices)]
        if len(new):
            g.input_indices = np.append(g.input_indices, new).astype(np.uint16)
            g.values = np.concatenate([g.values, np.zeros((len(out), len(new)), np.float32)], axis=1)
        where = {int(c): k for k, c in reversed(list(enumerate(g.input_indices)))}
        cols = np.array([where[int(c)] for c in controls], np.intp)
        moved = g.values[np.ix_(at, cols)] + todo[out[at], None] * share[None, :]
        moved[np.abs(moved) < tolerance] = 0.0
        g.values[np.ix_(at, cols)] = moved
        todo[out[at]] = 0.0
        keep = np.ones(len(g.input_indices), bool)
        keep[cols] = np.any(g.values[:, cols], axis=0)
        g.input_indices, g.values = g.input_indices[keep], g.values[:, keep]


# --------------------------------------------------------------------------- neutral, joints, LODs


SAME_PLACE_CM = 1e-4       # joints nearer than this (1 µm) are at one place, as the DNA put them


def same_place(dna: DNA) -> float:
    """SAME_PLACE_CM in the DNA's units (its translations are in cm or in m)."""
    from .space import UNIT_TO_METRES
    return SAME_PLACE_CM / 100.0 / UNIT_TO_METRES.get(dna.descriptor.translation_unit, 0.01)


def _joints_at(dna: DNA) -> np.ndarray:
    """(J, 3) where the joints are at rest, in the DNA's space."""
    from .skeleton import local_matrices, world_matrices
    d = dna.definition
    return world_matrices(local_matrices(d.neutral_translations, d.neutral_rotations,
                                         degrees=dna.descriptor.rotation_unit == "degrees"), d.joint_parents)[:, :3, 3]


def _skinned(dna: DNA, mesh_index: int, min_weight: float) -> np.ndarray:
    """(J bools) the joints that some vertex of the mesh follows, by a weight of `min_weight` at least."""
    out = np.zeros(len(dna.definition.joint_names), bool)
    for w, j in zip(dna.meshes[mesh_index].skin_weights, dna.meshes[mesh_index].skin_joints):
        w = np.asarray(w)
        out[np.asarray(j)[(w >= min_weight) & (w > 0)]] = True
    return out


def shared_pivots(dna: DNA, mesh_index: int, rest: np.ndarray | None = None,
                  min_weight: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
    """(joints no vertex of the mesh follows, for each the one some do at its very place): the pairs the DNA puts on
    one pivot, such as the lower lip's turn on the jaw's hinge. Where they are is told by `rest` (J, 3, DNA units): the
    joints of the DNA the character was assembled from, which has them together even where an earlier edit pulled
    them apart; the DNA's own joints by default."""
    ok = _skinned(dna, mesh_index, min_weight)
    lone, has = np.flatnonzero(~ok), np.flatnonzero(ok)
    if not (len(lone) and len(has)):
        return np.zeros(0, np.intp), np.zeros(0, np.intp)
    at = _joints_at(dna) if rest is None else np.asarray(rest, np.float64)
    gap = np.linalg.norm(at[lone][:, None, :] - at[has][None, :, :], axis=2)
    k = gap.argmin(1)
    twin = gap[np.arange(len(lone)), k] <= same_place(dna)
    return lone[twin], has[k[twin]]


def rejoin(dna: DNA, mesh_index: int, moves: np.ndarray, rest: np.ndarray | None = None,
           keep: np.ndarray | None = None) -> np.ndarray:
    """`moves` (J, 3, DNA units, for the DNA's joints as they are), each pair of shared_pivots that is apart ending at
    one place: the first goes where the second does. That puts back a pivot an earlier edit pulled apart (a wrap of
    1.1.0 moved the lower lip's turn with the teeth, away from the jaw's hinge). `keep` (J bools): joints left with
    their move, such as those shared with the body, or those a part carries. Changes `moves` and returns it."""
    lone, twin = shared_pivots(dna, mesh_index, rest)
    if keep is not None:
        lone, twin = lone[~keep[lone]], twin[~keep[lone]]
    if len(lone):
        at = _joints_at(dna)
        apart = np.linalg.norm(at[twin] - at[lone], axis=1) > same_place(dna)
        lone, twin = lone[apart], twin[apart]
        moves[lone] = at[twin] + moves[twin] - at[lone]
    return moves


def match_joints(dna: DNA, mesh_index: int, displacement: np.ndarray, min_weight: float = 0.05,
                 fixed: np.ndarray | None = None, rest: np.ndarray | None = None) -> np.ndarray:
    """Least-squares joint moves (J, 3) for a neutral-mesh displacement (P, 3), in DNA units. `fixed` (J bools):
    joints that don't move (those the head shares with the body), whatever their vertices do. A joint no vertex
    follows moves as the one at its very place that some do (the lower lip's turn at the jaw's hinge; see
    shared_pivots, which `rest` goes to), else as the mean of its descendants that some do, else as its parent. To
    also put back together a pair that is apart, see rejoin."""
    m = dna.meshes[mesh_index]
    J = len(dna.definition.joint_names)
    num = np.zeros((J, 3)); den = np.zeros(J)
    for v, (w, j) in enumerate(zip(m.skin_weights, m.skin_joints)):
        w2 = np.where(w >= min_weight, w * w, 0.0)
        np.add.at(num, j, w2[:, None] * displacement[v])
        np.add.at(den, j, w2)
    out = np.zeros((J, 3))
    ok = den > 0
    out[ok] = num[ok] / den[ok, None]
    # joints with no skinned vertices: the move of a skinned one at their very place (two joints the DNA puts on one
    # pivot stay on it; one that doesn't move keeps the other there too), else the mean of their skinned descendants,
    # else their parent's move
    from .skeleton import topo_order
    d = dna.definition
    set_ = ok.copy()
    lone, twin = shared_pivots(dna, mesh_index, rest, min_weight)
    held = np.zeros(J, bool) if fixed is None else np.asarray(fixed, bool)
    out[lone] = np.where(held[twin, None], 0.0, out[twin])
    set_[lone] = True
    parents = d.joint_parents
    order = topo_order(parents)
    acc = np.where(ok[:, None], out, 0.0); cnt = ok.astype(float)
    for j in reversed(order):
        p = int(parents[j])
        if p != j:
            acc[p] += acc[j]; cnt[p] += cnt[j]
    for j in order:
        if set_[j]:
            continue
        p = int(parents[j])
        if cnt[j] > 0:
            out[j] = acc[j] / cnt[j]
        elif p != j:
            out[j] = out[p]
    if fixed is not None:
        out[np.asarray(fixed, bool)] = 0.0
    return out


def apply_joint_moves(dna: DNA, world_moves: np.ndarray) -> None:
    """Move joints by world-space (DNA units) offsets, rewriting their local neutral translations."""
    from .skeleton import local_matrices, world_matrices
    d = dna.definition
    deg = dna.descriptor.rotation_unit == "degrees"
    world = world_matrices(local_matrices(d.neutral_translations, d.neutral_rotations, degrees=deg), d.joint_parents)
    new_pos = world[:, :3, 3] + world_moves
    t = np.array(d.neutral_translations, np.float64)
    for j, p in enumerate(d.joint_parents):
        p = int(p)
        if p == j:
            t[j] = new_pos[j]
        else:
            t[j] = world[p, :3, :3].T @ (new_pos[j] - new_pos[p])
    # a joint that goes with its parent (or a root that stays) keeps its translation exactly, not to a rounding
    parents = np.asarray(d.joint_parents, np.int64)
    ahead = np.where((parents == np.arange(len(parents)))[:, None], 0.0, world_moves[parents])
    same = np.all(world_moves == ahead, axis=1)
    t[same] = d.neutral_translations[same]
    d.neutral_translations = t.astype(np.float32)


def lod_transfer(source_rest: np.ndarray, source_delta: np.ndarray, target_rest: np.ndarray, k: int = 4,
                 nearest=None) -> np.ndarray:
    """Carry a displacement from one LOD to another by inverse-distance weighting of the k nearest
    source vertices. `nearest(points, k)` -> (indices, distances) may be supplied (e.g. a KD-tree)."""
    if nearest is None:
        def nearest(points, kk):
            idx = np.zeros((len(points), kk), np.intp); dist = np.zeros((len(points), kk))
            for s in range(0, len(points), 512):
                block = points[s:s + 512]
                d2 = ((block[:, None, :] - source_rest[None, :, :]) ** 2).sum(-1)
                part = np.argpartition(d2, kk, axis=1)[:, :kk]
                idx[s:s + 512] = part
                dist[s:s + 512] = np.sqrt(np.take_along_axis(d2, part, 1))
            return idx, dist
    idx, dist = nearest(target_rest, k)
    w = 1.0 / np.maximum(dist, 1e-6)
    w /= w.sum(axis=1, keepdims=True)
    return np.einsum("pk,pki->pi", w, source_delta[idx])


def boundary_loops(faces, layout_positions) -> list[np.ndarray]:
    """The open boundaries of a mesh (its edges that only one face uses), as the position indexes of each connected
    loop. `faces` are layout indexes per face, as a DNA mesh stores them."""
    lp = np.asarray(layout_positions, np.int64)
    if not len(faces):
        return []
    ring = [lp[np.asarray(f, np.int64)] for f in faces]
    a = np.concatenate(ring)
    b = np.concatenate([np.roll(r, -1) for r in ring])
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    keep = lo != hi
    n = int(hi.max()) + 1
    edges, count = np.unique(lo[keep] * n + hi[keep], return_counts=True)
    edges = edges[count == 1]
    parent = np.arange(n)

    def root(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for x, y in zip((edges // n).tolist(), (edges % n).tolist()):
        rx, ry = root(x), root(y)
        if rx != ry:
            parent[rx] = ry
    loops: dict[int, list[int]] = {}
    for v in sorted(set((edges // n).tolist()) | set((edges % n).tolist())):
        loops.setdefault(root(v), []).append(v)
    return [np.array(v, np.intp) for v in loops.values()]


def neck_seam(head_points: np.ndarray, head_loops: list[np.ndarray], bodies: list[tuple[np.ndarray, list]],
              tol: float) -> tuple[np.ndarray, int, np.ndarray]:
    """Pair a head mesh's open boundary with one body mesh's (`bodies`: (points, boundary loops) per body mesh, all
    points in one space): (head vertices, which body mesh, the body vertex of each). A head loop counts when one of
    its vertices is within `tol` of the body mesh's boundary, and then all of them must be, each with a body vertex
    of its own, and the body loops they touch must be covered whole (a head LOD and the body LOD cut to fit it). Of
    the body meshes that fit, the one pairing the most vertices wins. Raises ValueError, saying why, when none
    fits."""
    head_points = np.asarray(head_points, np.float64)
    hb = np.concatenate(head_loops) if head_loops else np.zeros(0, np.intp)
    loop_of = np.concatenate([np.full(len(v), i) for i, v in enumerate(head_loops)]) if head_loops else hb
    best, why = None, "the head mesh has no open boundary" if not len(hb) else "no open boundary of the head "                                                                              "meets one of the body's"
    for which, (points, loops) in enumerate(bodies):
        if not len(hb) or not loops:
            continue
        bb = np.concatenate(loops)
        points = np.asarray(points, np.float64)
        d = np.linalg.norm(head_points[hb][:, None, :] - points[bb][None, :, :], axis=2)
        near, dist = d.argmin(1), d.min(1)
        hit = dist <= tol
        if not hit.any():
            continue
        touched = np.unique(loop_of[hit])
        sel = np.isin(loop_of, touched)
        if not hit[sel].all():
            why = f"{int((~hit[sel]).sum())} vertices of the head's neck boundary are off the body's"
            continue
        partners = bb[near[sel]]
        if len(np.unique(partners)) != len(partners):
            why = "two vertices of the head's neck boundary meet the same body vertex"
            continue
        spare = sum(len(v) for v in loops if np.isin(v, partners).any()) - len(partners)
        if spare:
            why = f"the head's neck boundary covers only part of the body's ({spare} of its vertices are left)"
            continue
        score = (int(sel.sum()), -float(dist[sel].mean()))
        if best is None or score > best[0]:
            best = (score, hb[sel], which, partners)
    if best is None:
        raise ValueError(why)
    return best[1], best[2], best[3]


def hold_seam(rest: np.ndarray, new: np.ndarray, seam: np.ndarray, targets: np.ndarray, radius: float) -> np.ndarray:
    """`new` (P, 3) with the seam vertices (`seam`, indexes) put on `targets`, and every vertex within `radius` of the
    seam (measured on `rest`) moved by its nearest seam vertex's correction, fading smoothly to none at `radius`."""
    out = np.array(new, np.float64)
    seam = np.asarray(seam, np.intp)
    if not len(seam):
        return out
    corr = np.asarray(targets, np.float64) - out[seam]
    rest = np.asarray(rest, np.float64)
    anchors = rest[seam]
    near = np.zeros(len(rest), np.intp); dist = np.zeros(len(rest))
    for a in range(0, len(rest), 4096):
        d = np.linalg.norm(rest[a:a + 4096, None, :] - anchors[None, :, :], axis=2)
        near[a:a + 4096] = d.argmin(1)
        dist[a:a + 4096] = d.min(1)
    t = np.clip(dist / radius, 0.0, 1.0) if radius > 0 else (dist > 0).astype(np.float64)
    fade = 1.0 - t * t * (3.0 - 2.0 * t)          # 1 on the seam, 0 from `radius` on (smoothstep)
    out += fade[:, None] * corr[near]
    out[seam] = targets
    return out


def copy_expression_joints(dna: DNA, source: int, target: int) -> int:
    col = E.joint_column(dna, source)
    E.set_joint_column(dna, target, col)
    return len(col)


def set_skin_weights(dna: DNA, mesh_index: int, weights: list[np.ndarray], joints: list[np.ndarray]) -> None:
    m = dna.meshes[mesh_index]
    max_inf = m.max_influences or 8
    new_w, new_j = [], []
    for w, j in zip(weights, joints):
        order = np.argsort(-w)[:max_inf]
        w, j = np.asarray(w)[order], np.asarray(j)[order]
        keep = w > 1e-6
        w, j = w[keep], j[keep]
        s = w.sum()
        new_w.append((w / s if s > 0 else w).astype(np.float32)); new_j.append(j.astype(np.uint16))
    m.skin_weights, m.skin_joints = new_w, new_j


# --------------------------------------------------------------------------- levels of detail


@dataclass
class LODReach:
    """What each control moves at one level of detail. The arrays are indexed by control (raw, PSD, ...)
    and count distinct blend shape channels, joints and animated (wrinkle) maps; the totals count them
    for the whole rig."""
    lod: int
    shapes: np.ndarray
    joints: np.ndarray
    maps: np.ndarray
    shapes_total: int
    joints_total: int
    maps_total: int


def _rows(lods: np.ndarray, lod: int) -> int:
    return int(lods[lod]) if lod < len(lods) else 0


def _for_lod(mapping, lod: int) -> np.ndarray | None:
    return mapping.for_lod(lod).astype(np.int64) if lod < len(mapping.lods) else None


def _twist_swing_writes(dna: DNA) -> dict[int, tuple[tuple, bool]]:
    """Per twist or swing output joint, the driver controls of the setup that writes its rotation last, and
    whether that rotation moves. As core.rbf.TwistSwingEval: one swing and one twist per driver (the last ones
    given), drivers in turn, a driver's swing outputs and then its twist outputs; a twist output with blend weight
    1 always gets the rest rotation."""
    ts = dna.twist_swing
    setups: dict[tuple, dict] = {}
    for kind, items in (("swing", ts.swings if ts else []), ("twist", ts.twists if ts else [])):
        for s in items:
            setups.setdefault(tuple(int(i) for i in s.input_control_indices), {})[kind] = s
    final: dict[int, tuple[tuple, bool]] = {}
    for key, parts in setups.items():
        for kind in ("swing", "twist"):
            s = parts.get(kind)
            for w, j in zip(s.blend_weights if s else [], s.output_joint_indices if s else []):
                final[int(j)] = (key, kind == "swing" or float(w) != 1.0)
    return final


def _uncovered(lo: float, hi: float, spans: list[tuple[float, float]]) -> bool:
    """Whether some of [lo, hi] lies outside every closed interval in spans."""
    if lo == hi:
        return not any(a <= lo <= b for a, b in spans)
    x = lo
    for a, b in sorted(spans):
        if b < x:
            continue
        if a > x:
            return True
        x = max(x, b)
        if x >= hi:
            return False
    return x < hi


def _first_match(am, n: int) -> np.ndarray:
    """Rows of the first n of a conditional table that can be the first matching row of their run (consecutive
    rows with the same input and output), which is the only one RigLogic uses for an input value."""
    inp, out = am.input_indices[:n], am.output_indices[:n]
    lo = np.minimum(am.from_values[:n], am.to_values[:n])
    hi = np.maximum(am.from_values[:n], am.to_values[:n])
    usable = np.ones(n, bool)
    start = 0
    for r in range(1, n + 1):
        if r == n or inp[r] != inp[r - 1] or out[r] != out[r - 1]:
            for k in range(start + 1, r):          # runs of one row, the usual case, need nothing
                usable[k] = _uncovered(float(lo[k]), float(hi[k]),
                                       [(float(lo[q]), float(hi[q])) for q in range(start, k)])
            start = r
    return usable


def _per_control(controls: np.ndarray, targets: np.ndarray, size: int) -> np.ndarray:
    """Distinct targets per control, from parallel arrays of (control, target)."""
    if not len(controls):
        return np.zeros(size, np.int64)
    span = int(targets.max()) + 1
    pairs = np.unique(controls * span + targets)         # one key per (control, target)
    return np.bincount(pairs // span, minlength=size)


def _shape_rows(dna: DNA, lod: int) -> tuple[np.ndarray, np.ndarray]:
    """(control, channel) of the blend shape rows RigLogic uses at `lod`: of its first rows, the last one per channel,
    and only channels a mesh of the LOD has a target for (when every such mesh was read with its blend shapes; else
    the rows are all we know)."""
    d, b = dna.definition, dna.behavior
    n = _rows(b.blend_shape_lods, lod)
    s_in, s_out = b.blend_shape_inputs[:n].astype(np.int64), b.blend_shape_outputs[:n].astype(np.int64)
    _, last = np.unique(s_out[::-1], return_index=True)          # the last row per channel is the one that counts
    keep = np.sort(len(s_out) - 1 - last)
    s_in, s_out = s_in[keep], s_out[keep]
    mesh_ids = _for_lod(d.lod_meshes, lod)
    meshes = [dna.meshes[m] if m < len(dna.meshes) else None for m in (mesh_ids if mesh_ids is not None else [])]
    if mesh_ids is not None and all(m is not None and m.complete for m in meshes):   # else rows are all we know
        keep = np.isin(s_out, np.array(sorted({t.channel for m in meshes for t in m.blend_shapes}), np.int64))
        s_in, s_out = s_in[keep], s_out[keep]
    return s_in, s_out


def lod_channels(dna: DNA, lod: int) -> np.ndarray:
    """The blend shape channels that can still show at `lod`, sorted: those lod_reach counts in shapes_total."""
    return np.unique(_shape_rows(dna, lod)[1])


def lod_reach(dna: DNA, lod: int) -> LODReach:
    """What each control still moves at `lod`, as RigLogic evaluates it there.

    At a level of detail RigLogic reads only the first rows of the blend shape mapping, of each joint
    group and of the animated maps table (behavior.*_lods). A control can therefore lose its blend shape,
    some of its joints or its wrinkle maps at a lower LOD. A blend shape counts only when a mesh of the
    LOD has a target for its channel, and a joint or map only when the LOD lists it, since anything else
    cannot show at that LOD. Where rows write one blend shape channel or one joint attribute, the last one
    wins. A wrinkle map row counts if it can be the first matching row of its run and its slope or cut isn't
    0. Twist and swing joints get their rotation from their driver joint, which overwrites what joint groups
    give their rotation: RigLogic keeps one twist and one swing per driver, the last ones, and where several
    drivers write a joint, the last one wins.

    Not resolved: a row that reads an RBF pose control counts even if the solver producing that control is
    not evaluated at this LOD (rbf.lod_solvers).
    """
    d, b = dna.definition, dna.behavior
    inputs = [b.blend_shape_inputs, b.animated_maps.input_indices, *(g.input_indices for g in b.joint_groups)]
    size = max(len(d.raw_control_names) + b.psd_count, max((int(a.max()) + 1 for a in inputs if len(a)), default=0))

    s_in, s_out = _shape_rows(dna, lod)

    listed = _for_lod(d.lod_joints, lod)
    in_lod = np.ones(len(d.joint_names), bool) if listed is None else np.isin(np.arange(len(d.joint_names)), listed)
    twisted = np.zeros(len(d.joint_names), bool)
    j_in, j_out = [np.zeros(0, np.int64)], [np.zeros(0, np.int64)]
    for joint, (ins, moves) in _twist_swing_writes(dna).items():
        twisted[joint] = True
        if moves and in_lod[joint]:
            j_in.append(np.array(ins, np.int64)); j_out.append(np.full(len(ins), joint, np.int64))
    rows = [_rows(g.lods, lod) for g in b.joint_groups]
    written = np.concatenate([np.zeros(0, np.int64)] + [g.output_indices[:n].astype(np.int64)
                                                         for g, n in zip(b.joint_groups, rows)])
    _, last = np.unique(written[::-1], return_index=True)       # groups write in turn: the last write wins
    final = np.zeros(len(written), bool)
    final[len(written) - 1 - last] = True
    start = 0
    for g, n in zip(b.joint_groups, rows):
        kept = np.nonzero(final[start:start + n])[0]
        start += n
        r, c = np.nonzero(g.values[kept])
        outputs = g.output_indices[kept[r]].astype(np.int64)
        joints = outputs // 9
        keep = in_lod[joints] & ~(twisted[joints] & np.isin(outputs % 9, (3, 4, 5)))
        j_in.append(g.input_indices[c].astype(np.int64)[keep]); j_out.append(joints[keep])
    j_in, j_out = np.concatenate(j_in), np.concatenate(j_out)

    am = b.animated_maps
    n = _rows(b.animated_map_lods, lod)
    live = _first_match(am, n) & ((am.slope_values[:n] != 0) | (am.cut_values[:n] != 0))
    m_in, m_out = am.input_indices[:n].astype(np.int64)[live], am.output_indices[:n].astype(np.int64)[live]
    listed = _for_lod(d.lod_animated_maps, lod)
    if listed is not None:
        keep = np.isin(m_out, listed)
        m_in, m_out = m_in[keep], m_out[keep]

    return LODReach(lod, _per_control(s_in, s_out, size), _per_control(j_in, j_out, size),
                    _per_control(m_in, m_out, size), len(np.unique(s_out)), len(np.unique(j_out)),
                    len(np.unique(m_out)))
