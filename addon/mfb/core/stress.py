"""Pose Stress Test maths: pose a DNA's skin mesh in many poses and find where the skin is stretched, crushed or
turned inside out. No bpy: the panel, the pose shown and the colours are in blender/stress_test.py.

The poses come from the rig itself (`poses`):
- expressions: each raw expression control of the face at 1, alone;
- combinations: each corrective (PSD) with the raw controls it multiplies at 1, the poses the rig has a shape for;
- joint poses: each RBF pose, its driver joints turned to the pose's target (the neck in a head DNA, the arms,
  legs and spine in a body DNA).

A pose is made as RigLogic makes it (`Poser`): the blend shapes it weighs, then the joints, with linear blend
skinning, in the DNA's own space and units. Nothing needs Blender, so a test of some 800 poses of a face takes
seconds, whatever the scene shows.

What counts as broken (`Limits`) is measured on the mesh's own edges and triangles against its own neutral: how much
longer an edge gets, how much smaller a triangle gets, and whether a triangle faces the other way. Some stretching
is normal, the lips stretch in a smile, so the measure is compared with the same pose of a reference DNA, the one
the character had before its edits: a problem is where the edited mesh does at least `factor` times worse than the
reference and also `factor` beyond its own neutral. Without a reference, the second condition alone counts.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..dna.reader import DNA
from . import expression as X
from .fit import colours_digest
from .riglogic import RigLogic
from .skeleton import euler_to_matrix, local_matrices, topo_order, world_matrices

EXPRESSION, COMBINATION, JOINT_POSE = "expression", "combination", "joint pose"
KINDS = (EXPRESSION, COMBINATION, JOINT_POSE)
STRETCHED, CRUSHED, INSIDE_OUT = 1, 2, 3            # a vertex's problem (`Result.marks`), worst last
PROBLEM_NAMES = {STRETCHED: "stretched", CRUSHED: "crushed", INSIDE_OUT: "inside out"}
DEFAULT_FACTOR = 1.5
COLOUR_ATTR = "MFB Stress"              # the mesh's colour attribute showing a pose's problems
PROP_COLOURS = "mfb_stress_colours"     # on a mesh: the name of the colour attribute the test made there, the only
                                        # one it replaces or removes (and Export to Unreal leaves out)
PROP_COLOURS_SUM = "mfb_stress_colours_sum"     # and a digest of the colours it wrote there
# RGBA (linear) per vertex problem: none light grey, stretched orange, crushed blue, inside out magenta
COLOURS = np.array([[0.6, 0.6, 0.6, 1.0], [1.0, 0.3, 0.0, 1.0], [0.0, 0.25, 1.0, 1.0], [0.9, 0.0, 0.8, 1.0]],
                   np.float32)
_QUAT_PARTS = ("qx", "qy", "qz", "qw")


@dataclass(frozen=True)
class Pose:
    """A pose to test: its name, its kind (KINDS) and the raw controls it sets ((raw control index, value), the
    others at 0; for a joint pose, the quaternion parts of its driver joints)."""
    name: str
    kind: str
    raw: tuple[tuple[int, float], ...]


def _quat_controls(dna: DNA) -> set[int]:
    """The raw controls that are parts of a joint's rotation (`neck_01.qx` ...), which only joint poses set."""
    return {i for i, n in enumerate(dna.definition.raw_control_names) if n.rpartition(".")[2] in _QUAT_PARTS}


def poses(dna: DNA, kinds=KINDS) -> list[Pose]:
    """The poses of a DNA to test, of the kinds asked, in that order: expressions and combinations by control,
    joint poses by solver. A combination one of whose inputs is no raw control (an RBF pose or ML control, or
    another corrective, see core/expression.raw_inputs) can't be set from raw controls: it is left out, as the joint
    poses that drive it are tested. A joint pose that turns nothing (a solver's rest pose) is left out too."""
    d = dna.definition
    raw_n, quat = len(d.raw_control_names), _quat_controls(dna)
    graph = X.expression_graph(dna) if EXPRESSION in kinds or COMBINATION in kinds else {}
    out: list[Pose] = []
    for kind in kinds:
        if kind == EXPRESSION:
            out += [Pose(e.name, EXPRESSION, ((c, 1.0),)) for c, e in sorted(graph.items())
                    if not e.is_psd and c not in quat]
        elif kind == COMBINATION:
            for c, e in sorted(graph.items()):
                ins = X.raw_inputs(graph, c, raw_n) if e.is_psd else None
                if ins and not ins & quat:
                    out.append(Pose(e.name, COMBINATION, tuple((i, 1.0) for i in sorted(ins))))
        elif kind == JOINT_POSE and dna.rbf is not None:
            for s in dna.rbf.solvers:
                inputs = [int(i) for i in s.raw_control_indices]
                if not inputs:
                    continue
                targets = np.asarray(s.raw_control_values, np.float64).reshape(-1, len(inputs))
                for k, p in enumerate(s.pose_indices):
                    if k >= len(targets):
                        break
                    raw = tuple((i, float(v)) for i, v in zip(inputs, targets[k]))
                    if _turns(d.raw_control_names, raw):
                        out.append(Pose(dna.rbf.poses[int(p)].name, JOINT_POSE, raw))
    return out


def colours(marks) -> np.ndarray:
    """(P, 4) RGBA colours for the vertices' problems (`Result.marks`)."""
    return COLOURS[np.asarray(marks, np.intp)]


def owned_colours(me):
    """The colour attribute the test made on a mesh (bpy Mesh, or anything shaped like one), or None: the one its
    record names, if that is still a point float colour holding the colours the test wrote. A layer of the user's made
    since under that name, or one painted over, is not it."""
    name = me.get(PROP_COLOURS)
    attr = me.color_attributes.get(name) if name else None
    if attr is None or attr.domain != "POINT" or attr.data_type != "FLOAT_COLOR":
        return None
    if me.get(PROP_COLOURS_SUM) != colours_digest(attr):
        return None
    return attr


def _turns(names, raw) -> bool:
    """Whether quaternion parts set a joint away from its neutral: some x, y or z part off 0."""
    return any(abs(v) > 1e-6 for i, v in raw if names[i].rpartition(".")[2] != "qw")


def quat_matrix(q) -> np.ndarray:
    """(3, 3) rotation of a quaternion (x, y, z, w), normalised first; the identity for one of length 0."""
    x, y, z, w = np.asarray(q, np.float64)
    n = x * x + y * y + z * z + w * w
    if n < 1e-12:
        return np.eye(3)
    s = 2.0 / n
    return np.array([[1 - s * (y * y + z * z), s * (x * y - z * w), s * (x * z + y * w)],
                     [s * (x * y + z * w), 1 - s * (x * x + z * z), s * (y * z - x * w)],
                     [s * (x * z - y * w), s * (y * z + x * w), 1 - s * (x * x + y * y)]])


def triangles(mesh) -> np.ndarray:
    """(T, 3) position indices of a DNA mesh's faces, each face split into a fan of triangles."""
    lp = np.asarray(mesh.layout_positions, np.intp)
    out = [np.stack([np.full(len(f) - 2, f[0]), f[1:-1], f[2:]], axis=1) for f in (lp[np.asarray(f, np.intp)]
                                                                                   for f in mesh.faces) if len(f) >= 3]
    return np.concatenate(out).astype(np.intp) if out else np.zeros((0, 3), np.intp)


class Poser:
    """One DNA mesh posed as RigLogic poses it at LOD 0: blend shapes, then joints (linear blend skinning)."""

    def __init__(self, dna: DNA, mesh_index: int):
        d, m = dna.definition, dna.meshes[mesh_index]
        if m is None:
            raise ValueError(f"The DNA's mesh {mesh_index} wasn't read")
        self.dna, self.rig = dna, RigLogic(dna)
        self.names = list(d.raw_control_names)
        self.degrees = dna.descriptor.rotation_unit == "degrees"
        self.rest = np.asarray(m.positions, np.float64)
        n = len(self.rest)
        sizes = np.array([len(w) for w in m.skin_weights], np.intp)
        pv = np.repeat(np.arange(n), sizes)
        pw = np.concatenate([np.asarray(w, np.float64) for w in m.skin_weights]) if n else np.zeros(0)
        pj = np.concatenate([np.asarray(j, np.intp) for j in m.skin_joints]) if n else np.zeros(0, np.intp)
        keep = pw > 0
        pv, pw, pj = pv[keep], pw[keep], pj[keep]
        self.total = np.bincount(pv, pw, n)
        joints = len(d.joint_names)
        self._pv, self._pw, self._pj = pv, pw, pj           # (vertex, weight, joint) of every influence
        self.neutral = local_matrices(d.neutral_translations, d.neutral_rotations, degrees=self.degrees)
        self.parents = np.asarray(d.joint_parents, np.intp)
        depth = np.zeros(joints, np.intp)
        for j in topo_order(self.parents):
            if self.parents[j] != j:
                depth[j] = depth[self.parents[j]] + 1
        self.levels = [np.flatnonzero(depth == k) for k in range(int(depth.max(initial=0)) + 1)]
        self.inv_bind = np.linalg.inv(world_matrices(self.neutral, self.parents))
        self.shapes = {t.channel: (np.asarray(t.vertex_indices, np.intp), np.asarray(t.deltas, np.float64))
                       for t in m.blend_shapes}
        # raw control -> (joint, quaternion part) for the joints RigLogic reads as quaternions
        index = {name: j for j, name in enumerate(d.joint_names)}
        self.quat_joints = [(index.get(name, -1), idx) for name, idx in self.rig.quat_inputs]
        self.joint_index = index

    def _own(self, pose: Pose, names) -> tuple[list[tuple[int, float]], dict[int, list[float]]]:
        """(what a pose sets here, {joint: quaternion} for the joints it turns that have no raw controls here). `names`
        are the raw controls of the DNA the pose is from: another DNA can number them otherwise, or lack those that
        Hand Corrective Poses added."""
        if names is None or names == self.names:
            return list(pose.raw), {}
        at = {n: i for i, n in enumerate(self.names)}
        own, turned = [], {}
        for i, v in pose.raw:
            joint, _, part = names[i].rpartition(".")
            if names[i] in at:
                own.append((at[names[i]], v))
            elif part in _QUAT_PARTS and joint in self.joint_index:
                turned.setdefault(self.joint_index[joint], [0.0, 0.0, 0.0, 1.0])[_QUAT_PARTS.index(part)] = v
        return own, turned

    def points(self, pose: Pose, names=None) -> tuple[np.ndarray, np.ndarray]:
        """(the mesh's points in the pose, (P,) bools: the vertices the pose moves). `names`: the raw controls the
        pose counts in, when it is another DNA's."""
        own, others = self._own(pose, names)
        raw = np.zeros(len(self.names))
        for i, v in own:
            raw[i] = v
        quats = np.tile([0.0, 0.0, 0.0, 1.0], (len(self.quat_joints), 1))
        set_by_pose = {i for i, _ in own}
        for q, (_, idx) in enumerate(self.quat_joints):
            if set_by_pose & set(idx):
                quats[q] = raw[list(idx)]
        out = self.rig.evaluate_raw(raw.astype(np.float32), quats.astype(np.float32))
        local = self.neutral.copy()
        move = out.joint_deltas.astype(np.float64)
        turned = np.flatnonzero(np.abs(move).max(1) > 0)
        if len(turned):
            local[turned, :3, :3] = (local[turned, :3, :3] @ euler_to_matrix(move[turned, 3:6], degrees=self.degrees)
                                     * (1.0 + move[turned, None, 6:9]))
            local[turned, :3, 3] += move[turned, :3]       # a rotation on top of the neutral's, as a Maya joint's
        for q, (j, _) in enumerate(self.quat_joints):
            if j >= 0 and not np.allclose(quats[q], (0, 0, 0, 1)):
                local[j, :3, :3] = local[j, :3, :3] @ quat_matrix(quats[q])     # relative to its neutral
        for j, q in others.items():
            local[j, :3, :3] = local[j, :3, :3] @ quat_matrix(q)
        world = np.empty_like(local)
        world[self.levels[0]] = local[self.levels[0]]
        for level in self.levels[1:]:                       # parents first: each level at once
            world[level] = world[self.parents[level]] @ local[level]
        skin = world @ self.inv_bind
        moved_joints = np.flatnonzero(np.abs(skin - np.eye(4)).reshape(len(skin), -1).max(1) > 1e-9)
        p = self.rest.copy()
        moved = np.zeros(len(p), bool)
        for ch in np.flatnonzero(out.blend_shapes):
            shape = self.shapes.get(int(ch))
            if shape is not None:
                p[shape[0]] += shape[1] * float(out.blend_shapes[ch])
                moved[shape[0]] = True
        if len(moved_joints):
            # each vertex: the weighted mean of where its joints put it; a joint that doesn't move keeps it in place
            turns = np.zeros(len(skin), bool)
            turns[moved_joints] = True
            sel = np.flatnonzero(turns[self._pj])
            if len(sel):
                v, w, m = self._pv[sel], self._pw[sel], skin[self._pj[sel]]
                x = p[v]
                to = (m[:, :3, 0] * x[:, 0:1] + m[:, :3, 1] * x[:, 1:2] + m[:, :3, 2] * x[:, 2:3] + m[:, :3, 3]
                      - x) * w[:, None]
                n = len(p)
                add = np.stack([np.bincount(v, to[:, c], n) for c in range(3)], axis=1)
                hit = np.zeros(n, bool)
                hit[v] = True
                hit &= self.total > 1e-6                    # a vertex no joint moves stays
                p[hit] += add[hit] / self.total[hit, None]
                moved |= hit
        return p, moved


@dataclass
class Result:
    """What one pose does to the mesh: how many vertices each problem marks, the worst stretch (an edge's length
    over its neutral one, against the reference's where there is one) and the worst crush (a triangle's area over
    its neutral one, likewise), and `marks`, (P,) the problem of each vertex (0 for none; the worst where several)."""
    pose: Pose
    counts: dict[int, int] = field(default_factory=dict)
    stretch: float = 1.0
    crush: float = 1.0
    marks: np.ndarray | None = None

    @property
    def problems(self) -> int:
        return int(sum(self.counts.values()))

    def summary(self) -> str:
        """`stretched 2.1x (40 vertices), inside out (6 vertices)`, worst first."""
        parts = []
        for kind in (INSIDE_OUT, CRUSHED, STRETCHED):
            n = self.counts.get(kind, 0)
            if not n:
                continue
            what = PROBLEM_NAMES[kind]
            if kind == STRETCHED:
                what += f" {self.stretch:.1f}x"
            elif kind == CRUSHED:
                what += f" to {self.crush * 100:.0f}%"
            parts.append(f"{what} ({n} {'vertex' if n == 1 else 'vertices'})")
        return ", ".join(parts)


class Tester:
    """Measures poses of an edited DNA's mesh, against the same mesh of a reference DNA (the one before the edits)
    or, without one, against its own neutral only. The two must have the mesh's topology: one vertex count and one
    set of faces."""

    def __init__(self, edited: DNA, mesh_index: int, reference: DNA | None = None, factor: float = DEFAULT_FACTOR):
        self.factor = float(factor)
        self.edited = Poser(edited, mesh_index)
        self.tris = triangles(edited.meshes[mesh_index])
        self.reference = None
        if reference is not None:
            ref = reference.meshes[mesh_index] if mesh_index < len(reference.meshes) else None
            if ref is None or len(ref.positions) != len(self.edited.rest) or not np.array_equal(
                    triangles(ref), self.tris):
                raise ValueError("The reference DNA's mesh has another topology than the edited one")
            self.reference = Poser(reference, mesh_index)
        t = self.tris
        e = np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), axis=1)
        self.edges = np.unique(e, axis=0)
        self._rest = {id(p): self._shape(p, p.rest) for p in (self.edited, self.reference) if p is not None}

    def _shape(self, poser: Poser, points: np.ndarray):
        """(edge lengths, triangle area vectors) of the mesh at some points."""
        e, t = self.edges, self.tris
        lengths = np.linalg.norm(points[e[:, 1]] - points[e[:, 0]], axis=1)
        cross = np.cross(points[t[:, 1]] - points[t[:, 0]], points[t[:, 2]] - points[t[:, 0]])
        return lengths, cross

    def _ratios(self, poser: Poser, points: np.ndarray, edges: np.ndarray, tris: np.ndarray):
        """For some edges and triangles: (length over the neutral's, area over the neutral's, facing the neutral's
        way); a degenerate neutral edge or triangle gives 1 and True."""
        lengths0, cross0 = self._rest[id(poser)]
        e, t = self.edges[edges], self.tris[tris]
        lengths = np.linalg.norm(points[e[:, 1]] - points[e[:, 0]], axis=1)
        cross = np.cross(points[t[:, 1]] - points[t[:, 0]], points[t[:, 2]] - points[t[:, 0]])
        l0, c0 = lengths0[edges], cross0[tris]
        a0 = np.linalg.norm(c0, axis=1)
        ok_l, ok_a = l0 > 1e-9 * max(float(l0.max(initial=0.0)), 1e-30), a0 > 1e-12 * max(float(a0.max(initial=0.0)),
                                                                                           1e-30)
        stretch = np.where(ok_l, lengths / np.where(ok_l, l0, 1.0), 1.0)
        area = np.where(ok_a, np.linalg.norm(cross, axis=1) / np.where(ok_a, a0, 1.0), 1.0)
        facing = ~ok_a | ((cross * c0).sum(1) > 0)
        return stretch, area, facing

    def measure(self, pose: Pose, marks: bool = False) -> Result:
        """What a pose does to the edited mesh; `marks` keeps each vertex's problem, for colouring."""
        points, moved = self.edited.points(pose)
        if self.reference is not None:
            ref_points, ref_moved = self.reference.points(pose, self.edited.names)
            moved = moved | ref_moved
        result = Result(pose)
        if marks:
            result.marks = np.zeros(len(points), np.int8)
        if not moved.any():
            return result
        tris = np.flatnonzero(moved[self.tris].any(1))       # the others keep their neutral shape in both
        edges = np.flatnonzero(moved[self.edges].any(1))
        f = self.factor
        stretch, area, facing = self._ratios(self.edited, points, edges, tris)
        rel_stretch, rel_area = stretch, area
        if self.reference is not None:
            r_stretch, r_area, r_facing = self._ratios(self.reference, ref_points, edges, tris)
            rel_stretch = stretch / np.maximum(r_stretch, 1e-12)
            rel_area = area / np.maximum(r_area, 1e-12)
            flipped = ~facing & r_facing
        else:
            flipped = ~facing
        stretched = (stretch > f) & (rel_stretch > f)
        crushed = (area < 1.0 / (f * f)) & (rel_area < 1.0 / (f * f)) & ~flipped
        bad_v = {}
        for kind, rows, items in ((STRETCHED, self.edges, edges[stretched]), (CRUSHED, self.tris, tris[crushed]),
                                  (INSIDE_OUT, self.tris, tris[flipped])):
            bad_v[kind] = np.unique(rows[items]) if len(items) else np.zeros(0, np.intp)
        if marks:
            for kind in (STRETCHED, CRUSHED, INSIDE_OUT):                # the worst problem last: it stays
                result.marks[bad_v[kind]] = kind
            final = result.marks
            result.counts = {k: int((final == k).sum()) for k in (STRETCHED, CRUSHED, INSIDE_OUT) if (final == k).any()}
        else:
            taken = np.zeros(len(points), bool)
            for kind in (INSIDE_OUT, CRUSHED, STRETCHED):
                fresh = bad_v[kind][~taken[bad_v[kind]]]
                taken[fresh] = True
                if len(fresh):
                    result.counts[kind] = int(len(fresh))
        if stretched.any():
            result.stretch = float(rel_stretch[stretched].max())
        if crushed.any():
            result.crush = float(rel_area[crushed].min())
        return result

    def run(self, poses_to_test, progress=None) -> list[Result]:
        """The poses with a problem, the worst first: the most vertices marked, then the farthest stretch.
        `progress(done, total)` is called now and then."""
        poses_to_test = list(poses_to_test)
        out = []
        for i, pose in enumerate(poses_to_test):
            r = self.measure(pose)
            if r.problems:
                out.append(r)
            if progress is not None and i % 25 == 0:
                progress(i, len(poses_to_test))
        out.sort(key=lambda r: (-r.counts.get(INSIDE_OUT, 0), -r.problems, -r.stretch, r.crush, r.pose.name))
        return out
