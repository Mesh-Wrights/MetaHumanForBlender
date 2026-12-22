"""Hand Corrective Poses (#170): the hand poses the MetaHuman body has no corrective for, the fit of their helper
joints to a sculpt, and the copy of a pose to the other hand. Numpy only, no bpy.

The body DNA has RBF poses for each finger joint curling and pushing, and for the wrist bending up and down. A spread
finger, the thumb across the palm and the wrist bent sideways get none. hand_poses() works out those poses from the
skeleton: the driver joint's rotation, in its own frame, as RigLogic reads it (the inverse of its neutral rotation,
times its rotation now; Unreal's AnimNode_RigLogic does the same).

fit_helpers() finds the helper joint moves (location, rotation, scale, in each bone's own frame, as Blender keeps
them) that bring linear blend skinning closest to a sculpted shape, by damped Gauss-Newton, within limits.

mirror_pose() copies a pose to the other side through the joints' rest frames: the MetaHuman body's right joints
are not its left ones mirrored across one axis (their translations flip in all three), so the Pose Editor's Mirror,
which flips one axis of its choosing, can't copy a hand pose.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..dna.reader import DNA
from .rbf import DIST_SWING, DIST_TWIST, quat_to_euler_xyz
from .skeleton import euler_to_matrix, local_matrices, world_matrices

KINDS = ("SPREAD", "THUMB", "WRIST")
SIDES = ("l", "r")
SPREAD_FINGERS = ("index", "ring", "pinky")       # away from the middle finger, which the hand spreads around
DEFAULT_ANGLES = {"SPREAD": 20.0, "THUMB": 45.0, "WRIST_THUMB": 20.0, "WRIST_PINKY": 30.0}
SNAP_DEGREES = 15.0         # a rotation axis this near one of the joint's own axes is that axis
NEW_SOLVER = dict(solver_type=1, distance_method=DIST_SWING, function_type=0, radius=90.0, automatic_radius=1,
                  weight_threshold=0.001, normalize_method=0)     # as the body's finger solvers are set


# --------------------------------------------------------------------------- rotations


def quat_from_matrix(m: np.ndarray) -> np.ndarray:
    """(x, y, z, w) of a 3x3 rotation, w >= 0."""
    m = np.asarray(m, np.float64)
    t = np.trace(m)
    if t > 0:
        s = np.sqrt(t + 1.0) * 2
        q = np.array([(m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s, s / 4])
    else:
        i = int(np.argmax(np.diag(m)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = np.sqrt(1.0 + m[i, i] - m[j, j] - m[k, k]) * 2
        q = np.zeros(4)
        q[i] = s / 4
        q[j] = (m[j, i] + m[i, j]) / s
        q[k] = (m[k, i] + m[i, k]) / s
        q[3] = (m[k, j] - m[j, k]) / s
    q /= np.linalg.norm(q)
    return -q if q[3] < 0 else q


def matrix_from_quat(q: np.ndarray) -> np.ndarray:
    x, y, z, w = np.asarray(q, np.float64) / (np.linalg.norm(q) or 1.0)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def axis_angle_quat(axis: np.ndarray, degrees: float) -> np.ndarray:
    a = np.asarray(axis, np.float64)
    a = a / np.linalg.norm(a)
    h = np.radians(degrees) / 2
    return np.array([*(a * np.sin(h)), np.cos(h)])


def euler_matrix(e: np.ndarray, degrees: bool = False) -> np.ndarray:
    """3x3 from Euler (x, y, z), R = Rz Ry Rx: Blender's XYZ order, and the DNA's."""
    return euler_to_matrix(np.asarray(e, np.float64).reshape(1, 3), degrees=degrees)[0]


def matrix_euler(m: np.ndarray, degrees: bool = False) -> np.ndarray:
    return quat_to_euler_xyz(quat_from_matrix(m), degrees)


def _exp(w: np.ndarray) -> np.ndarray:
    """Rotation matrix of a rotation vector."""
    a = float(np.linalg.norm(w))
    if a < 1e-12:
        return np.eye(3)
    return matrix_from_quat(np.array([*(w / a * np.sin(a / 2)), np.cos(a / 2)]))


def _skew(v: np.ndarray) -> np.ndarray:
    """(..., 3) -> (..., 3, 3): [v]x, so [v]x @ u = v x u."""
    v = np.asarray(v)
    o = np.zeros(v.shape[:-1] + (3, 3))
    o[..., 0, 1], o[..., 0, 2] = -v[..., 2], v[..., 1]
    o[..., 1, 0], o[..., 1, 2] = v[..., 2], -v[..., 0]
    o[..., 2, 0], o[..., 2, 1] = -v[..., 1], v[..., 0]
    return o


# --------------------------------------------------------------------------- the skeleton


def world_frames(dna: DNA) -> np.ndarray:
    """(J, 4, 4) the joints' rest frames in the DNA's space."""
    d = dna.definition
    return world_matrices(local_matrices(d.neutral_translations, d.neutral_rotations,
                                         degrees=dna.descriptor.rotation_unit == "degrees"), d.joint_parents)


def mirror_axis(dna: DNA, frames: np.ndarray | None = None) -> int:
    """The axis the body is mirrored across in the DNA's space: the one along which a left and a right joint are
    apart (hand_l and hand_r, else any _l/_r pair)."""
    names = dna.definition.joint_names
    frames = world_frames(dna) if frames is None else frames
    pairs = [("hand_l", "hand_r")] + [(n, n[:-2] + "_r") for n in names if n.endswith("_l")]
    for a, b in pairs:
        if a in names and b in names:
            gap = frames[names.index(a), :3, 3] - frames[names.index(b), :3, 3]
            if np.linalg.norm(gap) > 1e-6:
                return int(np.argmax(np.abs(gap)))
    return 0


def side_map(dna: DNA, joint: str, other: str, frames: np.ndarray | None = None,
             axis: int | None = None) -> np.ndarray:
    """3x3 K that takes a vector in `joint`'s frame to the mirrored vector in `other`'s frame: K = F_o^T M F_j, M
    the reflection across the body's middle. For the MetaHuman hand, K = -I."""
    names = dna.definition.joint_names
    frames = world_frames(dna) if frames is None else frames
    m = np.eye(3)
    m[mirror_axis(dna, frames) if axis is None else axis] *= -1
    return frames[names.index(other), :3, :3].T @ m @ frames[names.index(joint), :3, :3]


def mirror_rotation(k: np.ndarray, r: np.ndarray) -> np.ndarray:
    """A joint's local rotation for the other side: K R K^T (a proper rotation when K is a reflection, too)."""
    return k @ r @ k.T


def mirror_delta(dna: DNA, joint: str, other: str, delta: np.ndarray, frames: np.ndarray | None = None,
                 axis: int | None = None) -> np.ndarray:
    """A DNA joint delta (translation in the parent's frame, Euler rotation and scale - 1 in the joint's own) for the
    mirrored joint on the other side."""
    d = dna.definition
    names = d.joint_names
    frames = world_frames(dna) if frames is None else frames
    deg = dna.descriptor.rotation_unit == "degrees"
    delta = np.asarray(delta, np.float64)
    out = np.zeros(9)
    j, o = names.index(joint), names.index(other)
    pj, po = names[int(d.joint_parents[j])], names[int(d.joint_parents[o])]
    out[0:3] = side_map(dna, pj, po, frames, axis) @ delta[0:3]
    k = side_map(dna, joint, other, frames, axis)
    out[3:6] = matrix_euler(mirror_rotation(k, euler_matrix(delta[3:6], deg)), deg)
    out[6:9] = np.abs(k) @ delta[6:9]           # scale along the mirrored joint's axes (K a signed permutation)
    return out


def mirror_target(dna: DNA, joint: str, other: str, q: np.ndarray, frames: np.ndarray | None = None,
                  axis: int | None = None) -> np.ndarray:
    """A driver's RBF target (x, y, z, w) for the mirrored driver."""
    k = side_map(dna, joint, other, frames, axis)
    return quat_from_matrix(mirror_rotation(k, matrix_from_quat(q)))


# --------------------------------------------------------------------------- the poses


@dataclass
class HandPose:
    name: str
    kind: str            # SPREAD, THUMB or WRIST
    side: str            # l or r
    driver: str          # the joint whose rotation the solver reads
    solver: str          # the solver the pose goes on: the driver's own, or a new one (new_solver)
    target: np.ndarray   # (x, y, z, w): the driver's rotation in this pose, in its own frame
    degrees: float
    new_solver: bool = False


@dataclass
class HandPlan:
    poses: list[HandPose] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)       # why a pose asked for isn't made


def driver_solver(dna: DNA, joint: str) -> str | None:
    """The RBF solver that reads only `joint`'s rotation by its swing, else by its whole rotation: the one the body
    puts the joint's curl and push poses on. Not the _half solvers (twist angle). None if it has none."""
    raw = dna.definition.raw_control_names
    found = []
    for s in (dna.rbf.solvers if dna.rbf else []):
        joints = {raw[int(c)].rpartition(".")[0] for c in s.raw_control_indices}
        if joints == {joint} and s.distance_method != DIST_TWIST:
            found.append((s.distance_method != DIST_SWING, s.name))
    return min(found)[1] if found else None


def pose_prefix(solver: str) -> str:
    """index_l_01_UERBFSolver -> index_l_01: the body names a solver's poses after it."""
    return solver.removesuffix("_UERBFSolver").removesuffix("_RBFSolver")


def _snap(axis: np.ndarray, square_to: int | None = None) -> np.ndarray:
    """The joint's own axis nearest `axis` (a unit vector), if within SNAP_DEGREES: whole numbers in the DNA. With
    `square_to` (the joint's axis along its bone), always one of the other two: a spread or a side-bend turns about
    the axis square to the bone and to its curl, as the body's curl and up/down poses turn about one of its axes."""
    a = np.abs(axis)
    if square_to is not None:
        a[square_to] = -1.0
    k = int(np.argmax(a))
    if square_to is not None or np.degrees(np.arccos(min(1.0, abs(float(axis[k]))))) <= SNAP_DEGREES:
        out = np.zeros(3)
        out[k] = np.sign(axis[k])
        return out
    return axis


def _turn(frames, names, driver: str, along: np.ndarray, toward: np.ndarray, degrees: float,
          square: bool = False) -> np.ndarray:
    """The driver's local rotation (x, y, z, w) by `degrees` that swings `along` (world) toward `toward` (world).
    `square`: about the joint's own axis square to its bone (see _snap)."""
    n = np.cross(along, toward)
    if np.linalg.norm(n) < 1e-9:
        raise ValueError(f"{driver}: can't tell which way to turn it")
    f = frames[names.index(driver), :3, :3]
    local = f.T @ (n / np.linalg.norm(n))
    bone = int(np.argmax(np.abs(f.T @ along))) if square else None
    return axis_angle_quat(_snap(local / np.linalg.norm(local), bone), degrees)


def _perpendicular(v: np.ndarray, to: np.ndarray) -> np.ndarray:
    u = to / np.linalg.norm(to)
    return v - u * float(np.dot(v, u))


def hand_poses(dna: DNA, kinds=KINDS, sides=SIDES, angles: dict | None = None) -> HandPlan:
    """The poses to add, worked out from the body's rest skeleton:
    - SPREAD: index, ring and little finger turned at their first joint away from the middle finger, about the
      joint's own axis square to the finger and to its curl;
    - THUMB: the thumb turned at its first joint toward the little finger's knuckle, across the palm;
    - WRIST: the hand bent sideways at the wrist, toward the thumb and toward the little finger, about the axis
      square to the hand and to its up/down bend.
    Each goes on its driver's own solver (driver_solver), else on a new one. Poses the DNA already has, or whose
    joints it lacks, are skipped and listed."""
    angles = {**DEFAULT_ANGLES, **(angles or {})}
    names = dna.definition.joint_names
    frames = world_frames(dna)
    plan = HandPlan()
    existing = {p.name for p in dna.rbf.poses} if dna.rbf else set()

    def at(n: str) -> np.ndarray:
        return frames[names.index(n), :3, 3]

    def want(kind, side, driver, name_tail, degrees, need, along, toward, square=True):
        missing = [n for n in need if n not in names]
        if missing:
            plan.skipped.append(f"{name_tail.format(prefix=driver)}: the body has no {', '.join(missing)}")
            return
        solver = driver_solver(dna, driver)
        name = name_tail.format(prefix=pose_prefix(solver) if solver else driver)
        if name in existing:
            plan.skipped.append(f"{name}: already there")
            return
        try:
            q = _turn(frames, names, driver, along(), toward(), degrees, square)
        except ValueError as exc:
            plan.skipped.append(f"{name}: {exc}")
            return
        plan.poses.append(HandPose(name, kind, side, driver, solver or f"{driver}_UERBFSolver", q.astype(np.float32),
                                   degrees, new_solver=solver is None))

    for side in sides:
        s = f"_{side}"
        if "SPREAD" in kinds:
            deg = float(angles["SPREAD"])
            for f in SPREAD_FINGERS:
                a, b, m = f"{f}_01{s}", f"{f}_02{s}", f"middle_01{s}"
                want("SPREAD", side, a, "{prefix}_spread_%03d" % round(deg), deg, (a, b, m),
                     lambda a=a, b=b: at(b) - at(a),
                     lambda a=a, b=b, m=m: _perpendicular(at(a) - at(m), at(b) - at(a)))
        if "THUMB" in kinds:
            deg = float(angles["THUMB"])
            a, tip, p = f"thumb_01{s}", f"thumb_03{s}", f"pinky_01{s}"
            want("THUMB", side, a, "{prefix}_across_%03d" % round(deg), deg, (a, tip, p),
                 lambda a=a, tip=tip: at(tip) - at(a), lambda a=a, p=p: at(p) - at(a), square=False)
        if "WRIST" in kinds:
            h, m, i, p = f"hand{s}", f"middle_01{s}", f"index_01{s}", f"pinky_01{s}"
            for toward, key, sign in (("thumb", "WRIST_THUMB", 1.0), ("pinky", "WRIST_PINKY", -1.0)):
                deg = float(angles[key])
                want("WRIST", side, h, "{prefix}_side_%s_%02d" % (toward, round(deg)), deg, (h, m, i, p),
                     lambda h=h, m=m: at(m) - at(h),
                     lambda h=h, m=m, i=i, p=p, sign=sign: sign * _perpendicular(at(i) - at(p), at(m) - at(h)))
    return plan


def length_axis(dna: DNA, joint: str) -> int:
    """The joint's own axis along its bone (to its first child): its solver's twist axis."""
    d = dna.definition
    j = d.joint_names.index(joint)
    kids = [k for k, p in enumerate(d.joint_parents) if int(p) == j and k != j]
    if not kids:
        return 0
    t = np.asarray(d.neutral_translations[kids[0]], np.float64)
    return int(np.argmax(np.abs(t)))


# --------------------------------------------------------------------------- helper joints


def helper_joints(dna: DNA) -> set[int]:
    """The joints RBF poses move (the body's correctives: palm, knuckle, side, bulge joints...), less those a
    twist/swing setup turns and the solvers' driver joints."""
    from .dna_edit import ensure_rbf_layers, joint_column, pose_control
    ensure_rbf_layers(dna)
    out: set[int] = set()
    for p in range(len(dna.rbf.poses)):
        c = pose_control(dna, p, create=False)
        if c >= 0:
            out.update(joint_column(dna, c))
    raw = dna.definition.raw_control_names
    names = dna.definition.joint_names
    drivers = {raw[int(c)].rpartition(".")[0] for s in dna.rbf.solvers for c in s.raw_control_indices}
    twisted = {int(j) for t in (*dna.twist_swing.twists, *dna.twist_swing.swings) for j in t.output_joint_indices}
    return {j for j in out if names[j] not in drivers and j not in twisted}


# --------------------------------------------------------------------------- the fit


@dataclass
class FitResult:
    params: np.ndarray          # (H, 9): location, Euler rotation (radians, XYZ), scale, in each bone's frame
    before_rms: float           # how far the skin is from the sculpt, root mean square over the moved vertices
    after_rms: float            # the same with the fitted joints, as the skinning model has it
    before_max: float
    after_max: float
    limited: list[int]          # helpers a limit held back
    iterations: int


def basis(params: np.ndarray) -> np.ndarray:
    """(H, 9) -> (H, 4, 4): T @ R @ S, as Blender composes a pose bone's matrix_basis."""
    params = np.asarray(params, np.float64)
    out = np.tile(np.eye(4), (len(params), 1, 1))
    for h, p in enumerate(params):
        out[h, :3, :3] = euler_matrix(p[3:6]) * p[6:9][None, :]
        out[h, :3, 3] = p[0:3]
    return out


def skin(weights: np.ndarray, frames: np.ndarray, local: np.ndarray, params: np.ndarray) -> np.ndarray:
    """(P, 3): what the helpers add to each vertex, sum over h of w * A_h @ basis_h @ u."""
    b = frames @ basis(params)                                      # (H, 4, 4)
    moved = np.einsum("hij,phj->phi", b[:, :3, :3], local) + b[None, :, :3, 3]
    return np.einsum("ph,phi->pi", weights, moved)


def _limit(p: np.ndarray, max_move: float, max_angle: float, max_scale: float) -> bool:
    """Bring a helper's values (9) within the limits, in place; True if one held it back."""
    held = False
    n = float(np.linalg.norm(p[0:3]))
    if n > max_move:
        p[0:3] *= max_move / n
        held = True
    q = quat_from_matrix(euler_matrix(p[3:6]))
    angle = 2 * np.arccos(np.clip(q[3], -1, 1))
    if angle > max_angle:
        axis = q[:3] / (np.linalg.norm(q[:3]) or 1)
        p[3:6] = matrix_euler(matrix_from_quat(axis_angle_quat(axis, np.degrees(max_angle))))
        held = True
    s = np.clip(p[6:9], 1 - max_scale, 1 + max_scale)
    held |= bool(np.any(s != p[6:9]))
    p[6:9] = s
    return held


def fit_helpers(posed: np.ndarray, target: np.ndarray, weights: np.ndarray, frames: np.ndarray, local: np.ndarray,
                start: np.ndarray, *, max_move: float, max_angle: float = np.radians(45.0), max_scale: float = 0.5,
                stiffness: float = 0.01, channels=(True, True, True), moved: np.ndarray | None = None,
                iterations: int = 30) -> FitResult:
    """Helper joint values that bring the skin closest to `target`, least squares over every vertex the helpers move
    (those not sculpted hold them back), each helper kept near where it was by `stiffness` (per vertex it carries,
    as if that much of the move were asked of each), and within the limits: `max_move` (scene units, from its rest
    place), `max_angle` (radians from rest) and `max_scale` (from 1).

    posed (P, 3): the skin now; target (P, 3): the sculpt; weights (P, H): the helpers' skin weights (normalized with
    the vertex's other joints); frames (H, 4, 4): each helper's matrix with its basis at rest (its parent posed);
    local (P, H, 3): each vertex at rest in each helper's rest frame; start (H, 9): the helpers' values now.
    channels: fit (location, rotation, scale). All in one space (the armature's)."""
    posed, target = np.asarray(posed, np.float64), np.asarray(target, np.float64)
    weights, frames = np.asarray(weights, np.float64), np.asarray(frames, np.float64)
    local, start = np.asarray(local, np.float64), np.asarray(start, np.float64)
    H = len(start)
    moved = np.linalg.norm(target - posed, axis=1) > 0 if moved is None else np.asarray(moved, bool)
    base = posed - skin(weights, frames, local, start)

    def residual(p):
        return base + skin(weights, frames, local, p) - target

    def stats(r):
        d = np.linalg.norm(r[moved], axis=1) if moved.any() else np.zeros(1)
        return float(np.sqrt(np.mean(d * d))), float(d.max())

    # how strongly each helper holds: the vertices it carries, and their spread around it (for turns and scales)
    carried = weights.sum(0)                                                    # (H,)
    spread = np.sqrt(np.einsum("ph,phi->h", weights, local ** 2) / np.maximum(carried, 1e-12))
    hold = np.concatenate([np.ones(3)[None] * carried[:, None], np.ones(3)[None] * (carried * spread ** 2)[:, None],
                           np.ones(3)[None] * (carried * spread ** 2)[:, None]], axis=1)  # (H, 9)
    use = np.concatenate([np.full(3, channels[0]), np.full(3, channels[1]), np.full(3, channels[2])])
    cols = np.flatnonzero(np.tile(use, H))
    penalty = stiffness * hold.ravel()[cols]

    p = start.copy()
    r = residual(p)
    before = stats(r)
    reg = np.zeros(H * 9)                      # each helper's step from where it started, in the solved coordinates

    def cost(r, reg):
        return float(np.sum(r * r)) + float(np.sum(penalty * reg[cols] ** 2))

    current = cost(r, reg)
    mu = 1e-3
    done = 0
    for done in range(1, iterations + 1):
        b = frames[:, :3, :3]                                       # A_h's linear part (H, 3, 3)
        jac = np.zeros((len(posed), 3, H, 9))
        for h in range(H):
            rot = euler_matrix(p[h, 3:6])
            ar = b[h] @ rot
            su = local[:, h] * p[h, 6:9]                            # S u
            w = weights[:, h][:, None, None]
            jac[:, :, h, 0:3] = w * b[h]
            jac[:, :, h, 3:6] = -w * (ar @ _skew(su))
            jac[:, :, h, 6:9] = w * (ar[None] * local[:, h][:, None, :])
        J = jac.reshape(len(posed) * 3, H * 9)[:, cols]
        N = J.T @ J
        g = J.T @ r.ravel() + penalty * reg[cols]
        improved = False
        for _ in range(8):
            A = N + np.diag(penalty + mu * (np.diag(N) + 1e-12))
            try:
                step = -np.linalg.solve(A, g)
            except np.linalg.LinAlgError:
                step = -np.linalg.lstsq(A, g, rcond=None)[0]
            full = np.zeros(H * 9)
            full[cols] = step
            trial = p.copy()
            for h in range(H):
                s = full[h * 9:h * 9 + 9]
                trial[h, 0:3] += s[0:3]
                trial[h, 3:6] = matrix_euler(euler_matrix(p[h, 3:6]) @ _exp(s[3:6]))
                trial[h, 6:9] += s[6:9]
                _limit(trial[h], max_move, max_angle, max_scale)
            new_reg = reg + full
            rt = residual(trial)
            c = cost(rt, new_reg)
            if c < current:
                small = current - c < 1e-10 * max(current, 1e-30)
                p, r, reg, current = trial, rt, new_reg, c
                mu = max(mu / 3, 1e-9)
                improved = True
                break
            mu *= 10
        if not improved or small:
            break
    limited = []
    for h in range(H):
        q = p[h].copy()
        if _limit(q, max_move * (1 - 1e-6), max_angle * (1 - 1e-6), max_scale * (1 - 1e-6)):
            limited.append(h)
    after = stats(r)
    return FitResult(p, before[0], after[0], before[1], after[1], limited, done)
