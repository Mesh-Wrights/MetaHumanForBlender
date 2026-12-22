"""ARKit Face Shapes: the 52 face shapes of Apple's ARKit, each made from a MetaHuman head by its own face rig. No
Blender here (blender/arkit.py builds the copy of the head and exports it).

Apps and engines that don't run RigLogic (Unity, Godot, avatar and VTubing apps, web viewers) take a face as a mesh
with the 52 ARKit blend shapes, named as Apple's ARFaceAnchor.BlendShapeLocation names them (eyeBlinkLeft, jawOpen,
...). Each shape here is the head as the face rig poses it for that expression: the MetaHuman raw controls MAPPING
gives the expression are run through RigLogic (core/riglogic.py) at the chosen LOD, its blend shapes are added to the
neutral mesh, and its joint motion is skinned in, linearly by the DNA's skin weights, as Blender's Armature modifier
and Unreal do. The shape is what that pose moves, so the joints are baked into it: a joint that turns (the jaw, the
eyes) moves its vertices along a straight line between rest and the pose, not along the arc.

Left and Right are the face's own sides, as Apple's documentation says ("the eyeBlinkRight coefficient refers to the
face's right eye") and as the L and R of the MetaHuman controls.

MAPPING is the table of Live Link Face Import (core/livelink.py, #137), with its ARKit names as Apple writes them
(Live Link Face's file capitalises the first letter): our own, made by reading what each ARKit shape does beside what
each MetaHuman control does on the face board. Epic's own mapping is an Unreal asset that can't ship with the
add-on. Once both are in, they should share one table.
"""
from __future__ import annotations

import numpy as np

from .riglogic import RigLogic
from .skeleton import euler_to_matrix, topo_order

# The 52 ARFaceAnchor.BlendShapeLocation names, grouped and ordered as Apple's documentation lists them, with what
# each one describes there.
SHAPES: tuple[tuple[str, str], ...] = (
    # left eye
    ("eyeBlinkLeft", "the left eyelids close"),
    ("eyeLookDownLeft", "the left eyelids follow a look down"),
    ("eyeLookInLeft", "the left eyelids follow a look to the right (toward the nose)"),
    ("eyeLookOutLeft", "the left eyelids follow a look to the left (away from the nose)"),
    ("eyeLookUpLeft", "the left eyelids follow a look up"),
    ("eyeSquintLeft", "the face around the left eye contracts"),
    ("eyeWideLeft", "the left eyelids open wide"),
    # right eye
    ("eyeBlinkRight", "the right eyelids close"),
    ("eyeLookDownRight", "the right eyelids follow a look down"),
    ("eyeLookInRight", "the right eyelids follow a look to the left (toward the nose)"),
    ("eyeLookOutRight", "the right eyelids follow a look to the right (away from the nose)"),
    ("eyeLookUpRight", "the right eyelids follow a look up"),
    ("eyeSquintRight", "the face around the right eye contracts"),
    ("eyeWideRight", "the right eyelids open wide"),
    # mouth and jaw
    ("jawForward", "the lower jaw moves forward"),
    ("jawLeft", "the lower jaw moves left"),
    ("jawRight", "the lower jaw moves right"),
    ("jawOpen", "the lower jaw opens"),
    ("mouthClose", "the lips close, whatever the jaw does"),
    ("mouthFunnel", "both lips contract into an open shape"),
    ("mouthPucker", "both closed lips contract and press together"),
    ("mouthLeft", "both lips move left together"),
    ("mouthRight", "both lips move right together"),
    ("mouthSmileLeft", "the left mouth corner moves up"),
    ("mouthSmileRight", "the right mouth corner moves up"),
    ("mouthFrownLeft", "the left mouth corner moves down"),
    ("mouthFrownRight", "the right mouth corner moves down"),
    ("mouthDimpleLeft", "the left mouth corner moves back"),
    ("mouthDimpleRight", "the right mouth corner moves back"),
    ("mouthStretchLeft", "the left mouth corner moves left"),
    ("mouthStretchRight", "the right mouth corner moves right"),
    ("mouthRollLower", "the lower lip rolls in toward the mouth"),
    ("mouthRollUpper", "the upper lip rolls in toward the mouth"),
    ("mouthShrugLower", "the lower lip moves out"),
    ("mouthShrugUpper", "the upper lip moves out"),
    ("mouthPressLeft", "the lower lip presses up on the left"),
    ("mouthPressRight", "the lower lip presses up on the right"),
    ("mouthLowerDownLeft", "the lower lip moves down on the left"),
    ("mouthLowerDownRight", "the lower lip moves down on the right"),
    ("mouthUpperUpLeft", "the upper lip moves up on the left"),
    ("mouthUpperUpRight", "the upper lip moves up on the right"),
    # eyebrows, cheeks and nose
    ("browDownLeft", "the outer left eyebrow moves down"),
    ("browDownRight", "the outer right eyebrow moves down"),
    ("browInnerUp", "the inner part of both eyebrows moves up"),
    ("browOuterUpLeft", "the outer left eyebrow moves up"),
    ("browOuterUpRight", "the outer right eyebrow moves up"),
    ("cheekPuff", "both cheeks puff out"),
    ("cheekSquintLeft", "the cheek around and below the left eye moves up"),
    ("cheekSquintRight", "the cheek around and below the right eye moves up"),
    ("noseSneerLeft", "the left side of the nose rises around the nostril"),
    ("noseSneerRight", "the right side of the nose rises around the nostril"),
    # tongue
    ("tongueOut", "the tongue comes out"),
)
NAMES: tuple[str, ...] = tuple(n for n, _ in SHAPES)
MEANING: dict[str, str] = dict(SHAPES)

RAW_PREFIX = "CTRL_expressions."            # the raw controls MAPPING names, without it
FACE_PREFIX = "FACIAL_"                     # the face joints: what the face rig moves (build.FACE_JOINT_PREFIX)
HELPER_PARTS = ("saliva", "eyeshell", "eyeEdge", "cartilage")   # see-through meshes that only shade the face


def _swap(name: str) -> str:
    """Left <-> Right inside a name."""
    return name.replace("Left", "\0").replace("Right", "Left").replace("\0", "Right")


def _other_side(raw: str) -> str:
    """A MetaHuman control of the face's left side -> the same control of its right: the side letter at the end
    (L -> R, and UL -> UR, DL -> DR for the four lip corners), and a direction in the name (eyeLookRightL, the left
    eye looking to the face's right, -> eyeLookLeftR: the right eye looking toward the nose)."""
    raw = _swap(raw)
    return raw[:-1] + "R" if raw.endswith("L") else raw


def _sides(left: dict) -> dict:
    """A table written for the face's left side, with its right side added: each ARKit name ending in Left gets its
    Right twin (unless the table names that too), with its controls on the other side (_other_side)."""
    out = {}
    for name, targets in left.items():
        out[name] = dict(targets)
        twin = name[:-4] + "Right"
        if name.endswith("Left") and twin not in left:
            out[twin] = {_other_side(r): w for r, w in targets.items()}
    return out


# ARKit name -> {MetaHuman raw control (CTRL_expressions.<name>, without the prefix): weight}. The shape poses each
# control at its weight, kept within 0..1. The same table as Live Link Face Import's (see the module's docstring).
_ALL4 = ("UL", "UR", "DL", "DR")
MAPPING: dict[str, dict[str, float]] = _sides({
    # eyes: the look shapes say which way each eye turns, In toward the nose. The left eye looking in looks to the
    # face's right
    "eyeBlinkLeft": {"eyeBlinkL": 1.0},
    "eyeLookDownLeft": {"eyeLookDownL": 1.0},
    "eyeLookInLeft": {"eyeLookRightL": 1.0},
    "eyeLookOutLeft": {"eyeLookLeftL": 1.0},
    "eyeLookUpLeft": {"eyeLookUpL": 1.0},
    "eyeSquintLeft": {"eyeSquintInnerL": 1.0},
    "eyeWideLeft": {"eyeWidenL": 1.0},
    "cheekSquintLeft": {"eyeCheekRaiseL": 1.0},
    # brows
    "browDownLeft": {"browDownL": 1.0, "browLateralL": 0.3},
    "browOuterUpLeft": {"browRaiseOuterL": 1.0},
    "browInnerUp": {"browRaiseInL": 1.0, "browRaiseInR": 1.0},
    # nose
    "noseSneerLeft": {"noseWrinkleL": 1.0},
    # jaw
    "jawOpen": {"jawOpen": 1.0},
    "jawForward": {"jawFwd": 1.0},
    "jawLeft": {"jawLeft": 1.0},
    "jawRight": {"jawRight": 1.0},
    # mouth: a smile is a corner pull and a little cheek raise
    "mouthSmileLeft": {"mouthCornerPullL": 1.0, "eyeCheekRaiseL": 0.25},
    "mouthFrownLeft": {"mouthCornerDepressL": 1.0},
    "mouthDimpleLeft": {"mouthDimpleL": 1.0},
    "mouthStretchLeft": {"mouthStretchL": 1.0},
    "mouthPressLeft": {"mouthLipsPressL": 1.0},
    "mouthLowerDownLeft": {"mouthLowerLipDepressL": 1.0},
    "mouthUpperUpLeft": {"mouthUpperLipRaiseL": 1.0},
    "mouthLeft": {"mouthLeft": 1.0},
    "mouthRight": {"mouthRight": 1.0},
    "mouthClose": {f"mouthLipsTogether{c}": 1.0 for c in _ALL4},
    "mouthFunnel": {f"mouthFunnel{c}": 1.0 for c in _ALL4},
    "mouthPucker": {**{f"mouthLipsPurse{c}": 1.0 for c in _ALL4}, **{f"mouthLipsTowards{c}": 0.4 for c in _ALL4}},
    "mouthRollLower": {"mouthLowerLipRollInL": 1.0, "mouthLowerLipRollInR": 1.0},
    "mouthRollUpper": {"mouthUpperLipRollInL": 1.0, "mouthUpperLipRollInR": 1.0},
    "mouthShrugLower": {"jawChinRaiseDL": 1.0, "jawChinRaiseDR": 1.0},
    "mouthShrugUpper": {"jawChinRaiseUL": 1.0, "jawChinRaiseUR": 1.0},
    "cheekPuff": {"mouthCheekBlowL": 1.0, "mouthCheekBlowR": 1.0},
    "tongueOut": {"tongueOut": 1.0},
})


# Shapes made on top of another: the shape is the face posed with both, less the face posed with the other alone.
# Apple's mouthClose closes the lips whatever the jaw does, and is used with jawOpen (its picture shows the jaw open
# and the lips closed): on a closed jaw the MetaHuman lips-together controls move nothing.
ON_TOP_OF: dict[str, str] = {"mouthClose": "jawOpen"}


class ARKitError(ValueError):
    """Why the shapes can't be made. Nothing was made."""


# --------------------------------------------------------------------------- the controls


def missing_controls(raw_names, mapping: dict | None = None) -> list[str]:
    """The controls the mapping names that the DNA's raw controls lack (their weights are left out), sorted."""
    mapping = MAPPING if mapping is None else mapping
    have = set(raw_names)
    return sorted({c for targets in mapping.values() for c in targets if RAW_PREFIX + c not in have})


def raw_values(names, raw_names, mapping: dict | None = None) -> np.ndarray:
    """The raw control values that pose ARKit shapes `names` (one name, or several together): each control the
    mapping names at its weight (the sum, where several entries name it), within 0..1; every other control at 0.
    Controls the DNA lacks are left out."""
    mapping = MAPPING if mapping is None else mapping
    names = (names,) if isinstance(names, str) else tuple(names)
    index = {n: i for i, n in enumerate(raw_names)}
    raw = np.zeros(len(index), np.float32)
    for name in names:
        for control, weight in mapping.get(name, {}).items():
            i = index.get(RAW_PREFIX + control)
            if i is not None:
                raw[i] += weight
    return np.clip(raw, 0.0, 1.0)


# --------------------------------------------------------------------------- the mesh the rig poses


def joint_moves(dna, deltas: np.ndarray) -> np.ndarray:
    """(J, 4, 4): how far each joint moves from rest, in the DNA's space (posed world @ rest world inverse), for
    RigLogic's joint deltas (J, 9: translation, Euler rotation, scale). As the rig applies them to the bones
    (blender/rig.py): the translation is added to the joint's own in its parent's frame, the rotation turns the joint
    after its rest rotation, and the scale scales it after that."""
    d = dna.definition
    degrees = dna.descriptor.rotation_unit == "degrees"
    n = len(d.joint_names)
    deltas = np.asarray(deltas, np.float64).reshape(n, 9)
    rest_r = euler_to_matrix(d.neutral_rotations, degrees=degrees)
    turn = euler_to_matrix(deltas[:, 3:6], degrees=degrees)
    rest = np.zeros((n, 4, 4))
    rest[:, :3, :3] = rest_r
    rest[:, :3, 3] = d.neutral_translations
    rest[:, 3, 3] = 1.0
    posed = rest.copy()
    posed[:, :3, :3] = rest_r @ turn * (1.0 + deltas[:, None, 6:9])
    posed[:, :3, 3] += deltas[:, 0:3]
    parents = np.asarray(d.joint_parents)
    rest_w, posed_w = np.empty_like(rest), np.empty_like(posed)
    for j in topo_order(parents):
        p = int(parents[j])
        rest_w[j] = rest[j] if p == j else rest_w[p] @ rest[j]
        posed_w[j] = posed[j] if p == j else posed_w[p] @ posed[j]
    return posed_w @ np.linalg.inv(rest_w)


def _skin_table(mesh) -> tuple[np.ndarray, np.ndarray]:
    """(P, k) weights and joints of a DNA mesh's vertices, padded with zero weights."""
    counts = np.fromiter((len(w) for w in mesh.skin_weights), np.intp, len(mesh.skin_weights))
    k = int(counts.max(initial=0))
    weights, joints = np.zeros((len(counts), k)), np.zeros((len(counts), k), np.intp)
    if k:
        rows = np.repeat(np.arange(len(counts)), counts)
        cols = np.arange(int(counts.sum())) - np.repeat(np.cumsum(counts) - counts, counts)
        weights[rows, cols] = np.concatenate([np.asarray(w, np.float64) for w in mesh.skin_weights])
        joints[rows, cols] = np.concatenate([np.asarray(j, np.intp) for j in mesh.skin_joints])
    return weights, joints


def skin(points: np.ndarray, weights: np.ndarray, joints: np.ndarray, moves: np.ndarray) -> np.ndarray:
    """Points moved by their joints, linearly (each vertex by the weighted sum of its joints' moves, divided by the
    sum of its weights, as Blender's Armature modifier does). A vertex with no weight stays."""
    if not weights.shape[1]:
        return np.asarray(points, np.float64).copy()
    total = weights.sum(1)
    blend = np.einsum("pk,pkij->pij", weights, moves[joints][:, :, :3, :])
    weighted = total > 1e-9
    blend[weighted] /= total[weighted, None, None]
    blend[~weighted] = np.eye(4)[:3]
    return np.einsum("pij,pj->pi", blend[:, :, :3], np.asarray(points, np.float64)) + blend[:, :, 3]


def posed_points(dna, mesh_index: int, blend_shapes: np.ndarray, moves: np.ndarray, table=None) -> np.ndarray:
    """(P, 3) a DNA mesh's points (the DNA's space) as the rig poses them: its neutral points plus each of its blend
    shapes at its channel's weight, moved by the joints. `table`: _skin_table(mesh), when it is at hand."""
    mesh = dna.meshes[mesh_index]
    co = np.asarray(mesh.positions, np.float64).copy()
    for t in mesh.blend_shapes:
        w = float(blend_shapes[t.channel]) if t.channel < len(blend_shapes) else 0.0
        if w and len(t.vertex_indices):
            np.add.at(co, np.asarray(t.vertex_indices, np.intp), w * np.asarray(t.deltas, np.float64))
    weights, joints = table if table is not None else _skin_table(mesh)
    return skin(co, weights, joints, moves)


def lod_meshes(dna, lod: int, helpers: bool = False) -> list[int]:
    """The DNA's meshes at `lod` that have geometry: the head, teeth, eyes and eyelashes, and with `helpers` the
    see-through meshes too (HELPER_PARTS)."""
    d = dna.definition
    out = []
    for mi in (int(m) for m in d.lod_meshes.for_lod(lod)):
        mesh = dna.meshes[mi] if mi < len(dna.meshes) else None
        if mesh is None or not len(mesh.positions):
            continue
        if not helpers and d.mesh_names[mi].split("_lod")[0] in HELPER_PARTS:
            continue
        out.append(mi)
    return out


def make_shapes(dna, lod: int, meshes, mapping: dict | None = None, names=NAMES, progress=None) -> dict:
    """{mesh index: {"neutral": (P, 3), shape name: (P, 3) delta from neutral}} in the DNA's space, for each ARKit
    shape in `names`, made by RigLogic at `lod` (joints and blend shapes) from the raw controls the mapping gives it
    (for a shape of ON_TOP_OF, the delta from the face posed in the other shape). `progress(done, total)` is called
    after each shape. Raises ARKitError when the DNA can't make them."""
    if not 0 <= lod < dna.descriptor.lod_count:
        raise ARKitError(f"The head DNA has LODs 0 to {dna.descriptor.lod_count - 1}, not {lod}")
    meshes = list(meshes)
    if not meshes:
        raise ARKitError(f"The head DNA has no mesh with geometry at LOD {lod}")
    raw_names = dna.definition.raw_control_names
    mapping = MAPPING if mapping is None else mapping
    if not any(RAW_PREFIX + c in set(raw_names) for t in mapping.values() for c in t):
        raise ARKitError("The head DNA has none of the MetaHuman face controls (CTRL_expressions.*) the ARKit "
                         "shapes are made from")
    rl = RigLogic(dna, lod)
    tables = {mi: _skin_table(dna.meshes[mi]) for mi in meshes}

    def pose(raw):
        res = rl.evaluate_raw(raw)
        moves = joint_moves(dna, res.joint_deltas)
        return {mi: posed_points(dna, mi, res.blend_shapes, moves, tables[mi]) for mi in meshes}

    neutral = pose(np.zeros(rl.raw_count, np.float32))
    out = {mi: {"neutral": neutral[mi]} for mi in meshes}
    for k, name in enumerate(names):
        base = ON_TOP_OF.get(name)
        posed = pose(raw_values((name, base) if base else name, raw_names, mapping))
        under = pose(raw_values(base, raw_names, mapping)) if base else neutral
        for mi in meshes:
            out[mi][name] = posed[mi] - under[mi]
        if progress is not None:
            progress(k + 1, len(names))
    return out


# --------------------------------------------------------------------------- the copy's skin


def face_joint_owner(joint_names, parents) -> np.ndarray:
    """(J,) for each joint, the joint that takes its skin weights on the copy: a face joint (FACE_PREFIX) gives them
    to its nearest parent that isn't one (the head), so the copy follows the neck and the head while its face moves by
    its shapes alone; any other joint keeps its own. A face joint with no such parent keeps its own."""
    parents = np.asarray(parents)
    owner = np.arange(len(joint_names))
    for j in topo_order(parents):
        p = int(parents[j])
        if joint_names[j].startswith(FACE_PREFIX) and p != j:
            owner[j] = owner[p] if not joint_names[int(owner[p])].startswith(FACE_PREFIX) else owner[j]
    return owner


def merged_weights(mesh, owner: np.ndarray) -> list[dict[int, float]]:
    """Per vertex, {joint: weight} of a DNA mesh with each weight given to its joint's owner (face_joint_owner),
    weights on the same owner added up."""
    out = []
    for w, j in zip(mesh.skin_weights, mesh.skin_joints):
        merged: dict[int, float] = {}
        for weight, joint in zip(np.asarray(w, np.float64).tolist(), np.asarray(j, np.intp).tolist()):
            if weight > 0.0:
                o = int(owner[joint])
                merged[o] = merged.get(o, 0.0) + weight
        out.append(merged)
    return out
