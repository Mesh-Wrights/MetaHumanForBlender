"""Body Motion Retarget: play another skeleton's clip (Mixamo, BVH, mocap) on a MetaHuman body (numpy only, no bpy).

A bone map pairs the body's joints with the clip's bones by name: presets for Mixamo, BVH (CMU), Rokoko and the
Unreal Mannequin (data/retarget/*.json), or a map of the user's own, saved as JSON in the same form. The clip's motion
is taken bone by bone as a turn in world space, so the two skeletons' bone axes never have to agree:

- Match Rest Pose (plan): the clip is first turned about the vertical to face the way the body faces (G: from the
  left thigh to the right one, or the upper arms, of both at rest). Then each mapped joint of the body, from the hips
  down, swings (no twist) to point where its bone points in the clip's rest pose: from the joint to the next mapped
  joint (or the middle of several) down its chain. A T-pose clip on an A-pose body raises the body's arms. A joint's offset is its turn in
  that matched pose against its bone's rest turn.
- Retarget (solve): on each frame, each mapped joint takes its bone's world turn times that offset, so it points where
  its bone points. A joint between two mapped ones (spine_02 for a clip with three spine bones) keeps its rest turn
  from its parent. The hips move as the clip's hips do, scaled by the legs' length (k). Their height is set so that
  the lowest foot joint is as high above the floor as the clip's, scaled: the clip's floor is its lowest foot joint
  over all frames, the body's is its lowest foot joint at rest. So longer legs don't sink and shorter ones don't float.

Everything is worked out in the body armature's space: Blender bones (bone.matrix_local, pose basis) on both sides,
each armature object's world matrix taking it to the scene. Bone constraints and inherit options other than the
defaults aren't read.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .body import _DIGIT, base_name, is_main
from .skeleton import topo_order

PRESET_DIR = Path(__file__).resolve().parents[1] / "data" / "retarget"
FORMAT = 1                                      # the version of the JSON form a map is saved in

HIPS = "pelvis"
FEET = ("foot_l", "foot_r", "ball_l", "ball_r")
LEGS = (("thigh_l", "calf_l", "foot_l"), ("thigh_r", "calf_r", "foot_r"))
SIDES = (("thigh_l", "thigh_r"), ("upperarm_l", "upperarm_r"), ("clavicle_l", "clavicle_r"))     # left minus right


# ------------------------------------------------------------------------------------------------ names and maps


def norm(name: str) -> str:
    """A bone name as maps compare it: without a namespace ('mixamorig:', 'Armature|'), case or punctuation."""
    name = re.split(r"[:|]", name)[-1]
    return re.sub(r"[^a-z0-9]", "", name.lower())


def is_digit(name: str) -> bool:
    """A finger or toe joint of a MetaHuman body."""
    return bool(_DIGIT.match(base_name(name)))


def body_joints(names, parents, driven=None) -> list[int]:
    """The joints of a MetaHuman body a clip turns: the torso, limbs, fingers and toes (body.is_main), but its root and
    the joints the body rig drives (`driven`: (J,) bools), which follow the others."""
    out = []
    for j, name in enumerate(names):
        if is_main(name) and int(parents[j]) != j and not (driven is not None and driven[j]):
            out.append(j)
    return out


def read_map(data) -> tuple[str, dict[str, list[str]]]:
    """(name, {joint: [bone names, the first found wins]}) of a bone map as JSON gives it:
    {"name": ..., "bones": {"pelvis": "Hips", "spine_01": ["Spine", "LowerBack"], ...}}. Raises ValueError, saying
    what is wrong, for anything else."""
    if not isinstance(data, dict) or not isinstance(data.get("bones"), dict):
        raise ValueError('it isn\'t a bone map: it needs a "bones" object of body joint: clip bone names')
    out = {}
    for joint, bones in data["bones"].items():
        bones = [bones] if isinstance(bones, str) else bones
        if not isinstance(bones, list) or not all(isinstance(b, str) for b in bones):
            raise ValueError(f'the bones of "{joint}" aren\'t a name or a list of names')
        if any(b.strip() for b in bones):
            out[str(joint)] = [b for b in bones if b.strip()]
    return str(data.get("name", "")), out


def map_data(name: str, mapping: dict[str, str]) -> dict:
    """The JSON form of a bone map, {joint: clip bone}, joints without a bone left out (read_map reads it)."""
    return {"name": name, "format": FORMAT, "bones": {j: b for j, b in mapping.items() if b}}


def load_map(path) -> tuple[str, dict[str, list[str]]]:
    """read_map of a JSON file; ValueError says what is wrong with it."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError) as exc:
        raise ValueError(f"it can't be read ({exc})") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"it isn't JSON (line {exc.lineno}: {exc.msg})") from exc
    return read_map(data)


def presets(folder=PRESET_DIR) -> dict[str, tuple[str, str, dict[str, list[str]]]]:
    """{id (the file's stem): (name, description, map)} of the bone maps that come with the add-on, in their order."""
    found = []
    for path in sorted(Path(folder).glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        name, bones = read_map(data)
        found.append((data.get("order", 99), path.stem, name or path.stem, str(data.get("description", "")), bones))
    return {stem: (name, text, bones) for _, stem, name, text, bones in sorted(found)}


def auto_map(candidates: dict[str, list[str]], source_names, targets) -> dict[str, str]:
    """{joint: clip bone} for each joint of `targets` whose candidates name a bone of `source_names` (norm()); the
    first candidate found wins, and a bone goes to one joint only."""
    by_norm = {}
    for name in source_names:
        by_norm.setdefault(norm(name), name)
    out, used = {}, set()
    for joint in targets:
        for bone in candidates.get(joint, ()):
            found = by_norm.get(norm(bone))
            if found is not None and found not in used:
                out[joint] = found
                used.add(found)
                break
    return out


def best_preset(maps: dict, source_names, targets) -> str | None:
    """The id of the preset that maps the most joints of `targets` to bones of `source_names` (None if none maps the
    hips). Of presets that map as many, the one that maps the most of the body (its joints other than fingers and
    toes) wins, then the first: a CMU library file has one finger bone a side with a Mixamo name, so Mixamo maps as
    many joints as BVH (CMU) does, but leaves out a spine and a neck bone. `maps`: presets()."""
    found = {k: auto_map(m[2], source_names, targets) for k, m in maps.items()}
    scores = {k: (len(v), sum(not is_digit(j) for j in v)) for k, v in found.items() if HIPS in v}
    return max(scores, key=lambda k: scores[k]) if scores else None


# ------------------------------------------------------------------------------------------------ the maths


@dataclass
class Rig:
    parents: np.ndarray             # (B,) each bone's parent, -1 for none
    rest: np.ndarray                # (B, 4, 4) the bones at rest, in armature space (Blender's bone.matrix_local)
    world: np.ndarray               # (4, 4) the armature object's world matrix

    def __post_init__(self):
        self.parents = np.asarray(self.parents, np.int64)
        self.rest = np.asarray(self.rest, np.float64)
        self.world = np.asarray(self.world, np.float64)
        self.order = topo_order(np.where(self.parents < 0, np.arange(len(self.parents)), self.parents))
        self.rel = self.rest.copy()                 # a bone at rest against its parent at rest
        for b, p in enumerate(self.parents):
            if p >= 0:
                self.rel[b] = np.linalg.inv(self.rest[p]) @ self.rest[b]


def pose(rig: Rig, basis: np.ndarray) -> np.ndarray:
    """(..., B, 4, 4) the posed bones in armature space, from each bone's pose basis (..., B, 4, 4) (Blender's
    matrix_basis): a bone's matrix is its parent's times its rest against its parent's times its basis."""
    basis = np.asarray(basis, np.float64)
    out = np.empty_like(basis)
    for b in rig.order:
        p = rig.parents[b]
        out[..., b, :, :] = (out[..., p, :, :] @ rig.rel[b] if p >= 0 else rig.rest[b]) @ basis[..., b, :, :]
    return out


def ortho(m: np.ndarray) -> np.ndarray:
    """The rotation nearest each (..., 3, 3) matrix: its scale taken out."""
    u, _, vt = np.linalg.svd(m)
    r = u @ vt
    flip = np.linalg.det(r) < 0
    if np.any(flip):
        u[flip, :, -1] *= -1
        r = u @ vt
    return r


def swing(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The smallest rotation (3, 3) that turns direction `a` to direction `b` (none when either has no length)."""
    la, lb = np.linalg.norm(a), np.linalg.norm(b)
    if la < 1e-12 or lb < 1e-12:
        return np.eye(3)
    a, b = a / la, b / lb
    v, c = np.cross(a, b), float(a @ b)
    if c < -1.0 + 1e-12:                            # opposite: half a turn about any axis square to them
        axis = np.cross(a, np.eye(3)[int(np.argmin(np.abs(a)))])
        axis /= np.linalg.norm(axis)
        return 2.0 * np.outer(axis, axis) - np.eye(3)
    vx = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])
    return np.eye(3) + vx + vx @ vx / (1.0 + c)


def yaw(a: np.ndarray, b: np.ndarray, up: np.ndarray) -> np.ndarray | None:
    """(3, 3) the turn about `up` (a unit vector) that takes direction `a` to direction `b`, both seen from above, or
    None when either is vertical."""
    a, b = a - up * float(a @ up), b - up * float(b @ up)
    if np.linalg.norm(a) < 1e-9 or np.linalg.norm(b) < 1e-9:
        return None
    angle = np.arctan2(float(np.cross(a, b) @ up), float(a @ b))
    k = np.array([[0.0, -up[2], up[1]], [up[2], 0.0, -up[0]], [-up[1], up[0], 0.0]])
    return np.eye(3) + np.sin(angle) * k + (1.0 - np.cos(angle)) * k @ k


@dataclass
class Plan:
    """What a retarget needs from both rest poses (plan()); `matched` is the body in the clip's rest pose."""
    pairs: list[tuple[int, int]]            # (body bone, clip bone), the body's in hierarchy order
    keyed: list[int]                        # body bones that get keys, in hierarchy order
    to_body: np.ndarray                     # (4, 4) clip armature space to body armature space
    turn: np.ndarray                        # (3, 3) G: turns the clip to face the way the body faces
    offsets: np.ndarray                     # (P, 3, 3) each pair's turn from its clip bone to its body joint
    start: np.ndarray                       # (B, 4, 4) the body as it starts: keyed bones at rest, others posed
    matched: dict                           # {body bone: (4, 4)} the keyed bones in the clip's rest pose
    up: np.ndarray                          # (3,) the scene's up (+Z) in body armature space
    k: float                                # how much longer the body's legs are than the clip's
    hips: int                               # the index in `pairs` of the hips
    feet: list[int]                         # the indexes in `pairs` of the feet and balls
    floor: float                            # the body's lowest foot joint at rest, along `up`
    height: float                           # the body's hips above `floor` at rest
    clip_height: float                      # the clip's hips above its lowest foot joint, at its rest
    notes: list[str] = field(default_factory=list)


def _mapped_parent(rig: Rig, b: int, mapped) -> int:
    """The nearest bone above `b` that is in `mapped`, or -1."""
    p = rig.parents[b]
    while p >= 0 and p not in mapped:
        p = rig.parents[p]
    return int(p)


def plan(src: Rig, tgt: Rig, tgt_names, tgt_basis: np.ndarray, pairs: dict[int, int], keyable) -> Plan:
    """Match Rest Pose: how the body (`tgt`, whose bones are posed by `tgt_basis` (B, 4, 4) but those it keys) takes
    the clip's (`src`) turns. `pairs`: {body bone: clip bone}, body bones of `keyable` only. Keyed: the mapped joints
    and the joints of `keyable` between a mapped one and the nearest mapped one above it. Raises ValueError when the
    hips (pelvis) aren't mapped."""
    names = list(tgt_names)
    index = {n: i for i, n in enumerate(names)}
    keyable = set(int(k) for k in keyable)
    pairs = {int(t): int(s) for t, s in pairs.items() if int(t) in keyable}
    hips = index.get(HIPS)
    if hips is None or hips not in pairs:
        raise ValueError(f"{HIPS} has no bone in the map: map it to the clip's hips")
    keyed = set(pairs)
    for t in pairs:
        chain, p = [], tgt.parents[t]
        while p >= 0 and p not in pairs:
            chain.append(int(p))
            p = tgt.parents[p]
        if p >= 0:
            keyed.update(c for c in chain if c in keyable)
    stray = [names[t] for t in pairs if t != hips and _mapped_parent(tgt, t, pairs) < 0]
    if stray:
        raise ValueError(f"{', '.join(stray[:3])} isn't below {HIPS}: it can't follow the clip's hips")
    order = [b for b in tgt.order if b in keyed]
    pair_list = [(t, pairs[t]) for t in order if t in pairs]
    basis = np.asarray(tgt_basis, np.float64).copy()
    basis[list(keyed)] = np.eye(4)
    start = pose(tgt, basis)

    to_body = np.linalg.inv(tgt.world) @ src.world
    clip = to_body @ src.rest                       # the clip at rest, in the body's space
    clip_rot, clip_at = ortho(clip[:, :3, :3]), clip[:, :3, 3]
    at = start[:, :3, 3]
    up = np.linalg.inv(tgt.world)[:3, :3] @ np.array([0.0, 0.0, 1.0])
    up /= np.linalg.norm(up)

    notes = []
    side = next(((l, r) for l, r in ((index.get(a), index.get(b)) for a, b in SIDES) if l in pairs and r in pairs),
                None)
    turn = yaw(clip_at[pairs[side[0]]] - clip_at[pairs[side[1]]], at[side[0]] - at[side[1]], up) \
        if side is not None else None
    if turn is None:
        turn = np.eye(3)
        notes.append("The clip isn't turned to face the way the body faces: map both thighs (or upper arms)")
    clip_rot, clip_at = turn @ clip_rot, clip_at @ turn.T

    matched = {}
    for b in order:
        p = tgt.parents[b]
        m = (matched[p] if p in matched else start[p]) @ tgt.rel[b] if p >= 0 else start[b].copy()
        if b in pairs and b != hips:
            kids = [c for c in pairs if _mapped_parent(tgt, c, pairs) == b]
            if kids:
                to_kid = m @ np.linalg.inv(start[b])
                aim = np.mean([(to_kid @ start[c])[:3, 3] for c in kids], axis=0) - m[:3, 3]
                want = np.mean([clip_at[pairs[c]] for c in kids], axis=0) - clip_at[pairs[b]]
                m[:3, :3] = swing(aim, want) @ m[:3, :3]
        matched[b] = m
    offsets = np.array([clip_rot[s].T @ matched[t][:3, :3] for t, s in pair_list])

    k, legs = 1.0, []
    for chain in LEGS:
        ids = [index.get(n) for n in chain]
        if all(i in pairs for i in ids):
            legs.append((sum(np.linalg.norm(at[b] - at[a]) for a, b in zip(ids, ids[1:])),
                         sum(np.linalg.norm(clip_at[pairs[b]] - clip_at[pairs[a]]) for a, b in zip(ids, ids[1:]))))
    feet = [i for i, (t, _) in enumerate(pair_list) if names[t] in FEET]
    floor = min(float(at[pair_list[i][0]] @ up) for i in feet) if feet else float(at[hips] @ up)
    clip_floor = min(float(clip_at[pair_list[i][1]] @ up) for i in feet) if feet else float(clip_at[pairs[hips]] @ up)
    height, clip_height = float(at[hips] @ up) - floor, float(clip_at[pairs[hips]] @ up) - clip_floor
    if legs and sum(s for _, s in legs) > 1e-9:
        k = sum(t for t, _ in legs) / sum(s for _, s in legs)
    elif feet and clip_height > 1e-9:
        k = height / clip_height
    else:
        notes.append("The hips' motion isn't scaled: map the thighs, calves and feet")
    if not feet:
        notes.append("The feet aren't kept on the ground: map the feet")
    return Plan(pair_list, order, to_body, turn, offsets, start, matched, up, float(k),
                next(i for i, (t, _) in enumerate(pair_list) if t == hips), feet, floor, height, clip_height, notes)


def _bases(tgt: Rig, plan_: Plan, posed: dict) -> np.ndarray:
    """(..., K, 4, 4) the pose basis of each keyed bone (plan_.keyed) that gives the posed bones `posed`."""
    out = []
    for b in plan_.keyed:
        p = tgt.parents[b]
        parent = (posed[p] if p in posed else plan_.start[p]) @ tgt.rel[b] if p >= 0 else tgt.rest[b]
        out.append(np.linalg.inv(parent) @ posed[b])
    return np.stack(out, axis=-3)


def matched_basis(tgt: Rig, plan_: Plan) -> np.ndarray:
    """(K, 4, 4) the pose basis of each keyed bone in the clip's rest pose (Match Rest Pose)."""
    return _bases(tgt, plan_, plan_.matched)


def solve(plan_: Plan, src: Rig, tgt: Rig, src_basis: np.ndarray, scale_root: bool = True,
          feet: bool = True) -> np.ndarray:
    """(F, K, 4, 4) the pose basis of each keyed bone (plan_.keyed) on each frame of the clip, whose bones are posed by
    `src_basis` (F, Bs, 4, 4). `scale_root`: the hips move by the legs' scale (plan_.k), else as far as the clip's.
    `feet`: the hips' height keeps the lowest foot joint as high above the floor as the clip's, scaled."""
    clip = plan_.to_body @ pose(src, src_basis)
    rot = plan_.turn @ ortho(clip[..., :3, :3])
    at = clip[..., :3, 3] @ plan_.turn.T
    rest_at = (plan_.to_body @ src.rest)[:, :3, 3] @ plan_.turn.T
    up, k = plan_.up, plan_.k if scale_root else 1.0
    frames = len(clip)
    t_hips, s_hips = plan_.pairs[plan_.hips]
    foot_pairs = [plan_.pairs[i] for i in plan_.feet]

    move = at[:, s_hips] - rest_at[s_hips]
    hips_at = plan_.start[t_hips][:3, 3] + k * (move - np.outer(move @ up, up))
    if foot_pairs:
        lowest = np.min([at[:, s] @ up for _, s in foot_pairs], axis=0)
        floor = float(lowest.min())                 # the clip's floor: its lowest foot joint on any frame
        height = plan_.floor + plan_.height + k * ((at[:, s_hips] @ up - floor) - plan_.clip_height)
    else:
        lowest, floor = None, 0.0
        height = plan_.start[t_hips][:3, 3] @ up + k * (move @ up)
    hips_at += np.outer(height - hips_at @ up, up)

    pair_of = {t: i for i, (t, _) in enumerate(plan_.pairs)}
    posed = {}
    for b in plan_.keyed:
        p = tgt.parents[b]
        parent = posed[p] if p in posed else np.broadcast_to(plan_.start[p] if p >= 0 else np.eye(4), (frames, 4, 4))
        m = parent @ (tgt.rel[b] if p >= 0 else tgt.rest[b])
        if b in pair_of:
            i = pair_of[b]
            m[:, :3, :3] = rot[:, plan_.pairs[i][1]] @ plan_.offsets[i]
        if b == t_hips:
            m[:, :3, 3] = hips_at
        posed[b] = m
    if feet and foot_pairs:
        body_lowest = np.min([posed[t][:, :3, 3] @ up for t, _ in foot_pairs], axis=0)
        shift = plan_.floor + k * (lowest - floor) - body_lowest
        for b in plan_.keyed:
            posed[b][:, :3, 3] += np.outer(shift, up)
    return _bases(tgt, plan_, posed)
