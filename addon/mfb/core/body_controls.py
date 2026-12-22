"""Body Animation Controls: the control rig laid over a MetaHuman body (numpy only).

The controls are bones of an armature of their own, `<name>_controls`, never of the character's: its skeleton, its
DNA and what Export to Unreal writes stay as they are. Each of the body's segment joints (JOINTS: the root, the
pelvis, the spine, the neck and the head, the clavicles, the arms and legs, the hands, the feet and the balls of the
feet) copies the transform of one bone of the controls (Rig.follow), in world space. No other joint is touched: the
twist and corrective joints stay with the body's live rig (RigLogic), which reads the pose the controls give, and the
fingers and toes keep their own channels.

What moves what (each control is CTRL_<name>):
- root: the whole character. body: everything above the feet and hands in IK (the centre of gravity). hips: the
  pelvis alone. chest: the five spine joints, each turning by a fifth of the chest's turn (Rig.spread), so the spine
  bends smoothly. neck: the two neck joints, a half each. head: the head.
- clavicle_l/_r: a shoulder. toes_l/_r: the ball of a foot.
- An arm or a leg has an FK chain (upperarm_fk, lowerarm_fk, hand_fk; thigh_fk, calf_fk, foot_fk: turn each joint)
  and an IK chain (hand_ik or foot_ik: where the hand or foot goes; elbow or knee: where the elbow or knee points).
  A switch on the controls armature (switch_name: ik_arm_l, ...) blends between the two (Rig.blend): 1 is IK, 0 FK.
  In IK the hand or foot stays on the end of its chain, turned as its control (Rig.turn): a control out of reach
  leaves the limb straight towards it, never the hand off the wrist or the foot off the ankle.

A bone of the controls whose transform a joint copies has that joint's rest frame, so the body doesn't move when the
controls are added. Controls that are moved freely (root aside: body, hips, chest, neck, head, foot_ik, the poles) are
upright or flat on the floor instead, and a mechanism bone (MCH_) under them carries the joint's frame.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

SPINE = ("spine_01", "spine_02", "spine_03", "spine_04", "spine_05")
NECK = ("neck_01", "neck_02")
SIDES = ("l", "r")
LIMBS = {f"{kind}_{s}": tuple(f"{j}_{s}" for j in chain)
         for kind, chain in (("arm", ("upperarm", "lowerarm", "hand")), ("leg", ("thigh", "calf", "foot")))
         for s in SIDES}
JOINTS = ("root", "pelvis", *SPINE, *NECK, "head", "clavicle_l", "clavicle_r",
          *LIMBS["arm_l"], *LIMBS["arm_r"], *LIMBS["leg_l"], *LIMBS["leg_r"], "ball_l", "ball_r")

PREFIX = "CTRL_"            # a control the animator moves
MECHANISM = "MCH_"          # a bone that only carries a control's motion to a joint
BODY, IK, FK, MCH = "BODY", "IK", "FK", "MCH"     # what a bone is: its bone collection on the controls armature
POLE_SHARE = 0.5            # a knee or elbow control is this share of its limb in front of the knee or behind the elbow
STRAIGHT = 1e-3             # a limb bent by less than this share of its length is straight: the pole goes by `front`


def switch_name(limb: str) -> str:
    """The custom property of the controls armature that switches a limb between IK (1) and FK (0)."""
    return f"ik_{limb}"


def missing(names) -> list[str]:
    """The segment joints a skeleton lacks: the controls need all of them."""
    have = set(names)
    return [j for j in JOINTS if j not in have]


@dataclass
class Bone:
    name: str
    matrix: np.ndarray                      # (4, 4) at rest, in the armature's space: its axes (Y along it), its head
    length: float
    parent: str = ""
    kind: str = MCH                         # BODY, IK, FK (controls) or MCH (hidden)
    side: str = ""                          # "l", "r" or "" (the middle)
    shape: tuple | None = None              # (vertices (N, 3) in the bone's own space, edges (E, 2)) of a control
    lock_location: bool = False
    lock_rotation: bool = False
    connect: bool = False


@dataclass
class Rig:
    bones: dict = field(default_factory=dict)       # name -> Bone, each after its parent
    follow: dict = field(default_factory=dict)      # body joint -> the bone whose transform it copies
    blend: dict = field(default_factory=dict)       # MCH bone -> (FK bone, IK bone, switch)
    spread: dict = field(default_factory=dict)      # MCH bone -> (the control whose turn it takes a share of, share)
    ik: dict = field(default_factory=dict)          # limb -> (the chain's last bone, its target, its pole)
    turn: dict = field(default_factory=dict)        # MCH bone -> the bone whose rotation (in world space) it copies
    snap: dict = field(default_factory=dict)        # limb -> {"fk": [(FK control, IK bone it matches)],
    #                                                 "target": (IK control, the bone of it the hand or foot follows,
    #                                                 the FK control it matches), "pole": (pole, (3 FK controls)),
    #                                                 "distance": how far the pole is from the knee or elbow}
    size: float = 1.0                               # the body's height to the head joint, in armature units

    def add(self, bone: Bone) -> Bone:
        if bone.name in self.bones:
            raise ValueError(f"two control bones named {bone.name}")
        if bone.parent and bone.parent not in self.bones:
            raise ValueError(f"{bone.name}'s parent {bone.parent} comes after it")
        self.bones[bone.name] = bone
        return bone


# --------------------------------------------------------------------------- maths


def unit(v) -> np.ndarray:
    v = np.asarray(v, np.float64)
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else v * 0.0


def frame(head, y, z_hint) -> np.ndarray:
    """(4, 4) a bone's rest matrix: its head, Y along `y`, Z as near `z_hint` as Y lets it be."""
    yy = unit(y)
    xx = unit(np.cross(yy, z_hint))
    if not xx.any():                                    # z_hint along y: any side will do
        xx = unit(np.cross(yy, [1.0, 0.0, 0.0] if abs(yy[0]) < 0.9 else [0.0, 1.0, 0.0]))
    m = np.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = xx, yy, np.cross(xx, yy), head
    return m


def to_local(points, matrix) -> np.ndarray:
    """Points of the armature's space in a bone's own space (its rest matrix, whose axes are of unit length)."""
    m = np.asarray(matrix, np.float64)
    return (np.asarray(points, np.float64) - m[:3, 3]) @ m[:3, :3]


def pole_point(a, b, c, away, distance: float) -> np.ndarray:
    """Where a knee or elbow control goes: `distance` from the middle joint `b` of the limb a-b-c, on the side it bends
    to. A limb that is (nearly) straight bends to `away`."""
    a, b, c = (np.asarray(x, np.float64) for x in (a, b, c))
    line = c - a
    t = float((b - a) @ line) / max(float(line @ line), 1e-30)
    bend = b - (a + t * line)
    if np.linalg.norm(bend) <= STRAIGHT * np.linalg.norm(line):
        bend = np.asarray(away, np.float64) - line * (float(np.asarray(away) @ line) / max(float(line @ line), 1e-30))
    return b + unit(bend) * distance


def signed_angle(u, v, normal) -> float:
    """The angle from u to v, negative when it turns the other way round `normal` (as Blender's IK pole angle)."""
    u, v = unit(u), unit(v)
    angle = float(np.arccos(np.clip(u @ v, -1.0, 1.0)))
    turn = np.cross(u, v)
    if np.linalg.norm(turn) > 1e-12 and float(unit(turn) @ unit(normal)) > np.cos(1.0):
        angle = -angle
    return angle


def pole_angle(base_head, base_tail, base_x, tip, pole) -> float:
    """The pole angle (radians) that keeps a two-bone IK chain as it is at rest: base_* is the chain's first bone (its
    X axis), tip the end of its last bone, pole where the pole target is."""
    base_head, base_tail, tip, pole = (np.asarray(x, np.float64) for x in (base_head, base_tail, tip, pole))
    normal = np.cross(tip - base_head, pole - base_head)
    toward = np.cross(normal, base_tail - base_head)
    return signed_angle(base_x, toward, base_tail - base_head)


# --------------------------------------------------------------------------- shapes (in armature space)


def _circle(centre, normal, radius: float, n: int = 24):
    a = unit(np.cross(normal, [0.0, 0.0, 1.0] if abs(unit(normal)[2]) < 0.9 else [1.0, 0.0, 0.0]))
    b = np.cross(unit(normal), a)
    t = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    points = np.asarray(centre) + radius * (np.cos(t)[:, None] * a + np.sin(t)[:, None] * b)
    return points, np.stack([np.arange(n), (np.arange(n) + 1) % n], axis=1)


def _box(centre, axes, half):
    """A box: `axes` (3, 3) its directions (rows), `half` its half sizes along them."""
    corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], np.float64)
    points = np.asarray(centre) + (corners * np.asarray(half)) @ np.asarray(axes)
    edges = [(i, j) for i in range(8) for j in range(i + 1, 8) if bin(i ^ j).count("1") == 1]
    return points, np.array(edges)


def _rectangle(centre, along, across, length: float, width: float):
    c = np.asarray(centre)
    points = np.array([c + sa * along * length / 2 + sb * across * width / 2 for sa, sb in
                       ((-1, -1), (1, -1), (1, 1), (-1, 1))])
    return points, np.array([(0, 1), (1, 2), (2, 3), (3, 0)])


def _diamond(centre, radius: float):
    axes = np.eye(3) * radius
    points = np.asarray(centre) + np.concatenate([axes, -axes])
    edges = [(i, j) for i in range(6) for j in range(i + 1, 6) if j != i + 3]
    return points, np.array(edges)


def _shape(bone: Bone, points_edges) -> Bone:
    points, edges = points_edges
    bone.shape = (to_local(points, bone.matrix), np.asarray(edges, np.int64))
    return bone


# --------------------------------------------------------------------------- the rig


def plan(names, parents, rest, lengths=None) -> Rig:
    """The control rig of a MetaHuman body. names, parents: the armature's bones; rest (J, 4, 4): their rest matrices
    in the armature's space (Y along each bone); lengths: their lengths (only for how long the bones copying a joint
    are drawn). Raises ValueError when segment joints are missing (missing())."""
    lacking = missing(names)
    if lacking:
        raise ValueError(f"the skeleton lacks {len(lacking)} joints of a MetaHuman body ({', '.join(lacking[:4])})")
    index = {n: j for j, n in enumerate(names)}
    rest = np.asarray(rest, np.float64)

    def at(j):
        return rest[index[j], :3, 3]

    def joint_rest(j):
        m = rest[index[j]].copy()
        m[:3, :3] = m[:3, :3] / np.linalg.norm(m[:3, :3], axis=0)          # a scaled armature's rest: axes only
        return m

    up = unit(at("head") - at("root"))
    size = float(np.linalg.norm(at("head") - at("root")))
    toes = sum(at(f"ball_{s}") - at(f"foot_{s}") for s in SIDES)
    front = unit(toes - up * float(toes @ up))
    if not front.any():
        raise ValueError("the feet don't say where the body faces: the balls of the feet are above the ankles")
    floor = at("root")
    rig = Rig(size=size)

    def upright(head):
        return frame(head, up, front)

    def flat(head):
        return frame(head, front, up)

    def deform(name, joint, parent, kind=MCH, side="", length=None):
        """A bone with the joint's rest frame, which the joint copies when `joint` follows it."""
        return rig.add(Bone(name, joint_rest(joint), length or 0.1 * size, parent, kind, side))

    def ctrl(name):
        return PREFIX + name

    def mch(name):
        return MECHANISM + name

    # the middle: root, body, hips, chest and spine, neck, head
    root = deform(ctrl("root"), "root", "", BODY, length=0.15 * size)
    _shape(root, _circle(floor, up, 0.25 * size, 32))
    rig.follow["root"] = root.name
    body = _shape(rig.add(Bone(ctrl("body"), flat(at("pelvis")), 0.1 * size, root.name, BODY)),
                  _circle(at("pelvis"), up, 0.2 * size, 32))
    hips = _shape(rig.add(Bone(ctrl("hips"), upright(at("pelvis")), 0.08 * size, body.name, BODY,
                               lock_location=True)), _circle(at("pelvis") - up * 0.04 * size, up, 0.13 * size))
    deform(mch("pelvis"), "pelvis", hips.name)
    rig.follow["pelvis"] = mch("pelvis")
    top = at("spine_05")
    chest = _shape(rig.add(Bone(ctrl("chest"), upright(at("spine_01")), float(np.linalg.norm(top - at("spine_01"))),
                                body.name, BODY, lock_location=True)),
                   _circle(at("spine_04"), up, 0.12 * size))

    def bending(chain, control, parent, after):
        """Mechanism bones that share a control's turn along a chain of joints (spine, neck)."""
        for k, joint in enumerate(chain):
            nxt = at(chain[k + 1]) if k + 1 < len(chain) else at(after)
            rig.add(Bone(mch(joint), upright(at(joint)), max(float(np.linalg.norm(nxt - at(joint))), 0.02 * size),
                         parent))
            rig.spread[mch(joint)] = (control, 1.0 / len(chain))
            deform(mch(joint) + "_d", joint, mch(joint), length=0.05 * size)
            rig.follow[joint] = mch(joint) + "_d"
            parent = mch(joint)

    bending(SPINE, chest.name, body.name, "neck_01")
    neck_base = mch("spine_05") + "_d"
    neck = _shape(rig.add(Bone(ctrl("neck"), upright(at("neck_01")), float(np.linalg.norm(at("head") - at("neck_01"))),
                               neck_base, BODY, lock_location=True)),
                  _circle((at("neck_01") + at("head")) / 2, up, 0.06 * size))
    bending(NECK, neck.name, neck_base, "head")
    head = _shape(rig.add(Bone(ctrl("head"), upright(at("head")), 0.12 * size, mch("neck_02") + "_d", BODY,
                               lock_location=True)), _circle(at("head") + up * 0.1 * size, up, 0.09 * size))
    deform(mch("head") + "_d", "head", head.name)
    rig.follow["head"] = mch("head") + "_d"

    # the limbs
    for s in SIDES:
        clav = deform(ctrl(f"clavicle_{s}"), f"clavicle_{s}", neck_base, BODY, s,
                      float(np.linalg.norm(at(f"upperarm_{s}") - at(f"clavicle_{s}"))))
        clav.lock_location = True
        _shape(clav, _circle((at(f"clavicle_{s}") + at(f"upperarm_{s}")) / 2, at(f"upperarm_{s}") - at(f"clavicle_{s}"),
                             0.035 * size))
        rig.follow[f"clavicle_{s}"] = clav.name
        for kind, parent, away, end_name, pole_name in (("arm", clav.name, -front, "hand", "elbow"),
                                                        ("leg", hips.name, front, "foot", "knee")):
            limb = f"{kind}_{s}"
            a, b, c = LIMBS[limb]
            pa, pb, pc = at(a), at(b), at(c)
            switch = switch_name(limb)
            reach = float(np.linalg.norm(pb - pa) + np.linalg.norm(pc - pb))
            pole_at = pole_point(pa, pb, pc, away, POLE_SHARE * reach)
            toward = pole_at - pb
            # FK: a chain of controls with the joints' frames
            fk, up_chain = [], parent
            for j, nxt, radius in ((a, pb, 0.05), (b, pc, 0.04), (c, None, 0.035)):
                tail = nxt if nxt is not None else at(j) + (at(j) - at(b)) * 0.3
                bone = deform(ctrl(f"{j[:-2]}_fk_{s}"), j, up_chain, FK, s, float(np.linalg.norm(tail - at(j))))
                bone.lock_location = True
                mid = at(j) + (tail - at(j)) * 0.4
                _shape(bone, _circle(mid, tail - at(j), radius * size))
                fk.append(bone.name)
                up_chain = bone.name
            # IK: two bones from joint to joint, their X axes to the pole, and the target and pole controls
            first = rig.add(Bone(mch(f"{a[:-2]}_ik_{s}"), frame(pa, pb - pa, np.cross(toward, pb - pa)),
                                 float(np.linalg.norm(pb - pa)), parent))
            second = rig.add(Bone(mch(f"{b[:-2]}_ik_{s}"), frame(pb, pc - pb, np.cross(toward, pc - pb)),
                                  float(np.linalg.norm(pc - pb)), first.name, connect=True))
            first_d = deform(mch(f"{a[:-2]}_ikd_{s}"), a, first.name).name
            second_d = deform(mch(f"{b[:-2]}_ikd_{s}"), b, second.name).name
            if kind == "arm":
                target = deform(ctrl(f"hand_ik_{s}"), c, root.name, IK, s, 0.08 * size)
                _shape(target, _box(at(c) + unit(pc - pb) * 0.03 * size, np.eye(3), [0.04 * size] * 3))
                result = target.name
            else:
                target = rig.add(Bone(ctrl(f"foot_ik_{s}"), flat(pc), 0.1 * size, root.name, IK, s))
                ball = at(f"ball_{s}")
                sole = floor + (pc + ball) / 2 - up * float(((pc + ball) / 2 - floor) @ up)
                length = 2.0 * float(np.linalg.norm((ball - pc) - up * float((ball - pc) @ up))) + 0.06 * size
                _shape(target, _rectangle(sole + front * 0.02 * size, front, unit(np.cross(front, up)), length,
                                          0.07 * size))
                result = deform(mch(f"foot_ik_{s}"), c, target.name).name
            # the hand or foot stays on the end of the chain, turned as its control: a target out of reach doesn't
            # pull it off the wrist or the ankle
            end = deform(mch(f"{c[:-2]}_ike_{s}"), c, second.name).name
            rig.turn[end] = result
            pole = _shape(rig.add(Bone(ctrl(f"{pole_name}_{s}"), upright(pole_at), 0.04 * size, root.name, IK, s,
                                       lock_rotation=True)), _diamond(pole_at, 0.025 * size))
            rig.ik[limb] = (second.name, target.name, pole.name)
            # what each joint copies: FK and IK blended by the switch
            for j, fk_bone, ik_bone in zip((a, b, c), fk, (first_d, second_d, end)):
                deform(mch(j), j, "")
                rig.blend[mch(j)] = (fk_bone, ik_bone, switch)
                rig.follow[j] = mch(j)
            rig.snap[limb] = {"fk": list(zip(fk, (first_d, second_d, end))),
                              "target": (target.name, result, fk[2]), "pole": (pole.name, tuple(fk)),
                              "distance": POLE_SHARE * reach}
        toes = deform(ctrl(f"toes_{s}"), f"ball_{s}", mch(f"foot_{s}"), FK, s, 0.06 * size)
        toes.lock_location = True
        _shape(toes, _circle(at(f"ball_{s}"), front, 0.035 * size))
        rig.follow[f"ball_{s}"] = toes.name
    return rig
