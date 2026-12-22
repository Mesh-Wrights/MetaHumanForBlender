"""Body Game LOD: what a level of detail of the body keeps of LOD 0's joints and correctives, by body part (no bpy).

A MetaHuman body DNA lists the joints each LOD has (definition.lod_joints) and the RBF solvers RigLogic evaluates at
each (rbf.lod_solvers). Helper joints are the joints the body's RigLogic moves: the correctives of the RBF solvers and
the twist joints. A helper joint still moves at a LOD when RigLogic drives it there and the LOD lists it (a joint the
LOD doesn't list has no vertex of that LOD's mesh to move). In Epic's archetype body (UE 5.7), LOD 1 keeps 28 of the
172 finger helper joints and 42 of the 72 RBF solvers; LOD 2 and 3 keep no corrective at all.

A joint's body part is told by its name (`index_02_bulge_l` is a finger joint), or else by its nearest parent whose
name tells it; a solver's by the joint it reads.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

PARTS = ("Fingers", "Hands", "Arms", "Torso", "Neck", "Legs", "Feet", "Other")
_BY_WORD = {"thumb": "Fingers", "index": "Fingers", "middle": "Fingers", "ring": "Fingers", "pinky": "Fingers",
            "hand": "Hands", "wrist": "Hands",
            "clavicle": "Arms", "upperarm": "Arms", "lowerarm": "Arms",
            "root": "Torso", "pelvis": "Torso", "spine": "Torso",
            "neck": "Neck", "head": "Neck",
            "thigh": "Legs", "calf": "Legs",
            "foot": "Feet", "ball": "Feet", "ankle": "Feet", "bigtoe": "Feet", "indextoe": "Feet",
            "middletoe": "Feet", "ringtoe": "Feet", "littletoe": "Feet"}
# what a part is called in a sentence: "no finger helper joints"
_SINGULAR = {"Fingers": "finger", "Hands": "hand", "Arms": "arm", "Torso": "torso", "Neck": "neck", "Legs": "leg",
             "Feet": "foot", "Other": "other"}


def _word_part(name: str) -> str | None:
    """The body part a joint's name tells: its first word (`index` of `index_02_bulge_l`), or None."""
    return _BY_WORD.get(name.split("_", 1)[0].lower())


def joint_parts(names, parents) -> list[str]:
    """The body part of each joint: the one its name tells, else its nearest parent's that tells one, else Other."""
    out: list[str | None] = [_word_part(n) for n in names]
    for j in range(len(names)):
        seen, k = set(), j
        while out[k] is None and k not in seen:
            seen.add(k)
            p = int(parents[k])
            if p == k or p < 0 or p >= len(names):
                break
            k = p
        out[j] = out[j] or out[k] or "Other"
    return out


@dataclass
class Kept:
    """How many of LOD 0's a LOD keeps."""
    kept: int = 0
    of: int = 0

    @property
    def text(self) -> str:
        return f"{self.kept} of {self.of}"


@dataclass
class PartReach:
    part: str
    joints: Kept            # the joints of LOD 0 the LOD lists
    helpers: Kept           # the joints RigLogic moves at LOD 0 that it still moves at the LOD
    correctives: Kept       # the RBF solvers of LOD 0 RigLogic still evaluates at the LOD


@dataclass
class BodyLODReach:
    lod: int
    parts: list[PartReach]          # only parts LOD 0 has something of
    meshes: list[str]               # the LOD's meshes
    vertices: int | None = None     # how many vertices they have, when the DNA's geometry was read
    vertices_lod0: int | None = None

    def part(self, name: str) -> PartReach | None:
        return next((p for p in self.parts if p.part == name), None)

    @property
    def total(self) -> PartReach:
        def add(kind):
            return Kept(sum(getattr(p, kind).kept for p in self.parts), sum(getattr(p, kind).of for p in self.parts))
        return PartReach("All", add("joints"), add("helpers"), add("correctives"))


def _for_lod(mapping, lod: int, count: int) -> np.ndarray:
    """The indices a LOD mapping lists for `lod`; every one of `count` when the mapping has no such LOD."""
    if mapping is None or lod >= len(mapping.lods):
        return np.arange(count)
    return np.asarray(mapping.for_lod(lod), np.int64)


def _driven(dna, lod: int) -> np.ndarray:
    from .riglogic import RigLogic          # numpy only too, but heavy: only when the caller gives no `driven`
    return RigLogic(dna, lod).driven_joints()


def solver_joints(dna) -> list[str]:
    """The joint each RBF solver of the DNA reads (its first quaternion input), or "" when it reads none."""
    names = dna.definition.raw_control_names
    out = []
    for s in (dna.rbf.solvers if dna.rbf is not None else []):
        joints = [names[int(i)].rpartition(".")[0] for i in s.raw_control_indices if int(i) < len(names)]
        out.append(next((j for j in joints if j), ""))
    return out


def body_lod_reach(dna, lod: int, driven=None) -> BodyLODReach:
    """What the body DNA keeps at `lod` of LOD 0's joints, helper joints and correctives, by body part.
    `driven(lod)` gives the joints RigLogic writes at a LOD (default: core.riglogic's driven_joints)."""
    d = dna.definition
    driven = driven or (lambda k: _driven(dna, k))
    lod = max(0, min(int(lod), dna.descriptor.lod_count - 1))
    names = list(d.joint_names)
    parts = joint_parts(names, d.joint_parents)
    n = len(names)

    def listed(k):
        out = np.zeros(n, bool)
        out[_for_lod(d.lod_joints, k, n)] = True
        return out

    at0, at = listed(0), listed(lod)
    moved0 = np.asarray(driven(0), bool) & at0
    moved = (np.asarray(driven(lod), bool) & at) if lod else moved0

    solvers = dna.rbf.solvers if dna.rbf is not None else []
    by_joint = dict(zip(names, parts))          # a solver's part: its joint's, else the one its name tells
    s_parts = [by_joint.get(j) or _word_part(j or s.name) or "Other" for j, s in zip(solver_joints(dna), solvers)]
    lod_solvers = dna.rbf.lod_solvers if dna.rbf is not None else None
    s0 = set(_for_lod(lod_solvers, 0, len(solvers)).tolist())
    sl = set(_for_lod(lod_solvers, lod, len(solvers)).tolist())

    rows = []
    for part in PARTS:
        mine = np.array([p == part for p in parts], bool)
        mine_s = [i for i, p in enumerate(s_parts) if p == part and i in s0]
        row = PartReach(part, Kept(int((mine & at & at0).sum()), int((mine & at0).sum())),
                        Kept(int((mine & moved & moved0).sum()), int((mine & moved0).sum())),
                        Kept(sum(1 for i in mine_s if i in sl), len(mine_s)))
        if row.joints.of or row.helpers.of or row.correctives.of:
            rows.append(row)

    meshes = [int(m) for m in _for_lod(d.lod_meshes, lod, len(d.mesh_names))]
    meshes0 = [int(m) for m in _for_lod(d.lod_meshes, 0, len(d.mesh_names))]
    geometry = getattr(dna, "meshes", None) or []

    def count(ids):
        have = [geometry[m] for m in ids if m < len(geometry)]
        return sum(len(m.positions) for m in have) if have and all(m is not None for m in have) else None

    return BodyLODReach(lod, rows, [d.mesh_names[m] for m in meshes], count(meshes), count(meshes0))


def lost(reach: BodyLODReach, most: int = 4) -> str:
    """A short sentence on what the LOD loses: "LOD 2: no finger helper joints, no finger correctives". The parts that
    lose everything come first, then the ones that lose some; at most `most` of them."""
    if reach.lod == 0:
        return "LOD 0: the whole body rig"
    none, some = [], []
    for p in reach.parts:
        word = _SINGULAR[p.part]
        for label, k in (("helper joints", p.helpers), ("correctives", p.correctives)):
            if k.of and not k.kept:
                none.append(f"no {word} {label}")
            elif k.kept < k.of:
                some.append(f"{k.kept} of {k.of} {word} {label}")
    items = none + some
    if not items:
        return f"LOD {reach.lod}: keeps every helper joint and corrective"
    more = len(items) - most
    return f"LOD {reach.lod}: " + ", ".join(items[:most]) + (f" and {more} more" if more > 0 else "")
