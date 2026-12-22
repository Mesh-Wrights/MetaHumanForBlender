"""Extra Bones: the maths of chains of bones added to a MetaHuman (ears, horns, a tail, a ponytail). No bpy.

Points are in the character's space, in metres, Z up, the character facing -Y (Blender's front view), its left
side at +X, as the Character Assembler builds it. A chain is its joints' points: bone i runs from point i to
point i + 1.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass

import numpy as np

NAME = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")       # a chain's name: Unreal and FBX take bone names like these


@dataclass(frozen=True)
class Preset:
    """A chain to start from. offset: where it starts from its parent joint (metres, the left one for a pair);
    direction: where it points; curl: how far it bends over its length (degrees, toward `towards`)."""
    label: str
    name: str
    parent: str
    count: int
    length: float
    offset: tuple
    direction: tuple
    curl: float
    towards: tuple
    pair: bool


PRESETS = {
    "EARS": Preset("Ears", "ear", "head", 2, 0.12, (0.075, 0.0, 0.1), (0.5, 0.0, 1.0), 15.0, (1.0, 0.0, 0.0), True),
    "HORNS": Preset("Horns", "horn", "head", 3, 0.16, (0.045, -0.07, 0.15), (0.3, 0.0, 1.0), 60.0,
                    (0.0, 1.0, 0.0), True),
    "TAIL": Preset("Tail", "tail", "pelvis", 6, 0.9, (0.0, 0.12, 0.02), (0.0, 1.0, -0.3), 35.0, (0.0, 0.0, -1.0),
                   False),
    "PONYTAIL": Preset("Ponytail", "ponytail", "head", 4, 0.3, (0.0, 0.1, 0.12), (0.0, 0.5, -1.0), 20.0,
                       (0.0, 1.0, 0.0), False),
}


def name_problem(name: str) -> str:
    """Why `name` can't name a chain (its bones are <name>_01, ...), or ""."""
    if not NAME.match(name or ""):
        return f"{name!r} can't name bones: use letters, digits and _, starting with a letter"
    if name.upper().startswith(("FACIAL_", "CTRL_")):
        return f"{name!r} starts like the face rig's joints and controls: choose another name"
    return ""


def bone_names(name: str, count: int, side: str = "") -> list[str]:
    """The bones of a chain: <name>_01, <name>_02, ... with _l or _r for a side of a pair."""
    suffix = f"_{side}" if side else ""
    return [f"{name}_{i + 1:02d}{suffix}" for i in range(count)]


def _unit(v, what: str = "direction") -> np.ndarray:
    v = np.asarray(v, np.float64)
    n = float(np.linalg.norm(v))
    if n < 1e-12:
        raise ValueError(f"The {what} can't be zero")
    return v / n


def _rotate(v: np.ndarray, axis: np.ndarray, angle: float) -> np.ndarray:
    """v turned by `angle` (radians) about the unit `axis` (Rodrigues)."""
    c, s = math.cos(angle), math.sin(angle)
    return v * c + np.cross(axis, v) * s + axis * float(axis @ v) * (1.0 - c)


def chain_points(start, direction, length: float, count: int, curl: float = 0.0, towards=(0.0, 0.0, 1.0)) \
        -> np.ndarray:
    """(count + 1, 3): the joints of a chain from `start`, `count` bones of equal length adding up to `length`,
    the first pointing along `direction`, each next one turned a further curl / count degrees toward `towards`
    (or away, with a negative curl). Raises ValueError for a zero direction, a length or count below one."""
    if count < 1:
        raise ValueError("A chain needs one bone at least")
    if not length > 0:
        raise ValueError("The chain's length must be above zero")
    d = _unit(direction)
    axis = np.cross(d, _unit(towards, "bend direction"))
    if np.linalg.norm(axis) < 1e-9:                  # bending toward where it points: no bend to make
        axis = np.zeros(3)
    else:
        axis = axis / np.linalg.norm(axis)
    step = math.radians(curl) / count
    points = [np.asarray(start, np.float64)]
    for i in range(count):
        seg = _rotate(d, axis, step * (i + 0.5)) if axis.any() else d
        points.append(points[-1] + seg * (length / count))
    return np.array(points)


def mirror(points) -> np.ndarray:
    """The other side's points: X flipped."""
    out = np.array(points, np.float64)
    out[..., 0] = -out[..., 0]
    return out


def _along(points: np.ndarray, chain: np.ndarray) -> np.ndarray:
    """For each point, how far along the chain (from its start, as a length) the nearest point of it is; before the
    start it is negative, past the end above the chain's length (measured along the first or last bone)."""
    seg = chain[1:] - chain[:-1]
    lengths = np.linalg.norm(seg, axis=1)
    starts = np.concatenate([[0.0], np.cumsum(lengths)[:-1]])
    best = np.full(len(points), np.inf)
    out = np.zeros(len(points))
    for i, (a, s, ln) in enumerate(zip(chain[:-1], seg, lengths)):
        t = (points - a) @ s / (ln * ln)
        lo = -np.inf if i == 0 else 0.0
        hi = np.inf if i == len(seg) - 1 else 1.0
        tc = np.clip(t, lo, hi)
        d = np.linalg.norm(points - (a + tc[:, None] * s), axis=1)
        closer = d < best - 1e-12
        best[closer] = d[closer]
        out[closer] = starts[i] + tc[closer] * ln
    return out


def chain_weights(points, chain, blend: float = 1.0) -> np.ndarray:
    """(len(points), bones + 1) skin weights of points (a mesh's vertices) on a chain: column 0 is the chain's
    parent joint, column i + 1 bone i. Each bone weighs most at its middle, fading linearly into its neighbours';
    before the chain's start the parent takes it all, past the middle of the last bone the last bone. blend (0 to 1):
    how much of each bone's half the fade takes; 0 gives each point wholly to one bone (rigid pieces, such as horns).
    Rows add up to 1."""
    points = np.asarray(points, np.float64).reshape(-1, 3)
    chain = np.asarray(chain, np.float64)
    if len(chain) < 2:
        raise ValueError("A chain needs one bone at least")
    blend = float(np.clip(blend, 0.0, 1.0))
    s = _along(points, chain)
    lengths = np.linalg.norm(chain[1:] - chain[:-1], axis=1)
    ends = np.concatenate([[0.0], np.cumsum(lengths)])
    knots = np.concatenate([[0.0], (ends[:-1] + ends[1:]) / 2])     # the parent at the start, each bone's middle
    n = len(knots)
    w = np.zeros((len(points), n))
    for k in range(n - 1):
        a, b = knots[k], knots[k + 1]
        mid, half = (a + b) / 2, (b - a) / 2 * blend
        inside = (s >= a) & (s < b)
        if half > 1e-12:
            u = np.clip((s - (mid - half)) / (2 * half), 0.0, 1.0)
        else:
            u = (s >= mid).astype(np.float64)
        w[inside, k] = 1.0 - u[inside]
        w[inside, k + 1] = u[inside]
    w[s < 0.0, 0] = 1.0
    w[s >= knots[-1], -1] = 1.0
    return w
