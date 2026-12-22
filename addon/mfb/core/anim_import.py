"""Animation Round Trip maths: reading a face curves file, putting its samples on the scene's frames, and carrying a
skeleton's animation from an imported armature onto the character's. No bpy: the operator is in
blender/anim_round_trip.py.

Face curves files are what Export to Unreal writes (export_ue.bake_face_curves) and what the Unreal script
ue/mfb_export_face_curves.py writes from an Animation Sequence: {"format": "mfb_face_curves", "version": 1,
"fps", "times": [seconds], "curves": {CTRL_expressions_<control>: [values]}}.

Bones: an FBX from Unreal comes in its own units and axes, and its bones may point another way than the rig's. Both
skeletons share the rest pose, so a similarity (scale, turn, move) fitted on the joints' rest positions maps the
file's space onto the rig's, and each bone takes the turn it makes from its own rest, in that space, from its rest
in the rig: the bones' own axes never matter.
"""
from __future__ import annotations

import json
import math

import numpy as np

FORMAT, VERSION = "mfb_face_curves", 1
PREFIX = "CTRL_expressions_"
REST_MATCH = 0.01       # how far (of the skeleton's height) a joint of the file's rest may be from the rig's


def _number(v) -> bool:
    return not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(float(v))


def load_face_curves(path) -> tuple[float, list[float], dict[str, list[float]]]:
    """(fps or 0 when the file gives none, times in seconds, {curve: values}). ValueError, saying what is wrong, for
    a file that can't be used."""
    with open(path, encoding="utf-8") as f:
        try:
            data = json.load(f)
        except ValueError as exc:
            raise ValueError(f"not a JSON file ({exc})") from None
    if not isinstance(data, dict):
        raise ValueError('not a face curves file: it should hold "times" and "curves"')
    if data.get("format", FORMAT) != FORMAT:
        raise ValueError(f"not a face curves file (format {data.get('format')!r})")
    version = data.get("version", 1)
    if isinstance(version, bool) or not isinstance(version, int) or not 1 <= version <= VERSION:
        raise ValueError(f"face curves version {version!r} isn't one this add-on reads (up to {VERSION})")
    times = data.get("times")
    if not isinstance(times, list) or not times or not all(_number(t) for t in times):
        raise ValueError('"times" is missing, empty or holds something that is not a number')
    if any(b <= a for a, b in zip(times, times[1:])):
        raise ValueError('"times" must keep increasing')
    curves = data.get("curves")
    if not isinstance(curves, dict) or not curves:
        raise ValueError('no curves: "curves" is missing or empty')
    out = {}
    for name, values in curves.items():
        if not isinstance(values, list) or len(values) != len(times) or not all(_number(v) for v in values):
            raise ValueError(f"curve {name} doesn't hold one number per time")
        out[str(name)] = [float(v) for v in values]
    fps = data.get("fps", 0)
    return (float(fps) if _number(fps) and fps > 0 else 0.0), [float(t) for t in times], out


def on_frames(times, values, fps: float) -> np.ndarray:
    """A curve's samples at each frame of a scene at `fps`, from the first time to the last (linear in between):
    frame i is at time times[0] + i / fps."""
    t = np.asarray(times, np.float64)
    count = int(math.floor((t[-1] - t[0]) * fps + 1e-3)) + 1     # times are written to the microsecond
    at = t[0] + np.arange(count) / fps
    return np.interp(at, t, np.asarray(values, np.float64))


def similarity(src, dst) -> tuple[float, np.ndarray, np.ndarray]:
    """(scale, 3 x 3 turn, move) that best puts the points `src` on `dst` (n x 3 each, least squares, Umeyama),
    as one 4 x 4 matrix: similarity_matrix()."""
    a, b = np.asarray(src, np.float64), np.asarray(dst, np.float64)
    ca, cb = a.mean(0), b.mean(0)
    a0, b0 = a - ca, b - cb
    u, sv, vt = np.linalg.svd(b0.T @ a0 / len(a))
    d = np.eye(3)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        d[2, 2] = -1.0
    r = u @ d @ vt
    var = (a0 ** 2).sum() / len(a)
    s = float(np.trace(np.diag(sv) @ d) / var) if var > 0 else 1.0
    return s, r, cb - s * r @ ca


def similarity_matrix(s: float, r, t) -> np.ndarray:
    m = np.eye(4)
    m[:3, :3] = s * np.asarray(r)
    m[:3, 3] = t
    return m


def _unit(m) -> np.ndarray:
    """A 4 x 4 with its 3 x 3 part's scale taken out (columns of length 1)."""
    out = np.array(m, np.float64)
    out[:3, :3] /= np.linalg.norm(out[:3, :3], axis=0, keepdims=True)
    return out


def carry(src_rest, src_pose, dst_rest, fit) -> np.ndarray:
    """The pose (armature space, 4 x 4) a rig bone takes for an imported bone: the imported bone's turn from its
    rest, seen in the rig's space through the fit (similarity_matrix), applied to the rig bone's rest; its head
    where the imported head lands."""
    f = np.asarray(fit, np.float64)
    r = f[:3, :3] / np.cbrt(np.linalg.det(f[:3, :3]))
    turn = _unit(src_pose)[:3, :3] @ _unit(src_rest)[:3, :3].T
    out = np.eye(4)
    out[:3, :3] = r @ turn @ r.T @ _unit(dst_rest)[:3, :3]
    out[:3, 3] = (f @ np.append(np.asarray(src_pose)[:3, 3], 1.0))[:3]
    return out


def basis(rest, pose, parent_rest=None, parent_pose=None) -> np.ndarray:
    """A bone's matrix_basis (its own pose, from its rest, in its parent's) for a pose in armature space, as Blender
    puts a bone that inherits its parent's turn and scale: rest^-1 parent_rest parent_pose^-1 pose."""
    if parent_rest is None:
        return np.linalg.inv(rest) @ pose
    return np.linalg.inv(np.linalg.inv(parent_rest) @ rest) @ np.linalg.inv(parent_pose) @ pose


def quat(m) -> np.ndarray:
    """(w, x, y, z) of a 3 x 3 turn (scale taken out), w >= 0."""
    a = np.asarray(m, np.float64)[:3, :3]
    a = a / np.linalg.norm(a, axis=0, keepdims=True)
    t = np.trace(a)
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        q = [0.25 * s, (a[2, 1] - a[1, 2]) / s, (a[0, 2] - a[2, 0]) / s, (a[1, 0] - a[0, 1]) / s]
    elif a[0, 0] > a[1, 1] and a[0, 0] > a[2, 2]:
        s = math.sqrt(1.0 + a[0, 0] - a[1, 1] - a[2, 2]) * 2
        q = [(a[2, 1] - a[1, 2]) / s, 0.25 * s, (a[0, 1] + a[1, 0]) / s, (a[0, 2] + a[2, 0]) / s]
    elif a[1, 1] > a[2, 2]:
        s = math.sqrt(1.0 + a[1, 1] - a[0, 0] - a[2, 2]) * 2
        q = [(a[0, 2] - a[2, 0]) / s, (a[0, 1] + a[1, 0]) / s, 0.25 * s, (a[1, 2] + a[2, 1]) / s]
    else:
        s = math.sqrt(1.0 + a[2, 2] - a[0, 0] - a[1, 1]) * 2
        q = [(a[1, 0] - a[0, 1]) / s, (a[0, 2] + a[2, 0]) / s, (a[1, 2] + a[2, 1]) / s, 0.25 * s]
    q = np.asarray(q)
    q /= np.linalg.norm(q)
    return -q if q[0] < 0 else q


def continuous(quats) -> np.ndarray:
    """Quaternions (frames x 4) flipped where needed so each is on the same side as the one before: keys that
    interpolate the short way."""
    q = np.array(quats, np.float64)
    for i in range(1, len(q)):
        if np.dot(q[i], q[i - 1]) < 0:
            q[i] = -q[i]
    return q
