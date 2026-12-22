"""Photo Match maths (core/photo.py), in plain Python: no Blender, no Epic data. Points of a made-up face are shown
through known cameras; the solver must find each camera again (its turn, place and focal length) from those points,
with and without noise, and refuse points that can't give a camera, saying why.

python tests/photo_match_core_test.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "addon"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _plainpath  # noqa: E402,F401  (mfb.core without Blender)
from mfb.core import photo as P  # noqa: E402
from mfb.core import wrap as W  # noqa: E402

results = []


def check(label, cond, detail=""):
    results.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{' - ' + str(detail) if detail != '' else ''}")


# A made-up face in cm, about average: x to the person's left, y up, z forward (out of the face), the middle of the
# head at the origin. Not a MetaHuman's: only roughly where such points are on a face.
FACE = {
    "eye_out_r": (-4.5, 3.0, 8.6), "eye_in_r": (-1.6, 2.9, 9.3), "eye_in_l": (1.6, 2.9, 9.3),
    "eye_out_l": (4.5, 3.0, 8.6), "nose_tip": (0.0, -0.3, 12.7), "mouth_r": (-2.4, -3.8, 9.8),
    "mouth_l": (2.4, -3.8, 9.8), "chin": (0.0, -6.2, 10.6), "nose_bridge": (0.0, 3.8, 10.5),
    "nose_base": (0.0, -1.3, 11.4), "wing_r": (-1.8, -0.6, 10.6), "wing_l": (1.8, -0.6, 10.6),
    "ear_top_r": (-8.1, 3.8, 0.1), "ear_back_r": (-8.2, 1.7, -1.5), "ear_lobe_r": (-6.9, -2.0, 1.3),
    "ear_top_l": (8.1, 3.8, 0.1), "ear_back_l": (8.2, 1.7, -1.5), "ear_lobe_l": (6.9, -2.0, 1.3),
}
FRONT = ("eye_out_r", "eye_in_r", "eye_in_l", "eye_out_l", "nose_tip", "mouth_r", "mouth_l", "chin", "nose_bridge",
         "nose_base", "wing_r", "wing_l")
LEFT_SIDE = ("eye_in_l", "eye_out_l", "nose_tip", "mouth_l", "chin", "nose_bridge", "nose_base", "wing_l",
             "ear_top_l", "ear_back_l", "ear_lobe_l")
# the face somewhere in the world, turned: the solver mustn't count on where it is nor which way it faces
TURN = P._rotation(np.array([0.3, -0.5, 0.2]))
OFFSET = np.array([12.0, -40.0, 150.0])


def world(keys):
    return np.array([FACE[k] for k in keys]) @ TURN.T + OFFSET


def camera(yaw, pitch, distance, lens, size):
    """A camera `distance` cm from the face's middle, turned `yaw` degrees to the person's left and `pitch` up from
    straight in front, looking at it, with a `lens` mm lens (35 mm equivalent)."""
    y, p = np.radians(yaw), np.radians(pitch)
    eye = np.array([np.sin(y) * np.cos(p), np.sin(p), np.cos(y) * np.cos(p)]) * distance
    r = P.look_at(eye @ TURN.T + OFFSET, OFFSET, TURN @ [0.0, 1.0, 0.0])
    return P.Camera(r, -r @ (eye @ TURN.T + OFFSET), P.focal_px(lens, size))


def angle(a, b):
    """Degrees between two rotations."""
    return float(np.degrees(np.arccos(np.clip((np.trace(a @ b.T) - 1) / 2, -1, 1))))


def where(cam):
    return -np.asarray(cam.rotation).T @ cam.translation


def errors(fit, truth):
    """(rotation error in degrees, place error relative to the distance, focal error relative)."""
    dist = np.linalg.norm(where(truth) - OFFSET)
    return (angle(fit.camera.rotation, truth.rotation), np.linalg.norm(where(fit.camera) - where(truth)) / dist,
            abs(fit.camera.focal / truth.focal - 1))


def refused(call, *words):
    """The message of the Refused that `call` raises, if it says each of `words`; else None."""
    try:
        call()
    except P.Refused as exc:
        return str(exc) if all(w in str(exc) for w in words) else None
    return None


rng = np.random.default_rng(84)

# --- the points: the head's landmarks that sit on a vertex, documented by index
with_uv = {m.key for m in W.LANDMARKS if m.uv is not None}
check("every point is a landmark of core.wrap that sits on a vertex (they share their keys and labels)",
      set(P.KEYS) == with_uv and all(P.LABEL[k] for k in P.KEYS), sorted(with_uv ^ set(P.KEYS)))
check("each its own vertex of a head's LOD 0", len(set(P.VERTEX.values())) == len(P.VERTEX)
      and all(0 <= i < P.HEAD_VERTICES for i in P.VERTEX.values()))
check("the face points are asked for first: eye corners, nose tip, mouth corners",
      P.KEYS[:7] == ("eye_out_r", "eye_in_r", "eye_in_l", "eye_out_l", "nose_tip", "mouth_r", "mouth_l"))

# --- the camera model
size = (4000, 3000)
cam = camera(30, 10, 60, 50, size)
uv = P.project(cam, world(FRONT), size)
check("50 mm on a 4000 px wide photo: 5556 px, and back", abs(P.focal_px(50, size) - 5555.56) < 0.01
      and abs(P.lens_mm(P.focal_px(85, (3000, 4500)), (3000, 4500)) - 85) < 1e-9)
check("projecting: the face's middle in the middle of the photo", np.abs(P.project(cam, OFFSET[None], size)[0]
                                                                      - [2000, 1500]).max() < 1e-6)
check("projecting: a point behind the camera gives nan", np.isnan(P.project(cam, [2 * where(cam) - OFFSET],
                                                                             size)).all())
m = P.blender_matrix(cam)
check("as a Blender camera: it looks along its -Z at the face, its Y up the face",
      np.allclose(m[:3, 3], where(cam)) and float(-m[:3, 2] @ (OFFSET - where(cam))) > 0.99 * 60
      and float(m[:3, 1] @ (TURN @ [0, 1, 0])) > 0.9)
back = P.from_blender(m, cam.focal)
check("and back from a Blender camera", np.allclose(back.rotation, cam.rotation) and np.allclose(
    back.translation, cam.translation))

# --- exact points: every camera found again
CASES = (("front, 50 mm", 0, 0, 60, 50, FRONT + ("ear_top_l", "ear_top_r"), size),
         ("three-quarter, 35 mm, from above", 40, 20, 45, 35, FRONT + ("ear_top_l", "ear_back_l", "ear_lobe_l"), size),
         ("side, 85 mm, portrait photo", 85, -5, 110, 85, LEFT_SIDE, (3000, 4500)),
         ("front, 24 mm close up", -15, 5, 30, 24, FRONT, (1080, 1350)),
         ("three-quarter, 135 mm", -35, 0, 180, 135, FRONT + ("ear_top_r", "ear_back_r", "ear_lobe_r"), size))
for name, yaw, pitch, dist, lens, keys, sz in CASES:
    truth = camera(yaw, pitch, dist, lens, sz)
    fit = P.solve(world(keys), P.project(truth, world(keys), sz), sz, names=keys)
    e = errors(fit, truth)
    check(f"exact, {name}: turn, place and focal length found", e[0] < 0.05 and e[1] < 1e-3 and e[2] < 1e-3
          and fit.rms < 0.01, f"{e[0]:.4f} deg, {e[1]:.2e}, {e[2]:.2e}, {fit.rms:.4f} px")

# --- with noise: a click is good to about a pixel or two. How well the focal length (and with it the distance) can be
# told depends on the view; where it can't be told well, the spread reported says so.
for name, yaw, pitch, dist, lens, keys, sz in CASES[:3]:
    truth = camera(yaw, pitch, dist, lens, sz)
    worst, rms, spread = [0.0, 0.0, 0.0], [], []
    for _ in range(10):
        clicked = P.project(truth, world(keys), sz) + rng.normal(0, 1.5, (len(keys), 2))
        fit = P.solve(world(keys), clicked, sz)
        worst = [max(a, b) for a, b in zip(worst, errors(fit, truth))]
        rms.append(fit.rms)
        spread.append(fit.lens_spread)
    told = max(0.08, 4 * float(np.mean(spread)))
    check(f"1.5 px noise, {name}: turn within 1.5 deg; place and focal length within 8% or 4 times the spread "
          f"reported", worst[0] < 1.5 and worst[1] < told and worst[2] < told,
          f"worst {worst[0]:.2f} deg, {worst[1]:.3f}, {worst[2]:.3f}; spread {np.mean(spread):.3f}")
    check(f"1.5 px noise, {name}: the error reported is about the noise", 0.5 < np.mean(rms) < 2.5,
          f"{np.mean(rms):.2f} px")
check("the side view's lens is the least sure of the three", spread and np.mean(spread) > 0.03,
      f"{np.mean(spread):.3f}")

# --- the lens is known: 4 points are enough
truth = camera(20, 0, 60, 50, size)
keys = ("eye_out_r", "eye_out_l", "nose_tip", "chin")
clicked = P.project(truth, world(keys), size)
fit = P.solve(world(keys), clicked, size, focal=truth.focal)
e = errors(fit, truth)
check("lens kept, 4 points: turn and place found, the focal length kept", e[0] < 0.05 and e[1] < 1e-3
      and fit.camera.focal == truth.focal and fit.lens_spread == 0, f"{e[0]:.4f} deg, {e[1]:.2e}")
keys = FRONT
truth = camera(10, 0, 60, 50, size)
clicked = P.project(truth, world(keys), size) + rng.normal(0, 1.5, (len(keys), 2))
wrong = P.solve(world(keys), clicked, size, focal=P.focal_px(25, size))
right = P.solve(world(keys), clicked, size, focal=truth.focal)
check("a wrong lens kept fits worse than the right one", wrong.rms > 2 * right.rms,
      f"{wrong.rms:.1f} px against {right.rms:.1f} px")

# --- what the points say about the lens
truth = camera(0, 0, 400, 300, size)                # far away, a long lens, from the front: nearly orthographic
keys = FRONT[:7]
clicked = P.project(truth, world(keys), size) + rng.normal(0, 1.5, (len(keys), 2))
fit = P.solve(world(keys), clicked, size)
check("a long lens from the front, few points: the lens is called a guess", fit.lens_spread > P.WEAK_LENS
      and P.lens_note(fit) != "", f"spread {fit.lens_spread:.2f}")
truth = camera(40, 10, 45, 35, size)
keys = FRONT + ("ear_top_l", "ear_back_l", "ear_lobe_l")
fit = P.solve(world(keys), P.project(truth, world(keys), size) + rng.normal(0, 1.5, (len(keys), 2)), size)
check("a three-quarter view up close with an ear: the lens is told", fit.lens_spread < P.WEAK_LENS
      and P.lens_note(fit) == "", f"spread {fit.lens_spread:.3f}")

# --- the last camera as a start: same result
truth = camera(30, 10, 60, 50, size)
keys = FRONT + ("ear_top_l",)
clicked = P.project(truth, world(keys), size) + rng.normal(0, 1, (len(keys), 2))
a = P.solve(world(keys), clicked, size)
b = P.solve(world(keys), clicked, size, start=camera(0, 0, 80, 85, size))
check("points clicked with a pixel or so of noise: no note that they don't fit", P.fit_note(a, clicked) == "")
check("a start elsewhere ends at the same camera", angle(a.camera.rotation, b.camera.rotation) < 0.01
      and abs(a.rms - b.rms) < 1e-6)

# --- points clicked anywhere: a large error says they don't fit (left and right swapped can't be told this way: a
# face is nearly symmetrical, so its mirror image fits a camera on its other side)
keys = FRONT + ("ear_top_l",)
clicked = rng.uniform([1200, 800], [2800, 2200], (len(keys), 2))
try:
    fit = P.solve(world(keys), clicked, size)
    check("points clicked anywhere: the error says they don't fit", fit.rms > 50 and P.fit_note(fit, clicked),
          f"{fit.rms:.0f} px")
except P.Refused as exc:
    check("points clicked anywhere: refused", "No camera" in str(exc), str(exc))

# --- points that can't give a camera: refused, saying why and what to do
keys = FRONT[:4]
truth = camera(0, 0, 60, 50, size)
c4 = P.project(truth, world(keys), size)
said = refused(lambda: P.solve(world(keys), c4, size), "at least 5", "4 placed")
check("4 points, the lens to find: refused, at least 5", said, said)
said = refused(lambda: P.solve(world(keys[:3]), c4[:3], size, focal=truth.focal), "at least 4", "lens kept")
check("3 points, the lens kept: refused, at least 4", said, said)
line = np.array([[0, 0, 0], [1, 1, 1], [2, 2, 2], [3, 3, 3], [5, 5, 5], [7, 7, 7.0]]) + OFFSET
said = refused(lambda: P.solve(line, rng.uniform(0, 3000, (6, 2)), size), "one line on the head")
check("points on one line on the head: refused", said, said)
flat = np.c_[np.linspace(100, 3000, 6), np.full(6, 1500.0)]
said = refused(lambda: P.solve(world(FRONT[:6]), flat, size), "one line in the photo")
check("points on one line in the photo: refused", said, said)
twice = P.project(truth, world(FRONT[:6]), size)
twice[3] = twice[1]
said = refused(lambda: P.solve(world(FRONT[:6]), twice, size, names=FRONT[:6]), "eye_in_r and eye_out_l",
               "same spot")
check("two points on the same spot: refused, naming them", said, said)
said = refused(lambda: P.solve(world(FRONT), P.project(truth, world(FRONT), size), (0, 0)), "no pixels")
check("a photo without pixels: refused", said, said)
said = refused(lambda: P.solve(world(FRONT), P.project(truth, world(FRONT), size), size, focal=0.0), "more than 0")
check("a focal length of 0: refused", said, said)
try:
    P.solve(world(FRONT), P.project(truth, world(FRONT), size)[:5], size)
    check("points3d and points2d of different lengths: a ValueError", False)
except P.Refused:
    check("points3d and points2d of different lengths: a ValueError", False, "Refused")
except ValueError:
    check("points3d and points2d of different lengths: a ValueError", True)

print(f"\n{sum(results)} passed, {len(results) - sum(results)} failed")
sys.exit(0 if all(results) else 1)
