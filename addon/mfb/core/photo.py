"""Photo Match maths: where a camera stood, and which lens it had, from points clicked on its photo.

A photo of a face and a few points clicked on it (the eye corners, the tip of the nose, the mouth corners...) are
matched to the same points on the MetaHuman head, each a vertex of its LOD 0 mesh. From those pairs, `solve` finds
the camera: its turn and place (the pose) and its focal length. It's a perspective-n-point problem with an unknown
focal length, solved in two steps:
1. starting guesses: a Direct Linear Transform (DLT, from 6 points not in one plane) and a weak-perspective camera
   (a scaled orthographic one, fitted to the points) tried at a few focal lengths;
2. each refined by Levenberg-Marquardt, the error being the distance in pixels between where each point was clicked
   and where the camera shows its vertex. The best one wins.

The camera model is a pinhole with square pixels and its centre (the principal point) in the middle of the photo:
a photo cropped around its middle keeps that, only its focal length in pixels changes. Pixels are counted from the
photo's top-left corner, u to the right and v down. The solved camera is in OpenCV's convention: x right, y down,
looking along +z; blender_matrix turns it into a Blender camera's matrix_world.

Every MetaHuman head shares one vertex order, so the points are given by their vertex index on LOD 0 (VERTEX). They
are the landmarks of core.wrap that sit on a vertex (core.wrap gives them by UV; tests/blender_photo_match_test.py
checks that both agree on the archetype head). No bpy.
"""
from __future__ import annotations

from collections import namedtuple

import numpy as np

from .wrap import LANDMARKS

HEAD_VERTICES = 24049           # vertices of a MetaHuman head's LOD 0 mesh

# Vertex index on a MetaHuman head's LOD 0 of each point, in the order Place Points asks for them: the most useful
# first. Left and right are the person's own: in a photo from the front, their left eye is on the photo's right.
VERTEX = {
    "eye_out_r": 14748,         # right eye: outer corner
    "eye_in_r": 13747,          # right eye: inner corner
    "eye_in_l": 7768,           # left eye: inner corner
    "eye_out_l": 8769,          # left eye: outer corner
    "nose_tip": 17088,          # tip of the nose
    "mouth_r": 37,              # mouth: right corner
    "mouth_l": 3108,            # mouth: left corner
    "chin": 17441,              # front of the chin
    "nose_bridge": 2941,        # bridge of the nose, between the eyes
    "nose_base": 17148,         # base of the nose, where it meets the upper lip
    "wing_r": 17467,            # right wing of the nose: widest point
    "wing_l": 11423,            # left wing of the nose: widest point
    "ear_top_r": 18867,         # right ear: top
    "ear_back_r": 1058,         # right ear: rearmost point
    "ear_lobe_r": 19660,        # right ear: bottom of the lobe
    "ear_top_l": 21880,         # left ear: top
    "ear_back_l": 4129,         # left ear: rearmost point
    "ear_lobe_l": 22673,        # left ear: bottom of the lobe
    "nostril_front_r": 13154,   # right nostril: front of its rim
    "nostril_back_r": 13144,    # right nostril: back of its rim
    "nostril_front_l": 7179,    # left nostril: front of its rim
    "nostril_back_l": 7169,     # left nostril: back of its rim
}
KEYS = tuple(VERTEX)
LABEL = {m.key: m.label for m in LANDMARKS if m.key in VERTEX}

MIN_POINTS = 5          # with the focal length to find: 7 unknowns (turn 3, place 3, focal length 1), 2 per point
MIN_POINTS_LENS = 4     # with the focal length known: 6 unknowns
SENSOR_MM = 36.0        # the sensor width a Blender camera's focal length is given for: a 35 mm equivalent
FOCAL_MM = (12.0, 2000.0)       # the focal lengths (35 mm equivalent) a solve keeps within
WEAK_LENS = 0.15        # above this relative uncertainty, the focal length the points give is called a guess
POOR_FIT = 0.03         # above this error, relative to how far the clicks spread, the points are said not to fit

Camera = namedtuple("Camera", "rotation translation focal")     # world to camera (3x3, 3), focal length in pixels
Fit = namedtuple("Fit", "camera residuals rms max worst lens_spread")
"""A solved camera and how well it fits: per point, the distance (px) between where it was clicked and where the
camera shows its vertex; their root mean square and maximum, the index of the worst point, and how uncertain the
focal length is (its standard deviation, relative: 0.1 is 10%; 0 when it was given)."""


class Refused(ValueError):
    """The points can't give a camera: too few, on one line, or no camera sees them as clicked."""


def focal_px(lens_mm: float, size) -> float:
    """A Blender camera's focal length (mm, its sensor 36 mm wide along the photo's longer side) in pixels."""
    return float(lens_mm) / SENSOR_MM * max(size)


def lens_mm(focal: float, size) -> float:
    """A focal length in pixels as a Blender camera's (mm, its sensor 36 mm wide along the photo's longer side)."""
    return float(focal) * SENSOR_MM / max(size)


# --------------------------------------------------------------------------- projecting


def _centre(size) -> np.ndarray:
    return np.array([size[0], size[1]], np.float64) / 2.0


def project(camera: Camera, points, size) -> np.ndarray:
    """Where the camera shows world-space points on a photo of `size` (width, height) pixels: (u, v) per point,
    from the top-left corner, v down. A point behind the camera gives nan."""
    c = np.asarray(points, np.float64) @ np.asarray(camera.rotation).T + camera.translation
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = camera.focal * c[:, :2] / c[:, 2:3] + _centre(size)
    uv[c[:, 2] <= 0] = np.nan
    return uv


def blender_matrix(camera: Camera) -> np.ndarray:
    """The matrix_world (4x4) of a Blender camera that sees as `camera` does: Blender's looks along its -Z, its Y up."""
    r = np.asarray(camera.rotation, np.float64)
    m = np.eye(4)
    m[:3, :3] = r.T @ np.diag([1.0, -1.0, -1.0])
    m[:3, 3] = -r.T @ np.asarray(camera.translation, np.float64)
    return m


def from_blender(matrix_world, focal: float) -> Camera:
    """The camera a Blender camera with this matrix_world (rotation and place, no scale) and focal length (px) is."""
    m = np.asarray(matrix_world, np.float64)
    rot = m[:3, :3] / np.linalg.norm(m[:3, :3], axis=0)
    r = np.diag([1.0, -1.0, -1.0]) @ rot.T
    return Camera(r, -r @ m[:3, 3], float(focal))


def look_at(eye, target, up) -> np.ndarray:
    """The rotation (world to camera, OpenCV's convention) of a camera at `eye` looking at `target`, `up` up."""
    z = np.asarray(target, np.float64) - eye
    z /= np.linalg.norm(z)
    x = np.cross(-np.asarray(up, np.float64), z)         # y (down) cross z
    if np.linalg.norm(x) < 1e-9:
        x = np.cross(z, [1.0, 0.0, 0.0] if abs(z[0]) < 0.9 else [0.0, 1.0, 0.0])
    x /= np.linalg.norm(x)
    return np.stack([x, np.cross(z, x), z])


# --------------------------------------------------------------------------- checking the points


def _spread(points: np.ndarray) -> np.ndarray:
    """The singular values of the centred points: how far they spread along their main directions."""
    return np.linalg.svd(points - points.mean(0), compute_uv=False)


def check(points3d, points2d, size, focal: float | None = None, names=None) -> None:
    """Raise Refused, saying what to do, when these pairs can't give a camera: too few, two on one spot, all on one
    line (on the head or in the photo), or a photo without pixels. `names`: what to call each point."""
    p3, p2 = np.asarray(points3d, np.float64), np.asarray(points2d, np.float64)
    if p3.ndim != 2 or p3.shape[1] != 3 or p2.shape != (len(p3), 2):
        raise ValueError(f"points3d is {p3.shape} and points2d {p2.shape}: give n x 3 and n x 2")
    if not (np.isfinite(p3).all() and np.isfinite(p2).all()):
        raise ValueError("a point is not finite")
    if len(size) != 2 or min(size) <= 0:
        raise Refused("The photo has no pixels: load it again")
    if focal is not None and not focal > 0:
        raise Refused("The focal length must be more than 0 mm")
    least = MIN_POINTS if focal is None else MIN_POINTS_LENS
    n = len(p3)
    if n < least:
        lens = "" if focal is None else " with the lens kept"
        raise Refused(f"Place at least {least} points{lens}: {n} placed. The eye corners, the tip of the nose and the "
                      f"mouth corners are a good start")
    names = list(names) if names is not None else [f"point {i + 1}" for i in range(n)]
    tol = 1e-6 * max(size)
    for i in range(n):
        for j in range(i + 1, n):
            if np.abs(p2[i] - p2[j]).max() <= tol:
                raise Refused(f"{names[i]} and {names[j]} are on the same spot in the photo: move one of them")
    s2, s3 = _spread(p2), _spread(p3)
    if s2[1] <= 0.02 * s2[0]:
        raise Refused("The points lie on one line in the photo: add some off that line, such as an eye corner and "
                      "the chin")
    if s3[1] <= 0.02 * s3[0]:
        raise Refused("The points lie on one line on the head: add some off that line, such as an eye corner and "
                      "the chin")


# --------------------------------------------------------------------------- solving


def _skew(v: np.ndarray) -> np.ndarray:
    """Per row of v (n x 3), the matrix of the cross product with it (n x 3 x 3)."""
    o = np.zeros(len(v))
    return np.stack([np.stack([o, -v[:, 2], v[:, 1]], 1),
                     np.stack([v[:, 2], o, -v[:, 0]], 1),
                     np.stack([-v[:, 1], v[:, 0], o], 1)], 1)


def _rotation(w: np.ndarray) -> np.ndarray:
    """The rotation by the vector w (its length in radians: Rodrigues)."""
    a = float(np.linalg.norm(w))
    if a < 1e-12:
        return np.eye(3)
    k = _skew((w / a)[None])[0]
    return np.eye(3) + np.sin(a) * k + (1.0 - np.cos(a)) * k @ k


def _orthonormal(m: np.ndarray) -> np.ndarray:
    u, _, vt = np.linalg.svd(m)
    r = u @ vt
    return r if np.linalg.det(r) > 0 else u @ np.diag([1.0, 1.0, -1.0]) @ vt


class _Problem:
    """The pairs to fit, centred and scaled so that the numbers stay near 1: the 3D points around their middle and
    divided by their spread, the 2D points around the photo's centre (pixels kept: the error is in pixels)."""

    def __init__(self, p3, p2, size, focal, f_range):
        self.mid = p3.mean(0)
        self.scale = float(np.sqrt(((p3 - self.mid) ** 2).sum(1).mean())) or 1.0
        self.x = (p3 - self.mid) / self.scale
        self.uv = p2 - _centre(size)
        self.focal = focal                  # known, or None
        self.log_range = np.log(f_range)

    def residuals(self, r, t, f) -> np.ndarray | None:
        c = self.x @ r.T + t
        if (c[:, 2] <= 1e-9).any():
            return None
        return (f * c[:, :2] / c[:, 2:3] - self.uv).ravel()

    def jacobian(self, r, t, f) -> np.ndarray:
        """d(residuals) / d(turn of the camera (left, 3), place (3)[, log of the focal length])."""
        rx = self.x @ r.T
        c = rx + t
        z = c[:, 2]
        a = np.zeros((len(c), 2, 3))
        a[:, 0, 0] = a[:, 1, 1] = f / z
        a[:, :, 2] = -f * c[:, :2] / (z * z)[:, None]
        j = [a @ -_skew(rx), a]
        if self.focal is None:
            j.append((f * c[:, :2] / z[:, None])[:, :, None])
        return np.concatenate(j, 2).reshape(2 * len(c), -1)

    def refine(self, r, t, f, iterations: int = 100):
        """Levenberg-Marquardt from (r, t, f): (r, t, f, cost) at its end, cost being the sum of squared errors."""
        res = self.residuals(r, t, f)
        if res is None:
            return r, t, f, np.inf
        cost, lam = float(res @ res), 1e-3
        for _ in range(iterations):
            j = self.jacobian(r, t, f)
            jtj, g = j.T @ j, j.T @ res
            better = False
            for _ in range(10):
                try:
                    step = -np.linalg.solve(jtj + lam * np.diag(np.diag(jtj) + 1e-12), g)
                except np.linalg.LinAlgError:
                    lam *= 10.0
                    continue
                r2, t2 = _rotation(step[:3]) @ r, t + step[3:6]
                f2 = f
                if self.focal is None:
                    f2 = float(np.exp(np.clip(np.log(f) + step[6], *self.log_range)))
                res2 = self.residuals(r2, t2, f2)
                cost2 = float(res2 @ res2) if res2 is not None else np.inf
                if cost2 < cost:
                    done = cost - cost2 < 1e-10 * (cost + 1e-12)
                    r, t, f, res, cost = _orthonormal(r2), t2, f2, res2, cost2
                    lam = max(lam / 10.0, 1e-12)
                    better = True
                    break
                lam *= 10.0
            if not better or done:
                break
        return r, t, f, cost

    def placed(self, r, f) -> np.ndarray:
        """The place (t) that puts the points' middle (the origin: they are centred) where the clicks' middle is,
        as far from the camera as makes them as big as clicked."""
        rx = self.x @ r.T
        spread3 = np.sqrt((rx[:, :2] ** 2).sum(1).mean()) or 1.0
        mid2 = self.uv.mean(0)
        spread2 = np.sqrt(((self.uv - mid2) ** 2).sum(1).mean()) or 1.0
        z = f * spread3 / spread2
        return np.array([mid2[0] * z / f, mid2[1] * z / f, z])

    def weak_perspective(self) -> list[np.ndarray]:
        """Rotations of the scaled orthographic camera that best fits the points, and of its mirror image through
        the plane the points lie closest to: for points nearly in one plane, a weak perspective can't tell whether
        that plane leans towards the camera or away from it."""
        a, *_ = np.linalg.lstsq(np.c_[self.x, np.ones(len(self.x))], self.uv, rcond=0.05)
        u, _, vt = np.linalg.svd(a[:3].T)                  # the 2 x 3 linear part: scale times two rows of R
        rows = u @ vt[:2]
        r = np.vstack([rows, np.cross(rows[0], rows[1])])
        n = np.linalg.svd(self.x)[2][2]                    # the normal of the plane the points lie closest to
        mirror = np.diag([1.0, 1.0, -1.0]) @ r @ (np.eye(3) - 2.0 * np.outer(n, n))
        return [r, _orthonormal(mirror)]

    def dlt(self):
        """(r, t, f) from the Direct Linear Transform, or None: it needs 6 points not in one plane."""
        x, uv = self.x, self.uv
        if len(x) < 6 or _spread(x)[2] <= 0.05 * _spread(x)[0]:
            return None
        rows = []
        for (X, Y, Z), (u, v) in zip(x, uv):
            rows.append([X, Y, Z, 1, 0, 0, 0, 0, -u * X, -u * Y, -u * Z, -u])
            rows.append([0, 0, 0, 0, X, Y, Z, 1, -v * X, -v * Y, -v * Z, -v])
        p = np.linalg.svd(np.array(rows))[2][-1].reshape(3, 4)
        if np.linalg.det(p[:, :3]) < 0:
            p = -p
        # RQ decomposition of the left 3 x 3: p[:, :3] = K R
        q, k = np.linalg.qr(np.flipud(p[:, :3]).T)
        k, q = np.flipud(np.fliplr(k.T)), np.flipud(q.T)
        d = np.diag(np.sign(np.diag(k)))
        k, q = k @ d, d @ q
        if np.linalg.det(q) < 0:
            return None
        f = float((k[0, 0] + k[1, 1]) / 2.0)
        if not f > 0:
            return None
        t = np.linalg.solve(k, p[:, 3])
        return _orthonormal(q), t, f

    def to_world(self, r, t, f) -> Camera:
        return Camera(r, self.scale * t - r @ self.mid, float(f))


def solve(points3d, points2d, size, focal: float | None = None, start: Camera | None = None, names=None) -> Fit:
    """The camera that best shows the world-space points `points3d` where `points2d` were clicked, on a photo of
    `size` (width, height) pixels. `focal`: the focal length in pixels when it is known (else it's solved, kept
    between FOCAL_MM). `start`: a camera to try first, such as the last one solved. Raises Refused (check) when the
    points can't give a camera, or when no camera sees them all in front of it."""
    check(points3d, points2d, size, focal, names)
    p3, p2 = np.asarray(points3d, np.float64), np.asarray(points2d, np.float64)
    f_range = (focal_px(FOCAL_MM[0], size), focal_px(FOCAL_MM[1], size))
    pb = _Problem(p3, p2, size, focal, f_range)
    focals = [focal] if focal is not None else [focal_px(mm, size) for mm in (24.0, 50.0, 100.0, 250.0)]
    starts = []
    if start is not None:
        r = np.asarray(start.rotation, np.float64)
        starts.append((r, (r @ pb.mid + np.asarray(start.translation)) / pb.scale, focal or start.focal))
    found = pb.dlt()
    if found is not None:
        starts.append((found[0], found[1], focal or float(np.clip(found[2], *f_range))))
    for r in pb.weak_perspective():
        for f in focals:
            starts.append((r, pb.placed(r, f), f))
    best = (None, None, None, np.inf)
    for r, t, f in starts:
        out = pb.refine(r, t, f)
        if out[3] < best[3]:
            best = out
        if best[3] < 1e-8 * len(p3):                         # exact: no other start can do better
            break
    if not np.isfinite(best[3]):
        # no start kept every point in front of the camera: try turning the camera about the points
        for yaw in np.radians(np.arange(-180, 180, 45)):
            for pitch in np.radians((-45, 0, 45)):
                r = _rotation(np.array([pitch, 0.0, 0.0])) @ _rotation(np.array([0.0, yaw, 0.0]))
                for f in focals:
                    out = pb.refine(r, pb.placed(r, f), f)
                    if out[3] < best[3]:
                        best = out
    r, t, f, cost = best
    if not np.isfinite(cost):
        raise Refused("No camera sees the points as placed: check that each is on its feature, and that left and "
                      "right are the person's own (their left eye is on the right of a photo from the front)")
    res = pb.residuals(r, t, f).reshape(-1, 2)
    dist = np.linalg.norm(res, axis=1)
    spread = 0.0
    if focal is None:
        j = pb.jacobian(r, t, f)
        dof = max(j.shape[0] - j.shape[1], 1)
        sigma2 = max(cost / dof, 1.0)                        # a click is good to a pixel at best
        try:
            spread = float(np.sqrt(max(np.linalg.inv(j.T @ j)[6, 6] * sigma2, 0.0)))
        except np.linalg.LinAlgError:
            spread = np.inf
    return Fit(pb.to_world(r, t, f), dist, float(np.sqrt((dist ** 2).mean())), float(dist.max()), int(dist.argmax()),
               spread)


def fit_note(fit: Fit, points2d) -> str:
    """A warning when the camera found shows the points far from where they were clicked, for the size of the face
    in the photo, or ""."""
    p2 = np.asarray(points2d, np.float64)
    spread = float(np.sqrt(((p2 - p2.mean(0)) ** 2).sum(1).mean()))
    if fit.rms > POOR_FIT * spread:
        return ("The points don't fit the head well: check that each is on its feature, and that left and right are "
                "the person's own (their left eye is on the right of a photo from the front)")
    return ""


def lens_note(fit: Fit) -> str:
    """A warning when the points say little about the focal length, or ""."""
    if fit.lens_spread > WEAK_LENS:
        return ("The points say little about the lens: add points further back, such as the ears, or a nose tip "
                "seen from the side, or keep a lens you know")
    return ""
