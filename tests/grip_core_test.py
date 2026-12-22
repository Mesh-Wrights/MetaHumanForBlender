"""Grip a Prop maths (core/grip.py), in plain Python: no Blender, no Epic data.

python tests/grip_core_test.py

On a hand made here whose answers are known: the curl axes of fingers bent in a plane, the skinning split into
weighted points (they add up to the vertex, and turning the joints moves them exactly as skinning the turned bones
does), the speed bound, and closing a finger onto props whose distance is known in closed form: a floor under the
finger (the tip touches first and everything stops), a bar across it (each segment touches in turn, base first), a
blade thinner than a step (the finger stops on it, never goes through), a prop far away (the joints reach their
limits), a finger already in the prop (left as it is).
"""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "addon"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _plainpath  # noqa: E402,F401  (mfb.core without Blender)
from mfb.core import grip as G  # noqa: E402

results = []


def check(label, cond, detail=""):
    results.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{' - ' + str(detail) if str(detail) else ''}")


def mat(r=np.eye(3), t=(0, 0, 0)):
    m = np.eye(4)
    m[:3, :3], m[:3, 3] = r, t
    return m


# ------------------------------------------------------------------ a hand: fingers along +x, bent toward -y
def hand_heads(side="l", straight=(), thumb_straight=False):
    """Rest heads of a hand whose fingers lie along +x in the x-y plane, each a little bent toward -y (the palm)."""
    heads = {f"hand_{side}": (0.0, 0.0, 0.0)}
    for i, f in enumerate(("index", "middle", "ring", "pinky")):
        z = 2.0 - 1.3 * i
        bend = 0.0 if f in straight else 0.08
        pts, a, p = [], 0.0, np.array([1.0, 0.0, z])
        for seg, length in zip(("metacarpal", "01", "02", "03"), (7.0, 4.5, 2.6, 2.0)):
            pts.append(p.copy())
            p = p + length * np.array([math.cos(a), math.sin(a), 0.0])
            a -= bend
        for seg, q in zip(("metacarpal", "01", "02", "03"), pts):
            heads[f"{f}_{seg}_{side}"] = tuple(q)
    a = 0.0 if thumb_straight else 0.1
    heads[f"thumb_01_{side}"] = (1.0, -1.0, 3.0)
    heads[f"thumb_02_{side}"] = (4.0, -1.0, 4.0)
    heads[f"thumb_03_{side}"] = (4.0 + 3.0 * math.cos(a), -1.0 - 3.0 * math.sin(a), 4.0)
    return heads


axes = G.bend_axes(hand_heads(), "l")
check("bend axes: one per finger, of length 1", set(axes) == set(G.FINGERS)
      and all(abs(np.linalg.norm(a) - 1) < 1e-9 for a in axes.values()))
check("bend axis of a finger bent toward -y in the x-y plane is -z (turning about it bends it further)",
      np.allclose(axes["index"], (0, 0, -1)), axes["index"])
r = G.rotation(axes["index"], math.radians(30))
check("a positive turn about the bend axis takes +x toward -y", (r @ (1, 0, 0))[1] < -0.4)
axes2 = G.bend_axes(hand_heads(straight=("ring",)), "l")
check("a straight finger takes the others' axis", np.allclose(axes2["ring"], (0, 0, -1)), axes2["ring"])
try:
    G.bend_axes(hand_heads(straight=("index", "middle", "ring", "pinky")), "l")
    check("fingers all straight: refused", False)
except G.GripError as exc:
    check("fingers all straight: refused, said why", "straight" in str(exc), exc)
heads = hand_heads()
del heads["middle_02_l"]
try:
    G.bend_axes(heads, "l")
    check("a joint missing: refused", False)
except G.GripError as exc:
    check("a joint missing: refused, naming it", "middle_02_l" in str(exc), exc)
check("chain: 01, 02, 03 of the side", G.chain("pinky", "r") == ["pinky_01_r", "pinky_02_r", "pinky_03_r"])

# ------------------------------------------------------------------ axes, turns, twists
frame = mat(G.rotation((1, 1, 0), 0.7)) * 2.0
frame[3, 3] = 1.0
check("local axis: a world direction in a joint's frame (its scale left out)",
      np.allclose(G.rotation((1, 1, 0), 0.7) @ G.local_axis(frame, (0, 0, 1)), (0, 0, 1)))
q = (math.cos(0.3), 0.0, 0.0, math.sin(0.3))
check("twist of a turn of 0.6 rad about z is 0.6 about z, -0.6 about -z, 0 about x",
      abs(G.twist(q, (0, 0, 1)) - 0.6) < 1e-9 and abs(G.twist(q, (0, 0, -1)) + 0.6) < 1e-9
      and abs(G.twist(q, (1, 0, 0))) < 1e-9)


# ------------------------------------------------------------------ a finger: three joints along +x, curling about -z
def fk(rest, axes_local, base_turns, angles, scale=1.0):
    """World matrices of a chain from rest heads (along +x), each joint turned by base_turns then angles."""
    out, parent = [], mat() * 1.0
    parent[:3, :3] *= scale
    prev = np.zeros(3)
    for k, head in enumerate(rest):
        local = mat(G.rotation(axes_local[k], base_turns[k] + angles[k]), np.asarray(head) - prev)
        parent = parent @ local
        out.append(parent.copy())
        prev = np.asarray(head)
    return np.array(out)


REST = [(0.0, 0.0, 0.0), (4.5, 0.0, 0.0), (7.1, 0.0, 0.0)]
AX = np.array([(0.0, 0.0, -1.0)] * 3)
BASE = [0.1, 0.2, 0.05]                 # the pose the finger has now
# vertices: a tube around the chain, radius 0.8, from x = -0.5 to 9
xs = np.linspace(-0.5, 9.0, 40)
ring = [(0.8 * math.cos(t), 0.8 * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 8, endpoint=False)]
REST_PTS = np.array([(x, y, z) for x in xs for y, z in ring])


def weights_for(p):
    """Each vertex's weights for 4 bones: the hand (0) and the three joints; blended across each knuckle."""
    w = np.zeros((len(p), 4))
    bounds = [0.0, 4.5, 7.1]
    for i, x in enumerate(p[:, 0]):
        k = int(np.searchsorted(bounds, x))       # 0: before the first joint
        w[i, k] = 1.0
        for j, b in enumerate(bounds):           # blend 0.6 either side of a joint
            if abs(x - b) < 0.6:
                t = (x - b + 0.6) / 1.2
                w[i] = 0.0
                w[i, j] = 1.0 - t
                w[i, j + 1] = t
    return w * 2.0                                  # not normalised: the modifier normalises


def skinned(frames, rest_frames, w, pts):
    """The armature modifier: normalised linear blend of the bones' skinning matrices."""
    mats = [np.eye(4)] + [frames[k] @ np.linalg.inv(rest_frames[k]) for k in range(3)]
    wn = w / w.sum(1, keepdims=True)
    h = np.concatenate([pts, np.ones((len(pts), 1))], 1)
    return np.einsum("vb,bij,vj->vi", wn, np.array(mats), h)[:, :3]


rest_frames = fk(REST, AX, [0, 0, 0], [0, 0, 0])
now_frames = fk(REST, AX, BASE, [0, 0, 0])
W8 = weights_for(REST_PTS)
now_pts = skinned(now_frames, rest_frames, W8, REST_PTS)
mats_now = np.array([np.eye(4)] + [now_frames[k] @ np.linalg.inv(rest_frames[k]) for k in range(3)])
wp = G.weighted_points(now_pts, W8, mats_now, [0, 1, 2, 3], 3)
check("weighted points add up to the vertex", np.allclose(wp[:, :, :3].sum(1), now_pts), )
check("... and their shares to 1", np.allclose(wp[:, :, 3].sum(1), 1.0))
finger = G.Finger(now_frames, AX, wp, [1.5, 1.7, 1.4])
check("no turn: the vertices where they are", np.allclose(finger.at([0, 0, 0]), now_pts))
turn = [0.4, -0.3, 0.7]
expect = skinned(fk(REST, AX, BASE, turn), rest_frames, W8, REST_PTS)
check("turning the joints moves the vertices as skinning the turned bones does (knuckles blended too)",
      np.abs(finger.at(turn) - expect).max() < 1e-9, np.abs(finger.at(turn) - expect).max())
scaled = fk(REST, AX, BASE, [0, 0, 0], scale=0.01)
rest_s = fk(REST, AX, [0, 0, 0], [0, 0, 0], scale=0.01)
pts_s = skinned(scaled, rest_s, W8, REST_PTS * 0.01)
fs = G.Finger(scaled, AX, G.weighted_points(pts_s, W8, np.array(
    [np.eye(4)] + [scaled[k] @ np.linalg.inv(rest_s[k]) for k in range(3)]), [0, 1, 2, 3], 3), [1, 1, 1])
check("... in an armature scaled to 1/100 too",
      np.abs(fs.at(turn) - skinned(fk(REST, AX, BASE, turn, 0.01), rest_s, W8, REST_PTS * 0.01)).max() < 1e-9)
check("segments: before the first joint none, then 0, 1, 2 along the finger",
      finger.segment[0] == -1 and finger.segment[len(ring) * 15] == 0 and finger.segment[-1] == 2
      and list(np.unique(finger.segment)) == [-1, 0, 1, 2])
rates = np.array([1.0, 0.5, 2.0])
du = 1e-5
moved = np.linalg.norm(finger.at(rates * du) - finger.at([0, 0, 0]), axis=1) / du
bound = finger.speed([0, 0, 0], rates)
check("speed bound is at least how fast each vertex moves", (bound >= moved - 1e-6).all(), (moved - bound).max())
moved = np.linalg.norm(finger.at(turn + rates * du) - finger.at(turn), axis=1) / du
check("... after a turn too", (finger.speed(turn, rates) >= moved - 1e-6).all())


# ------------------------------------------------------------------ closing onto props
def run(distance, gap=0.1, limits=(1.5, 1.7, 1.4), unit_mm=10.0):
    f = G.Finger(now_frames, AX, wp, limits)
    return f, G.close(f, distance, gap, unit_mm)


def floor(h):
    return lambda p: p[:, 1] + h            # a floor at y = -h: above it positive


f, c = run(floor(4.0))
pts = f.at(c.angles)
clear = floor(4.0)(pts) - 0.1
check("floor: closes until the skin is the gap away", abs(clear.min()) <= G.TOUCH_MM / 10 + 1e-9, clear.min())
check("floor: nothing past the gap", clear.min() >= -G.TOUCH_MM / 10 - 1e-9)
check("floor: the tip's segment touches, so every joint stops", c.touched and c.touched[-1][0] == 2, c.touched)
check("floor: the joints turned toward the palm", (c.angles > 0).all() and (c.angles < f.limits).all(), c.angles)


def bar(cx, cy, radius):
    """A bar along z: signed distance to its round surface."""
    return lambda p: np.hypot(p[:, 0] - cx, p[:, 1] - cy) - radius


bar_d = bar(5.0, -4.0, 2.0)
f, c = run(bar_d)
pts = f.at(c.angles)
check("bar: nothing past the gap", (bar_d(pts) - 0.1).min() >= -G.TOUCH_MM / 10 - 1e-9, (bar_d(pts) - 0.1).min())
joints = [j for j, _ in c.touched]
check("bar: the segments touch base first, each in turn", joints == sorted(joints) and len(joints) >= 2, c.touched)
check("bar: wraps around it (the last joint turned the most past the first)", c.angles[2] > 0.3, c.angles)
near = [(bar_d(pts[f.segment == k]) - 0.1).min() for k in range(3) if (f.segment == k).any()]
check("bar: each segment that touched is the gap away", all(near[j] <= G.TOUCH_MM / 10 + 1e-9 for j in joints),
      near)
check("closing took a reasonable number of steps", c.steps < 300, c.steps)


def blade(top, thickness):
    """A slab from y = top - thickness to y = top, very wide: signed distance to it."""
    mid, half = top - thickness / 2, thickness / 2
    return lambda p: np.abs(p[:, 1] - mid) - half


thin = blade(-3.5, 0.002)                   # 0.02 mm at 10 mm per unit: far thinner than a step
f, c = run(thin, gap=0.0)
pts = f.at(c.angles)
check("blade thinner than a step: stops on it, never through", (pts[f.segment >= 0][:, 1] > -3.5 - 1e-6).all()
      and c.touched, (pts[:, 1].min(), c.touched))

far = bar(50.0, -50.0, 1.0)
f, c = run(far)
check("prop out of reach: every joint closes to its limit", np.allclose(c.angles, f.limits) and not c.touched,
      c.angles)
f, c = run(floor(0.3))
check("in the prop, not allowed to open: left as it is, said so", c.inside and not c.angles.any())
f = G.Finger(now_frames, AX, wp, [1.5, 1.7, 1.4], opens=[-0.6, -0.4, -0.4])
floor_in = floor(1.9)
check("(this floor is in the finger's tip at the start)", (floor_in(f.at([0, 0, 0])) < 0).any())
c = G.close(f, floor_in, 0.1, 10.0)
clear = floor_in(f.at(c.angles))[f.segment >= 0] - 0.1
check("in the prop, allowed to open: opens out of it, then touches at the gap", c.opened and not c.inside
      and abs(clear.min()) <= G.TOUCH_MM / 10 + 1e-9 and c.touched, (clear.min(), c.angles, c.touched))
check("... its joints opened (turned back), none closed past where it was", (c.angles < 0).any(), c.angles)
f = G.Finger(now_frames, AX, wp, [1.5, 1.7, 1.4], opens=[-0.01, -0.01, -0.01])
c = G.close(f, floor(0.3), 0.1, 10.0)
check("too deep to open out of: left as it is", c.opened and c.inside and not c.angles.any(), c.angles)
f, c = run(floor(4.0), limits=(0.0, 0.0, 0.0))
check("joints at their limits: nothing moves", not c.angles.any())

print(f"\n{sum(results)}/{len(results)} passed")
sys.exit(0 if all(results) else 1)
