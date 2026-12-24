"""Wrap maths (core/wrap.py): the lines between landmarks, the warp, the pull onto a surface, what follows the head.

python tests/wrap_core_test.py [<head.dna> [<another head.dna>]]

The maths run on a small made-up head. With head DNAs, it also finds the landmarks on their LOD 0 meshes, checks
that two heads get the same vertices, and gives the first head the shape of the second.
"""
import ast
import copy
import re
import sys
from itertools import combinations
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "addon"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _plainpath  # noqa: E402,F401  (mfb.dna / mfb.core without Blender)
from mfb.core import expression as X, wrap as W  # noqa: E402

results = []


def check(label, cond, detail=""):
    results.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{' - ' + str(detail) if detail != '' else ''}")


def made_up_head(n=24):
    """(a stand-in for W.Head, its points): a ball of quads open at the bottom (its neck seam), one unit of radius,
    facing -Y, with eyes, a mouth and the needed landmarks on its front."""
    grid = np.linspace(-1.0, 1.0, n + 1)
    index, points, faces = {}, [], []

    def vertex(p):
        key = tuple(np.round(p, 6))
        if key not in index:
            index[key] = len(points)
            points.append(np.tan(np.array(p) * np.pi / 4))
        return index[key]
    for axis, side in ((0, -1), (0, 1), (1, -1), (1, 1), (2, 1)):           # a cube without its bottom
        for a in range(n):
            for b in range(n):
                quad = []
                for i, j in ((a, b), (a + 1, b), (a + 1, b + 1), (a, b + 1)):
                    p = np.zeros(3)
                    p[axis], p[(axis + 1) % 3], p[(axis + 2) % 3] = side, grid[i], grid[j]
                    quad.append(vertex(p))
                faces.append(quad if side > 0 else quad[::-1])
    points = np.array(points)
    points /= np.linalg.norm(points, axis=1, keepdims=True)
    head = object.__new__(W.Head)
    head.faces, head.count = np.array(faces), len(points)
    sides = np.concatenate([np.roll(head.faces, -k, 1)[:, :2] for k in range(4)])
    head.edges, used = np.unique(np.sort(sides, axis=1), axis=0, return_counts=True)
    head.seam = np.unique(head.edges[used == 1])
    step = 2.0 / n

    def front(x, z):                                # the front's vertex at these steps from its middle
        return index[tuple(np.round((x * step, -1.0, z * step), 6))]

    def row(x0, x1, z):
        return [front(x, z) for x in range(x0, x1 + (1 if x1 > x0 else -1), 1 if x1 > x0 else -1)]
    head.lines = {}
    for s, side in (("l", 1), ("r", -1)):
        for name, up in (("lid_up", 1), ("lid_low", -1)):
            head.lines[f"{name}_{s}"] = np.array([front(2 * side, 4), *row(3 * side, 7 * side, 4 + up), front(8 * side, 4)])
        for name, z in (("line_up", -4), ("line_low", -5)):
            head.lines[f"{name}_{s}"] = np.array([front(4 * side, -4), *row(3 * side, 0, z)])
        for name, z in (("lip_up", -3), ("lip_low", -6)):
            head.lines[f"{name}_{s}"] = np.array([front(4 * side, -4), *row(3 * side, 0, z)])
    head.loops = {f"lid_{s}": np.unique(np.concatenate([head.lines[f"lid_up_{s}"], head.lines[f"lid_low_{s}"]]))
                  for s in "lr"}
    head.loops["line"] = np.unique(np.concatenate([v for k, v in head.lines.items() if k.startswith("line")]))
    head.vertex = {"nose_tip": front(0, 1), "nose_bridge": front(0, 5), "chin": front(0, -9),
                   "eye_in_l": front(2, 4), "eye_out_l": front(8, 4), "eye_in_r": front(-2, 4),
                   "eye_out_r": front(-8, 4), "mouth_l": front(4, -4), "mouth_r": front(-4, -4),
                   "ear_top_l": index[(1.0, 0.0, 0.0)], "ear_top_r": index[(-1.0, 0.0, 0.0)]}
    head.outside = np.ones(head.count, bool)
    inner = {front(x * s, 4) for x in range(3, 8) for s in (1, -1)}
    head.outside[list(inner)] = False
    return head, points, sorted(inner)


def ellipsoid(radii, centre, inwards=False):
    """The surface of an ellipsoid, as W.wrap takes one: the nearest point of it is radii² p / (radii² + t), for the t
    that puts it on the surface, found by halving."""
    def surface(points):
        p = np.asarray(points, float) - centre
        low = np.full((len(p), 1), -radii.min() ** 2)
        high = np.full((len(p), 1), radii.max() * np.linalg.norm(p, axis=1).max() + 1)
        for _ in range(60):
            t = (low + high) / 2
            out = ((radii * p / (radii ** 2 + t)) ** 2).sum(1, keepdims=True) > 1
            low, high = np.where(out, t, low), np.where(out, high, t)
        x = radii ** 2 * p / (radii ** 2 + high)
        n = x / radii ** 2
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        return x + centre, -n if inwards else n
    return surface


# --- the landmarks asked for
check("every landmark has its own key and a label", len(set(W.KEYS)) == len(W.LANDMARKS) and all(
    m.label for m in W.LANDMARKS), f"{len(W.KEYS)}, {len(W.NEEDED)} needed")
line_keys = {k for line in W._LINES.values() for k in (line.start, *line.mids, line.end)}
check("every point of a line is a landmark, and every landmark is a vertex or on a line", line_keys <= set(W.KEYS)
      and all(m.uv is not None or m.key in line_keys for m in W.LANDMARKS))
needed_uv = {m.key: m.uv for m in W.LANDMARKS if m.uv is not None}
check("the landmarks of both sides mirror each other", all(
    abs(needed_uv[k][0] + needed_uv[k[:-1] + "r"][0] - 1) < 1e-9 and needed_uv[k][1] == needed_uv[k[:-1] + "r"][1]
    for k in needed_uv if k.endswith("_l")))


def doc_text(path):
    return (Path(__file__).resolve().parents[1] / path).read_text(encoding="utf-8")


def table_rows(text):
    """The rows of the landmark table in a doc, below its header, up to the first line that isn't a row."""
    lines = text.splitlines()
    rows = []
    for line in lines[lines.index("| Key | Where | Needed |") + 2:]:
        if not line.startswith("|"):
            break
        rows.append(line)
    return rows


# the docs list every landmark as the code has it, so a script knows what to write (#103)
expected = [f"| `{m.key}` | {m.label} | "
            f"{'needed' if m.needed else 'open mouth' if m.key in W.LOWER_LIP else 'optional'} |" for m in W.LANDMARKS]
for doc in ("docs/neutral-pose.md", "addon/mfb/docs/GUIDE.md"):
    rows = table_rows(doc_text(doc))
    wrong = [(got, want) for got, want in zip(rows, expected) if got != want]
    check(f"{doc} lists every landmark, in order, with its label and whether it is needed", rows == expected,
          f"{len(rows)} rows for {len(expected)}; first wrong: {wrong[:1]}" if rows != expected else len(rows))
examples = re.findall(r"```python\n(.*?)```", doc_text("docs/neutral-pose.md"), re.S)
bad = []
for example in examples:
    try:
        ast.parse(example)
    except SyntaxError as exc:
        bad.append(f"{exc.msg}, line {exc.lineno}")
check("the how-to's script examples are Python", examples and not bad, bad or len(examples))
howto = " ".join(doc_text("docs/neutral-pose.md").split())
check("and counts them right", f"{len(W.NEEDED)} points are needed" in howto and f"The {len(W.NEEDED)} *needed*"
      in howto and f"{len(W.KEYS) - len(W.NEEDED)} are optional" in howto, f"{len(W.NEEDED)} of {len(W.KEYS)}")

# --- lines
angle = np.linspace(0, np.pi, 5)
arc = np.stack([np.cos(angle), np.zeros(5), np.sin(angle)], 1)
c = W.curve(arc)
check("the curve goes through its points", all(np.linalg.norm(c - p, axis=1).min() < 1e-9 for p in arc))
check("and stays close to the arc between them", np.abs(np.linalg.norm(c, axis=1) - 1).max() < 0.02,
      f"{np.abs(np.linalg.norm(c, axis=1) - 1).max():.4f}")
check("uneven clicks, in a line or not, give a finite curve through them", all(
    np.isfinite(c := W.curve(q)).all() and max(np.linalg.norm(c - p, axis=1).min() for p in q) < 1e-9
    for q in (np.array([[0, 0, 0], [1, 0, 0], [10, 0, 0.0]]), np.array([[0, 0, 0], [9, 0, 0], [10, 0, 0.0]]),
              *np.random.default_rng(2).uniform(0, 1, (200, 3, 3)) * [1, 1e-3, 1e-3],
              *np.random.default_rng(3).uniform(0, 1, (200, 5, 3)) ** 4)))
check("points at the same place don't break it", np.isfinite(W.curve(arc[[0, 0, 1, 1, 2]])).all()
      and len(W.curve(arc[[0, 0, 0]])) == 1)

# --- the warp of space
rng = np.random.default_rng(1)
at = rng.uniform(-1, 1, (40, 3))
turn = np.linalg.qr(rng.normal(size=(3, 3)))[0]
turn *= np.sign(np.linalg.det(turn))
to = 1.7 * at @ turn.T + [0.3, -2.0, 0.1]
far = rng.uniform(-3, 3, (50, 3))
check("the spline takes its points where they go", np.abs(W.spline(at, at + 0.1 * at ** 2)(at) - at - 0.1 * at ** 2)
      .max() < 1e-9)
check("and is exact for a turn, a scale and a move, far from them too",
      np.abs(W.spline(at, to)(far) - (1.7 * far @ turn.T + [0.3, -2.0, 0.1])).max() < 1e-8)
scale, t, fit = W.similarity(at, to)
check("similarity finds them", abs(scale - 1.7) < 1e-9 and np.abs(t - turn).max() < 1e-9
      and np.abs(fit(far) - W.spline(at, to)(far)).max() < 1e-8)

# --- the solver
head, ball, inner = made_up_head()
plate = W._Plate(ball, head.edges)
a, b = rng.normal(size=(2, head.count, 3))
check("bending is symmetric", abs((plate(a) * b).sum() - (a * plate(b)).sum()) < 1e-6 * np.abs(plate(a) * b).sum())
check("and none for a move", np.abs(plate(np.ones((head.count, 3)))).max() < 1e-9)
probe = np.zeros((head.count, 3))
probe[7] = 1.0
check("the solver's diagonal is the bending's", np.abs(plate(probe)[7] - plate.diagonal[7]).max() < 1e-6 * plate.diagonal[7])

# --- the head onto itself (#101): landmarks where it has them, on its own surface, move nothing. Nor do those of the
# head turned, scaled and moved anything but with it, the details of its lines turned too
own = ellipsoid(np.ones(3), np.zeros(3))            # the made-up head's surface: its vertices are on it
size = head.size(ball)
shown = head.shown(ball)
on_lines = np.unique(np.concatenate(list(head.lines.values())))
ids, goal = W.targets(head, ball, shown, own)
check("landmarks where the head has them, on its own surface: no line moves (#101)",
      np.isin(on_lines, ids).all() and np.abs(goal - ball[ids]).max() < 1e-9 * size,
      f"{len(ids)} vertices held, up to {np.abs(goal - ball[ids]).max() / size:.1e} of the face")
itself = W.wrap(head, ball, shown, own)
off = np.linalg.norm(itself - ball, axis=1)
check("the head wrapped onto itself stays as it is: its lines, all its points, nothing turned over",
      off[on_lines].max() < 1e-6 * size and off.max() < 1e-6 * size and not W.folds(head, ball, itself).any(),
      f"lines up to {off[on_lines].max() / size:.1e} of the face, all up to {off.max() / size:.1e}")

def turned_by(angle):
    """A turn of `angle` radians about an axis that is none of X, Y or Z."""
    axis = np.array([0.3, 0.8, 0.5]) / np.linalg.norm([0.3, 0.8, 0.5])
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * k @ k


for angle in (0.1, 0.4):                            # misplaced refuses past 25 degrees (0.44 rad)
    def moved(q, t=turned_by(angle)):
        return (1.3 * np.asarray(q) + [0.2, -0.4, 0.1]) @ t.T
    ids, goal = W.targets(head, ball, {k: moved(v[None])[0] for k, v in shown.items()}, lambda q: (q, None))
    off = np.linalg.norm(goal - moved(ball[ids]), axis=1)
    check(f"the head turned by {angle} rad, scaled and moved: its lines go with it, their details turned too",
          off.max() < 1e-9 * 1.3 * size, f"up to {off.max() / (1.3 * size):.1e} of the face")
ear = {**shown, "ear_top_l": shown["ear_top_l"] + [0.0, 0.0, 0.12 * size]}  # placed far from where it goes
ids, goal = W.targets(head, ball, ear, own)
held = dict(zip(ids.tolist(), goal))
off = max(float(np.abs(held[i] - ball[i]).max()) for i in on_lines.tolist())
check("a landmark elsewhere doesn't turn the lines: an ear's, misplaced", off < 1e-9 * size,
      f"up to {off / size:.1e} of the face")

# --- a closed mouth, its lower lip not placed: the lower lip keeps its place beside the upper one (#254)
lip_low = np.unique(np.concatenate([head.lines[f"line_low_{s}"][1:] for s in "lr"]))    # their corners are the upper's


def lips_apart(share):
    """The made-up head, its lower lip's line brought to `share` of the way from the upper's to where it is."""
    out = ball.copy()
    for s in "lr":
        up, low = head.lines[f"line_up_{s}"][1:], head.lines[f"line_low_{s}"][1:]
        out[low] = ball[up] + share * (ball[low] - ball[up])
    return out / np.linalg.norm(out, axis=1, keepdims=True)


def lower_goal(points, onto, by=lambda q: q):
    """Where the lower lip's line goes with the 30 needed landmarks alone, where the head moved `by` has them."""
    at = head.shown(points)
    ids, goal = W.targets(head, points, {k: by(at[k][None])[0] for k in W.NEEDED}, onto)
    held = dict(zip(ids.tolist(), goal))
    return np.array([held.get(i, np.full(3, np.inf)) for i in lip_low.tolist()])        # inf: not held, it must be


rest = lips_apart(0.13)
gap = W.opening(head, rest, "line")
off = np.abs(lower_goal(rest, own) - rest[lip_low]).max()
check("lips a little apart at rest, on the head's own surface: the lower one stays (#254)",
      0.005 * size < gap < W.AT_REST * size and off < 1e-6 * size,
      f"{gap / size:.2%} of the face apart, moved by {off / size:.1e}")
off = np.abs(lower_goal(rest, lambda q: (q, None), moved) - moved(rest[lip_low])).max()
check("the head turned, scaled and moved: the lower lip goes with it", off < 1e-9 * 1.3 * size,
      f"up to {off / (1.3 * size):.1e} of the face")


def rough(points):
    """The made-up head's surface with bumps as close together as the points a line is put on it with."""
    on, facing = own(points)
    return on * (1.0 + 0.003 * np.sign(np.sin(1e4 * on[:, :1]))), facing


off = np.linalg.norm(lower_goal(rest, rough) - rest[lip_low], axis=1).max()
check("on a rough surface it stays too, but for the bumps: they don't move the lips apart", off < 0.0045,
      f"{off / size:.2%} of the face, the bumps {0.003 / size:.2%}")
for share, stays in ((0.17, True), (0.22, False)):          # either side of AT_REST
    p = lips_apart(share)
    now = p.copy()
    now[lip_low] = lower_goal(p, own)
    was, left = (W.opening(head, q, "line") / size for q in (p, now))
    check(f"lips {was:.2%} of the face apart: {'at rest, they stay so' if stays else 'an open mouth, it closes'}",
          (was < W.AT_REST) == stays and (abs(left - was) < 1e-6 if stays else left < 1e-3), f"then {left:.2%}")

# --- joints at one place (#101): the lower lip's turn on the jaw's hinge, in a DNA in cm or in m
NAMES = ["root", "jaw", "hinge", "near", "neck", "on_neck"]


def skeleton(unit, hinge=(0.0, 0.0, 0.0)):
    """A stand-in for a DNA: the jaw and the neck followed by vertices, the hinge and on_neck at their places (the
    hinge `hinge` cm off), near 50 micrometres from the jaw, all under a root at the origin. In `unit` (cm or m)."""
    s = 1.0 if unit == "cm" else 0.01
    at = np.array([[0, 0, 0], [0, -2, -3], np.add([0, -2, -3], hinge), [0, -2, -2.995], [0, 0, -6], [0, 0, -6.0]]) * s
    mesh = SimpleNamespace(skin_weights=[np.array([1.0])] * 3 + [np.array([0.6, 0.4])],
                           skin_joints=[np.array([1]), np.array([1]), np.array([4]), np.array([4, 1])])
    return SimpleNamespace(
        definition=SimpleNamespace(joint_names=NAMES, joint_parents=np.zeros(len(NAMES), np.intp),
                                   neutral_translations=at, neutral_rotations=np.zeros((len(NAMES), 3))),
        descriptor=SimpleNamespace(rotation_unit="degrees", translation_unit=unit), meshes=[mesh])


skin_move = np.array([[0, 0, -1.0], [0, 0, -1.0], [1.0, 0, 0], [0.5, 0, -0.5]])        # in cm
neck_fixed = np.array([n == "neck" for n in NAMES])
jn = {n: i for i, n in enumerate(NAMES)}
in_cm = X.match_joints(skeleton("cm"), 0, skin_move, fixed=neck_fixed)
check("a joint no vertex follows moves as the one at its very place: the lower lip's turn with the jaw",
      np.abs(in_cm[jn["hinge"]] - in_cm[jn["jaw"]]).max() < 1e-12 and np.abs(in_cm[jn["jaw"]]).max() > 0.5,
      in_cm[jn["hinge"]].tolist())
check("one 50 micrometres away is at another place: it moves as its parent",
      np.abs(in_cm[jn["near"]] - in_cm[jn["root"]]).max() < 1e-12
      and np.abs(in_cm[jn["near"]] - in_cm[jn["jaw"]]).max() > 0.1, in_cm[jn["near"]].tolist())
check("one at the place of a joint that doesn't move stays too, whatever that joint's vertices do",
      np.abs(in_cm[jn["on_neck"]]).max() == 0 and np.abs(in_cm[jn["neck"]]).max() == 0, in_cm[jn["on_neck"]].tolist())
in_m = X.match_joints(skeleton("m"), 0, skin_move * 0.01, fixed=neck_fixed)
check("the same in a DNA in metres: one place within a micrometre, not within a micrometre of a metre",
      np.abs(in_m - 0.01 * in_cm).max() < 1e-12 and abs(X.same_place(skeleton("m")) - 1e-6) < 1e-18
      and abs(X.same_place(skeleton("cm")) - 1e-4) < 1e-16, f"up to {np.abs(in_m - 0.01 * in_cm).max():.1e} m off")
apart = skeleton("cm", hinge=(0, 0.7, 0))           # a wrap of 1.1.0 took the lower lip's turn 7 mm off the hinge
assembled = X._joints_at(skeleton("cm"))            # where the DNA assembled has the joints
rejoined = X.rejoin(apart, 0, X.match_joints(apart, 0, skin_move, fixed=neck_fixed, rest=assembled), assembled,
                    keep=neck_fixed)
ends = X._joints_at(apart) + rejoined
unjoined = X._joints_at(apart) + X.match_joints(apart, 0, skin_move, fixed=neck_fixed)
check("a pivot pulled apart goes back together, with the DNA assembled to tell it; without, it stays apart",
      np.abs(ends[jn["hinge"]] - ends[jn["jaw"]]).max() < 1e-12
      and np.abs(ends[jn["jaw"]] - unjoined[jn["jaw"]]).max() < 1e-12
      and np.linalg.norm(unjoined[jn["hinge"]] - unjoined[jn["jaw"]]) > 0.5,
      f"{np.linalg.norm(ends[jn['hinge']] - ends[jn['jaw']]):.1e} cm apart, "
      f"{np.linalg.norm(unjoined[jn['hinge']] - unjoined[jn['jaw']]):.2f} without")
check("and one that doesn't move keeps its place", np.abs(rejoined[jn["neck"]]).max() == 0)

# --- wrap the made-up head onto an ellipsoid over it
radii, centre = np.array([1.15, 1.3, 1.1]), np.array([0.02, -0.05, 0.08])
surface = ellipsoid(radii, centre)
true = ball * radii + centre                        # where a plain stretch would take each vertex
placed = {k: surface(v[None])[0][0] for k, v in head.shown(true).items() if not k.startswith("line_low")}
check("nothing to say about landmarks over the head", W.misplaced(head, ball, placed) == "",
      W.misplaced(head, ball, placed))
steps = []
new = W.wrap(head, ball, placed, surface, progress=steps.append)
size = head.size(ball)
on = np.linalg.norm(surface(new)[0] - new, axis=1) / size
seam_far = W._distance(ball, ball[head.seam])
upper = head.outside & (seam_far > 1.05 * np.linalg.norm(ball[head.seam] - ball[head.vertex["chin"]], axis=1).min())
check("the head is on the surface", np.percentile(on[upper], 95) < 2e-3 and on[upper].max() < 0.02,
      f"p95 {np.percentile(on[upper], 95):.1e}, max {on[upper].max():.1e} of the face over {upper.sum()} vertices")
check("the neck seam hasn't moved", np.abs(new[head.seam] - ball[head.seam]).max() < 1e-12)
check("the landmarks are where they were placed", max(np.linalg.norm(new[head.vertex[k]] - placed[k])
                                                      for k in head.vertex) < 1e-9)
on_line = W._at_length(c2 := new[head.lines["lid_up_l"]], W._along(c2), W._along(ball[head.lines["lid_up_l"]]))
check("a lid's edge keeps its spacing", np.abs(on_line - c2).max() < 0.02 * size, f"{np.abs(on_line - c2).max():.1e}")
check("with no lower lip placed, the mouth is closed", W.opening(head, new, "line") < 1e-3 * size
      < 0.05 * W.opening(head, ball, "line"), f"{W.opening(head, new, 'line') / size:.1e} of the face")


def facing(points):
    n = np.cross(points[head.faces[:, 2]] - points[head.faces[:, 0]], points[head.faces[:, 3]] - points[head.faces[:, 1]])
    return n / np.linalg.norm(n, axis=1, keepdims=True)


kept = head.outside[head.faces].all(1)
lips = [np.isin(head.faces, np.concatenate([head.lines[f"line_{e}_{s}"][1:] for s in "lr"])).any(1) for e in ("up", "low")]
kept &= ~(lips[0] & lips[1])            # but those across the mouth, which closing it leaves flat
turned = (facing(new) * facing(ball)).sum(1)[kept].min()
check("no face turns over", turned > 0.3, f"cosine {turned:.2f} or more")
check("progress goes up to 1", steps == sorted(steps) and abs(steps[-1] - 1) < 1e-9)
check("a source whose normals point inwards gives the same", np.abs(W.wrap(head, ball, placed, ellipsoid(
    radii, centre, True)) - new).max() < 1e-9)
big = W.wrap(head, 100 * ball, {k: 100 * v for k, v in placed.items()},
             lambda p: (lambda h: (100 * h[0], h[1]))(surface(np.asarray(p) / 100)))
check("and so does a scene in centimetres", np.abs(big / 100 - new).max() < 1e-6, f"{np.abs(big / 100 - new).max():.1e}")


def with_hole(points):                              # the same source, its inner side nearer at the back of the head
    h, n = surface(points)
    back = np.asarray(points)[:, 1] > 0.3
    return h, np.where(back[:, None], -n, n)


part = W.wrap(head, ball, placed, with_hole)
check("a surface facing the other way isn't taken for the head's", np.linalg.norm(part - new, axis=1)[
    ball[:, 1] < 0].max() < 0.1 * size and np.isfinite(part).all())
region = ball[:, 1] < -0.2
only = W.wrap(head, ball, placed, surface, region)
check("a region: its vertices go to the surface", np.percentile(on[upper & region], 95) < 2e-3
      and np.percentile(np.linalg.norm(surface(only)[0] - only, axis=1)[upper & region], 95) < 5e-3 * size)

# --- what stops a wrap
label = {m.key: m.label for m in W.LANDMARKS}
less = {k: v for k, v in placed.items() if k != "chin"}
check("a missing landmark is named", label["chin"] in W.misplaced(head, ball, less), W.misplaced(head, ball, less))
same = {**placed, "lid_up_l1": placed["lid_up_l0"]}
check("two at the same place", "same place" in W.misplaced(head, ball, same), W.misplaced(head, ball, same))
for what, g, word in (("too big", lambda p: 3 * p, "times the size"), ("away", lambda p: p + [0, 0, 3], "away"),
                      ("turned", lambda p: p @ np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1.0]]), "turned")):
    said = W.misplaced(head, ball, {k: g(v) for k, v in placed.items()})
    check(f"a source {what}", word in said, said)
for what, a, b in (("two clicks along a lid swapped", "lid_up_l0", "lid_up_l1"),
                   ("the last two", "lid_low_r1", "lid_low_r2"),
                   ("the upper and the lower lid swapped", "lid_up_l1", "lid_low_l1"),
                   ("the two edges of the upper lip swapped", "lip_up_c", "line_up_c"),
                   ("the lower lip's edge above the line between the lips", "lip_low_l", "line_up_l"),
                   ("an upper lid's with another of the lower one's", "lid_up_l2", "lid_low_l1"),
                   ("the inner corners of both eyes swapped", "eye_in_l", "eye_in_r")):
    said = W.misplaced(head, ball, {**placed, a: placed[b], b: placed[a]})
    check(f"{what}: refused, both named", label[a] in said and label[b] in said, said)
for s, side in (("l", "Left"), ("r", "Right")):
    low = W.misplaced(head, ball, {**placed, f"lid_up_{s}1": placed[f"lid_low_{s}1"] - [0, 0, 0.015 * head.size(ball)]})
    check(f"{side} eye: one click of the upper lid just under the lower one: refused", "cross" in low
          and label[f"lid_up_{s}1"] in low and label[f"lid_low_{s}1"] in low, low)
other = {"l": "r", "r": "l"}


def twin(k):
    for s in "lr":
        for end in (f"_{s}", *(f"_{s}{i}" for i in range(3))):
            if k.endswith(end) and k[:-len(end)] + end.replace(s, other[s]) in placed:
                return k[:-len(end)] + end.replace(s, other[s])
    return k


said = W.misplaced(head, ball, {k: placed[twin(k)] for k in placed})
check("left and right swapped", "swap" in said, said)
said = W.misplaced(head, ball, {**placed, "ear_top_l": placed["ear_top_r"]})
check("one landmark far off is named", label["ear_top_l"] in said, said)

# --- an open mouth: its lower lip's three landmarks, or none
down = {k: v - [0, 0, 0.12] for k, v in head.shown(true).items() if k.startswith("line_low")}
down = {k: surface(v[None])[0][0] for k, v in down.items()}
low_lip = ("line_low_l", "line_low_c", "line_low_r")
for n in range(1, 7):
    some = {k: down[k] for i, k in enumerate(low_lip) if n >> i & 1}
    said = W.misplaced(head, ball, {**placed, **some})
    check(f"only {', '.join(some)}: refused, the missing ones named", all((label[k] in said) == (k not in some)
                                                                          for k in low_lip), said)
low = {k: placed[k] - [0, 0, 0.15] for k in ("lip_low_l", "lip_low_c", "lip_low_r")}
open_mouth = {**placed, **down, **{k: surface(v[None])[0][0] for k, v in low.items()}}
for what, base in (("closed", placed), ("open", open_mouth)):
    passed = [(a, b) for a, b in combinations(base, 2)
              if not W.misplaced(head, ball, {**base, a: base[b], b: base[a]})]
    check(f"a {what} mouth: any two landmarks swapped are refused", not passed, f"{len(base)} landmarks, {passed}")
check("nothing is left to place, then", W.missing(placed) == W.missing(open_mouth) == [])
check("the needed ones come first, then the rest of the lower lip's", W.missing(
    {k: v for k, v in open_mouth.items() if k not in ("line_low_c", "lip_low_r")}) == ["lip_low_r", "line_low_c"])
check("all three: nothing to say", W.misplaced(head, ball, open_mouth) == "", W.misplaced(head, ball, open_mouth))
parted = W.wrap(head, ball, open_mouth, surface)
middle = head.lines["line_low_l"][-1]
check("and the lower lip goes where they are", np.linalg.norm(parted[middle] - down["line_low_c"]) < 1e-9
      and np.linalg.norm(parted[head.lines["line_up_l"][-1]] - placed["line_up_c"]) < 1e-9
      and W.opening(head, parted, "line") > 0.08, W.opening(head, parted, "line"))

# --- faces turned over
check("a good wrap turns none over, the mouth closed or open", W.turned(head, ball, new, placed) == (0, "")
      and W.turned(head, ball, parted, open_mouth) == (0, ""))
ear = head.vertex["ear_top_l"]
ring = np.unique(head.faces[(head.faces == ear).any(1)])
folded = new.copy()
folded[ring, 2] = 2 * folded[ear, 2] - folded[ring, 2]                 # mirrored: the faces around it look inwards
count, where = W.turned(head, ball, folded, placed)
check("faces turned over are counted, near their landmark", count >= 4 and where == "ear_top_l", f"{count}, {where}")
check("a wrap of a head with a fold keeps it, though none turned over since", W.turned(
    head, folded, stuck := W.wrap(head, folded, placed, surface), placed)[0] == 0
    and W.turned(head, ball, stuck, placed)[0] >= 4, W.turned(head, ball, stuck, placed))

# --- the eyeball
eye = np.array([0.4, -0.7, 0.3])
edge = eye + 0.3 * np.stack([np.cos(u := np.linspace(0, 2 * np.pi, 40, endpoint=False)), -0.8 + 0.1 * np.sin(u),
                             0.5 * np.sin(u)], 1)
place = W.eye_place(edge, 1.3 * edge + [0.1, 0.2, -0.1], eye)
check("an eye scaled and moved: so is the eyeball", abs(place.scale - 1.3) < 1e-6
      and np.abs(W.put(place, eye[None])[0] - (1.3 * eye + [0.1, 0.2, -0.1])).max() < 1e-6, place.scale)
flat = W.eye_place(edge * [1, 0, 1], edge * [1.2, 0, 1.2], eye * [1, 0, 1])
check("a flat edge gives a place too", np.isfinite(flat.to).all() and 0.8 < flat.scale < 1.7, flat.scale)
wide = ball.copy()
wide[head.lines["lid_low_l"][1:-1]] -= [0, 0, 0.2]
check("the opening of the eye grows with the lid's move", abs(W.opening(head, wide, "lid_l") - W.opening(
    head, ball, "lid_l") - 0.2) < 0.02, W.opening(head, wide, "lid_l") - W.opening(head, ball, "lid_l"))
up, low = head.lines["lid_up_l"], head.lines["lid_low_l"]
shut = ball.copy()
shut[low[1:-1]] = shut[up[1:-1]]                    # closed, both edges along the same line
check("closed, it is 0", W.opening(head, shut, "lid_l") < 1e-9)
for what, edge, i in (("in the middle", up, len(up) // 2), ("next to a corner", up, 1), ("of the lower lid", low, 1)):
    notch = shut.copy()
    notch[edge[i]] += [0, 0, 0.1 if edge is up else -0.1]
    check(f"one vertex of an edge open, {what}, is measured", W.opening(head, notch, "lid_l") > 0.05,
          W.opening(head, notch, "lid_l"))

# --- a pose: a vertex that follows a joint, one that follows none
Bag = SimpleNamespace
one = Bag(definition=Bag(raw_control_names=["up"], neutral_translations=np.zeros((1, 3)), joint_parents=np.array([0]),
                         neutral_rotations=np.zeros((1, 3))), descriptor=Bag(rotation_unit="degrees"),
          meshes=[Bag(positions=np.array([[1, 2, 3], [4, 5, 6.0]]), blend_shapes=[], skin_joints=[np.array([0]), np.zeros(0, int)],
                      skin_weights=[np.array([1.0]), np.zeros(0)])])
push = Bag(evaluate_raw=lambda raw: Bag(blend_shapes=[], joint_deltas=raw[0] * np.array([[0, 2, 0, 0, 0, 90, 0, 0, 0.0]])))
check("at rest both stay", np.abs(W.posed(one, 0, {}, push) - one.meshes[0].positions).max() < 1e-9)
check("posed, the first turns and moves, the other stays", np.abs(W.posed(one, 0, {"up": 1.0}, push) - [
    [-2, 3, 3], [4, 5, 6]]).max() < 1e-6, W.posed(one, 0, {"up": 1.0}, push).round(3).tolist())

# --- head DNAs
paths = sys.argv[1:]
if paths:
    from mfb.dna.reader import read_dna
    from mfb.core.skeleton import local_matrices, world_matrices
    dnas = [read_dna(p) for p in paths]
    heads = [W.Head(d.meshes[0]) for d in dnas]
    d, h, p = dnas[0], heads[0], np.asarray(dnas[0].meshes[0].positions, float)
    check("every line is found on the head, from its first landmark", all(
        h.lines[k][0] == h.vertex[line.start] and len(set(h.lines[k].tolist())) == len(h.lines[k]) > 10
        for k, line in W._LINES.items()), {k: len(v) for k, v in h.lines.items()})
    edges = {tuple(e) for e in h.edges.tolist()}
    check("along its edges", all(tuple(sorted(e)) in edges for k, v in h.lines.items() if k.startswith("lid")
                                 for e in zip(v[:-1].tolist(), v[1:].tolist())))
    shown = h.shown(p)
    check("every landmark has its place on it", set(shown) == set(W.KEYS) and W.misplaced(h, p, shown) == "")
    closed = {k: shown[k] for k in W.NEEDED}
    low = np.unique(np.concatenate([h.lines[f"line_low_{s}"][1:] for s in "lr"]))       # their corners are the upper's
    for what, placed in (("open", shown), ("closed", closed)):
        ids, goal = W.targets(h, p, placed, lambda q: (q, None))
        off = np.linalg.norm(goal - p[ids], axis=1)
        lower = np.isin(ids, low)
        check(f"landmarks placed where the head has them ({what} mouth): no line moves (#101), nor the lower lip's "
              f"(#254)", off.max() < 1e-9 and lower.sum() == len(low),
              f"{len(ids)} vertices, up to {off[~lower].max() * 10:.1e} mm, the lower lip's {lower.sum()}/{len(low)} "
              f"up to {off[lower].max(initial=0.0) * 10:.1e} mm")
    # the head turned, scaled and moved, every landmark placed where it has them: its lines go with it exactly, the
    # details of the lines turned too, and the lower lip of a closed mouth as far off the upper as it was
    turn = np.array([[np.cos(0.4), -np.sin(0.4), 0], [np.sin(0.4), np.cos(0.4), 0], [0, 0, 1]])
    for what, f in (("scaled by 1.1 and moved", lambda q: 1.1 * q + [0.5, -2.0, 1.0]),
                    ("also turned 0.4 rad", lambda q: (1.1 * q + [0.5, -2.0, 1.0]) @ turn.T)):
        size = h.size(f(p))
        for mouth, placed in (("open", shown), ("closed", closed)):
            ids, goal = W.targets(h, p, {k: f(v[None])[0] for k, v in placed.items()}, lambda q: (q, None))
            off = np.linalg.norm(goal - f(p[ids]), axis=1)
            check(f"the head {what}, its mouth {mouth}: its lines go with it",
                  off.max() < 1e-9 * size and np.isin(low, ids).all(),
                  f"up to {off.max() / size:.1e} of the face")
    # a head whose own mouth is open, by 8 mm more than at rest or a little: a closed one on the source closes it, both
    # lips on one line
    for by, least in ((0.8, 0.7), (0.13, W.AT_REST * h.size(p))):
        agape = p.copy()
        agape[low, 1] -= by
        ids, goal = W.targets(h, agape, closed, lambda q: (q, None))
        shut = agape.copy()
        shut[ids] = goal
        check(f"the mouth of a head open by {by * 10:.1f} mm more goes shut on a source with a closed one",
              W.opening(h, agape, "line") > least and W.opening(h, shut, "line") < 0.02,
              f"{W.opening(h, agape, 'line') * 10:.2f} mm, then {W.opening(h, shut, 'line') * 10:.2f}")
    metres = copy.copy(d)                               # the same head in metres: the same joints at one place
    metres.descriptor = copy.copy(d.descriptor)
    metres.descriptor.translation_unit_id = 1
    metres.definition = copy.copy(d.definition)
    metres.definition.neutral_translations = np.asarray(d.definition.neutral_translations, np.float64) * 0.01
    metres.meshes = [None if m is None else copy.copy(m) for m in d.meshes]
    for m in (m for m in metres.meshes if m is not None):
        m.positions = np.asarray(m.positions, np.float64) * 0.01
    pairs = [X.shared_pivots(x, 0) for x in (d, metres)]
    check("in a DNA in metres, the same joints share a pivot, and are the teeth's", metres.descriptor.translation_unit
          == "m" and all((a == b).all() for a, b in zip(*pairs)) and len(pairs[0][0]) > 0
          and all((a[2] == b[2]).all() for a, b in zip(W.rigid(d, 0), W.rigid(metres, 0))),
          f"{len(pairs[0][0])} pairs in cm, {len(pairs[1][0])} in m")
    left = np.array([shown[k] for k in W.KEYS if k.endswith("_l")])
    right = np.array([shown[k[:-1] + "r"] for k in W.KEYS if k.endswith("_l")])
    check("the left ones face the right ones, at +X", (left[:, 0] > 0.05).all()
          and np.abs(left - right * [-1, 1, 1]).max() < 0.5, f"{np.abs(left - right * [-1, 1, 1]).max():.2f} cm")
    check("the seam is the neck's", len(h.seam) > 50 and p[h.seam, 1].max() < shown["chin"][1])
    check("the inside of the mouth, the nostrils and the lids' backs aren't outside", 2000 < (~h.outside).sum() < 6000
          and h.outside[list(h.vertex.values())].all(), int((~h.outside).sum()))
    gaps = W.closing(d, 0, h)
    check("eyes and mouth close on this head", set(gaps) == {"left eye", "right eye", "mouth"}
          and all(share < W.WIDE[k] for k, (_, share) in gaps.items()), {k: f"{v[1]:.2%}" for k, v in gaps.items()})
    less = copy.copy(d)
    less.definition = copy.copy(d.definition)
    less.definition.raw_control_names = [n.replace("eyeBlinkL", "blinkedL") for n in d.definition.raw_control_names]
    check("without a control to close the eyes, they are left out", set(W.closing(less, 0, h)) == {"mouth"})
    rest = W.posed(d, 0, {})
    check("posed at rest is the neutral", np.abs(rest - p).max() < 1e-3, f"{np.abs(rest - p).max():.1e}")
    fixed = np.array([not n.startswith("FACIAL_") for n in d.definition.joint_names])
    meshes, joints = W.followers(d, 0, h, p, p, fixed)
    check("a head that hasn't moved takes nothing with it", max(np.abs(v - d.meshes[k].positions).max()
                                                                for k, v in meshes.items()) < 1e-4
          and max(np.abs(v).max() for v in joints.values()) < 1e-6, f"{len(meshes)} meshes, {len(joints)} joints")
    names = {d.definition.joint_names[j] for j in joints}
    check("the eyes and the teeth are among what follows", {"FACIAL_L_Eye", "FACIAL_R_Eye", "FACIAL_L_EyelidUpperA",
                                                            "FACIAL_C_TeethUpper", "FACIAL_C_Tongue1"} <= names
          and not {"FACIAL_C_Jaw", "head"} & names)
    # the lower lip's turn sits on the jaw's hinge: it stays with the jaw however the mouth grows, not with the teeth,
    # which grow about the lips (#101)
    wide = p.copy()
    wide[:, 0] *= 1.1                                       # a mouth 10% wider: the teeth grow by 10% about the lips
    wide[:, 1] -= 0.3                                       # and 3 mm lower, the jaw with it
    hinge, jaw = (d.definition.joint_names.index(n) for n in ("FACIAL_C_LowerLipRotation", "FACIAL_C_Jaw"))
    _, joints = W.followers(d, 0, h, p, wide, fixed)
    moves = X.match_joints(d, 0, wide - p, fixed=fixed)
    check("the lower lip's turn isn't the teeth's: Match Joints moves it with the jaw, whose hinge it is",
          hinge not in joints and "FACIAL_C_TeethLower" in {d.definition.joint_names[j] for j in joints}
          and np.abs(moves[hinge] - moves[jaw]).max() < 1e-9 and np.abs(moves[jaw]).max() > 0.01,
          f"the jaw moved {np.round(moves[jaw], 3)}, the lower lip's turn {np.round(moves[hinge], 3)}")
    bad = copy.copy(d.meshes[0])
    bad.uvs = np.asarray(bad.uvs) * 0.5
    try:
        W.Head(bad)
        check("another UV layout is refused", False)
    except W.NotAHead as exc:
        check("another UV layout is refused", True, exc)
    moved = p * 1.1 + [0, 3.0, 0]
    meshes, joints = W.followers(d, 0, h, p, moved, fixed)
    k = d.definition.mesh_names.index("eyeLeft_lod0_mesh")
    check("a head scaled and moved: its eyeballs too", np.abs(meshes[k] - (d.meshes[k].positions * 1.1 + [0, 3, 0]))
          .max() < 1e-3, f"{np.abs(meshes[k] - (d.meshes[k].positions * 1.1 + [0, 3, 0])).max():.1e}")
    if len(dnas) > 1:
        e, q = dnas[1], np.asarray(dnas[1].meshes[0].positions, float)
        check("two heads get the same vertices", heads[1].vertex == h.vertex and all(
            (heads[1].lines[k] == h.lines[k]).all() for k in h.lines) and (heads[1].outside == h.outside).all())
        def closed(shape, follow):
            """How the eyes close (W.closing) on the first head given `shape`, the eyes following it or not."""
            given = copy.deepcopy(d)
            moves = X.match_joints(d, 0, shape - p, fixed=fixed)
            if follow:
                for j, v in W.followers(d, 0, h, p, shape, fixed)[1].items():
                    moves[j] = v
            given.meshes[0].positions = shape.astype(np.float32)
            X.apply_joint_moves(given, moves)
            return {k: v[1] for k, v in W.closing(given, 0, h).items() if k.endswith("eye")}

        # This head's eyes sit where its move takes them anyway: following shifts their pivots by about 2 mm, and the
        # gaps by a tenth of a millimetre either way, less than the measure tells apart. So here: no worse.
        got, without = closed(q, True), closed(q, False)
        check("the second head's shape: its eyes close with the eyes following, as well as without",
              all(got[k] < W.WIDE[k] and got[k] < without[k] + 0.001 for k in got),
              {k: f"{v:.2%} (without {without[k]:.2%})" for k, v in got.items()})
        # Scaled about the face, its eyes move off what the skin's joints do: following keeps them closing as before
        middle = p.mean(0)
        scaled = {f: [closed((q - middle) * f + middle, follow) for follow in (True, False)] for f in (0.9, 1.1)}
        check("and scaled by 0.9 or 1.1, with the eyes following they close as they did",
              all(abs(s[0][k] - got[k]) < 0.0015 for s in scaled.values() for k in got),
              {f: {k: f"{s[0][k]:.2%} (without {s[1][k]:.2%})" for k in got} for f, s in scaled.items()})
        check("but not without", all(abs(s[1][k] - without[k]) > 0.004 for s in scaled.values() for k in got))
        meshes = W.followers(d, 0, h, p, q, fixed)[0]
        k = d.definition.mesh_names.index("eyeLeft_lod0_mesh")
        off = np.linalg.norm(meshes[k] - e.meshes[k].positions, axis=1)
        check("and its eyeball is near the one it has", np.median(off) < 0.4, f"median {10 * np.median(off):.1f} mm")

print(f"\n{sum(results)}/{len(results)} wrap maths checks passed")
sys.exit(0 if all(results) else 1)
