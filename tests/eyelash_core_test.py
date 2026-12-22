"""Eyelash Maker maths (core/eyelash.py), in plain Python: no Blender, no Epic data. A made-up eye: an eyeball of
radius 12 at the origin, looking down -Y, with lid edges on an ellipse 2 units outside it.

python tests/eyelash_core_test.py
"""
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "addon"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _plainpath  # noqa: E402,F401  (mfb.core without Blender)
from mfb.core import eyelash as E  # noqa: E402

results = []


def check(label, cond, detail=""):
    results.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{' - ' + str(detail) if str(detail) else ''}")


RADIUS = 12.0


def edge(lid: str, k: int = 31) -> E.Lid:
    """An edge from the inner corner (-X) to the outer one (+X), over (up) or under (low) the eye's opening."""
    a = np.linspace(np.pi, 0.0, k) if lid == "up" else np.linspace(np.pi, 2 * np.pi, k)
    raw = np.stack([12.0 * np.cos(a), np.full(k, -10.0), 5.0 * np.sin(a)], axis=1)
    pts = (RADIUS + 2.0) * raw / np.linalg.norm(raw, axis=1, keepdims=True)
    uvs = np.stack([np.linspace(0.6, 0.7, k), np.full(k, 0.62 if lid == "up" else 0.61)], axis=1)
    opening = np.array([0.0, -(RADIUS + 2.0) * 0.95, 0.0])
    return E.Lid("l", lid, pts, uvs, np.zeros(3), RADIUS, opening)


def strands(lashes):
    k = int(lashes.sizes[0])
    return lashes.points.reshape(-1, k, 3)


def arc(s):
    return np.linalg.norm(np.diff(s, axis=1), axis=2).sum(1)


LIDS = [edge("up"), edge("low")]
PLAIN = E.Settings(upper=E.LidLashes(60, 9.0, 40.0, -10.0), lower=E.LidLashes(30, 5.0, 20.0, -15.0), spread=0.0,
                   random=0.0, width=0.1, points=8)

# --- the curve from the inner corner to the outer one
t = np.linspace(0, 1, 101)
p = E.profile(t, 0.4, 0.8, 0.7)
check("the curve: Inner at the inner corner, 1 at the peak, Outer at the outer corner",
      abs(p[0] - 0.4) < 1e-9 and abs(E.profile(0.7, 0.4, 0.8, 0.7) - 1) < 1e-9 and abs(p[-1] - 0.8) < 1e-9)
check("the curve rises to the peak, then falls", np.all(np.diff(p[:71]) >= -1e-12) and np.all(np.diff(p[70:]) <= 1e-12))
check("the curve is never above its peak", p.max() <= 1.0 + 1e-12)

rng = np.random.default_rng(0)
sp = E.spacing(200, PLAIN, rng)
check("spacing: as many as asked, in order, between START and END", len(sp) == 200 and np.all(np.diff(sp) >= 0)
      and sp.min() >= E.START and sp.max() <= E.END)
near_inner = ((sp > E.START) & (sp < E.START + 0.1)).sum()
near_peak = ((sp > 0.65) & (sp < 0.75)).sum()
check("closer together near the peak than at the inner end", near_peak > 1.5 * near_inner, f"{near_inner} / {near_peak}")
check("no lash for a count of 0", len(E.spacing(0, PLAIN, rng)) == 0)

# --- along the edge
lid = LIDS[0]
pt, uv, tan = E.on_edge(lid, np.array([0.0, 0.5, 1.0]))
check("on the edge: its ends at 0 and 1, UVs along", np.allclose(pt[0], lid.points[0]) and np.allclose(pt[2], lid.points[-1])
      and np.allclose(uv[0], lid.uvs[0]) and np.allclose(uv[2], lid.uvs[-1]))
check("the tangent points toward the outer corner", tan[1][0] > 0.9, tan[1])

# --- growing
L = E.make(LIDS, PLAIN, 1.0)
s = strands(L)
check("one strand per lash, `points` each", L.count == 90 and np.all(L.sizes == 8) and len(L.points) == 90 * 8
      and len(L.radius) == 90 * 8 and L.uvs.shape == (90, 2))
check("the lid of each lash", np.array_equal(L.lid, np.repeat([0, 1], [60, 30])))


def off_edge(points, lid):
    a, b = lid.points[:-1], lid.points[1:]
    ab = b - a
    tt = np.clip(((points[:, None] - a) * ab).sum(-1) / (ab ** 2).sum(-1), 0, 1)
    return np.linalg.norm(points[:, None] - a - tt[..., None] * ab, axis=-1).min(1)


check("roots on the edge they grow from", off_edge(s[:60, 0], LIDS[0]).max() < 1e-9
      and off_edge(s[60:, 0], LIDS[1]).max() < 1e-9)
check("root UVs within their edge's", np.all((L.uvs[:, 0] >= 0.6) & (L.uvs[:, 0] <= 0.7)))
tt = E.spacing(60, PLAIN, np.random.default_rng(0))
want = 9.0 * E.profile(tt, PLAIN.inner, PLAIN.outer, PLAIN.peak)
check("without Random, each lash as long as the curve says", np.allclose(arc(s[:60]), want, rtol=1e-9),
      f"{arc(s[:60]).min():.2f}..{arc(s[:60]).max():.2f}")
check("upper lashes longer than lower ones", arc(s[:60]).mean() > arc(s[60:]).mean() * 1.5)
out = s[:, -1] - s[:, 0]
check("lashes point out of the eye (-Y)", np.all(out[:, 1] < 0))
check("upper lashes curl up, lower ones down", np.all(s[:60, -1, 2] > s[:60, 0, 2]) and np.all(s[60:, -1, 2] < s[60:, 0, 2]))
gap = E.clearance(L, LIDS)
check("no lash goes into the eyeball", gap.min() > 0, f"closest {gap.min():.2f}")
check("the closest point of a lash is its root here", np.allclose(gap, np.linalg.norm(s[:, 0], axis=1) - RADIUS))

bad = E.make(LIDS, E.Settings(upper=E.LidLashes(20, 9.0, 0.0, -170.0), lower=E.LidLashes(0, 5.0, 0.0, 0.0),
                              random=0.0), 1.0)
check("a lash tilted into the eye is caught", (E.clearance(bad, LIDS) < 0).all())
check("clearance of posed points: the lashes drawn in to half their distance", np.allclose(
    E.clearance(L, LIDS, L.points * 0.5), 0.5 * (gap + RADIUS) - RADIUS))

straight = strands(E.make(LIDS, E.Settings(upper=E.LidLashes(10, 9.0, 0.0, 0.0), lower=E.LidLashes(0, 1, 0, 0),
                                           random=0.0), 1.0))
d = np.diff(straight, axis=1)
d /= np.linalg.norm(d, axis=2, keepdims=True)
check("Curl 0: straight lashes", np.allclose(d, d[:, :1], atol=1e-9))
curled = strands(E.make(LIDS, E.Settings(upper=E.LidLashes(10, 9.0, 90.0, 0.0), lower=E.LidLashes(0, 1, 0, 0),
                                         random=0.0, inner=1.0, outer=1.0), 1.0))
dd = np.diff(curled, axis=1)
turn = np.degrees(np.arccos(np.clip((dd[:, 0] * dd[:, -1]).sum(1) / np.linalg.norm(dd[:, 0], axis=1)
                                    / np.linalg.norm(dd[:, -1], axis=1), -1, 1)))
check("Curl 90 with a flat curve: each lash turns by 90 degrees from root to tip", np.allclose(turn, 90.0, atol=1e-6),
      f"{turn.min():.1f}..{turn.max():.1f}")

fanned = strands(E.make(LIDS, E.Settings(upper=E.LidLashes(40, 9.0, 0.0, 0.0), lower=E.LidLashes(0, 1, 0, 0),
                                         spread=1.0, random=0.0), 1.0))
flat = strands(E.make(LIDS, E.Settings(upper=E.LidLashes(40, 9.0, 0.0, 0.0), lower=E.LidLashes(0, 1, 0, 0),
                                       spread=0.0, random=0.0), 1.0))
along = E.on_edge(LIDS[0], E.spacing(40, PLAIN, np.random.default_rng(0)))[2]      # the edge's way at each root
lean = ((fanned[:, -1] - flat[:, -1]) * along).sum(1)
check("Spread: the inner lashes lean toward the inner corner, the outer ones toward the outer", lean[0] < 0 < lean[-1],
      f"{lean[0]:.2f}, {lean[-1]:.2f}")

r = L.radius.reshape(-1, 8)
check("width: Width at the root, a quarter at the tip", np.allclose(r[:, 0], 0.05) and np.allclose(r[:, -1], 0.05 * E.TIP_SHARE))
check("millimetres in the head's units", np.allclose(arc(strands(E.make(LIDS, PLAIN, 0.001))), arc(s) * 0.001))

wild = E.Settings(upper=PLAIN.upper, lower=PLAIN.lower, random=0.8, seed=4)
a, b = E.make(LIDS, wild, 1.0), E.make(LIDS, wild, 1.0)
c = E.make(LIDS, E.Settings(upper=PLAIN.upper, lower=PLAIN.lower, random=0.8, seed=5), 1.0)
check("the same seed gives the same lashes, another seed others", np.array_equal(a.points, b.points)
      and not np.array_equal(a.points, c.points))
check("Random varies the lengths", arc(strands(a))[:60].std() > arc(s)[:60].std())
check("with Random, still no lash in the eyeball", E.clearance(a, LIDS).min() > 0)
empty = E.make(LIDS, E.Settings(upper=E.LidLashes(0, 9, 0, 0), lower=E.LidLashes(0, 5, 0, 0)), 1.0)
check("no lashes at all: empty, not an error", empty.count == 0 and len(empty.points) == 0
      and len(E.clearance(empty, LIDS)) == 0)

# --- styles
check("three styles, as the issue names them", set(E.STYLES) == {"NATURAL", "LONG", "SPARSE_LOWER"})
check("Long: longer and more curled upper lashes than Natural", E.STYLES["LONG"].upper.length
      > E.STYLES["NATURAL"].upper.length and E.STYLES["LONG"].upper.curl > E.STYLES["NATURAL"].upper.curl)
check("Sparse Lower: fewer lower lashes than Natural", E.STYLES["SPARSE_LOWER"].lower.count
      < E.STYLES["NATURAL"].lower.count / 2)
mine = E.Settings(seed=9, width=0.2, points=12)
styled = E.with_style(mine, "LONG")
check("a style sets its values and keeps the seed, width and points", styled.upper == E.STYLES["LONG"].upper
      and styled.seed == 9 and styled.width == 0.2 and styled.points == 12 and styled.upper is not E.STYLES["LONG"].upper)
for name, st in E.STYLES.items():
    g = E.clearance(E.make(LIDS, st, 1.0), LIDS)
    check(f"style {name}: no lash in the eyeball", g.min() > 0, f"closest {g.min():.2f}")

# --- eyeballs and the head
ball = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], float) * 3 + [5, 0, 0]
centre, radius = E.eyeball(ball)
check("eyeball: centre and radius of its points", np.allclose(centre, [5, 0, 0]) and abs(radius - 3) < 1e-12)
check("which eye: the nearest eyeball", E.which_eye(np.array([[4.0, 0, 0], [6, 0, 0]]),
                                                    [(np.array([-5.0, 0, 0]), 3), (centre, 3)]) == 1)
pts = np.arange(30, dtype=float).reshape(10, 3)
head = NS(loops={"lid_l": np.array([0, 1, 2, 3]), "lid_r": np.array([5, 6, 7, 8])},
          lines={"lid_up_l": np.array([0, 1, 2]), "lid_low_l": np.array([0, 3, 2]),
                 "lid_up_r": np.array([5, 6, 7]), "lid_low_r": np.array([5, 8, 7])},
          uv=np.arange(20, dtype=float).reshape(10, 2))
lids = E.lids_from_head(head, pts, {"l": (np.ones(3), 1.0), "r": (np.zeros(3), 2.0)})
check("lids from the head: upper and lower of each eye, their points, UVs, eyeball and opening",
      [(x.side, x.lid) for x in lids] == [("l", "up"), ("l", "low"), ("r", "up"), ("r", "low")]
      and np.array_equal(lids[1].points, pts[[0, 3, 2]]) and np.array_equal(lids[3].uvs, head.uv[[5, 8, 7]])
      and lids[2].eye_radius == 2.0 and np.allclose(lids[0].opening, pts[[0, 1, 2, 3]].mean(0)))

print(f"{sum(results)} passed, {len(results) - sum(results)} failed")
sys.exit(0 if all(results) else 1)
