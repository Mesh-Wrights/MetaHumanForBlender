"""Plain-Python test of core/transfer.py (#92): an expression's movement carried from one face to another.

    python tests/transfer_core_test.py [<template.dna>]

Without a DNA it runs on a bumpy grid of quads. With the expression editor's template.dna it also runs on the
MetaHuman head: jawOpen and a smile carried onto a turned, larger and a wider copy of the face.
"""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "addon"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _plainpath  # noqa: E402,F401  (mfb.dna / mfb.core without Blender)
from mfb.core import transfer as TR  # noqa: E402

results = []


def check(label, cond, detail=""):
    results.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{(' - ' + str(detail)) if detail != '' else ''}")


def turn(axis, degrees):
    a = np.asarray(axis, np.float64) / np.linalg.norm(axis)
    t = np.radians(degrees)
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(t) * k + (1 - np.cos(t)) * k @ k


def gap(a, b):
    return float(np.abs(np.asarray(a) - np.asarray(b)).max())


def run(name, surface, source, move, wide, flips=0):
    """The checks every face gets: `wide` is the source made wider (x times 1.25), not a similar copy, onto which the
    transfer may turn up to `flips` triangles inside out that the source's movement doesn't."""
    R, k, at = turn((1, 2, 3), 40), 1.7, np.array([0.3, -2.0, 5.0])
    target = source @ R.T * k + at
    scale = 1.0 / np.abs(move).max()

    out = TR.transfer(surface, source, move, source)
    check(f"{name}: onto the same face, the movement is copied as it is", gap(out, move) * scale < 1e-9,
          gap(out, move) * scale)
    out = TR.transfer(surface, source, move, target)
    want = move @ R.T * k
    check(f"{name}: onto a turned face 1.7 times larger, the movement turns and grows with it",
          gap(out, want) * scale < 1e-9, gap(out, want) * scale)
    out = TR.transfer(surface, source, move, target, TR.TURN, unit=2.0)
    check(f"{name}: Turn Only turns it, at its own size (in the target's units)",
          gap(out, move @ R.T * 2.0) * scale < 1e-9)
    out = TR.transfer(surface, source, move, target, TR.SCALE)
    check(f"{name}: Scale Only scales it, in its own direction", gap(out, move * k) * scale < 1e-9)
    out = TR.transfer(surface, source, move, target, TR.AS_IS, unit=10.0)
    check(f"{name}: As Is copies it, in the target's units", gap(out, move * 10.0) * scale < 1e-12)
    out = TR.transfer(surface, source, move, target, strength=0.5)
    check(f"{name}: Strength 0.5 gives half of it", gap(out, want * 0.5) * scale < 1e-9)
    check(f"{name}: the size ratio of the turned face", abs(TR.size_ratio(source, target) - k) < 1e-9,
          TR.size_ratio(source, target))

    out = TR.transfer(surface, source, move, wide)
    moved = np.linalg.norm(move, axis=1) > 1e-6 / scale
    ratio = np.linalg.norm(out, axis=1)[moved] / np.linalg.norm(move, axis=1)[moved]
    check(f"{name}: onto a wider face, the movement grows by no more than the face widens (1 to 1.25)",
          moved.any() and ratio.min() > 0.97 and ratio.max() < 1.28 and np.median(ratio) > 1.01,
          f"{ratio.min():.3f} to {ratio.max():.3f}, median {np.median(ratio):.3f}")
    n = TR.made_inside_out(surface, source, source + move, wide, wide + out)
    check(f"{name}: the transfer turns no more than {flips} triangles inside out the source's movement doesn't",
          n <= flips, n)
    fold = move.copy()
    fold[moved] *= -40.0
    check(f"{name}: a movement pushed through the skin is found inside out",
          TR.made_inside_out(surface, source, source + move, source, source + fold) > 0)


# --------------------------------------------------------------------------- a bumpy grid

n = 12
u, v = np.meshgrid(np.linspace(-1, 1, n), np.linspace(-1, 1, n))
grid = np.stack([u.ravel(), v.ravel(), 0.3 * np.sin(2 * u.ravel()) * np.cos(3 * v.ravel())], axis=1)
quads = [np.array([i * n + j, i * n + j + 1, (i + 1) * n + j + 1, (i + 1) * n + j])
         for i in range(n - 1) for j in range(n - 1)]
surface = TR.Surface(quads, len(grid))
check("grid: two triangles a quad, every edge once", len(surface.tris) == 2 * len(quads)
      and len(surface.edges) == 2 * n * (n - 1))
R = turn((0, 1, 1), 25)
maps = surface.gradients(grid, grid * [1.25, 1, 1] @ R.T)
check("grid: the skin's map onto a turned, wider grid is that turn and stretch, and its turn alone is the turn",
      np.allclose(maps[:, :, 0], R[:, 0] * 1.25, atol=0.03) and np.allclose(TR.turns(maps), R, atol=0.03)
      and np.allclose(np.linalg.det(TR.turns(maps)), 1.0))
lump = np.exp(-((grid[:, 0] - 0.2) ** 2 + (grid[:, 1] + 0.1) ** 2) * 6)[:, None] * np.array([0.05, 0.1, 0.2])
run("grid", surface, grid, lump, grid * [1.25, 1, 1])

odd = TR.Surface(quads + [np.array([n * n])], n * n + 1)
lone = np.vstack([grid, [0, 0, 0]])
check("a vertex in no face gets the face's overall size ratio",
      np.allclose(odd.gradients(lone, lone * 2, 0)[-1], np.eye(3) * 2)
      and abs(TR.scale_ratio(odd, lone, lone * 2)[-1] - 2) < 1e-9)
try:
    TR.transfer(surface, grid, lump, grid, "SIDEWAYS")
    check("an unknown Fit is refused", False)
except ValueError:
    check("an unknown Fit is refused", True)

col = {0: np.array([1, 2, 3, 10, 20, 30, 0.1, 0.2, 0.3]), 5: np.ones(9), 7: np.ones(9)}
out = TR.joint_column(col, {0: 4, 5: 6}, 2.0, np.pi / 180)
check("joint deltas: each joint by name, translations scaled, rotations to the target's unit, scale kept",
      sorted(out) == [4, 6] and np.allclose(out[4], [2, 4, 6, *np.radians([10, 20, 30]), 0.1, 0.2, 0.3])
      and out[4].dtype == np.float32)

# --------------------------------------------------------------------------- the MetaHuman head

if len(sys.argv) > 1:
    from mfb.core import expression as X  # noqa: E402
    from mfb.core.riglogic import RigLogic  # noqa: E402
    from mfb.core.wrap import posed  # noqa: E402
    from mfb.dna.reader import read_dna  # noqa: E402

    dna = read_dna(sys.argv[1])
    m = dna.meshes[0]
    surface = TR.Surface(TR.faces_as_positions(m.faces, m.layout_positions), len(m.positions))
    logic = RigLogic(dna)
    neutral = posed(dna, 0, {}, logic)
    wide = neutral * [1.25, 1, 1]
    for expr in ("jawOpen", "mouthCornerPullL"):
        move = posed(dna, 0, {f"CTRL_expressions.{expr}": 1.0}, logic) - neutral
        run(f"head, {expr}", surface, neutral, move, wide, flips=5)
    t0 = time.perf_counter()
    for _ in range(10):
        TR.transfer(surface, neutral, move, wide)
    each = (time.perf_counter() - t0) / 10
    check("head: one expression carried over in under 0.5 s", each < 0.5, f"{each * 1000:.0f} ms")
    g = X.expression_graph(dna)
    check("head: the template has the expressions the test uses",
          {"jawOpen", "mouthCornerPullL"} <= {e.name for e in g.values()})

print(f"\n{sum(results)}/{len(results)} passed")
sys.exit(0 if all(results) else 1)
