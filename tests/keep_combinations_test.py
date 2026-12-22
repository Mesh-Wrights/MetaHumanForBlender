"""Keep Combinations on control vectors: python tests/keep_combinations_test.py <head.dna>

An edit of mouthCornerPullL (+1 at one vertex) goes into its shape, and Keep Combinations into its correctives
(core/expression.propagate), as Apply Sculpt does. RigLogic then evaluates the head on raw control vectors, and the
change left at that vertex is checked against what keep_left / keep_overlaps say:
- each corrective's own pose keeps the face as before, a two-way corrective at half weight takes back half;
- a pose where two compensated correctives fire with no corrective for both (mouthCornerPullL, mouthCornerPullR and
  jawOpen) takes the edit back twice, and keep_overlaps lists it; a three-way corrective that exists keeps its pose;
- every pose keep_overlaps lists shows, in RigLogic, the multiple it gives; at strength 0.5 and with a lock too.
"""
import copy
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "addon"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _plainpath  # noqa: E402,F401  (mfb.dna / mfb.core without Blender)
from mfb.core import dna_edit as E, expression as X  # noqa: E402
from mfb.core.riglogic import RigLogic  # noqa: E402
from mfb.dna.reader import read_dna  # noqa: E402

results = []


def check(label, cond, detail=""):
    results.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{' - ' + detail if detail else ''}")


source = read_dna(sys.argv[1], meshes={0})
graph = X.expression_graph(source)
raw_count = len(source.definition.raw_control_names)
by_name = {e.name: c for c, e in graph.items()}
L, R, J, S = (by_name[n] for n in ("mouthCornerPullL", "mouthCornerPullR", "jawOpen", "mouthStretchL"))
names = source.definition.raw_control_names
V = 0                                          # the vertex the edit moves


def edited(strength=1.0, locked=None):
    """(the DNA with the edit applied and propagated, the channels it changed: {channel: change at V})"""
    dna = copy.deepcopy(source)
    delta = np.zeros((len(dna.meshes[0].positions), 3), np.float32)
    delta[V, 1] = 1.0
    before = {}
    for c in [L, *X.keep_shares(graph, L, strength, locked)]:
        for ch in X.channels_for(dna, c):
            before[ch] = X.target_delta(dna, 0, ch)[V, 1]
    ch = X.ensure_channel(dna, L, graph[L].name)
    before.setdefault(ch, X.target_delta(dna, 0, ch)[V, 1])
    X.set_target_delta(dna, 0, ch, X.target_delta(dna, 0, ch) + delta)
    changed = X.propagate(dna, graph, L, 0, delta, mode="KEEP", strength=strength, locked=locked)
    moved = {}
    for c in [L, *changed]:
        for k in X.channels_for(dna, c):
            moved[k] = float(X.target_delta(dna, 0, k)[V, 1] - before.get(k, 0.0))
    return dna, moved


def left(rl, moved, controls: dict[int, float]) -> float:
    """The change at V RigLogic shows with these raw controls."""
    raw = np.zeros(raw_count, np.float32)
    for c, v in controls.items():
        raw[c] = v
    w = rl.evaluate_raw(raw).blend_shapes
    return float(sum(w[k] * d for k, d in moved.items()))


dna, moved = edited()
rl = RigLogic(dna)
shares = X.keep_shares(graph, L)
check("mouthCornerPullL feeds the correctives the issue counts", len(shares) > 10, f"{len(shares)} correctives")
rows = [("mouthCornerPullL alone", {L: 1}, 1.0),
        ("jawOpen = 0.5: half the edit taken back", {L: 1, J: 0.5}, 0.5),
        ("jawOpen and mouthStretchL: kept by their three-way corrective", {L: 1, J: 1, S: 1}, 0.0),
        ("jawOpen and mouthCornerPullR: taken back twice, no corrective for all three", {L: 1, J: 1, R: 1}, -1.0)]
for label, controls, want in rows:
    got = left(rl, moved, controls)
    check(f"RigLogic: {label}", abs(got - want) < 1e-4, f"{got:+.4f}, expected {want:+.1f}")
    if all(v == 1 for v in controls.values()):
        got = X.keep_left(graph, shares, controls)
        check(f"keep_left agrees: {label}", abs(got - want) < 1e-6, f"{got:+.2f}")

triple = next((c for c in shares if len(X.pose_set(graph, c)) == 3
               and X.raw_inputs(graph, c, raw_count) is not None), None)
check("a three-way corrective with mouthCornerPullL exists", triple is not None,
      graph[triple].name if triple is not None else "")
if triple is not None:
    got = left(rl, moved, {c: 1 for c in X.pose_set(graph, triple)})
    check("RigLogic: that three-way corrective's own pose is kept", abs(got) < 1e-4, f"{got:+.4f}")
own = [c for c in shares if X.raw_inputs(graph, c, raw_count) is not None]
worst = max(abs(left(rl, moved, {c: 1 for c in X.pose_set(graph, k)})) for k in own)
check("RigLogic: every corrective's own pose is kept", worst < 1e-4, f"{len(own)} poses, worst {worst:.2e}")

t = time.perf_counter()
over = X.keep_overlaps(graph, L, raw_count)
took = time.perf_counter() - t
listed = dict(over)
lrj = frozenset((L, R, J))
check("keep_overlaps lists mouthCornerPullL+mouthCornerPullR+jawOpen at -1", abs(listed.get(lrj, 0) + 1) < 1e-6,
      f"{len(over)} poses, in {took:.2f} s; first: {X.pose_name(graph, over[0][0])} {over[0][1]:+.2f}" if over else "")
check("keep_overlaps leaves out the poses a corrective has (Keep keeps them)", not any(
    p == X.pose_set(graph, c) for p in listed for c, e in graph.items() if e.is_psd))
moving = [c for c in shares if abs(shares[c]) >= 1e-9 and X.raw_inputs(graph, c, raw_count) is not None]
unions = {X.pose_set(graph, a) | X.pose_set(graph, b) for i, a in enumerate(moving) for b in moving[i + 1:]}
check("unlocked, keep_overlaps only lists unions of two correctives it changes", set(listed) <= unions,
      f"{len(set(listed) - unions)} others")
quarter = left(rl, moved, {L: 1, J: 0.25, R: 0.25})
check("at quarter weight the yawn shows the edit again, not a quarter of -1 (as the docs say)",
      abs(quarter - 0.5) < 1e-4, f"{quarter:+.4f}")
bad = [(p, m, g) for p, m in over if abs((g := left(rl, moved, {c: 1 for c in p})) - m) > 1e-4]
check("RigLogic shows, in every pose keep_overlaps lists, the multiple it gives", not bad,
      f"{len(over)} poses" + (f"; e.g. {X.pose_name(graph, bad[0][0])}: {bad[0][1]:+.2f} listed, "
                               f"{bad[0][2]:+.4f} shown" if bad else ""))
check("keep_overlaps is quick enough for the panel", took < 2.0, f"{took:.2f} s")

dna_h, moved_h = edited(strength=0.5)
rl_h = RigLogic(dna_h)
half = dict(X.keep_overlaps(graph, L, raw_count, strength=0.5))
check("strength 0.5: a corrective's own pose keeps half the edit, the -1 pose none, so it isn't listed",
      abs(left(rl_h, moved_h, {L: 1, J: 1}) - 0.5) < 1e-4 and abs(left(rl_h, moved_h, {L: 1, J: 1, R: 1})) < 1e-4
      and lrj not in half, f"{len(half)} poses listed")
bad = [p for p, m in half.items() if abs(left(rl_h, moved_h, {c: 1 for c in p}) - m) > 1e-4]
check("strength 0.5: RigLogic agrees with every pose listed", not bad, f"{len(half)} poses")

dna_6, moved_6 = edited(strength=0.6)
six = dict(X.keep_overlaps(graph, L, raw_count, strength=0.6))
got = left(RigLogic(dna_6), moved_6, {L: 1, J: 1, R: 1})
check("strength 0.6: the yawn takes the edit back (-0.2), and is listed for it although 0.2 < 0.4",
      abs(got + 0.2) < 1e-4 and abs(six.get(lrj, 0) + 0.2) < 1e-6, f"{got:+.4f}, listed {six.get(lrj)}")

dna_t, moved_t = edited(locked={triple})
got = left(RigLogic(dna_t), moved_t, {c: 1 for c in X.pose_set(graph, triple)})
listed_t = dict(X.keep_overlaps(graph, L, raw_count, locked={triple}))
check("with the three-way corrective locked, its own pose is taken back twice, and listed",
      abs(got + 1) < 1e-4 and abs(listed_t.get(X.pose_set(graph, triple), 0) + 1) < 1e-6,
      f"{got:+.4f}, listed {listed_t.get(X.pose_set(graph, triple))}")
none = X.keep_overlaps(graph, L, raw_count, locked=set(shares))
check("with every corrective locked, Keep changes nothing and lists nothing", none == [], f"{len(none)} listed")

lj = next(c for c in shares if X.pose_set(graph, c) == frozenset((L, J)))
dna_l, moved_l = edited(locked={lj})
rl_l = RigLogic(dna_l)
locked_over = X.keep_overlaps(graph, L, raw_count, locked={lj})
bad = [p for p, m in locked_over if abs(left(rl_l, moved_l, {c: 1 for c in p}) - m) > 1e-4]
check("with mouthCornerPullL+jawOpen locked: RigLogic agrees with every pose listed", not bad,
      f"{len(locked_over)} poses")

check("propagate changes the correctives keep_shares gives, by their share",
      set(X.propagate(copy.deepcopy(source), graph, L, 0, np.ones((len(source.meshes[0].positions), 3), np.float32)))
      == {c for c, v in shares.items() if abs(v) >= 1e-9})

# an edit that changes the joints too (Expression Transfer with Copy Joints): the correctives take that back as well
dna_j = copy.deepcopy(source)
old = E.joint_column(dna_j, L)
E.set_joint_column(dna_j, L, {j: v * 1.5 for j, v in old.items()})
delta = X.joint_change(old, E.joint_column(dna_j, L))
none = np.zeros((len(source.meshes[0].positions), 3), np.float32)
one = copy.deepcopy(dna_j)
t = time.perf_counter()
X.propagate(dna_j, graph, L, 0, none, joint_delta=delta)
took = time.perf_counter() - t


def joints(rl, pose):
    raw = np.zeros(raw_count, np.float32)
    raw[list(pose)] = 1.0
    return rl.evaluate_raw(raw).joint_deltas


rl_0, rl_j = RigLogic(source), RigLogic(dna_j)
worst = max(float(np.abs(joints(rl_0, X.pose_set(graph, k)) - joints(rl_j, X.pose_set(graph, k))).max()) for k in own)
check("a change of the joints: in every corrective's own pose they move as before", worst < 1e-3
      and np.abs(joints(rl_0, {L}) - joints(rl_j, {L})).max() > 0.1,
      f"{len(delta)} joints, worst {worst:.1e}, {took:.1f} s")
k = own[0]
column = E.joint_column(one, k)
for j, v in delta.items():
    column[j] = column.get(j, np.zeros(9, np.float32)) + np.float32(shares[k]) * v
E.set_joint_column(one, k, column)
both = E.joint_column(one, k), E.joint_column(dna_j, k)
check("... the same as setting each corrective's joints one by one", all(np.allclose(
    both[0].get(j, 0), both[1].get(j, 0), atol=2e-6) for j in set(both[0]) | set(both[1])))
rows = {int(a) for g in dna_j.behavior.joint_groups for a in g.output_indices}
still = next(a for a in range(len(source.definition.joint_names) * 9) if a not in rows)
v = np.zeros(9, np.float32)
v[still % 9] = 2.0
X.add_joint_columns(dna_j, {still // 9: v}, {k: 0.5})
check("... and a joint attribute nothing moved yet gets a row", E.joint_column(dna_j, k)[still // 9][still % 9] == 1.0)

print(f"\n{sum(results)}/{len(results)} checks passed")
