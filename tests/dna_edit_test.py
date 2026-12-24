"""Tests for core/dna_edit.py on a body DNA: python tests/dna_edit_test.py <SKM_Body.dna>"""
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "addon"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _plainpath  # noqa: E402,F401  (mfb.dna / mfb.core without Blender)
from mfb.core import dna_edit as E  # noqa: E402
from mfb.core.riglogic import RigLogic  # noqa: E402
from mfb.dna import reader as R  # noqa: E402
from mfb.dna.reader import read_dna  # noqa: E402
from mfb.dna.writer import write_dna  # noqa: E402

ok = True


def check(label, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{' - ' + detail if detail else ''}")


def deltas_at_pose(dna, pose_name):
    """Joint deltas with every solver's drivers at the target of `pose_name`."""
    rl = RigLogic(dna, 0)
    names = [j for j, _ in rl.quat_inputs]
    quats = np.tile(np.float32([0, 0, 0, 1]), (len(names), 1))
    for si, s in enumerate(dna.rbf.solvers):
        pnames = [dna.rbf.poses[p].name for p in s.pose_indices]
        if pose_name in pnames:
            t = E.solver_targets(dna, si)[pnames.index(pose_name)]
            for qi in range(len(t) // 4):
                joint = dna.definition.raw_control_names[s.raw_control_indices[qi * 4]].rpartition(".")[0]
                quats[names.index(joint)] = t[qi * 4:qi * 4 + 4]
    return rl.evaluate_raw(np.zeros(rl.raw_count, np.float32), quats).joint_deltas


dna = read_dna(sys.argv[1])
names = dna.definition.joint_names
check("original validates", not [m for m in E.validate_riglogic(dna) if m.level == "ERROR"])
before = deltas_at_pose(dna, "upperarm_l_out_85")

# 1. remove an unrelated pose: other poses must give identical results (index remap)
victim = [p.name for p in dna.rbf.poses].index("calf_l_back_120")
n_poses = len(dna.rbf.poses)
E.remove_pose(dna, victim)
after = deltas_at_pose(dna, "upperarm_l_out_85")
check("removing a pose keeps other poses intact", np.allclose(before, after, atol=1e-5),
      f"{n_poses} -> {len(dna.rbf.poses)} poses, max diff {np.abs(before - after).max():.2e}")

# 2. new solver on lowerarm_l with a pose that pushes a joint
si = E.add_solver(dna, "lowerarm_l_test_UERBFSolver", ["lowerarm_l"], radius=30.0)
target = np.float32([0.0, 0.0, 0.5, 0.8660254])           # 60 deg about Z
j = names.index("lowerarm_correctiveRoot_l") if "lowerarm_correctiveRoot_l" in names else names.index("lowerarm_twist_01_l")
delta = np.zeros(9, np.float32); delta[0:3] = (0.0, 1.5, 0.0)   # 1.5 cm up the Y axis
pi = E.add_pose(dna, si, "lowerarm_l_test_bend_60", target, {j: delta})
res = deltas_at_pose(dna, "lowerarm_l_test_bend_60")
check("new solver + pose drives its joint", np.allclose(res[j, 0:3], delta[0:3], atol=1e-3),
      f"{names[j]} moved {np.round(res[j, 0:3], 3)} cm")
check("edited DNA validates", not [m for m in E.validate_riglogic(dna) if m.level == "ERROR"],
      "; ".join(m.text for m in E.validate_riglogic(dna) if m.level != "INFO")[:200])

# 3. rename (find/replace), twist setup, write/read round trip
n = E.find_replace(dna, r"_test_", "_t_", regex=True)
check("find and replace renames solver and its poses", n == 3, f"{n} names changed (solver, default pose, bend pose)")
E.add_twist_setup(dna, "upperarm_l", ["upperarm_twist_01_l", "upperarm_twist_02_l"], axis=0)
with tempfile.TemporaryDirectory() as tmp:
    p = write_dna(dna, Path(tmp) / "edited.dna")
    back = read_dna(p)
    res2 = deltas_at_pose(back, "lowerarm_l_t_bend_60")
    check("edits survive write + read", np.allclose(res2[j, 0:3], delta[0:3], atol=1e-3)
          and len(back.rbf.poses) == len(dna.rbf.poses) and len(back.twist_swing.twists) == len(dna.twist_swing.twists))
    ref = read_dna(sys.argv[1])
    msgs = E.validate_against_reference(back, ref)
    check("MetaHuman Creator check passes (same joints/meshes)", not [m for m in msgs if m.level == "ERROR"],
          "; ".join(m.text for m in msgs)[:160])

# 4. remove the solver again: back to the original pose set
E.remove_solver(dna, E.solver_index(dna, "lowerarm_l_t_UERBFSolver"))
check("remove solver", "lowerarm_l_t_bend_60" not in [p.name for p in dna.rbf.poses]
      and np.allclose(deltas_at_pose(dna, "upperarm_l_out_85"), before, atol=1e-5))

# 4b. a pose several solvers use stays with the others when one of them, or its pose, is removed
dna = read_dna(sys.argv[1])
E.ensure_rbf_layers(dna)


def uses(dna):
    """{solver: (its poses by name, their targets)}"""
    return {s.name: ([dna.rbf.poses[p].name for p in s.pose_indices], E.solver_targets(dna, i).copy())
            for i, s in enumerate(dna.rbf.solvers)}


users = [E.pose_solvers(dna, i) for i in range(len(dna.rbf.poses))]
shared = max(range(len(users)), key=lambda i: len(users[i]))
check("the body has a pose that solvers share", len(users[shared]) > 1, f"{dna.rbf.poses[shared].name}: {len(users[shared])}")
gone, all_uses, count = dna.rbf.solvers[users[shared][0]].name, uses(dna), len(dna.rbf.poses)
own = [p for p, u in enumerate(users) if u == [users[shared][0]]]
E.remove_solver(dna, users[shared][0])
now = uses(dna)
check("removing a solver leaves the poses and targets of the others", gone not in now and len(now) == len(all_uses) - 1
      and all(now[n][0] == all_uses[n][0] and np.array_equal(now[n][1], all_uses[n][1]) for n in now)
      and len(dna.rbf.poses) == count - len(own), f"{sum(now[n][0] != all_uses[n][0] for n in now)} solvers changed")
pose = next(i for i in range(len(dna.rbf.poses)) if len(E.pose_solvers(dna, i)) > 1)
one, name, all_uses = E.pose_solvers(dna, pose)[0], dna.rbf.poses[pose].name, uses(dna)
E.remove_pose(dna, pose, one)
now = uses(dna)
check("removing a shared pose from one solver leaves it with the others", all(
      (name in now[s.name][0]) == (i != one and name in all_uses[s.name][0]) for i, s in enumerate(dna.rbf.solvers)))
check("the DNA still validates", not [m for m in E.validate_riglogic(dna) if m.level == "ERROR"])

# 5. a new attribute of a joint gets a row of its own: at every LOD the rows that ran still run, and no other starts to
dna = read_dna(sys.argv[1])


def running(group):
    """The attributes a joint group moves at each LOD."""
    return [set(group.output_indices[:int(n)].tolist()) for n in group.lods]


tried, wrong = 0, []
control = E.pose_control(dna, 0, create=False)
for g in list(dna.behavior.joint_groups):
    if len(g.output_indices) < 6:
        continue
    # take out a row of the group's first joint: the edit below has to add it. The body runs every row at every LOD;
    # here each LOD runs fewer than the one before, as a head's do
    joint, missing = divmod(int(g.output_indices[0]), 9)
    g.output_indices, g.values = g.output_indices[1:], g.values[1:]
    n = len(g.output_indices)
    g.lods = np.array([max(1, n - i * n // len(g.lods)) for i in range(len(g.lods))], np.uint16)
    before, attr = running(g), joint * 9 + missing
    first = [any(a // 9 == joint for a in lod) for lod in before]
    values = np.zeros(9, np.float32)
    values[missing] = 0.5
    column = dict(E.joint_column(dna, control))
    column[joint] = np.asarray(column.get(joint, np.zeros(9, np.float32))) + values
    E.set_joint_column(dna, control, column)
    after = running(g)
    tried += 1
    if any(b - a or (a - b) - {attr} or (attr in a) != f for a, b, f in zip(after, before, first)):
        wrong.append(names[joint])
check("a joint's new attribute runs at the LODs the joint runs at, and changes no other", tried > 0 and not wrong,
      f"{tried} joint groups tried; wrong for {wrong[:4]}")

# 6. a head: the neck's poses share their controls, each pose drives several, and correctives ("a head-turn control
# times neckStretchL") multiply one with an expression. A control goes with the last pose that drives it, whichever
# place it has in that pose's list, and a corrective that reads it goes as a whole: with one of its inputs taken out it
# would fire on the others alone, with the head not turned


def head():
    """A small head, built here: two solvers that share `default`; the neck's two turn poses share two controls, its
    `nod` and the jaw's `open` have one each; five correctives, four of them on a pose control."""
    u16, f32 = (lambda *a: np.array(a, np.uint16)), (lambda *a: np.array(a, np.float32))
    lod, none = (lambda *rows: R.LODMapping(u16(0), [u16(*rows)])), R.ConditionalTable(*[u16()] * 2, *[f32()] * 4)
    raw = [f"CTRL_expressions.{n}" for n in ("jawOpen", "smileL", "neckStretchL")] + [
        f"{j}.q{c}" for j in ("neck", "jaw") for c in "xyzw"]                     # 11 raw controls
    psd = [(11, 0), (11, 1), (12, 16), (12, 2), (13, 17), (13, 2), (14, 18), (14, 0), (15, 19), (15, 2)]
    columns = [0, 1, 2, *range(11, 20)]                                           # 16..19: the pose controls
    rows = [9 + k for k in range(6)] + [18 + k for k in range(6)]                 # joints 1 and 2
    values = np.float32(np.arange(len(rows) * len(columns)).reshape(len(rows), len(columns)) % 7 + 1)
    turn = lambda deg: [0.0, 0.0, float(np.sin(np.radians(deg / 2))), float(np.cos(np.radians(deg / 2)))]
    solver = lambda name, at, poses, targets: R.RBFSolver(name, u16(*range(at, at + 4)), u16(*poses), f32(*sum(
        targets, [])), 45.0, 0.001, 1, 0, 1, 1, 0, 0)
    dna = R.DNA(Path("head.dna"), (2, 5), {}, [(n, 0x10001) for n in ("desc", "defn", "bhvr", "geom")], {},
                R.Descriptor("head", 0, 0, 30, [], 0, 0, (0, 2, 4), 1, 0, "c", "db"),
                R.Definition(lod(0, 1, 2), lod(), lod(), lod(), [], raw, ["root", "neck", "jaw"], [], [], [], u16(),
                             u16(), u16(0, 0, 1), np.zeros((3, 3), np.float32), np.zeros((3, 3), np.float32)),
                R.Behavior(5, none, u16(*(r for r, _ in psd)), u16(*(c for _, c in psd)), np.ones(len(psd), np.float32),
                           27, 20, [R.JointGroup(u16(len(rows)), u16(*columns), u16(*rows), values, u16(1, 2))],
                           u16(0), u16(), u16(), u16(0), none), [], [])
    dna.rbf = R.RBFBehavior(lod(0, 1), [
        solver("neck_solver", 3, (0, 1, 2, 3), [turn(0), turn(30), turn(60), turn(-40)]),
        solver("jaw_solver", 7, (0, 4), [turn(0), turn(25)])],
        [R.RBFPose(n, 1.0) for n in ("default", "turnLeft_30", "turnLeft_60", "nod", "open")])
    dna.rbf_ext = R.RBFBehaviorExt(["headTurnLeftM", "headTurnLeftU", "nod", "open"], [
        R.RBFPoseExt(u16(), u16(*outs), np.ones(len(outs), np.float32))
        for outs in ((), (16, 17), (17, 16), (18,), (19,))])                     # `default` drives none, as a head's
    dna.twist_swing, dna.joint_representations = R.TwistSwingBehavior([], []), [(0, 0, 0)] * 3
    dna.ml = R.MLBehavior([], R.LODMapping(u16(), []), [], [], [])
    dna.layer_order += [(n, 0x10000) for n in ("mlbh", "rbfb", "rbfe", "jbmd", "twsw")]
    return dna


def correctives(dna):
    """{the inputs of each corrective, by name}, and the correctives that read a control no pose drives or that
    isn't there."""
    b, raw, base = dna.behavior, dna.definition.raw_control_names, E.rbf_base(dna)
    driven = {int(c) for p in dna.rbf_ext.poses for c in p.output_control_indices}
    name = lambda c: raw[c].split(".")[-1] if c < len(raw) else dna.rbf_ext.pose_control_names[c - base] \
        if 0 <= c - base < len(dna.rbf_ext.pose_control_names) else f"#{c}"
    rows, cols = b.psd_rows.astype(int), b.psd_columns.astype(int)
    found = {int(r): [int(c) for c in cols[rows == r]] for r in np.unique(rows)}
    return ({"+".join(sorted(name(c) for c in ins)) for ins in found.values()},
            [r for r, ins in found.items() if any(c >= len(raw) and c not in driven for c in ins)])


def moved(dna, jaw=0.0):
    """Every joint's deltas with the three expressions on, the neck at rest and the jaw turned `jaw` degrees."""
    return evaluated(dna, jaw).joint_deltas


def evaluated(dna, jaw=0.0):
    rl = RigLogic(dna, 0)
    quats = np.tile(np.float32([0, 0, 0, 1]), (len(rl.quat_inputs), 1))
    half = np.radians(jaw / 2)
    quats[[j for j, _ in rl.quat_inputs].index("jaw")] = [0, 0, np.sin(half), np.cos(half)]
    raw = np.zeros(rl.raw_count, np.float32)
    raw[:3] = 1.0
    return rl.evaluate_raw(raw, quats)


def sound(dna):
    """Whether the DNA passes the RigLogic checks, is written and read back the same, and has no corrective, joint
    column or name left of a control that is gone."""
    with tempfile.TemporaryDirectory() as tmp:
        back = read_dna(write_dna(dna, Path(tmp) / "head.dna"))
    total = E.rbf_base(dna) + len(dna.rbf_ext.pose_control_names)
    reads = [dna.behavior.psd_columns, dna.behavior.psd_rows, *(g.input_indices for g in dna.behavior.joint_groups)]
    return (not [m for m in E.validate_riglogic(dna) if m.level == "ERROR"] and correctives(back) == correctives(dna)
            and np.allclose(moved(back, 25.0), moved(dna, 25.0), atol=1e-5) and not correctives(dna)[1]
            and max(int(a.max()) for a in reads if len(a)) < total
            and len(np.unique(dna.behavior.psd_rows)) == dna.behavior.psd_count
            and {int(c) - E.rbf_base(dna) for p in dna.rbf_ext.poses for c in p.output_control_indices}
            == set(range(len(dna.rbf_ext.pose_control_names))))


ALL = {"jawOpen+smileL", "headTurnLeftM+neckStretchL", "headTurnLeftU+neckStretchL", "jawOpen+nod", "neckStretchL+open"}
first = head()
rest, opened = moved(first), moved(first, 25.0)
on = [np.round(evaluated(first, jaw).controls[11:16], 3).tolist() for jaw in (0.0, 25.0)]
check("the small head is sound: its correctives of the neck are off with the head at rest, the jaw's on when it opens",
      sound(first) and correctives(first)[0] == ALL and on == [[1, 0, 0, 0, 0], [1, 0, 0, 0, 1]], str(on))
dna = E.clone(first)
E.remove_pose(dna, 1, 0)                           # turnLeft_30: turnLeft_60 still drives both its controls
check("a pose removed whose controls another pose drives: every control and corrective stays", sound(dna)
      and correctives(dna)[0] == ALL and dna.rbf_ext.pose_control_names == first.rbf_ext.pose_control_names
      and np.allclose(moved(dna), rest, atol=1e-5), str(sorted(correctives(dna)[0])))
E.remove_pose(dna, 1, 0)                           # turnLeft_60, the last one on headTurnLeftU (its first) and ...M
check("the last pose on two controls removed: both go, with the correctives that read them, and only those",
      sound(dna) and correctives(dna)[0] == {"jawOpen+smileL", "jawOpen+nod", "neckStretchL+open"}
      and dna.rbf_ext.pose_control_names == ["nod", "open"] and dna.behavior.psd_count == 3,
      f"correctives {sorted(correctives(dna)[0])}, pose controls {dna.rbf_ext.pose_control_names}")
check("... and with the head at rest the expressions move the joints as before, with the jaw open too",
      np.allclose(moved(dna), rest, atol=1e-5) and np.allclose(moved(dna, 25.0), opened, atol=1e-5),
      f"moved by up to {max(np.abs(moved(dna) - rest).max(), np.abs(moved(dna, 25.0) - opened).max()):.3f}")
E.remove_pose(dna, [p.name for p in dna.rbf.poses].index("nod"), 0)
check("a pose with one control removed: its corrective goes as a whole, the others stay",
      sound(dna) and correctives(dna)[0] == {"jawOpen+smileL", "neckStretchL+open"}
      and dna.rbf_ext.pose_control_names == ["open"] and np.allclose(moved(dna), rest, atol=1e-5)
      and np.allclose(moved(dna, 25.0), opened, atol=1e-5), f"correctives {sorted(correctives(dna)[0])}, moved by up "
      f"to {max(np.abs(moved(dna) - rest).max(), np.abs(moved(dna, 25.0) - opened).max()):.3f}")
dna = E.clone(first)
E.remove_solver(dna, 0)                            # Delete Solver on the neck's
check("a solver removed: its poses' controls and their correctives go, the other solver's stay", sound(dna)
      and correctives(dna)[0] == {"jawOpen+smileL", "neckStretchL+open"} and dna.rbf_ext.pose_control_names == ["open"]
      and [p.name for p in dna.rbf.poses] == ["default", "open"] and np.allclose(moved(dna), rest, atol=1e-5)
      and np.allclose(moved(dna, 25.0), opened, atol=1e-5), f"correctives {sorted(correctives(dna)[0])}, pose controls "
      f"{dna.rbf_ext.pose_control_names}, moved by up to "
      f"{max(np.abs(moved(dna) - rest).max(), np.abs(moved(dna, 25.0) - opened).max()):.3f}")

# 7. Replace Names with nothing to search for changes no name (Python puts the new text between all characters)
dna = read_dna(sys.argv[1])
was = [s.name for s in dna.rbf.solvers] + [p.name for p in dna.rbf.poses] + list(dna.rbf_ext.pose_control_names)
counts = [E.find_replace(dna, "", "_v2", regex=regex) for regex in (False, True)]
now = [s.name for s in dna.rbf.solvers] + [p.name for p in dna.rbf.poses] + list(dna.rbf_ext.pose_control_names)
check("find and replace with an empty search changes nothing", counts == [0, 0] and now == was,
      f"{counts} names changed; the first solver is {now[0][:24]!r}")

# 8. the check for MetaHuman Creator says how far a joint moved in centimetres, whatever the DNA's unit
said = {}
for unit, per_cm in (("cm", 1.0), ("m", 0.01)):
    ref = read_dna(sys.argv[1], geometry=False)
    ref.descriptor.translation_unit_id = ("cm", "m").index(unit)
    ref.definition.neutral_translations = ref.definition.neutral_translations * np.float32(per_cm)
    for cm in (0.0002, 0.05, 2.0):
        dna = E.clone(ref)
        dna.definition.neutral_translations[5, 0] += np.float32(cm * per_cm)
        said[unit, cm] = [m.text.split(";")[0] for m in E.validate_against_reference(dna, ref) if "moved" in m.text]
want = {0.0002: [], 0.05: ["Neutral joint positions moved (up to 0.050 cm)"],
        2.0: ["Neutral joint positions moved (up to 2.000 cm)"]}
check("a moved joint is reported the same on a DNA in metres as on one in centimetres",
      all(said[unit, cm] == want[cm] for unit, cm in said), str({k: v for k, v in said.items() if v != want[k[1]]}))
sys.exit(0 if ok else 1)
