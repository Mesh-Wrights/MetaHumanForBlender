"""Hand Corrective Poses maths (core/hand_correctives.py, #170), in plain Python.

    python tests/hand_correctives_core_test.py [<SKM_Body.dna>]

Without a DNA (as in CI) it runs on a small two-handed skeleton built here, with the MetaHuman body's left/right
convention (a right joint's translation is its left one's, negated): which way each pose turns its joint, the copy to
the other hand, and the fit of helper joints to a shape they make, within its limits. With the archetype body DNA it
also checks the poses against the body's own solvers and skeleton, the copy against the body's own right-hand poses,
and that the fit gives back the skin of one of the body's own corrective poses.
"""
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "addon"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _plainpath  # noqa: E402,F401  (mfb.core without Blender)
from mfb.core import dna_edit as E  # noqa: E402
from mfb.core import hand_correctives as H  # noqa: E402

results = []


def check(label, cond, detail=""):
    results.append(bool(cond))
    shown = "" if isinstance(detail, str) and not detail else f" - {detail}"
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{shown}")


def turned(dna, frames, driver, child, q):
    """Where `child` goes when `driver` turns by q (its own frame), its parents staying."""
    names = dna.definition.joint_names
    f = frames[names.index(driver)]
    head, at = f[:3, 3], frames[names.index(child), :3, 3]
    return head + f[:3, :3] @ H.matrix_from_quat(q) @ f[:3, :3].T @ (at - head)


# --------------------------------------------------------------------------- a small skeleton


def small_body():
    """hand_l at x = 20 (cm) with its fingers along +x, the palm facing -z; the right side its mirror across x = 0,
    joint frames as MetaHuman's: hand_r turned the other way about x, and below it each joint's translation the left
    one's negated, its rotation the same."""
    names, parents, trans, rots = ["root"], [0], [[0, 0, 0]], [[0, 0, 0]]

    def add(name, parent, t, r=(0, 0, 0)):
        names.append(name); parents.append(names.index(parent)); trans.append(list(t)); rots.append(list(r))

    for s, k in (("l", 1), ("r", -1)):
        add(f"hand_{s}", "root", (k * 20, 0, 0), (-90 * k, 0, 0))
        # in hand_s's frame (turned -90 about x): local y is world -z, local z is world y
        for f, side in (("thumb", 3.0), ("index", 2.0), ("middle", 0.0), ("ring", -2.0), ("pinky", -4.0)):
            x0 = 2.0 if f == "thumb" else 9.0
            add(f"{f}_01_{s}", f"hand_{s}", (k * x0, 0, k * side), (0, 0, 0))
            add(f"{f}_02_{s}", f"{f}_01_{s}", (k * 4, 0, 0))
            add(f"{f}_03_{s}", f"{f}_02_{s}", (k * 3, 0, 0))
            add(f"{f}_01_side_inn_{s}", f"{f}_01_{s}", (k * 1, k * 0.5, k * 0.6))
    d = NS(joint_names=names, joint_parents=np.array(parents, np.uint16),
           neutral_translations=np.array(trans, np.float32), neutral_rotations=np.array(rots, np.float32),
           raw_control_names=[])
    return NS(definition=d, descriptor=NS(rotation_unit="degrees"), rbf=None)


small = small_body()
frames = H.world_frames(small)
names = small.definition.joint_names
check("the body's middle is across x", H.mirror_axis(small, frames) == 0)
k = H.side_map(small, "index_01_l", "index_01_r", frames)
check("left to right in the joints' own frames is -I, as on the MetaHuman hand", np.allclose(k, -np.eye(3)), k.round(3))
plan = H.hand_poses(small)
got = sorted(p.name for p in plan.poses)
check("all twelve hand poses, on new solvers (the skeleton has none), none skipped",
      len(plan.poses) == 12 and all(p.new_solver for p in plan.poses) and not plan.skipped
      and "index_01_l_spread_020" in got and "thumb_01_r_across_045" in got and "hand_l_side_thumb_20" in got
      and "hand_r_side_pinky_30" in got, got)
by = {p.name: p for p in plan.poses}
check("each target is a unit quaternion turning its joint by the angle asked",
      all(abs(np.linalg.norm(p.target) - 1) < 1e-5 and abs(2 * np.degrees(np.arccos(min(1, p.target[3]))) - p.degrees)
          < 1e-3 for p in plan.poses))
ok = []
for s in "lr":
    for f in H.SPREAD_FINGERS:
        p = by[f"{f}_01_{s}_spread_020"]
        mid = frames[names.index(f"middle_01_{s}"), :3, 3]
        rest = frames[names.index(f"{f}_02_{s}"), :3, 3]
        new = turned(small, frames, p.driver, f"{f}_02_{s}", p.target)
        ok.append(np.linalg.norm(new - mid) > np.linalg.norm(rest - mid) and abs(new[2] - rest[2]) < 1e-4)
check("spread turns index, ring and little finger away from the middle finger, in the palm", all(ok), ok)
ok = []
for s in "lr":
    p = by[f"thumb_01_{s}_across_045"]
    pinky = frames[names.index(f"pinky_01_{s}"), :3, 3]
    rest = frames[names.index(f"thumb_03_{s}"), :3, 3]
    ok.append(np.linalg.norm(turned(small, frames, p.driver, f"thumb_03_{s}", p.target) - pinky)
              < np.linalg.norm(rest - pinky))
check("thumb across brings the thumb's tip toward the little finger's knuckle", all(ok), ok)
ok = []
for s in "lr":
    thumb = frames[names.index(f"thumb_01_{s}"), :3, 3]
    rest = frames[names.index(f"middle_01_{s}"), :3, 3]
    for toward, closer in (("thumb", True), ("pinky", False)):
        p = by[f"hand_{s}_side_{toward}_{20 if toward == 'thumb' else 30}"]
        new = turned(small, frames, p.driver, f"middle_01_{s}", p.target)
        ok.append((np.linalg.norm(new - thumb) < np.linalg.norm(rest - thumb)) == closer)
check("wrist side-bend turns the hand toward the thumb, and toward the little finger", all(ok), ok)
check("each left pose's target, copied to the right hand, is the right pose's own",
      all(np.allclose(H.mirror_target(small, p.driver, E.mirror_name(p.driver), p.target, frames),
                      by[E.mirror_name(p.name)].target, atol=1e-5) for p in plan.poses if p.side == "l"))
delta = np.array([0.4, -0.2, 0.3, 5.0, -10.0, 3.0, 0.1, -0.05, 0.0])
m = H.mirror_delta(small, "index_01_side_inn_l", "index_01_side_inn_r", delta, frames)
check("a helper's move copied to the right hand: translation negated, rotation and scale the same",
      np.allclose(m, [-0.4, 0.2, -0.3, 5.0, -10.0, 3.0, 0.1, -0.05, 0.0], atol=1e-4), m.round(4))
back = H.mirror_delta(small, "index_01_side_inn_r", "index_01_side_inn_l", m, frames)
check("and copied back, it is the move it was", np.allclose(back, delta, atol=1e-4))
check("fewer poses when asked for less: left only, spread and wrist, angles given",
      sorted(p.name for p in H.hand_poses(small, ("SPREAD", "WRIST"), ("l",), {"SPREAD": 15, "WRIST_PINKY": 25}).poses)
      == ["hand_l_side_pinky_25", "hand_l_side_thumb_20", "index_01_l_spread_015", "pinky_01_l_spread_015",
          "ring_01_l_spread_015"])
gone = small_body()
gone.definition.joint_names = [n if n != "ring_02_r" else "ring_x_r" for n in names]
plan2 = H.hand_poses(gone, ("SPREAD",), ("r",))
check("a pose whose joints the body lacks is skipped, and says so",
      len(plan2.poses) == 2 and any("ring_02_r" in s for s in plan2.skipped), plan2.skipped)

# --------------------------------------------------------------------------- rotations


rng = np.random.default_rng(7)
ok = []
for _ in range(50):
    q = rng.normal(size=4); q /= np.linalg.norm(q); q = q if q[3] >= 0 else -q
    ok.append(np.allclose(H.quat_from_matrix(H.matrix_from_quat(q)), q, atol=1e-9))
    e = rng.uniform(-1.4, 1.4, 3)
    ok.append(np.allclose(H.matrix_euler(H.euler_matrix(e)), e, atol=1e-9))
check("quaternion, matrix and Euler (XYZ) conversions go there and back", all(ok))

# --------------------------------------------------------------------------- the fit, on a made-up hand


def made_up(n_helpers=3, n_verts=400, seed=1):
    r = np.random.default_rng(seed)
    rest_frames = np.tile(np.eye(4), (n_helpers, 1, 1))
    posed_frames = np.tile(np.eye(4), (n_helpers, 1, 1))
    for h in range(n_helpers):
        rest_frames[h, :3, :3] = H.euler_matrix(r.uniform(-1, 1, 3))
        rest_frames[h, :3, 3] = r.uniform(-3, 3, 3)
        posed_frames[h, :3, :3] = H.euler_matrix(r.uniform(-0.5, 0.5, 3)) @ rest_frames[h, :3, :3]
        posed_frames[h, :3, 3] = rest_frames[h, :3, 3] + r.uniform(-1, 1, 3)
    v = r.uniform(-4, 4, (n_verts, 3))
    centres = rest_frames[:, :3, 3]
    near = np.exp(-np.linalg.norm(v[:, None] - centres[None], axis=2) ** 2 / 4)       # (P, H)
    w = near * 0.6 / np.maximum(near.sum(1, keepdims=True), 1e-9) * (near.max(1, keepdims=True) > 0.05)
    local = np.einsum("hji,phj->phi", rest_frames[:, :3, :3], v[:, None] - centres[None])   # R^T (v - c)
    other = r.uniform(-0.2, 0.2, (n_verts, 3))
    return w, posed_frames, local, other


w, A, local, other = made_up()
start = np.tile(np.r_[0, 0, 0, 0, 0, 0, 1, 1, 1.0], (3, 1))
truth = start.copy()
truth[:, 0:3] = [[0.3, -0.2, 0.1], [-0.1, 0.25, 0.0], [0.05, 0.05, -0.3]]
truth[:, 3:6] = [[0.1, 0.0, -0.15], [0.0, 0.2, 0.05], [-0.1, 0.1, 0.0]]
truth[:, 6:9] = [[1.1, 0.95, 1.0], [1.0, 1.0, 1.2], [0.9, 1.05, 1.0]]
posed = other + H.skin(w, A, local, start)
target = other + H.skin(w, A, local, truth)
res = H.fit_helpers(posed, target, w, A, local, start, max_move=1.0, stiffness=1e-6)
check("the fit finds the helper moves that made the shape: location, rotation and scale",
      res.after_rms < 1e-4 * res.before_rms and np.allclose(res.params, truth, atol=1e-3),
      f"rms {res.before_rms:.4f} -> {res.after_rms:.2e} in {res.iterations} steps")
res = H.fit_helpers(posed, target, w, A, local, start, max_move=1.0, stiffness=1e-6, channels=(True, False, False))
check("with location only, it moves them only, and gets closer",
      np.allclose(res.params[:, 3:9], start[:, 3:9]) and res.after_rms < 0.7 * res.before_rms,
      f"rms {res.before_rms:.4f} -> {res.after_rms:.4f}")
res = H.fit_helpers(posed, target, w, A, local, start, max_move=0.1, max_angle=np.radians(3), max_scale=0.05,
                    stiffness=1e-6)
check("the limits hold: no joint moves, turns or scales further than asked, and each one held back is listed",
      np.all(np.linalg.norm(res.params[:, 0:3], axis=1) <= 0.1 + 1e-9)
      and all(2 * np.degrees(np.arccos(min(1, H.quat_from_matrix(H.euler_matrix(p[3:6]))[3]))) <= 3 + 1e-6
              for p in res.params)
      and np.all(np.abs(res.params[:, 6:9] - 1) <= 0.05 + 1e-9) and res.limited == [0, 1, 2]
      and res.after_rms < res.before_rms, f"limited {res.limited}, rms {res.before_rms:.4f} -> {res.after_rms:.4f}")
# one vertex pulled far, the rest as they are: the helpers barely move (the others hold them)
lone = posed.copy()
i = int(np.argmax(w[:, 0] * (w[:, 0] < 0.15)))
lone[i] += [5.0, 0, 0]
res = H.fit_helpers(posed, lone, w, A, local, start, max_move=1.0)
check("one vertex pulled far away doesn't make a joint fly off: the skin it doesn't touch holds it",
      np.linalg.norm(res.params[:, 0:3], axis=1).max() < 0.2, np.linalg.norm(res.params[:, 0:3], axis=1).round(3))
res = H.fit_helpers(posed, posed, w, A, local, start, max_move=1.0)
check("a shape the skin already has changes nothing", np.allclose(res.params, start) and res.before_rms == 0)

# --------------------------------------------------------------------------- the archetype body

if len(sys.argv) > 1:
    from mfb.dna.reader import read_dna
    dna = read_dna(sys.argv[1])
    E.ensure_rbf_layers(dna)
    names = dna.definition.joint_names
    frames = H.world_frames(dna)
    plan = H.hand_poses(dna)
    got = {p.name: p for p in plan.poses}
    check("archetype: all twelve poses, each on its driver's own solver, named as the body names them",
          len(plan.poses) == 12 and not any(p.new_solver for p in plan.poses) and not plan.skipped
          and {"index_l_01_spread_020", "ring_r_01_spread_020", "pinky_l_01_spread_020", "thumb_l_01_across_045",
               "hand_l_side_thumb_20", "hand_r_side_pinky_30"} <= set(got)
          and got["index_l_01_spread_020"].solver == "index_l_01_UERBFSolver"
          and got["hand_r_side_thumb_20"].solver == "hand_r_UERBFSolver", sorted(got))
    check("archetype: spread and side-bend turn about the joint's own y, square to its curl (z) and its length (x)",
          all(abs(abs(p.target[1]) - np.sin(np.radians(p.degrees) / 2)) < 1e-6 for p in plan.poses
              if p.kind in ("SPREAD", "WRIST")))
    ok = []
    for s in "lr":
        for f in H.SPREAD_FINGERS:
            p = got[f"{f}_{s}_01_spread_020"]
            mid = frames[names.index(f"middle_01_{s}"), :3, 3]
            rest = frames[names.index(f"{f}_02_{s}"), :3, 3]
            ok.append(np.linalg.norm(turned(dna, frames, p.driver, f"{f}_02_{s}", p.target) - mid)
                      > np.linalg.norm(rest - mid))
    check("archetype: spread turns each finger away from the middle finger", all(ok), ok)
    check("archetype: the left and right targets are each other's copies (the same numbers, as the body's own)",
          all(np.allclose(p.target, got[E.mirror_name(p.name)].target, atol=1e-3) for p in plan.poses))
    k = H.side_map(dna, "index_01_side_inn_l", "index_01_side_inn_r", frames)
    check("archetype: left to right is -I in the hand joints' frames", np.allclose(k, -np.eye(3), atol=1e-4), k.round(4))
    helpers = H.helper_joints(dna)
    check("archetype: helper joints are the correctives (side, palm, wrist), not drivers or twist joints",
          {names.index(n) for n in ("index_01_side_inn_l", "index_01_palm_l", "wrist_inner_l", "thumb_01_side_out_r")}
          <= helpers and not {names.index(n) for n in ("index_01_l", "hand_l", "lowerarm_twist_01_l")} & helpers,
          f"{len(helpers)} helper joints")
    # the copy against the body's own right-hand poses: the wrist and thumb poses are exact mirrors in the archetype
    # (not all of its finger poses are: the index curl's palm joints differ between the hands)
    pn = [p.name for p in dna.rbf.poses]
    worst, count = 0.0, 0
    for left in ("hand_l_up_90", "hand_l_down_90", "hand_l_up_20", "thumb_l_01_curl_050"):
        a = E.joint_column(dna, E.pose_control(dna, pn.index(left), create=False))
        b = E.joint_column(dna, E.pose_control(dna, pn.index(E.mirror_name(left)), create=False))
        for j, d in a.items():
            o = names.index(E.mirror_name(names[j]))
            m = H.mirror_delta(dna, names[j], names[o], d, frames)
            worst = max(worst, float(np.abs(m - b.get(o, np.zeros(9))).max())); count += 1
    check("archetype: copying the body's own left wrist and thumb poses gives its right ones", worst < 0.002,
          f"{count} joints, largest difference {worst:.4f}")
    # Validate for MetaHuman Creator says a DNA with added poses can't go back to Creator as it is
    ref = read_dna(sys.argv[1], geometry=False)
    E.ensure_rbf_layers(ref)
    edited = read_dna(sys.argv[1], geometry=False)
    E.ensure_rbf_layers(edited)
    p = got["index_l_01_spread_020"]
    E.add_pose(edited, E.solver_index(edited, p.solver), p.name, p.target)
    msgs = E.validate_against_reference(edited, ref)
    check("archetype: Validate for MetaHuman Creator warns of the added pose, and it isn't an error",
          any(m.level == "WARNING" and "index_l_01_spread_020" in m.text for m in msgs)
          and not any(m.level == "ERROR" for m in msgs), [f"{m.level}: {m.text}" for m in msgs])
    check("archetype: and the DNA as it was has no such warning",
          not any("RBF" in m.text or "solver" in m.text for m in E.validate_against_reference(ref, ref)))

    # the fit on the body's own skin: the left index curl's helpers at rest, the skin that pose makes as the sculpt
    body = dna.meshes[0]
    pose = pn.index("index_l_01_curl_070")
    col = E.joint_column(dna, E.pose_control(dna, pose, create=False))
    hj = sorted(col)
    P = len(body.positions)
    W = np.zeros((P, len(hj)))
    for v, (ws, js) in enumerate(zip(body.skin_weights, body.skin_joints)):
        ws = np.asarray(ws, np.float64)
        total = ws.sum() or 1.0
        for wv, jv in zip(ws, js):
            if int(jv) in hj:
                W[v, hj.index(int(jv))] = wv / total
    keep = W.sum(1) > 0
    W = W[keep]
    pos = np.asarray(body.positions, np.float64)[keep]
    F = frames[hj]
    loc = np.einsum("hji,phj->phi", F[:, :3, :3], pos[:, None] - F[None, :, :3, 3])
    parents = dna.definition.joint_parents
    truth = np.tile(np.r_[0, 0, 0, 0, 0, 0, 1, 1, 1.0], (len(hj), 1))
    for h, j in enumerate(hj):
        d = col[j]
        rn = H.euler_matrix(dna.definition.neutral_rotations[j], degrees=True)
        truth[h, 0:3] = rn.T @ d[0:3]                    # the DNA moves it in its parent's frame, Blender in its own
        truth[h, 3:6] = np.radians(d[3:6])
        truth[h, 6:9] = 1 + d[6:9]
    rest = np.tile(np.r_[0, 0, 0, 0, 0, 0, 1, 1, 1.0], (len(hj), 1))
    posed = pos + 0.0
    target = pos - H.skin(W, F, loc, rest) + H.skin(W, F, loc, truth)
    res = H.fit_helpers(posed, target, W, F, loc, rest, max_move=3.0, stiffness=1e-4)
    check("archetype: from the skin the index curl makes, the fit gives back that skin (its helpers at rest first)",
          res.after_rms < 0.02 * res.before_rms and res.after_max < 0.01,
          f"{len(hj)} helpers, {int(keep.sum())} vertices, rms {res.before_rms:.4f} -> {res.after_rms:.5f} cm, "
          f"worst {res.after_max:.4f} cm, {res.iterations} steps")

print(f"RESULT {sum(results)}/{len(results)} passed")
sys.exit(0 if all(results) else 1)
