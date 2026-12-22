"""Headless test of Hand Shape: sliders that reshape the hands of the body's LOD 0 mesh, then Apply Body.

blender -b --factory-startup --python tests/blender_hand_shape_test.py -- <archetype DNA folder> <out_dir>

On a body assembled alone from the archetype's SKM_Body.dna, with its LOD 0 and LOD 1:
- a slider shows at once on the Basis, on both hands, or on one (Left Only, Right Only); nothing else of the body
  moves, and back at 1 the mesh is bit for bit as it was;
- Apply Body takes it: the finger joints go where the hand's shape takes them, the helpers follow, LOD 1 too;
- after Apply Body, the sliders still give the same hands (from where they started), and Apply Body again agrees;
- a sculpt made since is kept; a hand moved as a whole (a longer forearm) is followed; hand joints moved by anything
  else start the sliders again; a mesh that can't take it is left as it is, and the panel says why;
- Reset Hands, undo, the file saved and opened again.
"""
import sys
import traceback
from pathlib import Path
from types import SimpleNamespace as NS

import bpy
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "addon"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _testutil import reset_scene  # noqa: E402
import mfb  # noqa: E402
from mfb.blender import body_ui as BU, expression_ui as XU, hand_shape_ui as HU, pose_ui, rig  # noqa: E402
from mfb.blender.assemble import AssembleOptions, assemble  # noqa: E402
from mfb.core import body as B  # noqa: E402
from mfb.core import hand_shape as H  # noqa: E402
from mfb.dna.reader import read_dna  # noqa: E402

arch, out = (Path(a) for a in sys.argv[sys.argv.index("--") + 1:][:2])
body_path = arch / "SKM_Body.dna"
out.mkdir(parents=True, exist_ok=True)
out = Path(__import__("tempfile").mkdtemp(dir=out, prefix="run_"))
ctx = bpy.context
results = []


def check(label, cond, detail=""):
    results.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{f' - {detail}' if str(detail) else ''}")


def build(name):
    reset_scene()
    bpy.ops.wm.save_as_mainfile(filepath=str(out / f"{name}.blend"))
    arm = assemble(AssembleOptions(body_dna=str(body_path), name=name, lods={0, 1}, materials=False,
                                   blend_shapes=False))["armatures"]["body"]
    ctx.view_layer.objects.active = arm
    return arm


def mesh(arm, lod=0):
    return next(o for o in arm.children if o.type == "MESH" and o.get("mfb_role") == "body"
                and o.data.name.split("_lod")[1][0] == str(lod))


def dna(arm):
    return pose_ui.working_dna(arm, "body")


def basis(arm, lod=0):
    """The body mesh's Basis, in DNA space."""
    return XU._to_dna(rig.character_space(arm, dna(arm)), XU._basis_coords(mesh(arm, lod)).astype(np.float64))


def frames(d):
    return HU._frames(d)


def expect(arm, rest_dna, rest_at, shapes, sculpt=None):
    """What the LOD 0 mesh should be (DNA space): the rest `rest_dna` (all vertices) with each hand of `shapes`
    ({side: Shape}), the hand joints at `rest_at`."""
    d = dna(arm)
    names, parents = d.definition.joint_names, d.definition.joint_parents
    _, x_axes = frames(d)
    m = d.meshes[0]
    tris = B.triangles(m)[0]
    new = np.array(rest_dna, np.float64)
    for side, hand in H.find_hands(names, parents, rest_at, x_axes).items():
        verts = H.hand_vertices(hand, m.skin_joints)
        w = H.weights(hand, m.skin_joints, m.skin_weights, verts)
        new[verts] = H.reshape(hand, shapes[side], new[verts], w, H.edges_among(tris, verts))
    return new if sculpt is None else new + sculpt


def hand_verts(arm, side):
    d = dna(arm)
    at, x_axes = frames(d)
    hand = H.find_hand(d.definition.joint_names, d.definition.joint_parents, at, x_axes, side)
    return H.hand_vertices(hand, d.meshes[0].skin_joints)


def apply(arm):
    said = []
    ctx.view_layer.update()
    try:
        done = BU.apply_body(NS(report=lambda kind, text: said.append((kind, text))), ctx, arm)
    except XU._Refused as exc:
        return str(exc), []
    return done, [t for k, t in said if k == {"WARNING"}]


def joint_error(arm, rest_at, shapes):
    """How far (cm) the DNA's hand joints are from where `shapes` take them from `rest_at`."""
    d = dna(arm)
    now, x_axes = frames(d)
    worst = 0.0
    for side, hand in H.find_hands(d.definition.joint_names, d.definition.joint_parents, rest_at, x_axes).items():
        for j, p in H.new_joints(hand, shapes[side]).items():
            worst = max(worst, float(np.linalg.norm(now[j] - p)))
    return worst


def main():
    arm = build("hands")
    g = arm.mfb_hand_shape
    check("Hand Shape is registered under Body Shape, its values on the character",
          getattr(bpy.types, "MFB_PT_hand_shape", None) is not None
          and bpy.types.MFB_PT_hand_shape.bl_parent_id == "MFB_PT_body" and g.hands == "BOTH"
          and H.Shape.of({f: getattr(g.left, f) for f in H.FIELDS}).neutral()
          and hasattr(bpy.ops.mfb, "hand_shape_reset"))
    d0 = dna(arm)
    rest_at, _ = frames(d0)
    rest_at = rest_at.copy()
    rest = basis(arm)
    co0 = XU._basis_coords(mesh(arm)).copy()
    both = np.union1d(hand_verts(arm, "l"), hand_verts(arm, "r"))
    others = np.setdiff1d(np.arange(len(rest)), both)

    # ------------------------------------------------------------------------------------------------ a slider
    g.left.finger_length = 1.3
    now = basis(arm)
    want = expect(arm, rest, rest_at, {"l": H.Shape(finger_length=1.3), "r": H.Shape(finger_length=1.3)})
    check("Finger Length 1.3 (Both): the right hand takes it too, the mesh shows it at once", g.right.finger_length
          == np.float32(1.3) and np.abs(now - want).max() < 1e-3 and np.linalg.norm(now - rest, axis=1).max() > 1.5,
          f"{np.abs(now - want).max():.2e} off, moved up to {np.linalg.norm(now - rest, axis=1).max():.2f} cm")
    co = XU._basis_coords(mesh(arm))
    check("nothing else of the body moves", np.array_equal(co[others], co0[others]) and g.status == "", g.status)
    check("the rest is kept on the body mesh", HU.PROP_REST in mesh(arm))
    g.left.finger_length = 1.0
    check("back at 1: the mesh bit for bit as it was", np.array_equal(XU._basis_coords(mesh(arm)), co0))

    g.hands = "LEFT"
    g.left.palm_width = 1.2
    co = XU._basis_coords(mesh(arm))
    right = hand_verts(arm, "r")
    check("Left Only: the left hand changes, the right keeps its shape and its values",
          np.array_equal(co[right], co0[right]) and g.right.palm_width == 1.0
          and np.abs(basis(arm) - rest).max() > 0.5,
          f"{np.abs(co[right] - co0[right]).max():.2e} {g.right.palm_width} {np.abs(basis(arm) - rest).max():.2f} cm")
    g.hands = "BOTH"

    # ------------------------------------------------------------------------------------------------ Apply Body
    g.left.finger_length = 1.3
    g.left.thumb_length = 1.2
    g.left.knuckle_size = 1.3
    g.left.finger_thickness = 1.1
    shapes = {"l": HU._values(g.left), "r": HU._values(g.right)}
    check("a slider in Both sets only its own value on the other hand",
          shapes["r"].palm_width == 1.0 and shapes["l"].palm_width == np.float32(1.2)
          and shapes["r"].finger_length == shapes["l"].finger_length)
    shown = basis(arm)
    low0 = basis(arm, 1)
    st = ctx.scene.mfb_body
    st.match_joints = st.transfer_lods = True
    done, warned = apply(arm)
    off = joint_error(arm, rest_at, shapes)
    d1 = dna(arm)
    now, _ = frames(d1)
    names = d1.definition.joint_names
    ix = {n: j for j, n in enumerate(names)}
    check("Apply Body: done, the finger joints where the hands' shape takes them",
          done == {"FINISHED"} and off < HU.MATCH_CM, f"{done}, {off:.3f} cm off at most; {warned}")
    check("the helper joints follow, the forearm stays (within 0.02 cm)",
          np.linalg.norm(now[ix["index_02_pip_l"]] - rest_at[ix["index_02_pip_l"]]) > 0.5
          and np.linalg.norm(now[ix["lowerarm_l"]] - rest_at[ix["lowerarm_l"]]) < 0.02,
          f'{np.linalg.norm(now[ix["index_02_pip_l"]] - rest_at[ix["index_02_pip_l"]]):.3f} '
          f'{np.linalg.norm(now[ix["lowerarm_l"]] - rest_at[ix["lowerarm_l"]]):.2e}')
    check("the DNA has the shape shown, and LOD 1 follows",
          np.abs(read_dna(arm[rig.PROP_BODY_DNA]).meshes[0].positions - shown).max() < 1e-3
          and np.linalg.norm(basis(arm, 1) - low0, axis=1).max() > 1.0)

    # ------------------------------------------------------------------------------------------------ after it
    g.left.finger_length = 1.4
    shapes = {"l": HU._values(g.left), "r": HU._values(g.right)}
    now = basis(arm)
    want = expect(arm, rest, rest_at, shapes)
    check("after Apply Body, a slider still starts from the hands as they were", g.status == ""
          and np.abs(now - want).max() < 1e-3, f"{g.status!r}, {np.abs(now - want).max():.2e}")
    done, _ = apply(arm)
    off = joint_error(arm, rest_at, shapes)
    check("and Apply Body again puts the joints where the new shape takes them", done == {"FINISHED"}
          and off < HU.MATCH_CM, f"{off:.3f} cm")

    obj = mesh(arm)
    v = int(hand_verts(arm, "l")[len(hand_verts(arm, "l")) // 2])
    co = XU._basis_coords(obj).copy()
    co[v] += [0.003, 0.0, 0.0]               # 3 mm (the character is in metres)
    XU._set_basis(obj, co)
    space = rig.character_space(arm, dna(arm))
    sculpt = np.zeros_like(rest)
    sculpt[v] = XU._to_dna(space, np.array([[0.003, 0.0, 0.0]]))[0]
    g.left.palm_length = 1.1
    shapes = {"l": HU._values(g.left), "r": HU._values(g.right)}
    now = basis(arm)
    want = expect(arm, rest, rest_at, shapes, sculpt)
    check("a sculpt made since is kept", np.abs(now - want).max() < 1e-3, f"{np.abs(now - want).max():.2e}")

    # a longer forearm, applied: the hand moves as a whole
    d = dna(arm)
    m = d.meshes[0]
    below = B._under(d.definition.joint_parents, ix["lowerarm_l"])
    part = np.array([min(float(w[below[j]].sum()), 1.0) for j, w in zip(m.skin_joints, m.skin_weights)])
    a, b = frames(d)[0][ix["lowerarm_l"]], frames(d)[0][ix["hand_l"]]
    t = np.clip((m.positions.astype(float) - a) @ ((b - a) / ((b - a) @ (b - a))), 0, 1) * part
    co = XU._to_blender(space, m.positions.astype(float) + t[:, None] * (0.08 * (b - a)))
    XU._set_basis(obj, co)
    done, _ = apply(arm)
    before = basis(arm)
    g.left.palm_length = 1.2
    after = basis(arm)
    lh = hand_verts(arm, "l")
    s1 = {"l": shapes["l"], "r": shapes["r"]}
    s2 = {"l": HU._values(g.left), "r": HU._values(g.right)}
    step = expect(arm, rest, rest_at, s2)[lh] - expect(arm, rest, rest_at, s1)[lh]
    check("a longer forearm applied: the hand moved as a whole, the sliders still follow it",
          done == {"FINISHED"} and g.status == "" and np.abs((after - before)[lh] - step).max() < 0.02,
          f"{g.status!r} {np.abs((after - before)[lh] - step).max():.3f}")

    # hand joints moved by something else: the sliders start again
    kept = obj[HU.PROP_REST]
    kept["dna"] = "elsewhere"
    j = kept["joints"]["index_02_l"]
    kept["joints"]["index_02_l"] = [j[0] + 1.0, j[1], j[2]]
    before = XU._basis_coords(obj).copy()
    g.left.knuckle_size = 1.0
    check("hand joints that moved some other way: the sliders start again at 1, the mesh stays, the panel says so",
          "starts again" in g.status and np.array_equal(XU._basis_coords(obj), before)
          and H.Shape.of({f: getattr(g.left, f) for f in H.FIELDS}).neutral()
          and H.Shape.of({f: getattr(g.right, f) for f in H.FIELDS}).neutral(), g.status)

    # a mesh that can't take it
    obj.location.x += 1.0
    before = XU._basis_coords(obj).copy()
    shown = basis(arm)
    g.left.finger_length = 1.2
    check("a body mesh moved in Object Mode: not shown, the mesh unchanged, the panel says why",
          g.status.startswith("Not shown") and "Apply" in g.status and np.array_equal(XU._basis_coords(obj), before),
          g.status)
    obj.location.x -= 1.0
    g.left.finger_length = 1.25
    check("once fixed, the next slider shows every value", g.status == ""
          and np.linalg.norm(basis(arm) - shown, axis=1).max() > 1.0,
          f"{g.status!r} {np.linalg.norm(basis(arm) - shown, axis=1).max():.2f} cm")

    # ------------------------------------------------------------------------------------------------ reset, undo, file
    ctx.view_layer.objects.active = arm
    done = bpy.ops.mfb.hand_shape_reset()
    check("Reset Hands: every slider at 1, the hands as they started", done == {"FINISHED"}
          and np.array_equal(XU._basis_coords(obj), before)
          and H.Shape.of({f: getattr(g.left, f) for f in H.FIELDS}).neutral(),
          np.abs(XU._basis_coords(obj) - before).max())

    if bpy.app.background:
        name = arm.name
        bpy.ops.ed.undo_push(message="Before")
        g.left.palm_width = 1.3
        changed = XU._basis_coords(obj).copy()
        bpy.ops.ed.undo_push(message="Palm Width")
        bpy.ops.ed.undo()
        arm = bpy.data.objects[name]
        g, obj = arm.mfb_hand_shape, mesh(arm)
        check("undo: the slider and the mesh as before", g.left.palm_width == 1.0
              and np.array_equal(XU._basis_coords(obj), before) and not np.array_equal(changed, before))
        g.left.palm_width = 1.3
        bpy.ops.wm.save_mainfile()
        bpy.ops.wm.open_mainfile(filepath=bpy.data.filepath)
        arm = bpy.data.objects[name]
        g, obj = arm.mfb_hand_shape, mesh(arm)
        check("the file opened again: the values and the rest kept", abs(g.left.palm_width - 1.3) < 1e-6
              and abs(g.right.palm_width - 1.3) < 1e-6 and HU.PROP_REST in obj
              and np.array_equal(XU._basis_coords(obj), changed))
        g.left.palm_width = 1.0
        check("... and a slider still works", g.status == "" and np.array_equal(XU._basis_coords(obj), before),
              g.status)


mfb.register()
try:
    main()
except Exception:
    traceback.print_exc()
    check("the suite ran to the end", False)
print(f"{sum(results)}/{len(results)} passed")
