"""Headless test of Neutral From Mesh with Any Topology (Expression Editor, Neutral Pose tab).

blender -b --factory-startup --python tests/blender_wrap_test.py -- <head.dna> <out_dir> [<face.dna> <body.dna>]

The source is the head itself reshaped, without its inside, triangulated and decimated: no MetaHuman topology left.
Its landmarks are where the reshaped head has them. After the wrap the head has its shape, the rig's controls still
move the face, the eyes and the mouth still close, and the Fit Report is written. With a face and a body DNA, the
same on a character with its body, in centimetres: the neck seam stays on the body, and Face Region Only keeps the
hair of the source out of the skull. Between the two, a head wrapped with Match Joints off: the joints inside the
eyes and the teeth still follow them, at every LOD, wrapped again too, and Joints Matching leaves them there;
the face's own stay. With Same Topology, the eyes, the teeth and the joints inside them stay (#99). Wrapped onto its
own surface, a head keeps its lines, nothing turns over and its eyes and mouth close as they did (#101, #254); a lower
lip's turn pulled off the jaw's hinge, as a wrap of 1.1.0 left it, goes back on it (#101). Landmarks set from a script
(set_landmarks) or from empties (Landmarks From Empties) are stored as clicks store them, and every wrap here runs from
landmarks set_landmarks stored; Place Landmarks with no viewport says what to use instead (#103).
"""
import copy
import sys
import traceback
from pathlib import Path
from types import SimpleNamespace

import bpy
import numpy as np
from mathutils import Matrix, Vector

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "addon"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _testutil import reset_scene  # noqa: E402
import mfb  # noqa: E402
from mfb.blender import expression_ui as XU, fit_report as FR, pose_ui, rig, wrap as BW  # noqa: E402
from mfb.blender.assemble import AssembleOptions, assemble  # noqa: E402
from mfb.core import wrap as W  # noqa: E402
from mfb.core.riglogic import RigLogic  # noqa: E402

head_path, out, *character = sys.argv[sys.argv.index("--") + 1:]
out = Path(out)
out.mkdir(parents=True, exist_ok=True)
results = []
ctx = bpy.context


def check(label, cond, detail=""):
    results.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{' - ' + str(detail) if detail != '' else ''}")


def run(op):
    """The operator's error, or None."""
    try:
        return None if op() == {"FINISHED"} else "cancelled"
    except RuntimeError as exc:                     # an operator's ERROR report raises in background mode
        return str(exc)


def start(name, **options):
    reset_scene()
    bpy.ops.wm.save_as_mainfile(filepath=str(out / f"{name}.blend"))
    arm = assemble(AssembleOptions(name=name, materials=False, **options))["armatures"]["head"]
    st = ctx.scene.mfb_expr
    st.armature, st.mode = arm, "NEUTRAL"
    bpy.ops.mfb.expr_refresh()
    return arm, st, XU._head_mesh(arm)


def reshaped(head_info, p):
    """World-space points of a head of `p`'s size, turned into another one: longer jaw, wider cheeks, other brow and
    nose, a smooth move everywhere."""
    size = head_info.size(p)
    q = (p - p[head_info.vertex["nose_base"]]) / size
    d = np.zeros_like(q)
    d[:, 0] = q[:, 0] * (0.10 * np.exp(-((q[:, 2] + 0.2) / 0.5) ** 2))
    d[:, 2] = np.where(q[:, 2] < 0, 0.12 * q[:, 2], 0.04 * q[:, 2]) + 0.02 * np.sin(4 * q[:, 0] ** 2)
    d[:, 1] = -0.10 * np.exp(-(q[:, 0] / 0.12) ** 2 - ((q[:, 2] - 0.15) / 0.2) ** 2) \
        + 0.05 * np.exp(-((q[:, 2] - 0.6) / 0.2) ** 2) * (q[:, 1] < 0.3)
    return p + d * size


def source_mesh(name, head_info, points, place=None, hair=0.0):
    """A head of another topology with the surface of `points`, its object placed by the matrix `place`."""
    me = bpy.data.meshes.new(name)
    faces = head_info.faces[head_info.outside[head_info.faces].all(1)]
    place = place or Matrix.Identity(4)
    points = np.array(points)
    if hair:                                        # locks over the skull, as a generated model has
        size = head_info.size(points)
        q = (points - points[head_info.vertex["nose_bridge"]]) / size
        over = np.clip((q[:, 2] - 0.55) / 0.1, 0, 1)
        points += hair * size * (over * (1 + np.sin(40 * q[:, 0])) / 2)[:, None] * [0, 0, 1]
    inverse = np.array(place.inverted())
    me.from_pydata((points @ inverse[:3, :3].T + inverse[:3, 3]).tolist(), [], faces.tolist())
    obj = bpy.data.objects.new(name, me)
    ctx.scene.collection.objects.link(obj)
    obj.matrix_world = place
    for kind, options in (("TRIANGULATE", {}), ("DECIMATE", {"ratio": 0.6})):
        mod = obj.modifiers.new(kind, kind)
        for k, v in options.items():
            setattr(mod, k, v)
    ctx.view_layer.update()
    obj.data = bpy.data.meshes.new_from_object(obj.evaluated_get(ctx.evaluated_depsgraph_get()))
    obj.modifiers.clear()
    ctx.view_layer.update()
    return obj


def put_landmarks(obj, shown):
    """The landmarks of a closed mouth, on the source's surface, set as a script sets them (#103)."""
    tree = FR.reference_tree(ctx, obj)
    return BW.set_landmarks(obj, {k: tree.find_nearest(p)[0] for k, p in shown.items() if not k.startswith("line_low")},
                            space="WORLD")


def refused(call, kind):
    """The message of the `kind` exception `call` raises, or None."""
    try:
        call()
    except kind as exc:
        return str(exc)
    return None


class Drawn:
    """Stands in for a panel layout: records the operators drawn."""

    def __init__(self, log):
        self.__dict__["log"] = log

    def __getattr__(self, name):
        def call(*args, **kw):
            if name == "operator":
                self.log.append(args[0])
            return Drawn(self.log)
        return call

    def __setattr__(self, name, value):
        self.__dict__[name] = value


def empty(name, at, parent=None):
    """A selected empty at `at`: in world space, or in its parent's own space. Its matrix_world isn't updated."""
    obj = bpy.data.objects.new(name, None)
    ctx.scene.collection.objects.link(obj)
    obj.parent, obj.location = parent, tuple(at)
    obj.select_set(True)
    return obj


def part(arm, name, lod=0):
    return next(o for o in arm.children if o.type == "MESH" and o.data.name.split(".")[0] == f"{name}_lod{lod}_mesh")


def basis(obj):
    return XU._world(obj, XU._basis_coords(obj))


def misplaced_ear(obj, up):
    """The source's landmark of the left ear's top put `up` (world units) higher: passes, and folds the ear."""
    at = XU._world(obj, BW.landmarks(obj)["ear_top_l"][None])[0] + [0, 0, up]
    return XU._local(obj, np.array(FR.reference_tree(ctx, obj).find_nearest(Vector(at))[0])[None])[0]


def bones(arm):
    return {b.name: np.array(arm.matrix_world @ b.head_local) for b in arm.data.bones}


def moves(dna, rest):
    """(controls, P, 3): how each raw control moves the LOD 0 head."""
    evaluate = RigLogic(dna)
    return {n: W.posed(dna, 0, {n: 1.0}, evaluate) - rest for n in dna.definition.raw_control_names}


def both(stem, *others):
    """An expression of each side: {ARKit name: controls}, `stem` the control's name without its side."""
    return {f"{others[0]}{side}": (stem + side[0],) for side in ("Left", "Right")}


def four(stem):
    return tuple(stem + s for s in ("UL", "UR", "DL", "DR"))


# The 52 expressions of face capture (ARKit's names), as the controls that play each
ARKIT = {
    **both("browDown", "browDown"), "browInnerUp": ("browRaiseInL", "browRaiseInR"),
    **both("browRaiseOuter", "browOuterUp"), "cheekPuff": ("mouthCheekBlowL", "mouthCheekBlowR"),
    **both("eyeCheekRaise", "cheekSquint"), **both("eyeBlink", "eyeBlink"), **both("eyeLookDown", "eyeLookDown"),
    "eyeLookInLeft": ("eyeLookRightL",), "eyeLookInRight": ("eyeLookLeftR",), "eyeLookOutLeft": ("eyeLookLeftL",),
    "eyeLookOutRight": ("eyeLookRightR",), **both("eyeLookUp", "eyeLookUp"), **both("eyeSquintInner", "eyeSquint"),
    **both("eyeWiden", "eyeWide"), "jawForward": ("jawFwd",), "jawLeft": ("jawLeft",), "jawOpen": ("jawOpen",),
    "jawRight": ("jawRight",), "mouthClose": ("jawOpen", *four("mouthLipsTogether")),
    **both("mouthDimple", "mouthDimple"), **both("mouthCornerDepress", "mouthFrown"),
    "mouthFunnel": four("mouthFunnel"), "mouthLeft": ("mouthLeft",), **both("mouthLowerLipDepress", "mouthLowerDown"),
    "mouthPressLeft": ("mouthPressUL", "mouthPressDL"), "mouthPressRight": ("mouthPressUR", "mouthPressDR"),
    "mouthPucker": four("mouthLipsPurse"), "mouthRight": ("mouthRight",),
    "mouthRollLower": ("mouthLowerLipRollInL", "mouthLowerLipRollInR"),
    "mouthRollUpper": ("mouthUpperLipRollInL", "mouthUpperLipRollInR"),
    "mouthShrugLower": ("jawChinRaiseDL", "jawChinRaiseDR"), "mouthShrugUpper": ("jawChinRaiseUL", "jawChinRaiseUR"),
    **both("mouthCornerPull", "mouthSmile"), **both("mouthStretch", "mouthStretch"),
    **both("mouthUpperLipRaise", "mouthUpperUp"), **both("noseWrinkle", "noseSneer"), "tongueOut": ("tongueOut",),
}


def played(arm):
    """{expression: how it moves the head, the eyeballs, the teeth and the tongue in Blender}, on the live rig."""
    parts = [part(arm, n) for n in ("head", "eyeLeft", "eyeRight", "teeth")]

    def shown():
        return np.concatenate([XU._evaluated_coords(ctx, o) for o in parts]).astype(float)
    XU._set_raw(arm, {})
    rest, out = shown(), {}
    for name, controls in ARKIT.items():
        XU._set_raw(arm, {rig.raw_attr_name(f"CTRL_expressions.{c}"): 1.0 for c in controls})
        out[name] = shown() - rest
    XU._set_raw(arm, {})
    return out


def state(arm):
    dna = XU._dna(arm)
    return {"head": basis(XU._head_mesh(arm)), "eye": basis(part(arm, "eyeLeft")), "teeth": basis(part(arm, "teeth")),
            "low": basis(part(arm, "head", 1)), "dna": np.array(dna.meshes[0].positions),
            "bones": np.array(list(bones(arm).values()))}


def same(a, b):
    return max(float(np.abs(a[k] - b[k]).max()) for k in a)


def whole(arm):
    """The character: what `state` gives, the lashes, the stored normals, and the face it shows closing its eyes."""
    dna = XU._dna(arm)
    keys = [dna.definition.mesh_names.index(f"{n}_mesh") for n in ("head_lod0", "head_lod1", "eyelashes_lod0")]
    out = {**state(arm), "lashes": basis(part(arm, "eyelashes"))}
    for k in keys:
        out[f"normals {k}"] = np.asarray(dna.meshes[k].normals, float)
        out[f"normals' places {k}"] = np.asarray(dna.meshes[k].layout_normals, float)
    XU._set_raw(arm, {rig.raw_attr_name(n): 1.0 for n in W.BLINK})
    out["posed"] = XU._evaluated_coords(ctx, XU._head_mesh(arm)).astype(float)
    XU._set_raw(arm, {})
    return out


def apart(a, b):
    """How far two characters are from each other, at most, in each of what `whole` gives; nothing: as good as same."""
    off = {k: float(np.abs(a[k] - b[k]).max()) if a[k].shape == b[k].shape else np.inf for k in a}
    return {k: f"{v:.1e}" for k, v in off.items() if v > (1e-3 if k.startswith("normals") or k == "dna" else 1e-5)}


mfb.register()
try:
    # ------------------------------------------------------------------ a head alone, in metres
    arm, st, head = start("wrap", head_dna=head_path, lods={0, 1})
    old_dna = XU._dna(arm)
    info = W.Head(old_dna.meshes[0])
    p = basis(head)
    size = info.size(p)
    want = reshaped(info, p)
    place = Matrix.Translation((0.3, -0.2, 0.1)) @ Matrix.Rotation(0.7, 4, "Z") @ Matrix.Scale(0.01, 4)
    source = source_mesh("source", info, want, place)
    print(f"source: {len(source.data.vertices)} vertices, {len(source.data.polygons)} faces; the head "
          f"{len(head.data.vertices)}")
    check("the source has no MetaHuman topology", len(source.data.vertices) != len(head.data.vertices)
          and all(len(f.vertices) == 3 for f in source.data.polygons))
    untouched = state(arm)
    st.source_mesh = source
    check("Same Topology is the default", st.source_topology == "SAME")
    err = run(bpy.ops.mfb.expr_neutral_from_mesh)
    check("which refuses the source and points to Any Topology", err and "pick Any Topology" in err, err)
    st.source_topology = "ANY"
    err = run(bpy.ops.mfb.expr_neutral_from_mesh)
    check("Any Topology without landmarks: refused, the first one named", err and W.LANDMARKS[0].label in err, err)
    check("counted for the panel", BW.counts(source) == (0, 0))

    # meshes the wrap changes or removes can't be what it wraps onto
    twin = source.copy()
    twin.data = part(arm, "head", 1).data
    built = source.copy()
    built[XU.G.PROP_BUILT] = "a preview"
    for what, obj in (("the head", head), ("a lower LOD of the head", part(arm, "head", 1)),
                      ("an eyeball", part(arm, "eyeLeft")), ("an object sharing a lower LOD's mesh", twin),
                      ("a mesh a game LOD preview built", built)):
        if obj.name not in ctx.scene.objects:
            ctx.scene.collection.objects.link(obj)
        ctx.view_layer.update()
        st.source_mesh = obj
        err = run(bpy.ops.mfb.expr_neutral_from_mesh)
        check(f"{what} as the source: refused", err and "own meshes" in err, err)
    for obj in (twin, built):
        bpy.data.objects.remove(obj)
    st.source_mesh = source

    # placing landmarks: what a click does, without the mouse
    setup = BW._Setup(ctx)
    tool = SimpleNamespace(setup=setup, source=source, placed={}, at=0)
    shown = info.shown(want)
    tree = FR.reference_tree(ctx, source)
    guess_off = []
    for _ in range(len(W.NEEDED)):
        key = W.KEYS[tool.at]
        while key.startswith("line_low"):
            tool.at += 1
            key = W.KEYS[tool.at]
        guess_off.append(np.linalg.norm(BW.MFB_OT_wrap_landmarks._guess(tool) - shown[key]) / size)
        BW.MFB_OT_wrap_landmarks.place(tool, tree.find_nearest(shown[key])[0])
    stored = BW.landmarks(source)
    check("each click stores a landmark on the source and asks for the next one", len(stored) == len(W.NEEDED)
          and list(stored) == [k for k in W.KEYS if k in W.NEEDED], len(stored))
    check("the circle shows about where the next one goes", max(guess_off[5:]) < 0.12,
          f"up to {max(guess_off[5:]):.2f} of the face off, {np.median(guess_off):.3f} in the middle")
    check("counted for the panel, the optional ones apart", BW.counts(source) == (len(W.NEEDED), 0))

    # from a script or in background mode (#103): Place Landmarks says what to use instead, and changes nothing
    clicked = BW.landmarks(source)
    for how in ("EXEC_DEFAULT", "INVOKE_DEFAULT"):
        err = run(lambda: bpy.ops.mfb.expr_wrap_landmarks(how))
        check(f"Place Landmarks with no viewport ({how}): an error says what to use", err and "set_landmarks" in err
              and "Landmarks From Empties" in err, err)
    for where, area in (("no area", None), ("a Text Editor", SimpleNamespace(type="TEXT_EDITOR"))):
        said = []
        done = BW.MFB_OT_wrap_landmarks.invoke(SimpleNamespace(report=lambda kind, text: said.append((kind, text))),
                                               SimpleNamespace(area=area), None)
        check(f"Place Landmarks invoked outside a 3D Viewport ({where}, a script's INVOKE_DEFAULT in a window): the "
              "same error", done == {"CANCELLED"} and said == [({"ERROR"}, BW.NO_VIEWPORT)]
              and "set_landmarks" in BW.NO_VIEWPORT, said)
    check("and nothing is placed", BW.landmarks(source).keys() == clicked.keys() and all(
        np.array_equal(BW.landmarks(source)[k], clicked[k]) for k in clicked))

    # set_landmarks: world-space points stored in the source's own space, the keys still missing returned
    on = {k: np.array(tree.find_nearest(p)[0]) for k, p in shown.items() if not k.startswith("line_low")}
    left = BW.set_landmarks(source, on, space="WORLD")
    stored = BW.landmarks(source)
    back = max(float(np.abs(XU._world(source, stored[k][None])[0] - on[k]).max()) for k in on) / size
    check("set_landmarks in WORLD: stored in the source's own space (in 32-bit floats), and none missing", left == []
          and list(stored) == [k for k in W.KEYS if k in on] and back < 1e-6 and
          float(np.abs(stored["chin"] - on["chin"]).max()) > size, f"{left}, {back:.1e} of the face back")
    raw = source[BW.PROP_LANDMARKS].to_dict()
    check("stored as the docs say: {key: [x, y, z]}", raw.keys() == stored.keys() and all(
        isinstance(v, list) and len(v) == 3 and all(isinstance(c, float) for c in v) for v in raw.values()))
    check("in LOCAL, as they are stored", BW.set_landmarks(source, stored) == [] and all(
        np.array_equal(BW.landmarks(source)[k], stored[k]) for k in stored))
    left = BW.set_landmarks(source, {k: stored[k] for k in W.NEEDED[:10]})
    check("they take the place of those placed before; the rest needed comes back in order",
          left == list(W.NEEDED[10:]) and list(BW.landmarks(source)) == list(W.NEEDED[:10]), left)
    left = BW.set_landmarks(source, {**stored, "line_low_c": stored["chin"]})
    check("one of the open mouth's three: the other two come back", left == ["line_low_l", "line_low_r"], left)
    BW.set_landmarks(source, stored)
    flat = source.matrix_world.copy()
    for what, call, kind, word in (
            ("a key that isn't a landmark's", lambda: BW.set_landmarks(source, {**stored, "eye_in_L": on["chin"]}),
             ValueError, "'eye_in_l'"),
            ("a point of two numbers", lambda: BW.set_landmarks(source, {"chin": (0.0, 1.0)}), ValueError, "chin"),
            ("a point that isn't finite", lambda: BW.set_landmarks(source, {"chin": (0.0, float("nan"), 0.0)}),
             ValueError, "finite"),
            ("text for a point", lambda: BW.set_landmarks(source, {"chin": "abc"}), ValueError, "finite"),
            ("another space", lambda: BW.set_landmarks(source, stored, space="GLOBAL"), ValueError, "WORLD"),
            ("an object that isn't a mesh", lambda: BW.set_landmarks(arm, stored), TypeError, "not a mesh"),
            ("a list for the points", lambda: BW.set_landmarks(source, []), TypeError, "give a dict"),
            ("keys alone, from an iterator", lambda: BW.set_landmarks(source, iter(["chin"])), TypeError,
             "give a dict"),
            ("a source scaled to nothing, in WORLD", lambda: (setattr(source, "matrix_world", Matrix.Diagonal(
                (0.0, 0.0, 0.0, 1.0))), BW.set_landmarks(source, on, space="WORLD")), ValueError, "scaled to nothing")):
        err = refused(call, kind)
        source.matrix_world = flat
        check(f"set_landmarks, {what}: refused, nothing changed", err and word in err
              and all(np.array_equal(BW.landmarks(source)[k], stored[k]) for k in stored)
              and len(BW.landmarks(source)) == len(stored), err)
    twin = source.copy()
    twin.data = source.data.copy()
    twin.pop(BW.PROP_LANDMARKS)                     # copied with the object
    check("the stored property of another source serves as points", BW.set_landmarks(
        twin, source[BW.PROP_LANDMARKS]) == [] and all(np.array_equal(BW.landmarks(twin)[k], stored[k]) for k in stored)
          and BW.landmarks(twin).keys() == stored.keys())
    twin.matrix_world = Matrix.Translation((0.3, 0.0, 0.1)) @ Matrix.Rotation(0.4, 4, "Z") @ source.matrix_world
    ctx.view_layer.update()
    BW.set_landmarks(twin, source[BW.PROP_LANDMARKS])
    moved = max(float(np.linalg.norm(XU._world(twin, BW.landmarks(twin)[k][None])[0] - XU._world(
        source, stored[k][None])[0])) for k in stored) / size
    BW.set_landmarks(twin, {k: source.matrix_world @ Vector(p) for k, p in BW.landmarks(source).items()}, space="WORLD")
    back = max(float(np.linalg.norm(XU._world(twin, BW.landmarks(twin)[k][None])[0] - XU._world(
        source, stored[k][None])[0])) for k in stored) / size
    check("... in that head's own space: on a head moved and turned, they move with it; through the other's transform, "
          "in WORLD, as the docs say, they land where they were", moved > 0.5 and back < 1e-5,
          f"{moved:.2f} and {back:.1e} of the face off")
    mesh = twin.data
    bpy.data.objects.remove(twin)
    bpy.data.meshes.remove(mesh)
    check("{} removes them all", BW.set_landmarks(source, {}) == list(W.NEEDED)
          and BW.PROP_LANDMARKS not in source)

    # Landmarks From Empties: where the empties are, a script having just made them; a copy's .001 left out
    for obj in ctx.selected_objects:
        obj.select_set(False)
    ear = "ear_top_l"
    BW.set_landmarks(source, {ear: on[ear]}, space="WORLD")
    made = [empty("nose_tip.001", on["nose_tip"]), empty("chin", XU._local(source, on["chin"][None])[0], source),
            *(empty(k, p) for k, p in on.items() if k not in ("nose_tip", "chin", ear)), empty("Empty", on["chin"])]
    source.select_set(True)
    err = run(bpy.ops.mfb.expr_wrap_from_empties)
    got = BW.landmarks(source)
    off = max(float(np.linalg.norm(XU._world(source, got[k][None])[0] - on[k])) for k in on) / size
    check("Landmarks From Empties: each where its empty is, parented, copied or not; the others stay", err is None
          and got.keys() == on.keys() and off < 1e-5, err or f"{len(got)} placed, up to {off:.1e} of the face off")
    check("the status line counts them and names what it left out", st.status.startswith(
        f"Landmarks on {source.name}: {len(on) - 1} from empties, {len(on)} placed. Ready to wrap")
          and st.status.endswith("Left out, not named after a landmark: 'Empty'"), st.status)
    err = run(lambda: bpy.ops.mfb.expr_wrap_from_empties(replace=True))
    check("with Replace, only the empties' stay", err is None and set(BW.landmarks(source)) == set(on) - {ear}, err)
    prop = bpy.ops.mfb.expr_wrap_from_empties.get_rna_type().properties["replace"]
    check("Replace is off at every run, never remembered from the last (the panel's button, Adjust Last Operation)",
          prop.is_skip_save and prop.default is False)
    made.append(empty("chin.001", on["chin"]))
    before = BW.landmarks(source)
    err = run(bpy.ops.mfb.expr_wrap_from_empties)
    check("two empties for one landmark: refused, nothing changed", err and "chin and chin.001" in err
          and BW.landmarks(source).keys() == before.keys(), err)
    for obj in made:
        bpy.data.objects.remove(obj)
    err = run(bpy.ops.mfb.expr_wrap_from_empties)
    check("no empty named after a landmark: refused", err and "Select empties named after" in err, err)
    marker = bpy.data.objects.new("chin", bpy.data.meshes.new("chin"))
    ctx.scene.collection.objects.link(marker)
    marker.select_set(True)
    wrong = [empty(k, on["chin"]) for k in ("Nose_Tip", "eye_in_L.001")]
    before = BW.landmarks(source)
    err = run(bpy.ops.mfb.expr_wrap_from_empties)
    tail = (". Not named after a landmark: 'Nose_Tip' (did you mean 'nose_tip'?), 'eye_in_L.001' (did you mean "
            "'eye_in_l'?); not an empty: 'chin' (a mesh)")
    check("only empties named with the wrong case: refused, naming them with the key each is closest to, and a marker "
          "that isn't an empty", err and err.rstrip().endswith(tail) and BW.landmarks(source).keys() == before.keys(),
          err)
    wrong += [empty(k, on["chin"]) for k in ("Empty", "Empty.001", "Empty.002")] + [empty("nose_tip", on["nose_tip"])]
    err = run(bpy.ops.mfb.expr_wrap_from_empties)
    check("... and with one right: placed, three of those left out named on the status line, those close to a key "
          "first, the others counted", err is None and st.status.endswith(
              "Left out, not named after a landmark: 'Nose_Tip' (did you mean 'nose_tip'?), 'eye_in_L.001' (did you "
              "mean 'eye_in_l'?), 'Empty' and 2 more; not an empty: 'chin' (a mesh)"), err or st.status)
    for obj in wrong:
        bpy.data.objects.remove(obj)
    mesh = marker.data
    bpy.data.objects.remove(marker)
    bpy.data.meshes.remove(mesh)
    check("these leave the character as it was", same(untouched, state(arm)) < 1e-6 and XU._dna(arm) is old_dna)
    for obj in ctx.selected_objects:
        obj.select_set(False)
    check("a script's landmarks are ready to wrap", put_landmarks(source, shown) == [])
    drawn = []
    XU._draw_landmarks(Drawn(drawn), st)
    check("the panel has Landmarks From Empties between Place Landmarks and the cross", [
        o for o in drawn if o.startswith("mfb.expr_wrap")] == ["mfb.expr_wrap_landmarks", "mfb.expr_wrap_from_empties",
                                                                "mfb.expr_wrap_clear"], drawn)

    # what stops it, nothing changed
    stay = source.matrix_world.copy()
    for what, matrix, word in (("away from the head", Matrix.Translation((0, 0, 0.5)) @ stay, "move it over"),
                               ("turned", stay @ Matrix.Rotation(1.5, 4, "Z"), "turn")):
        source.matrix_world = matrix
        ctx.view_layer.update()
        err = run(bpy.ops.mfb.expr_neutral_from_mesh)
        check(f"a source {what}: refused (its landmarks went with it)", err and word in err, err)
    source.matrix_world = stay
    kept = np.zeros(len(source.data.vertices) * 3)
    source.data.vertices.foreach_get("co", kept)
    co = kept.reshape(-1, 3).copy()
    tip = BW.landmarks(source)["nose_tip"]
    near = np.linalg.norm(co - tip, axis=1) < 2.0
    co[near] += (stay.to_3x3().inverted() @ Matrix.Identity(3)).to_scale()[0] * 0.02 * np.array([0, 0.5, 0.5])
    source.data.vertices.foreach_set("co", co.ravel())
    source.data.update()
    ctx.view_layer.update()
    err = run(bpy.ops.mfb.expr_neutral_from_mesh)
    check("a source sculpted since its landmarks: refused", err and "changed under its landmarks" in err, err)
    source.data.vertices.foreach_set("co", kept)
    source.data.update()
    ctx.view_layer.update()
    lifted = BW.landmarks(source)
    BW.set_landmarks(source, {**lifted, "chin": XU._local(source, (XU._world(source, lifted["chin"][None])[0]
                                                                   + [0.0, -0.08 * size, 0.0])[None])[0]})
    err = run(bpy.ops.mfb.expr_neutral_from_mesh)
    check("a landmark a script set off the surface: refused, and named", err and "off its surface" in err
          and W.LANDMARKS[2].label in err, err)
    BW.set_landmarks(source, lifted)
    source.hide_viewport = True
    ctx.view_layer.update()
    err = run(bpy.ops.mfb.expr_neutral_from_mesh)
    check("a source the view layer doesn't show: refused", err and "isn't evaluated" in err, err)
    source.hide_viewport = False
    ctx.view_layer.update()
    check("none of these changed the character", same(untouched, state(arm)) == 0 and XU._dna(arm) is old_dna)
    written = pose_ui.write_dna

    def full(dna, path, *a, **k):
        raise OSError("disk full")
    pose_ui.write_dna = full
    try:
        err = run(bpy.ops.mfb.expr_neutral_from_mesh)
    finally:
        pose_ui.write_dna = written
    check("one that can't write gives back the head, eyes, teeth, lower LODs, bones and DNA", err and "disk full" in err
          and same(untouched, state(arm)) < 1e-6 and XU._dna(arm) is old_dna, (err or "ran").splitlines()[0])

    # the wrap
    check("52 expressions", len(ARKIT) == 52, len(ARKIT))
    played_before = played(arm)
    eyes_before, bones_before = basis(part(arm, "eyeLeft")), bones(arm)
    err = run(bpy.ops.mfb.expr_neutral_from_mesh)
    check("no face turned over", "turned over" not in st.status, st.status)
    check("the wrap runs", err is None, err or st.status)
    dna, new = XU._dna(arm), basis(head)
    report = dict(arm[FR.PROP_REPORT]) if FR.PROP_REPORT in arm else {}
    check("the Fit Report is written, against the source", report.get("reference") == source.name
          and report["median_mm"] < 0.05 and st.status.startswith(f"Fit to {source.name}: "), report)
    face = FR._region(head, dna.meshes[0])[0] & info.outside        # the source has no inside to measure against
    fit = FR.distances_mm(FR.reference_tree(ctx, source), new[face])
    check("the outside of the face is on the source", np.percentile(fit, 90) < 0.1 and fit.max() < 2.0,
          f"p90 {np.percentile(fit, 90):.3f} mm, max {fit.max():.2f}")
    off = np.linalg.norm(new - want, axis=1)[info.outside] * 1000
    check("each vertex is near where the reshaped head has it", np.median(off) < 1.5, f"median {np.median(off):.2f} mm, "
                                                                                     f"p95 {np.percentile(off, 95):.2f}")
    space = XU._space(arm, dna)
    check("the DNA has the same neutral", np.abs(XU._to_blender(space, dna.meshes[0].positions)
                                                 - XU._basis_coords(head)).max() < 1e-6)
    check("the neck's edge stays", np.abs(new[info.seam] - p[info.seam]).max() < 1e-6)
    check("the head keeps its vertices and faces", len(head.data.vertices) == info.count
          and len(head.data.polygons) == len(info.faces))
    low = basis(part(arm, "head", 1))
    check("the lower LOD follows", np.percentile(FR.distances_mm(FR.reference_tree(ctx, head), low), 90) < 1.5
          and np.abs(low - untouched["low"]).max() > 2e-3)
    ball, after = basis(part(arm, "eyeLeft")), bones(arm)
    ratio = np.ptp(ball, axis=0) / np.ptp(eyes_before, axis=0)
    check("the eyeball keeps its shape and moves with its bone", np.ptp(ratio) < 1e-3 and 0.9 < ratio[0] < 1.2
          and np.abs((after["FACIAL_L_Eye"] - ball.mean(0)) - ratio[0] * (
              bones_before["FACIAL_L_Eye"] - eyes_before.mean(0))).max() < 1e-5,
          f"x{ratio[0]:.3f}, moved {1000 * np.linalg.norm(after['FACIAL_L_Eye'] - bones_before['FACIAL_L_Eye']):.1f} mm")
    lid = new[info.loops["lid_l"]]
    was = p[info.loops["lid_l"]]
    share = [np.linalg.norm(e - b.mean(0), axis=1) / np.ptp(b[:, 0]) for e, b in ((lid, ball), (was, eyes_before))]
    check("the lids lie over it as before", np.abs(share[0] - share[1]).max() < 0.03, np.abs(share[0] - share[1]).max())
    lips = (new - p)[info.loops["line"]].mean(0)
    teeth = (basis(part(arm, "teeth")) - untouched["teeth"]).mean(0)
    check("the teeth follow the mouth", np.linalg.norm(teeth - lips) < 0.15 * size and np.linalg.norm(teeth) > 1e-3,
          f"lips {np.round(1000 * lips, 1)}, teeth {np.round(1000 * teeth, 1)} mm")

    # every expression still plays, on the live rig and on the DNA
    played_after = played(arm)
    size_of = {n: (np.linalg.norm(m), np.linalg.norm(played_after[n])) for n, m in played_before.items()}
    far = {n: 1000 * np.linalg.norm(m, axis=1).max() for n, m in played_after.items()}
    times = {n: b / a for n, (a, b) in size_of.items()}
    alike = {n: float((played_before[n] * played_after[n]).sum() / (a * b)) for n, (a, b) in size_of.items()}
    check("each of the 52 moves the live face as much as before, the same way", min(far.values()) > 1.0
          and min(times.values()) > 0.85 and max(times.values()) < 1.2 and min(alike.values()) > 0.97,
          f"{min(times.values()):.2f} to {max(times.values()):.2f} times, cosine {min(alike.values()):.3f} or more, "
          f"the smallest {min(far, key=far.get)} {min(far.values()):.1f} mm")
    rest_old = np.asarray(old_dna.meshes[0].positions, float)
    rest_new = np.asarray(dna.meshes[0].positions, float)
    before, now = moves(old_dna, rest_old), moves(dna, rest_new)
    ratios = {n: float(np.linalg.norm(now[n]) / np.linalg.norm(m)) for n, m in before.items()
              if np.linalg.norm(m, axis=1).max() > 0.05}
    turn = {n: float((now[n] * before[n]).sum() / (np.linalg.norm(now[n]) * np.linalg.norm(before[n]))) for n in ratios}
    check(f"each of the {len(ratios)} controls that moves the face moves it as much, the same way", len(ratios) > 100
          and min(ratios.values()) > 0.7 and max(ratios.values()) < 1.5 and min(turn.values()) > 0.9,
          f"{min(ratios.values()):.2f} to {max(ratios.values()):.2f} times, cosine {min(turn.values()):.3f} or more")
    for names in (W.BLINK, W.LIPS, ("CTRL_expressions.mouthCornerPullL", "CTRL_expressions.browRaiseInR")):
        XU._set_raw(arm, {rig.raw_attr_name(n): 1.0 for n in names})
        live = XU._evaluated_coords(ctx, head)
        told = XU._to_blender(space, W.posed(dna, 0, dict.fromkeys(names, 1.0)))
        check(f"the live rig gives what is measured: {names[0].split('.')[1]}...", np.abs(live - told).max() < 2e-5
              and np.abs(live - XU._basis_coords(head)).max() > 2e-3, f"{np.abs(live - told).max():.1e} m")
    XU._set_raw(arm, {})
    gaps = W.closing(dna, 0, info)
    check("the eyes and the mouth still close", len(gaps) == 3 and all(v[1] < W.WIDE[k] for k, v in gaps.items())
          and "The eyes and mouth close" in st.status, {k: f"{10 * v[0]:.2f} mm" for k, v in gaps.items()})

    # again: nothing to change, and the source stays a source
    named = arm["mfb_head_dna"]
    err = run(bpy.ops.mfb.expr_neutral_from_mesh)
    check("the same wrap again changes nothing", err == "cancelled" and np.abs(basis(head) - new).max() < 1e-7, err)
    once = whole(arm)
    check("and the armature names the same working copy", arm["mfb_head_dna"] == named)
    keys = BW.landmarks(source)
    bad = {**keys, "lid_low_l1": keys["lid_low_l1"] + 0.6 * (keys["lid_up_l1"] - keys["lid_low_l1"]) * -1}
    BW._store(source, bad)
    err = run(bpy.ops.mfb.expr_neutral_from_mesh)
    check("a lower lid placed too low: applied, with the gap left", err is None and "left eye" in st.status
          and "Gaps left when closed" in st.status, err or st.status)

    BW._store(source, keys)
    err = run(bpy.ops.mfb.expr_neutral_from_mesh)
    check("placed right again: the eyes close", err is None and "The eyes and mouth close" in st.status, err or st.status)

    # each wrap takes the place of the one before: it starts from the head, and the DNA, as they were before the first
    def turned_over():
        return W.folds(info, p, basis(head)).sum()

    def wrapped(points, **options):
        """Wrap with these landmarks and options; gives the error and the character."""
        for k, v in options.items():
            setattr(st, k, v)
        BW._store(source, points)
        return run(bpy.ops.mfb.expr_neutral_from_mesh), whole(arm)

    def found():                                    # undo makes every Python reference stale
        a, h, s = (bpy.data.objects[n] for n in names)
        ctx.view_layer.update()
        return a, h, s, ctx.scene.mfb_expr
    names = arm.name, head.name, source.name
    clean = whole(arm)
    check("a lid corrected: the character is as if its landmark had been right at once", not apart(clean, once),
          apart(clean, once))
    clean_path, from_clean = arm["mfb_head_dna"], arm[BW.PROP_FROM].to_dict()
    clean_file = Path(clean_path).read_bytes()
    bpy.ops.ed.undo_push(message="Before the wrap")
    wrong = {**keys, "ear_top_l": misplaced_ear(source, 0.12 * size)}
    err, folded = wrapped(wrong)
    first = turned_over()
    check("an ear's landmark in the wrong place: applied, the faces turned over told", err is None and first > 0
          and f"{first} faces turned over, most near: {BW.LABEL['ear_top_l']}" in st.status, f"{first} / {err or st.status}")
    folded_path = arm["mfb_head_dna"]
    check("each wrap writes a working copy of its own, the one before as it was", folded_path != clean_path
          and Path(clean_path).read_bytes() == clean_file, f"{Path(clean_path).name}, {Path(folded_path).name}")

    # undo: the head and its DNA
    check("the two differ in all of it", all(np.abs(folded[k] - clean[k]).max() > 1e-4 for k in (
        "head", "low", "dna", "bones", "normals 0", "posed")), apart(clean, folded))
    bpy.ops.ed.undo_push(message="Neutral From Mesh")
    bpy.ops.ed.undo()
    arm, head, source, st = found()
    back = whole(arm)
    check("undone: the character, its DNA and how it moves are those before the wrap", not apart(clean, back)
          and arm["mfb_head_dna"] == clean_path and arm[BW.PROP_FROM].to_dict() == from_clean, apart(clean, back))
    bpy.ops.ed.redo()
    arm, head, source, st = found()
    back = whole(arm)
    check("redone: those after it", not apart(folded, back) and arm["mfb_head_dna"] == folded_path, apart(folded, back))

    # folds are told until they are gone
    st.status = ""
    err, again = wrapped(wrong)
    check("the same landmarks again: nothing changes, told again", err == "cancelled" and not apart(folded, again)
          and f"{first} faces turned over" in st.status, f"{err} / {st.status}")
    heard = []
    listen = SimpleNamespace(report=lambda kind, text: heard.append(text))
    for what in ("", ", the neutral edited since"):
        if what:
            XU._set_basis(head, XU._basis_coords(head) + np.where(
                np.arange(info.count) == info.vertex["chin"], 1e-3, 0)[:, None])
            check("the neutral edited", run(bpy.ops.mfb.expr_apply_neutral) is None)
        record = arm[BW.PROP_FROM].to_dict()
        other, teeth, held = out / "other.dna", out / "teeth.dna", XU.read_dna(record["dna"])
        other.write_bytes(clean_file)
        for k, name in enumerate(held.definition.mesh_names):
            if name.startswith("teeth"):
                held.meshes[k].positions = held.meshes[k].positions + np.float32(1.0)
        written(held, teeth)
        for gone, path in (("gone", out / "gone.dna"), ("another one", other), ("with other teeth only", teeth)):
            arm[BW.PROP_FROM] = {**record, "dna": str(path)}
            heard.clear()
            last, points, _ = BW._start(listen, BW._Setup(ctx))
            check(f"the DNA from before the first wrap {gone}{what}: told, the next starts from the head as it is",
                  last is None and np.abs(points - basis(head)).max() < 1e-6 and path.name in "".join(heard), heard)
        arm[BW.PROP_FROM] = record
    err, again = wrapped(wrong)
    check("with it, the faces still turned over are told", err is None and turned_over() == first
          and f"{first} faces turned over" in st.status, f"{turned_over()} / {err or st.status}")
    mine = arm["mfb_head_dna"]
    pose_ui.write_dna = full
    try:
        err, again = wrapped(keys)
    finally:
        pose_ui.write_dna = written
    check("one that can't write leaves the character, and the working copy it names", err and "disk full" in err
          and not apart(folded, again) and arm["mfb_head_dna"] == mine, apart(folded, again))
    err, again = wrapped(keys)
    check("corrected: none turned over, none told, the character as without the mistake", err is None and not turned_over()
          and "turned over" not in st.status and not apart(clean, again), f"{err or st.status} / {apart(clean, again)}")

    # an option turned on after a wrap without it (an ear's landmark doesn't move the eyes or the teeth, so their joints
    # stay too: a wrap that moves them, with Match Joints off, is checked further down)
    off, on = dict(match_joints=False, transfer_lods=False), dict(match_joints=True, transfer_lods=True)
    err, again = wrapped(wrong, **off)
    check("without Match Joints and Update Lower LODs, they stay", err is None and np.abs(again["head"] - clean["head"]).max()
          > 1e-3 and not {"low", "bones", "normals 1"} & set(apart(clean, again)), err or apart(clean, again))
    err, again = wrapped(keys, **on)
    check("both on and the landmark corrected: the character as with them at once", err is None and not apart(clean, again),
          err or apart(clean, again))
    wrapped(wrong, **off)
    err, again = wrapped(wrong, **on)
    check("both on with the same landmarks: too", err is None and not apart(folded, again), err or apart(folded, again))
    err, again = wrapped(keys)
    check("and back", err is None and not apart(clean, again), err or apart(clean, again))

    # an open mouth's three landmarks go together: the panel, the tool and the wrap say the same
    low = {k: v for k, v in zip(W.LOWER_LIP, [W.Head(XU._dna(arm).meshes[0]).shown(basis(head))[k] for k in W.LOWER_LIP])}
    full = BW.landmarks(source)
    check("all the needed ones: ready", BW.to_place(full) == "")
    some = {**full, "line_low_c": XU._local(source, low["line_low_c"][None])[0]}
    BW._store(source, some)
    said, err = BW.to_place(BW.landmarks(source)), run(bpy.ops.mfb.expr_neutral_from_mesh)
    check("one of the open mouth's three: not ready, and refused", "2 other landmarks" in said
          and err and "lower lip takes its three landmarks" in err, f"{said} / {err}")
    BW._store(source, full)

    # what it says about closing
    told = {"left eye": (0.10, 0.01), "right eye": (0.30, 0.03), "mouth": (0.15, 0.015)}
    check("a wide gap is given in mm, and warned about", BW.closing_note(told, 10.0, True)[0] ==
          "Gaps left when closed: right eye 3.0 mm" and "right eye 3.0 mm" in BW.closing_note(told, 10.0, True)[1])
    note, warning = BW.closing_note({"mouth": told["mouth"]}, 10.0, True)
    check("eyes that can't be checked aren't said to close", note.startswith("Closes: mouth. Closing not checked")
          and "left eye, right eye" in note and "left eye, right eye" in warning, note)
    note, warning = BW.closing_note({}, 10.0, True)
    check("nor anything with no controls at all", "lose" not in note.replace("Closing not checked", "")
          and "left eye, right eye, mouth" in warning, note)
    check("a head without its blend shapes: told", "assembled without its blend shapes" in BW.closing_note(
        told, 10.0, False)[0])
    check("Clear Landmarks", run(bpy.ops.mfb.expr_wrap_clear) is None and BW.PROP_LANDMARKS not in source)

    # ------------------------------------------------------------------ Match Joints off: the eyes' and teeth's joints
    # go with them all the same, at every LOD, and Joints Matching leaves them there (#99); the face's own stay
    arm, st, head = start("wrap_joints_off", head_dna=head_path, lods={0, 1})
    dna = XU._dna(arm)
    info = W.Head(dna.meshes[0])
    p = basis(head)
    want = reshaped(info, p)
    source = source_mesh("source_off", info, want)
    put_landmarks(source, info.shown(want))
    st.source_mesh, st.source_topology, st.match_joints, st.transfer_lods = source, "ANY", False, False
    names, meshes = dna.definition.joint_names, dna.definition.mesh_names

    def skin(*parts):
        return {names[j] for k, m in enumerate(meshes) if m.split("_lod")[0] in parts and dna.meshes[k] is not None
                for w, js in zip(dna.meshes[k].skin_weights, dna.meshes[k].skin_joints) for j in js[w > 0]}
    on_head = {names[j] for w, js in zip(dna.meshes[0].skin_weights, dna.meshes[0].skin_joints) for j in js[w > 0]}
    before = bones(arm)
    was = {n: basis(part(arm, *n)) for n in (("eyeLeft",), ("eyeLeft", 1), ("teeth",), ("teeth", 1), ("head", 1))}
    centre = (was["eyeLeft",].min(0) + was["eyeLeft",].max(0)) / 2
    radius = np.linalg.norm(was["eyeLeft",] - centre, axis=1).mean()
    in_eye = [n for n in names if n not in on_head and np.linalg.norm(before[n] - centre) < radius]
    # a joint of the teeth's at the very place of one of the face's is the jaw's hinge (the lower lip's turn): it goes
    # with the jaw, not the teeth (#101)
    hinge = {n: o for n in skin("teeth", "saliva") - on_head for o in on_head
             if np.linalg.norm(before[n] - before[o]) < 1e-6}
    in_teeth = sorted(skin("teeth", "saliva") - on_head - set(hinge))

    def kept(joints, which):
        """How far the joints are, at most, from where the part's own scale and move takes them; and that scale."""
        now, then = basis(part(arm, *which)), was[which]
        scale = float(np.ptp(now, axis=0)[0] / np.ptp(then, axis=0)[0])
        after = bones(arm)
        return max(float(np.abs((after[n] - now.mean(0)) - scale * (before[n] - then.mean(0))).max())
                   for n in joints), scale

    def face_moved():
        after = bones(arm)
        return max(float(np.abs(after[n] - before[n]).max()) for n in on_head)
    err = run(bpy.ops.mfb.expr_neutral_from_mesh)
    check("Match Joints and Update Lower LODs off: wrapped", err is None, err or st.status)
    off, scale = kept(in_eye, ("eyeLeft",))
    moved = 1000 * np.linalg.norm(bones(arm)["FACIAL_L_Eye"] - before["FACIAL_L_Eye"])
    check("the joints inside the eyeball move with it: the eye turns about its centre", "FACIAL_L_Eye" in in_eye
          and off < 1e-5 and moved > 0.1, f"{', '.join(in_eye)}: up to {off:.1e} m off, x{scale:.3f}, "
                                          f"the eye moved {moved:.1f} mm")
    off, _ = kept(in_eye, ("eyeLeft", 1))
    check("and the eyeball of the lower LOD with them, which shares them", off < 1e-5, f"up to {off:.1e} m off")
    off, scale = kept(in_teeth, ("teeth",))
    low, _ = kept(in_teeth, ("teeth", 1))
    check("so do the teeth's and the tongue's, the lower LODs' too, with the teeth at every LOD", {
        "FACIAL_C_TeethUpper", "FACIAL_C_Tongue3"} <= set(in_teeth) and max(off, low) < 1e-5 and np.abs(
        bones(arm)["FACIAL_C_TeethUpper"] - before["FACIAL_C_TeethUpper"]).max() > 1e-4,
          f"{len(in_teeth)} joints, up to {max(off, low):.1e} m off, x{scale:.3f}")
    check("the face's own joints and the head's lower LOD stay where they were", face_moved() < 1e-7
          and np.abs(basis(part(arm, "head", 1)) - was["head", 1]).max() < 1e-7,
          f"{len(on_head)} joints, up to {face_moved():.1e} m")

    # the next wrap takes its place, its eyes and teeth elsewhere: their joints go there, from where they are now
    ball = basis(part(arm, "eyeLeft"))
    source.matrix_world = Matrix.Translation((0.003, 0.0, 0.002)) @ source.matrix_world
    st.transfer_lods = True
    err = run(bpy.ops.mfb.expr_neutral_from_mesh)
    shift = 1000 * np.linalg.norm(basis(part(arm, "eyeLeft")).mean(0) - ball.mean(0))
    eye, _ = kept(in_eye, ("eyeLeft",))
    teeth, _ = kept(in_teeth, ("teeth",))
    check("wrapped again, Match Joints still off: the joints inside the eyes and teeth follow them there",
          err is None and shift > 1.0 and max(eye, teeth) < 1e-5 and face_moved() < 1e-7,
          f"{err or ''}the eyeball {shift:.1f} mm further, its joints up to {eye:.1e} m off, the teeth's {teeth:.1e}, "
          f"the face's moved {face_moved():.1e} m")

    # Joints Matching, as the guide says to after Match Joints off: the face's joints follow the skin, the eyes'
    # and teeth's stay where the wrap put them
    err = run(bpy.ops.mfb.expr_match_joints)
    eye, _ = kept(in_eye, ("eyeLeft",))
    teeth, _ = kept(in_teeth, ("teeth",))
    check("then Joints Matching: the face's joints move, the eyes' and teeth's keep their place in them",
          err is None and face_moved() > 1e-4 and max(eye, teeth) < 1e-5,
          f"{err or ''}the face's up to {1000 * face_moved():.1f} mm, the eye's {eye:.1e} m off, "
          f"the teeth's {teeth:.1e}")
    after = bones(arm)
    apart_mm = {n: 1000 * float(np.linalg.norm(after[n] - after[o])) for n, o in hinge.items()}
    check("and the lower lip's turn stays on the jaw's hinge, however wide the mouth grew (#101)",
          hinge == {"FACIAL_C_LowerLipRotation": "FACIAL_C_Jaw"} and max(apart_mm.values()) < 1e-3
          and np.linalg.norm(after["FACIAL_C_Jaw"] - before["FACIAL_C_Jaw"]) > 1e-4,
          f"{hinge}: {apart_mm} mm apart")
    # which joints are inside an eyeball: those the DNA assembled has there. An eyeball moved and grown without the
    # face's joints (a wrap with Match Joints off) would take in the lids' and lashes' around it
    dna = XU._dna(arm)
    k = meshes.index("eyeLeft_lod0_mesh")
    ball = dna.meshes[k].positions
    mid = (ball.min(0) + ball.max(0)) / 2
    try:
        dna.meshes[k].positions = (mid + 1.3 * (ball - mid) + [0.3, 0.0, 0.0]).astype(ball.dtype)
        eye_of = {n: {names[j] for j in np.flatnonzero(m)} for n, _, m in XU._rigid(arm, dna, 0)}
        by_now = {n: {names[j] for j in np.flatnonzero(m)} for n, _, m in W.rigid(dna, 0)}
    finally:
        dna.meshes[k].positions = ball
    more = sorted(by_now["eyeLeft",] - set(in_eye))
    check("which joints are inside the eyeball: those the DNA assembled has there, whatever falls in a moved one",
          eye_of["eyeLeft",] == set(in_eye) and more,
          f"{len(in_eye)} joints; grown by 30% and moved 3 mm, the eyeball would take in "
          f"{len(more)} more ({', '.join(more[:3])}, ...)")

    # Same Topology: the eyes and teeth don't move, nor do the joints inside them, with Match Joints on, or off and
    # then Joints Matching; the face's joints follow the skin around the eye
    arm, st, head = start("joints_same", head_dna=head_path, lods={0, 1})
    dna = XU._dna(arm)
    on_head = {names[j] for w, js in zip(dna.meshes[0].skin_weights, dna.meshes[0].skin_joints) for j in js[w > 0]}
    before = bones(arm)
    world = basis(head)
    near_eye = np.linalg.norm(world - centre, axis=1) < 3 * radius
    lift = np.where(near_eye, 0.002, 0.0)[:, None] * [0.0, -1.0, 0.0]          # 2 mm forward, around the left eye

    def inside_moved():
        after = bones(arm)
        return max(float(np.abs(after[n] - before[n]).max()) for n in (*in_eye, *in_teeth))
    XU._set_basis(head, XU._local(head, world + lift))
    st.match_joints = True
    err = run(bpy.ops.mfb.expr_apply_neutral)
    check("Same Topology, Match Joints on: the face's joints follow the skin, those in the eyes and teeth stay",
          err is None and face_moved() > 5e-4 and inside_moved() < 1e-7,
          f"{err or ''}{int(near_eye.sum())} vertices 2 mm forward: the face's joints up to "
          f"{1000 * face_moved():.2f} mm, "
          f"the eyes' and teeth's {inside_moved():.1e} m")
    XU._set_basis(head, XU._local(head, basis(head) + lift))
    st.match_joints = False
    err = run(bpy.ops.mfb.expr_apply_neutral)
    applied = bones(arm)
    err = err or run(bpy.ops.mfb.expr_match_joints)
    by_matching = max(float(np.abs(bones(arm)[n] - applied[n]).max()) for n in on_head)
    check("off, then Joints Matching: the same", err is None and by_matching > 1e-3 and inside_moved() < 1e-7,
          f"{err or ''}Joints Matching moved the face's joints up to {1000 * by_matching:.2f} mm, the eyes' and "
          f"teeth's are {inside_moved():.1e} m from where they were")

    # ------------------------------------------------------------------ the head onto its own surface (#101)
    # each of its triangles split in three at its centre: the same surface in another topology, with the 30 landmarks
    # a closed mouth takes where the head has them. Its lines stay, the lower lip's too (#254), nothing turns over, and
    # the eyes and mouth close as they did
    arm, st, head = start("identity", head_dna=head_path, lods={0})
    dna = XU._dna(arm)
    info = W.Head(dna.meshes[0])
    p = basis(head)
    head.data.calc_loop_triangles()
    tri = np.array([t.vertices[:] for t in head.data.loop_triangles])
    middle = len(p) + np.arange(len(tri))
    me = bpy.data.meshes.new("exact")
    me.from_pydata(np.concatenate([p, p[tri].mean(1)]).tolist(), [], np.concatenate(
        [np.column_stack([tri[:, i], tri[:, (i + 1) % 3], middle]) for i in range(3)]).tolist())
    exact = bpy.data.objects.new("exact", me)
    ctx.scene.collection.objects.link(exact)
    ctx.view_layer.update()
    at = info.shown(p)
    put_landmarks(exact, {k: at[k] for k in W.NEEDED})
    shut = W.closing(dna, 0, info)
    st.source_mesh, st.source_topology, st.wrap_face_only = exact, "ANY", True
    st.match_joints = st.transfer_lods = True
    was, held, named = np.array(dna.meshes[0].positions, np.float64), BW._held(dna), arm["mfb_head_dna"]
    said, apply = [], XU._apply_neutral

    def applying(*args, **kwargs):
        said.append(apply(*args, **kwargs))
        return said[-1]
    XU._apply_neutral = applying
    try:
        err = run(bpy.ops.mfb.expr_neutral_from_mesh)
    finally:
        XU._apply_neutral = apply
    after = XU._dna(arm)
    if (err == "cancelled" and said == [{"CANCELLED"}] and np.abs(basis(head) - p).max() < 1e-6
            and BW._held(after) == held and arm["mfb_head_dna"] == named):
        err = None                              # wrapped, and so close to what it was that there is nothing to apply
    mm = XU._cm_per_unit(after) * 10.0
    now = np.asarray(after.meshes[0].positions, np.float64)
    shift = np.linalg.norm(now - was, axis=1) * mm
    lower = np.concatenate([info.lines[f"line_low_{s}"][1:] for s in "lr"])     # their corners are the upper's too
    lines = np.setdiff1d(np.concatenate(list(info.lines.values())), lower)
    turned_over = int(W.folds(info, was, now).sum())
    closes = W.closing(after, 0, info)
    eyes = max(abs(closes[k][0] - shut[k][0]) * mm for k in ("left eye", "right eye"))
    check("the head wrapped onto its own surface: its lines stay, nothing turns over, the eyes and mouth close as they did "
          "(#101, #254)", err is None and shift[lines].max() < 0.01 and shift[lower].max() < 0.01 and turned_over == 0
          and eyes < 0.05 and abs(closes["mouth"][0] - shut["mouth"][0]) * mm < 0.05,
          f"{err or ''}lines up to {shift[lines].max():.4f} mm, the lower lip {shift[lower].max():.4f}, "
          f"median {np.median(shift):.4f}, max {shift.max():.2f}; {turned_over} faces turned over; "
          f"eyes closing {eyes:.3f} mm off, the mouth {shut['mouth'][0] * mm:.2f} then {closes['mouth'][0] * mm:.2f}")

    # a character wrapped by 1.1.0: its lower lip's turn went with the teeth, 7 mm off the jaw's hinge. Apply Neutral
    # and Joints Matching put it back on the hinge, which the DNA assembled has it on
    jn = after.definition.joint_names
    hinge, jaw = jn.index("FACIAL_C_LowerLipRotation"), jn.index("FACIAL_C_Jaw")

    def pull_apart():
        d, space = copy.deepcopy(XU._dna(arm)), XU._space(arm, XU._dna(arm))
        off = np.zeros((len(jn), 3))
        off[hinge] = [0.0, 0.0, 0.7 / XU._cm_per_unit(d)]
        XU.X.apply_joint_moves(d, off)
        XU._move_bones(arm, d, space, off)
        pose_ui.replace_dna(arm, "head", d)
        XU.ex_commit(ctx, "the lower lip's turn pulled off the jaw's hinge")

    def hinge_off():
        """How far the lower lip's turn is from the jaw's hinge, in mm: in the DNA, and as the bones have it."""
        at, b = W.joints_at(XU._dna(arm)), bones(arm)
        return (float(np.linalg.norm(at[hinge] - at[jaw])) * XU._cm_per_unit(XU._dna(arm)) * 10,
                1000 * float(np.linalg.norm(b["FACIAL_C_LowerLipRotation"] - b["FACIAL_C_Jaw"])))
    pull_apart()
    split = hinge_off()
    world = basis(head)
    chin = np.linalg.norm(world - world[info.vertex["chin"]], axis=1) < 0.02
    XU._set_basis(head, XU._local(head, world + np.where(chin, 0.001, 0.0)[:, None] * [0.0, -1.0, 0.0]))
    err = run(bpy.ops.mfb.expr_apply_neutral)
    applied = hinge_off()
    pull_apart()
    err = err or run(bpy.ops.mfb.expr_match_joints)
    matched = hinge_off()
    check("a lower lip's turn pulled off the jaw's hinge goes back on it: Apply Neutral, Joints Matching (#101)",
          err is None and min(split) > 6.9 and max(*applied, *matched) < 1e-3,
          f"{err or ''}{split[0]:.2f} mm off, then {applied[0]:.1e} mm (bones {applied[1]:.1e}) after Apply Neutral, "
          f"{matched[0]:.1e} (bones {matched[1]:.1e}) after Joints Matching")

    # ------------------------------------------------------------------ with its body, in centimetres
    if len(character) == 2:
        arm, st, head = start("wrap_body", head_dna=character[0], body_dna=character[1], metres=False)
        info = W.Head(XU._dna(arm).meshes[0])
        p = basis(head)
        size = info.size(p)
        want = reshaped(info, p)
        source = source_mesh("haired", info, want, hair=0.12)
        put_landmarks(source, info.shown(want))
        st.source_mesh, st.source_topology = source, "ANY"
        body = next(o for o in bpy.data.objects if o.type == "MESH" and o.name.startswith("body_lod0"))
        flesh = basis(body)
        refresh = pose_ui.refresh_lists

        def failing(context):
            raise ValueError("refresh failed")
        pose_ui.refresh_lists, saved = failing, pose_ui.commits
        try:
            err = run(bpy.ops.mfb.expr_neutral_from_mesh)
        finally:
            pose_ui.refresh_lists = refresh
        record = arm[BW.PROP_FROM].to_dict() if BW.PROP_FROM in arm else {"dna": ""}
        check("an error once the first wrap is saved: the next still knows where it started", err
              and pose_ui.commits == saved + 1 and Path(record["dna"]) == Path(character[0])
              and BW._start(None, BW._Setup(ctx))[0] is not None, f"{(err or 'ran').splitlines()[-1]} / {record}")
        st.wrap_face_only = True
        err = run(bpy.ops.mfb.expr_neutral_from_mesh)
        new = basis(head)
        report = dict(arm[FR.PROP_REPORT]) if FR.PROP_REPORT in arm else {}
        check("with its body, in centimetres: wrapped, the report in mm", err is None and 0.001 < report["median_mm"] < 0.05
              and "The eyes and mouth close" in st.status, err or report)
        body_dna = XU._body_dna(arm)
        seam, lost = XU._neck_seam(arm, XU._dna(arm), XU._space(arm, XU._dna(arm)), [0])
        gap = XU._seam_gap(XU._dna(arm), seam)
        check("the neck seam stays on the body, which hasn't moved", not lost and gap < XU.SEAM_GAP_CM
              and np.abs(basis(body) - flesh).max() == 0 and body_dna is not None, f"{gap:.1e} cm, {lost}")

        def locks(points):                          # how bumpy the top of the skull is, against the plain head
            q = (p - p[info.vertex["nose_bridge"]]) / size
            top = info.outside & (q[:, 2] > 0.7)
            n = W.normals(points, info.faces)
            return float(np.degrees(np.arccos(np.clip((n * W.normals(p, info.faces)).sum(1), -1, 1)))[top].mean())
        smooth = locks(new)
        st.wrap_face_only = False
        err = run(bpy.ops.mfb.expr_neutral_from_mesh)
        check("Face Region Only keeps the source's hair out of the skull", err is None and smooth < 8
              and locks(basis(head)) > 1.5 * smooth, f"{smooth:.1f} degrees off the plain skull, "
                                                     f"{locks(basis(head)):.1f} without it")
        st.wrap_face_only = True
        err = run(bpy.ops.mfb.expr_neutral_from_mesh)
        off = 10 * np.linalg.norm(basis(head) - new, axis=1)         # not 0: the first wrap put the seam on the body
        check("turned on after a wrap with the hair: the head as if it had been on at once", err is None
              and np.percentile(off, 99) < 0.02 and off.max() < 0.1, f"p99 {np.percentile(off, 99):.4f} mm, max {off.max():.4f}")

        # Neck on Body Follows: a sculpt left the head's neckline 2 mm off the body, the wrap brings the body to it
        st.wrap_face_only, st.neck = False, "FREE"
        XU._set_basis(head, basis(head) + np.float32([0, 0, 0.2]))          # Blender units are centimetres here
        err = run(bpy.ops.mfb.expr_apply_neutral)
        files = {p: Path(p).read_bytes() for p in (arm["mfb_head_dna"], arm["mfb_body_dna"])}
        edge = basis(head)[info.seam]
        st.neck = "BODY"
        err = err or run(bpy.ops.mfb.expr_neutral_from_mesh)
        seam, lost = XU._neck_seam(arm, XU._dna(arm), XU._space(arm, XU._dna(arm)),
                                   [0, *XU._lod_meshes(arm, XU._dna(arm), 0)])
        gap = XU._seam_gap(XU._dna(arm), seam)
        check("Neck on Body Follows: the head's neckline stays, the body's comes to it at every LOD", err is None
              and not lost and len(seam) == 8 and gap < XU.SEAM_GAP_CM and "The eyes and mouth close" in st.status
              and np.abs(basis(head)[info.seam] - edge).max() < 1e-4 and np.abs(basis(body) - flesh).max() > 0.15,
              err or f"{gap:.1e} cm, {lost}, {st.status}")
        check("both DNAs are new working copies, the earlier ones left as they were, for undo",
              not {arm["mfb_head_dna"], arm["mfb_body_dna"]} & set(files)
              and all(Path(p).read_bytes() == held for p, held in files.items()),
              f"{Path(arm['mfb_head_dna']).name}, {Path(arm['mfb_body_dna']).name}")
        st.wrap_face_only, st.neck = True, "KEEP"

        # the DNA the character was assembled from, damaged since
        broken = out / "broken.dna"
        broken.write_bytes(Path(character[0]).read_bytes()[:5000])
        arm[BW.PROP_FROM] = {**arm[BW.PROP_FROM].to_dict(), "dna": str(broken)}
        arm[pose_ui.ORIGINAL_PROP.format(kind="head")] = str(broken)
        err = run(bpy.ops.mfb.expr_neutral_from_mesh)
        check("with it, the neck seam can't be kept: refused, told why", err and "Can't keep the neck seam" in err
              and "can't be read" in err, err)
        st.neck = "FREE"
        err = run(bpy.ops.mfb.expr_neutral_from_mesh)
        check("with Neck on Free: wrapped from the head as it is", err is None
              and arm[BW.PROP_FROM]["dna"] != str(broken), err or st.status)
except Exception as exc:
    traceback.print_exc()
    check("the suite ran to the end", False, f"{type(exc).__name__}: {exc}")

print(f"\n{sum(results)}/{len(results)} wrap checks passed")
sys.exit(0 if all(results) else 1)
