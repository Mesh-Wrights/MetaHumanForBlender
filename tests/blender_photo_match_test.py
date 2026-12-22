"""Headless test of Photo Match (MetaHuman sidebar).

blender -b --factory-startup --python tests/blender_photo_match_test.py -- <head.dna> <out_dir>

Photos are made up: plain images of a known size. The points placed on them are where a known camera shows the
head's points, so the camera Solve Camera finds can be checked against it, and, through Blender's own
world_to_camera_view, that the Blender camera made of it shows the head's points where they were clicked.
"""
import sys
import traceback
from pathlib import Path

import bpy
import numpy as np
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Matrix, Vector

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "addon"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _testutil import reset_scene  # noqa: E402
import mfb  # noqa: E402
from mfb.blender import expression_ui as XU, menu, photo_match as PM  # noqa: E402
from mfb.core import photo as P, wrap as W  # noqa: E402
from mfb.dna.reader import read_dna  # noqa: E402
from mfb.blender.assemble import AssembleOptions, assemble  # noqa: E402

head_path, out = sys.argv[sys.argv.index("--") + 1:][:2]
out = Path(out)
out.mkdir(parents=True, exist_ok=True)
results = []
rng = np.random.default_rng(84)


def check(label, cond, detail=""):
    results.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{' - ' + str(detail) if not (isinstance(detail, str) and detail == '') else ''}")


def run(op, **kw):
    try:
        return op(**kw)
    except RuntimeError as exc:                     # an operator's ERROR report raises in background mode
        return str(exc)


class Recorder:
    """Stands in for a UILayout: records the operators, the labels and the properties a draw function adds."""

    def __init__(self, log):
        object.__setattr__(self, "log", log)

    def __getattr__(self, name):
        def call(*args, **kw):
            if name in ("operator", "prop"):
                self.log.append((name, args[-1]))
            elif name == "label":
                self.log.append((name, kw.get("text", "")))
            return self
        return call

    def __setattr__(self, name, value):
        pass                                     # operator properties, active, alert


def panel():
    log = []
    PM.MFB_PT_photo_match.draw(type("P", (), {"layout": Recorder(log)})(), bpy.context)
    return log


def photo_file(name, w, h):
    img = bpy.data.images.new(name, w, h)
    img.filepath_raw = str(out / f"{name}.png")
    img.file_format = "PNG"
    img.save()
    bpy.data.images.remove(img)
    return str(out / f"{name}.png")


def truth_camera(head, yaw, pitch, distance_faces, lens, size):
    """A camera turned `yaw` degrees from the face's front (to the person's left) and `pitch` up, looking at it,
    `distance_faces` face heights away, with a `lens` mm lens."""
    middle, front, up, height = PM._facing(bpy.context, head)
    side = np.cross(up, front)                      # the person's left (their right hand rule: up x front)
    y, p = np.radians(yaw), np.radians(pitch)
    way = front * np.cos(y) * np.cos(p) + side * np.sin(y) * np.cos(p) + up * np.sin(p)
    eye = middle + way * distance_faces * height
    r = P.look_at(eye, middle, up)
    return P.Camera(r, -r @ eye, P.focal_px(lens, size))


def angle(a, b):
    return float(np.degrees(np.arccos(np.clip((np.trace(np.asarray(a) @ np.asarray(b).T) - 1) / 2, -1, 1))))


def as_camera(cam, size):
    return P.from_blender(np.array(cam.matrix_world), PM._focal(cam, size))


def blender_shows(cam, world_points):
    """Where Blender's own camera maths put world points on the photo: pixels from its top-left corner."""
    w, h = PM.photo_size(cam)
    scene = bpy.context.scene
    out_ = []
    for p in world_points:
        v = world_to_camera_view(scene, cam, Vector(p))
        out_.append((v.x * w, (1.0 - v.y) * h))
    return np.array(out_)


def place(cam, truth, keys, noise=0.0):
    size = PM.photo_size(cam)
    head_pts = PM.head_points(bpy.context, head, keys)
    clicked = P.project(truth, head_pts, size) + (rng.normal(0, noise, (len(keys), 2)) if noise else 0.0)
    PM.set_points(cam, dict(zip(keys, clicked)))
    return clicked


def matrix(cam):
    return np.array(cam.matrix_world)


FRONT = ("eye_out_r", "eye_in_r", "eye_in_l", "eye_out_l", "nose_tip", "mouth_r", "mouth_l", "chin", "nose_bridge",
         "nose_base", "wing_r", "wing_l")

try:
    reset_scene()
    bpy.ops.wm.save_as_mainfile(filepath=str(out / "photo_match_test.blend"))
    mfb.register()
    res = assemble(AssembleOptions(head_dna=head_path, name="F", materials=False, face_board=False,
                                   blend_shapes=False))
    arm = res["armatures"]["head"]
    head = XU._head_meshes(arm)[0]
    scene, st = bpy.context.scene, bpy.context.scene.mfb_photo

    # ---------------------------------------------- the points: by vertex index, the same as core.wrap's by UV
    info = W.Head(read_dna(head_path, blend_shapes=False).meshes[0])
    check("each point's vertex is the one core.wrap finds by its UV on this head",
          all(info.vertex[k] == i for k, i in P.VERTEX.items()),
          {k: (i, info.vertex[k]) for k, i in P.VERTEX.items() if info.vertex[k] != i})
    check("the head's LOD 0 has the vertex count Photo Match expects", len(head.data.vertices) == P.HEAD_VERTICES,
          len(head.data.vertices))
    check("Photo Match is in the MetaHuman menu and the sidebar", "MFB_PT_photo_match" in [t[0] for t in menu.TOOLS]
          and bpy.types.MFB_PT_photo_match.bl_category == "MetaHuman")

    front_png, side_png = photo_file("front", 1600, 1200), photo_file("three_quarter", 1080, 1350)
    bad = out / "not_an_image.png"
    bad.write_bytes(b"not an image")

    # ---------------------------------------------- Add Photo refuses, changing nothing
    bpy.ops.mesh.primitive_cube_add()
    cube = bpy.context.active_object
    st.head = cube
    images, objects = len(bpy.data.images), len(bpy.data.objects)
    said = ""
    try:
        PM.add_photo(bpy.context, front_png)
    except P.Refused as exc:
        said = str(exc)
    check("a head that isn't a head's LOD 0: refused, nothing added", "isn't a MetaHuman head's LOD 0" in said
          and len(bpy.data.images) == images and len(bpy.data.objects) == objects, said)
    try:
        PM.add_photo(bpy.context, str(bad), head)
        said = ""
    except P.Refused as exc:
        said = str(exc)
    check("a file that isn't an image: refused, no image nor camera left", "can't read" in said
          and len(bpy.data.images) == images and len(bpy.data.objects) == objects and st.head == cube, said)
    bpy.data.objects.remove(cube)
    st.head = None
    check("with no head picked, the Expression Editor's or the active head is used", PM.find_head(bpy.context)
          in (None, head))
    bpy.context.view_layer.objects.active = head
    check("the active object, a head's LOD 0, is found", PM.find_head(bpy.context) == head)

    drawn = panel()
    check("the panel without photos: the head it uses, Add Photo, the note on rights", ("label", f"Uses {head.name}")
          in drawn and [x for k, x in drawn if k == "operator"] == ["mfb.photo_add"] and ("label", PM.RIGHTS) in drawn,
          drawn)

    # ---------------------------------------------- Add Photo
    cam = PM.add_photo(bpy.context, front_png)
    bg = PM.background(cam)
    check("Add Photo: a camera with the photo as its background image, over the head, half faded",
          PM.is_photo(cam) and bg is not None and bg.image.size[:] == (1600, 1200) and bg.alpha == PM.OPACITY
          and bg.display_depth == "FRONT" and cam.data.show_background_images)
    check("it is the scene camera, the render has the photo's size, the camera is in the Photo Match collection",
          scene.camera == cam and (scene.render.resolution_x, scene.render.resolution_y) == (1600, 1200)
          and cam.name in bpy.data.collections[PM.COLLECTION].objects and st.head == head)
    shown = blender_shows(cam, PM.head_points(bpy.context, head, FRONT))
    check("the new camera looks at the face from in front: every face point in the photo",
          ((shown > 0) & (shown < [1600, 1200])).all())
    check("no point placed yet, no fit", PM.points(cam) == {} and PM.PROP_FIT not in cam)

    # ---------------------------------------------- Solve Camera: exact points
    size = (1600, 1200)
    keys = FRONT + ("ear_top_l", "ear_back_l", "ear_lobe_l")
    truth = truth_camera(head, 30, 10, 6, 50, size)
    clicked = place(cam, truth, keys)
    r = run(bpy.ops.mfb.photo_solve)
    found = as_camera(cam, size)
    dist = np.linalg.norm(truth.translation)
    check("exact points, three-quarter at 50 mm: Solve Camera finds the camera",
          r == {"FINISHED"} and angle(found.rotation, truth.rotation) < 0.05
          and np.linalg.norm(matrix(cam)[:3, 3] - P.blender_matrix(truth)[:3, 3]) < 1e-3 * dist
          and abs(cam.data.lens - 50) < 0.05, f"{r}, {angle(found.rotation, truth.rotation):.4f} deg, "
                                              f"{cam.data.lens:.3f} mm")
    seen = blender_shows(cam, PM.head_points(bpy.context, head, keys))
    check("Blender's own camera maths show the head's points where they were clicked",
          np.abs(seen - clicked).max() < 0.05, f"{np.abs(seen - clicked).max():.4f} px")
    fit = cam[PM.PROP_FIT]
    check("the fit is stored and said: error in pixels, lens", fit["error_px"] < 0.01 and fit["points"] == len(keys)
          and fit["lens"] == "SOLVED" and "px" in st.status and "lens 50 mm" in st.status, st.status)

    # ---------------------------------------------- noise
    clicked = place(cam, truth, keys, noise=1.5)
    run(bpy.ops.mfb.photo_solve)
    found = as_camera(cam, size)
    check("1.5 px noise: the camera within a degree and 5% of the lens, the error reported about the noise",
          angle(found.rotation, truth.rotation) < 1.0 and abs(cam.data.lens / 50 - 1) < 0.05
          and 0.5 < cam[PM.PROP_FIT]["error_px"] < 2.5,
          f"{angle(found.rotation, truth.rotation):.2f} deg, {cam.data.lens:.1f} mm, "
          f"{cam[PM.PROP_FIT]['error_px']:.2f} px")

    # ---------------------------------------------- Undo gives the camera back
    name, head_name, arm_name = cam.name, head.name, arm.name
    before, lens_before = matrix(cam), cam.data.lens
    place(cam, truth_camera(head, -20, 0, 8, 85, size), keys)
    bpy.ops.ed.undo_push(message="points")
    run(bpy.ops.mfb.photo_solve)
    moved = not np.allclose(matrix(bpy.data.objects[name]), before)
    bpy.ops.ed.undo_push(message="Solve Camera")       # in the background, operators don't push their own step
    bpy.ops.ed.undo()
    cam = bpy.data.objects[name]
    head, arm = bpy.data.objects[head_name], bpy.data.objects[arm_name]      # after an undo, every reference is stale
    scene = bpy.context.scene
    st = scene.mfb_photo
    check("Ctrl+Z after Solve Camera: the camera back where it was", moved
          and np.allclose(matrix(cam), before, atol=1e-6) and abs(cam.data.lens - lens_before) < 1e-6)

    # ---------------------------------------------- a second photo, portrait, from the other side
    cam2 = PM.add_photo(bpy.context, side_png)
    size2 = (1080, 1350)
    keys2 = FRONT + ("ear_top_r", "ear_back_r", "ear_lobe_r")
    truth2 = truth_camera(head, -40, -5, 10, 85, size2)
    clicked2 = place(cam2, truth2, keys2)
    run(bpy.ops.mfb.photo_solve)
    seen = blender_shows(cam2, PM.head_points(bpy.context, head, keys2))
    check("a portrait photo at 85 mm: found, Blender shows the points where clicked",
          abs(cam2.data.lens - 85) < 0.1 and np.abs(seen - clicked2).max() < 0.05,
          f"{cam2.data.lens:.2f} mm, {np.abs(seen - clicked2).max():.4f} px")
    check("two photos listed", [c.name for c in PM.photos(scene)] == sorted([cam.name, cam2.name]))
    r = run(bpy.ops.mfb.photo_switch, name=cam.name)
    check("Switch Photo: its camera the scene's, the render its size", r == {"FINISHED"} and scene.camera == cam
          and (scene.render.resolution_x, scene.render.resolution_y) == (1600, 1200))
    run(bpy.ops.mfb.photo_switch, name=cam2.name)
    check("and back", scene.camera == cam2 and (scene.render.resolution_x, scene.render.resolution_y) == (1080, 1350))
    r = run(bpy.ops.mfb.photo_switch, name=head.name)
    check("Switch Photo to an object that isn't a photo's camera: refused", "isn't a photo's camera" in str(r), r)
    PM.background(cam2).alpha = 0.2
    PM.background(cam2).display_depth = "BACK"
    check("fading the photo: its opacity and depth are the background image's",
          abs(PM.background(cam2).alpha - 0.2) < 1e-6 and PM.background(cam2).display_depth == "BACK")

    # ---------------------------------------------- Keep Lens: 4 points
    st.lens = "KEEP"
    cam2.data.lens = 85.0
    truth3 = truth_camera(head, -25, 0, 9, 85, size2)
    place(cam2, truth3, ("eye_out_r", "eye_out_l", "nose_tip", "chin"))
    r = run(bpy.ops.mfb.photo_solve)
    found = as_camera(cam2, size2)
    check("Keep Lens, 4 points: the camera found, the lens kept", r == {"FINISHED"} and cam2.data.lens == 85.0
          and angle(found.rotation, truth3.rotation) < 0.05 and cam2[PM.PROP_FIT]["lens"] == "KEPT",
          f"{r}, {angle(found.rotation, truth3.rotation):.4f} deg")
    st.lens = "SOLVE"

    # ---------------------------------------------- the head moves: solving again follows it
    keys = FRONT + ("ear_top_l",)
    place(cam2, truth2, keys)
    run(bpy.ops.mfb.photo_solve)
    before = matrix(cam2)
    arm.location.x += 0.1
    bpy.context.view_layer.update()
    run(bpy.ops.mfb.photo_solve)
    check("the head moved 10 cm, the same clicks: the camera follows it", np.allclose(
        matrix(cam2)[:3, 3] - before[:3, 3], [0.1, 0, 0], atol=1e-4), (matrix(cam2)[:3, 3] - before[:3, 3]).round(5))
    arm.location.x -= 0.1
    bpy.context.view_layer.update()

    # ---------------------------------------------- refusals change nothing
    run(bpy.ops.mfb.photo_solve)
    before, lens_before = matrix(cam2), cam2.data.lens
    place(cam2, truth2, FRONT[:4])
    r = run(bpy.ops.mfb.photo_solve)
    check("4 points with the lens to find: refused, at least 5, the camera unchanged", "at least 5" in str(r)
          and np.array_equal(matrix(cam2), before) and cam2.data.lens == lens_before, r)
    PM.set_points(cam2, {k: (100.0 + 50 * i, 600.0) for i, k in enumerate(FRONT[:6])})
    r = run(bpy.ops.mfb.photo_solve)
    check("points on one line in the photo: refused", "one line in the photo" in str(r)
          and np.array_equal(matrix(cam2), before), r)
    place(cam2, truth2, keys)
    PM.background(cam2).offset = (0.1, 0.0)
    r = run(bpy.ops.mfb.photo_solve)
    check("the photo moved in its camera: refused, saying what to set", "Offset to 0" in str(r)
          and np.array_equal(matrix(cam2), before), r)
    PM.background(cam2).offset = (0.0, 0.0)
    bpy.context.view_layer.objects.active = head
    bpy.ops.object.mode_set(mode="EDIT")
    r = run(bpy.ops.mfb.photo_solve)
    bpy.ops.object.mode_set(mode="OBJECT")
    check("the head in Edit Mode: refused", "Edit Mode" in str(r) and np.array_equal(matrix(cam2), before), r)

    # ---------------------------------------------- the points from a script
    for bad_points, kind, word in (({"nose": (1, 2)}, ValueError, "Not the key"),
                                   ({"nose_tip": (1, 2, 3)}, ValueError, "two finite numbers"),
                                   ({"nose_tip": (1, float("nan"))}, ValueError, "two finite numbers")):
        try:
            PM.set_points(cam2, bad_points)
            said = ""
        except kind as exc:
            said = str(exc)
        check(f"set_points refuses {bad_points}", word in said and len(PM.points(cam2)) == len(keys), said)
    try:
        PM.set_points(head, {})
        said = ""
    except TypeError as exc:
        said = str(exc)
    check("set_points on an object that isn't a photo's camera: a TypeError", "not a Photo Match camera" in said)
    run(bpy.ops.mfb.photo_solve)
    drawn = panel()
    check("the panel: the head, a row per photo with its error, Add Photo, and for the photo shown Place Points, "
          "Clear, the lens, Solve Camera, the opacity; the note on rights", [x for k, x in drawn if k == "operator"]
          == ["mfb.photo_switch", "mfb.photo_switch", "mfb.photo_add", "mfb.photo_place", "mfb.photo_clear",
              "mfb.photo_solve"] and ("prop", "alpha") in drawn and ("prop", "lens") in drawn
          and ("label", PM.RIGHTS) in drawn and any(k == "label" and " px, lens " in x for k, x in drawn), drawn)
    r = run(bpy.ops.mfb.photo_clear)
    check("Clear Points: no point, no fit", r == {"FINISHED"} and PM.points(cam2) == {} and PM.PROP_FIT not in cam2)

    # ---------------------------------------------- Place Points needs a viewport
    r = run(bpy.ops.mfb.photo_place)
    check("Place Points from a script: refused, saying what to call", "set_points" in str(r), r)
    box = (100.0, 50.0, 900.0, 650.0)
    uv = PM.to_photo(box, (1600, 1200), *PM.to_region(box, (1600, 1200), (400.0, 300.0)))
    check("a click in the camera frame as a pixel of the photo, and back", np.allclose(uv, (400, 300))
          and np.allclose(PM.to_photo(box, (1600, 1200), 100.0, 650.0), (0, 0)))

    # ---------------------------------------------- saved with the file
    place(cam2, truth2, keys)
    run(bpy.ops.mfb.photo_solve)
    saved, name = PM.points(cam2), cam2.name
    bpy.ops.wm.save_mainfile()
    bpy.ops.wm.open_mainfile(filepath=str(out / "photo_match_test.blend"))
    cam2 = bpy.data.objects[name]
    check("the points and the fit are saved with the file", PM.PROP_FIT in cam2 and set(PM.points(cam2)) == set(saved)
          and all(np.allclose(PM.points(cam2)[k], saved[k]) for k in saved))
except Exception:
    traceback.print_exc()
    results.append(False)

print(f"\n{sum(results)} passed, {len(results) - sum(results)} failed")
sys.exit(0 if results and all(results) else 1)
