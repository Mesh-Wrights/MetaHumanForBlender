"""Photo Match (MetaHuman sidebar): line up a camera with each reference photo, to sculpt a likeness through it.

Add Photo makes a camera for a photo: the photo is its background image, shown over the head in the camera view
(its opacity fades it in and out). Place Points asks for the points of core.photo.KEYS on the photo, one click
each, in the camera view; each is a vertex of the head's LOD 0. They are stored on the camera
(`mfb_photo_points`: {key: [u, v]}, pixels from the photo's top-left corner, v down), so they're saved with the
file and serve again. Solve Camera (also after every click, once there are enough points) finds where the camera
stood and its focal length (core.photo.solve), and moves the camera there: the head then shows where the photo has
it. The fit (`mfb_photo_fit`) is stored on the camera, its error in pixels shown in the panel. Switching photos makes
that photo's camera the scene's, and sets the render size to the photo's, so the camera frame has its shape.

The head's points are read as it shows (its shape keys, sculpt and pose included), in world space: solve again
after sculpting, the camera gets better as the head gets closer to the person.

From a script: add_photo(context, filepath, head), set_points(camera, {key: (u, v)}), solve(context, camera) and
switch(context, camera). Nothing leaves the computer: the points are placed by hand, no face recognition.
"""
from __future__ import annotations

from pathlib import Path

import bpy
import numpy as np
from bpy.props import EnumProperty, PointerProperty, StringProperty
from bpy_extras import view3d_utils
from mathutils import Matrix, Vector

from ..core import photo as P
from . import fit_report as FR
from . import meshio as MIO

PROP_POINTS = "mfb_photo_points"
PROP_FIT = "mfb_photo_fit"
COLLECTION = "Photo Match"
OPACITY = 0.5
LENS_MM = 50.0
PLACED, CURRENT, HEAD = (0.25, 0.8, 1.0, 1.0), (1.0, 0.65, 0.1, 1.0), (1.0, 0.25, 0.6, 1.0)
RIGHTS = "Only use photos you have the right to use. They stay on this computer."
SIDES = "Left and right are the person's own: in a photo from the front, their left eye is on the right"


class Refused(P.Refused):
    """Photo Match can't do it now; the message says what to do. Nothing was changed."""


# --------------------------------------------------------------------------- photos and their cameras


def is_photo(obj) -> bool:
    return obj is not None and obj.type == "CAMERA" and PROP_POINTS in obj


def photos(scene) -> list:
    """The scene's photo cameras, by name."""
    return sorted((o for o in scene.objects if is_photo(o)), key=lambda o: o.name)


def active_photo(context):
    """The scene camera when it is a photo's, else None."""
    cam = context.scene.camera
    return cam if is_photo(cam) else None


def background(cam):
    """The camera's background image entry that shows its photo, or None."""
    return next((b for b in cam.data.background_images if b.source == "IMAGE" and b.image is not None), None)


def photo_size(cam) -> tuple[int, int]:
    """The photo's (width, height) in pixels; (0, 0) when it's missing or can't be read."""
    bg = background(cam)
    if bg is None:
        return 0, 0
    w, h = bg.image.size
    return int(w), int(h)


def points(cam) -> dict[str, np.ndarray]:
    """The points placed on a photo, {key: (u, v)} in pixels from its top-left corner, in core.photo.KEYS order."""
    stored = cam.get(PROP_POINTS) or {}
    return {k: np.array(stored[k], np.float64) for k in P.KEYS if k in stored}


def set_points(cam, placed: dict) -> None:
    """Set the points placed on a photo from a script: {key: (u, v)}, the keys of core.photo.KEYS, (u, v) in pixels
    from the photo's top-left corner, v down. Takes the place of every point placed before; {} removes them all. The
    last fit is dropped: solve again. Raises TypeError for an object that isn't a photo's camera, ValueError for a
    key that isn't a point's or a point that isn't two finite numbers; nothing is changed then."""
    if not is_photo(cam):
        raise TypeError(f"{getattr(cam, 'name', cam)!r} is not a Photo Match camera")
    unknown = [k for k in placed if k not in P.KEYS]
    if unknown:
        raise ValueError(f"Not the key of a point: {', '.join(map(repr, unknown))}. The keys: {', '.join(P.KEYS)}")
    out = {}
    for k in placed:
        try:
            p = np.array(placed[k], np.float64)
        except (TypeError, ValueError):
            p = None
        if p is None or p.shape != (2,) or not np.isfinite(p).all():
            raise ValueError(f"{k}: {placed[k]!r} is not two finite numbers")
        out[k] = [float(p[0]), float(p[1])]
    _store(cam, out)
    cam.pop(PROP_FIT, None)


def _store(cam, placed: dict) -> None:
    cam[PROP_POINTS] = {k: [float(c) for c in placed[k]] for k in P.KEYS if k in placed}


def _frame_problem(cam) -> str:
    """Why the photo doesn't fill the camera frame as the points assume, or ""."""
    bg = background(cam)
    if bg is None:
        return f"{cam.name} has no photo: add it again with Add Photo"
    if min(photo_size(cam)) <= 0:
        return (f"The photo of {cam.name}, {bg.image.filepath or bg.image.name}, can't be read: find it again "
                f"(Image Editor, Image > Replace) or add it again")
    if (tuple(bg.offset) != (0.0, 0.0) or bg.rotation != 0.0 or bg.scale != 1.0 or bg.use_flip_x or bg.use_flip_y
            or bg.frame_method != "FIT"):
        return (f"The photo of {cam.name} is moved in its camera: in the camera's Background Images, set Offset to 0, "
                f"Rotation to 0, Scale to 1, Fit, and Flip off")
    return ""


def fit_frame(scene, cam) -> None:
    """Give the render the photo's size, so the camera frame has its shape and the photo fills it."""
    w, h = photo_size(cam)
    r = scene.render
    if w and h and (r.resolution_x, r.resolution_y, r.pixel_aspect_x, r.pixel_aspect_y) != (w, h, 1.0, 1.0):
        r.resolution_x, r.resolution_y = w, h
        r.pixel_aspect_x = r.pixel_aspect_y = 1.0


def _camera_view(context) -> None:
    """Look through the scene camera in the 3D Viewport the operator runs in (none from a script)."""
    area = context.area
    if area is not None and area.type == "VIEW_3D" and area.spaces.active.region_3d is not None:
        area.spaces.active.region_3d.view_perspective = "CAMERA"
        area.tag_redraw()


def switch(context, cam) -> None:
    """Make the photo's camera the scene's, give the render its size and look through it."""
    if not is_photo(cam):
        raise TypeError(f"{getattr(cam, 'name', cam)!r} is not a Photo Match camera")
    context.scene.camera = cam
    fit_frame(context.scene, cam)
    _camera_view(context)


# --------------------------------------------------------------------------- the head


def find_head(context):
    """The head Photo Match uses: the one picked in its panel, else the Expression Editor's, else the active
    object when it's a head's LOD 0 mesh; None without one."""
    st = context.scene.mfb_photo
    if st.head is not None:
        return st.head
    expr = getattr(context.scene, "mfb_expr", None)
    arm = getattr(expr, "armature", None)
    if arm is not None and arm.type == "ARMATURE":
        from . import expression_ui as XU
        heads = XU._head_meshes(arm)
        if len(heads) == 1:
            return heads[0]
    obj = context.view_layer.objects.active
    if obj is not None and obj.type == "MESH" and len(obj.data.vertices) == P.HEAD_VERTICES:
        return obj
    return None


def _head(context, head=None):
    """The head to match the photos to (`head`, else find_head), checked; raises Refused when it can't be used."""
    head = head or find_head(context)
    if head is None:
        raise Refused("Pick the head in Photo Match first: an assembled head's LOD 0 mesh")
    if head.type != "MESH" or len(head.data.vertices) != P.HEAD_VERTICES:
        n = len(head.data.vertices) if head.type == "MESH" else 0
        raise Refused(f"{head.name} isn't a MetaHuman head's LOD 0: it has {n} vertices, a head's LOD 0 has "
                      f"{P.HEAD_VERTICES}. Pick the head's LOD 0 mesh")
    if head.mode == "EDIT" or head.data.is_editmode:
        raise Refused(f"{head.name} is in Edit Mode: switch to Object Mode or Sculpt Mode first")
    why = FR.not_shown(context, head)
    if why:
        raise Refused(why)
    return head


def head_points(context, head, keys) -> np.ndarray:
    """Where the head shows the points of `keys`, in world space: as evaluated (shape keys, sculpt and pose)."""
    ev = head.evaluated_get(context.evaluated_depsgraph_get())
    me = ev.to_mesh()
    try:
        if len(me.vertices) != P.HEAD_VERTICES:
            raise Refused(f"A modifier of {head.name} changes its vertices ({len(me.vertices)} where its LOD 0 has "
                          f"{P.HEAD_VERTICES}): turn off Subdivision and the like in the viewport")
        co = MIO.positions(me, np.float64)[[P.VERTEX[k] for k in keys]]
    finally:
        ev.to_mesh_clear()
    m = np.array(ev.matrix_world)
    return co @ m[:3, :3].T + m[:3, 3]


# --------------------------------------------------------------------------- adding a photo


def _collection(scene):
    coll = bpy.data.collections.get(COLLECTION)
    if coll is None:
        coll = bpy.data.collections.new(COLLECTION)
    if coll not in scene.collection.children_recursive:
        scene.collection.children.link(coll)
    return coll


def _facing(context, head) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """(the face's middle, the way it faces, its up, its height from the bridge of the nose to the chin)."""
    keys = ("nose_tip", "ear_back_l", "ear_back_r", "nose_bridge", "chin", "eye_out_l", "eye_out_r")
    p = dict(zip(keys, head_points(context, head, keys)))
    middle = (p["eye_out_l"] + p["eye_out_r"] + p["chin"] + p["nose_tip"]) / 4.0
    front = p["nose_tip"] - (p["ear_back_l"] + p["ear_back_r"]) / 2.0
    up = p["nose_bridge"] - p["chin"]
    height = float(np.linalg.norm(up)) or 1.0
    front /= np.linalg.norm(front) or 1.0
    up -= front * (up @ front)
    return middle, front, up / (np.linalg.norm(up) or 1.0), height


def add_photo(context, filepath: str, head=None):
    """Make a camera for the photo at `filepath`, in front of the head (the panel's when None), the photo its
    background image; make it the scene camera and return it. Raises Refused (nothing changed) when the head can't
    be used or the file can't be read as an image."""
    st = context.scene.mfb_photo
    head = _head(context, head)
    middle, front, up, height = _facing(context, head)
    path = Path(bpy.path.abspath(filepath))
    if not path.is_file():
        raise Refused(f"{path} isn't a file: pick a photo")
    known = {img.name for img in bpy.data.images}
    try:
        img = bpy.data.images.load(str(path), check_existing=True)
    except RuntimeError:
        raise Refused(f"Blender can't read {path.name} as an image: save it as a JPEG or PNG") from None
    if min(img.size) <= 0:
        if img.name not in known:
            bpy.data.images.remove(img)
        raise Refused(f"Blender can't read {path.name} as an image: save it as a JPEG or PNG")
    st.head = head
    data = bpy.data.cameras.new(f"Photo {path.stem}")
    data.sensor_fit, data.sensor_width, data.lens = "AUTO", P.SENSOR_MM, LENS_MM
    data.clip_start, data.clip_end = height * 0.02, height * 2000.0
    data.show_background_images = True
    bg = data.background_images.new()
    bg.image, bg.alpha, bg.display_depth, bg.frame_method = img, OPACITY, "FRONT", "FIT"
    bg.show_expanded = False
    cam = bpy.data.objects.new(data.name, data)
    _collection(context.scene).objects.link(cam)
    eye = middle + front * height * 8.0             # a 50 mm lens shows the head from about this far
    r = P.look_at(eye, middle, up)
    cam.matrix_world = Matrix(P.blender_matrix(P.Camera(r, -r @ eye, 1.0)).tolist())
    _store(cam, {})
    switch(context, cam)
    return cam


# --------------------------------------------------------------------------- solving


def _focal(cam, size) -> float:
    """The camera's focal length in pixels on a photo of `size`, as its sensor settings make it."""
    d = cam.data
    fit = d.sensor_fit
    if fit == "AUTO":
        return d.lens / d.sensor_width * max(size)
    if fit == "HORIZONTAL":
        return d.lens / d.sensor_width * size[0]
    return d.lens / d.sensor_height * size[1]


def solve(context, cam) -> tuple[str, str]:
    """Solve the photo's camera from its points and move it there: (what it found, a warning or ""). Raises
    Refused, and changes nothing, when it can't."""
    st = context.scene.mfb_photo
    if not is_photo(cam):
        raise Refused("Pick a photo first: Add Photo, or click one in the list")
    why = _frame_problem(cam)
    if why:
        raise Refused(why)
    head = _head(context)
    size = photo_size(cam)
    placed = points(cam)
    keys = list(placed)
    keep = st.lens == "KEEP"
    focal = _focal(cam, size) if keep else None
    start = None
    if cam.get(PROP_FIT) is not None:                   # the last camera solved, as the first start
        start = P.from_blender(np.array(cam.matrix_world), _focal(cam, size))
    p2 = np.array([placed[k] for k in keys]).reshape(-1, 2)
    fit = P.solve(head_points(context, head, keys), p2, size, focal, start, [P.LABEL[k] for k in keys])
    cam.matrix_world = Matrix(P.blender_matrix(fit.camera).tolist())
    d = cam.data
    if not keep:
        d.sensor_fit, d.sensor_width, d.lens = "AUTO", P.SENSOR_MM, P.lens_mm(fit.camera.focal, size)
    d.shift_x = d.shift_y = 0.0
    distance = float(np.linalg.norm(fit.camera.translation))
    d.clip_end = max(d.clip_end, distance * 4.0)
    d.clip_start = min(d.clip_start, distance * 0.05)
    worst = P.LABEL[keys[fit.worst]]
    cam[PROP_FIT] = {"error_px": fit.rms, "worst_px": fit.max, "worst": keys[fit.worst], "points": len(keys),
                     "lens_mm": d.lens, "lens": "KEPT" if keep else "SOLVED", "lens_spread": fit.lens_spread,
                     "head": head.name}
    if context.scene.camera == cam:
        fit_frame(context.scene, cam)
    said = (f"{cam.name}: {fit.rms:.1f} px off on average, at most {fit.max:.1f} px ({worst}), over {len(keys)} "
            f"points; lens {d.lens:.0f} mm{' (kept)' if keep else ''}")
    warn = P.fit_note(fit, p2) or ("" if keep else P.lens_note(fit))
    return said, warn


def fit_line(cam) -> str:
    """The last fit of a photo, short, for the panel; "" when it isn't solved."""
    f = cam.get(PROP_FIT)
    if f is None:
        return ""
    return f"{f['error_px']:.1f} px, lens {f['lens_mm']:.0f} mm"


# --------------------------------------------------------------------------- operators


class MFB_PhotoState(bpy.types.PropertyGroup):
    head: PointerProperty(
        name="Head", type=bpy.types.Object, poll=lambda self, obj: obj.type == "MESH",
        description="The head's LOD 0 mesh the photos are matched to (empty: the Expression Editor's head)")
    lens: EnumProperty(
        name="Lens", default="SOLVE",
        items=(("SOLVE", "Solve Lens", "Find the focal length from the points, with the camera's place"),
               ("KEEP", "Keep Lens", "Keep the photo camera's Focal Length (a 35 mm equivalent): set it when you "
                                     "know the lens. 4 points are then enough")))
    status: StringProperty()


class MFB_OT_photo_add(bpy.types.Operator):
    """Add a photo of the person, front, side or three-quarter: a camera for it, the photo its background image.
    Then place points on it"""
    bl_idname = "mfb.photo_add"
    bl_label = "Add Photo"
    bl_options = {"REGISTER", "UNDO"}

    filepath: StringProperty(subtype="FILE_PATH", options={"SKIP_SAVE"})
    filter_image: bpy.props.BoolProperty(default=True, options={"HIDDEN", "SKIP_SAVE"})
    filter_folder: bpy.props.BoolProperty(default=True, options={"HIDDEN", "SKIP_SAVE"})

    def invoke(self, context, event):
        if find_head(context) is None:
            self.report({"ERROR"}, "Pick the head in Photo Match first: an assembled head's LOD 0 mesh")
            return {"CANCELLED"}
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context):
        try:
            cam = add_photo(context, self.filepath)
        except P.Refused as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        said = f"{cam.name} added: Place Points on it"
        context.scene.mfb_photo.status = said
        self.report({"INFO"}, said)
        return {"FINISHED"}


class MFB_OT_photo_switch(bpy.types.Operator):
    """Look through this photo's camera: it becomes the scene camera, and the render takes the photo's size"""
    bl_idname = "mfb.photo_switch"
    bl_label = "Switch Photo"
    bl_options = {"REGISTER", "UNDO"}

    name: StringProperty(options={"SKIP_SAVE"})

    def execute(self, context):
        cam = context.scene.objects.get(self.name)
        if not is_photo(cam):
            self.report({"ERROR"}, f"{self.name!r} isn't a photo's camera in this scene")
            return {"CANCELLED"}
        switch(context, cam)
        return {"FINISHED"}


class MFB_OT_photo_solve(bpy.types.Operator):
    """Find where the camera stood and its focal length from the points placed on the photo, and move the camera
    there. Solve again after sculpting: the closer the head is to the person, the better the camera"""
    bl_idname = "mfb.photo_solve"
    bl_label = "Solve Camera"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return active_photo(context) is not None

    def execute(self, context):
        st = context.scene.mfb_photo
        try:
            said, warn = solve(context, active_photo(context))
        except P.Refused as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        st.status = f"{said}. {warn}" if warn else said
        self.report({"WARNING" if warn else "INFO"}, st.status)
        return {"FINISHED"}


class MFB_OT_photo_clear(bpy.types.Operator):
    """Remove every point placed on the photo, and its fit. The camera stays where it is"""
    bl_idname = "mfb.photo_clear"
    bl_label = "Clear Points"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        cam = active_photo(context)
        return cam is not None and bool(cam.get(PROP_POINTS))

    def execute(self, context):
        set_points(active_photo(context), {})
        return {"FINISHED"}


# --------------------------------------------------------------------------- placing the points


NAVIGATION = {"MIDDLEMOUSE", "WHEELUPMOUSE", "WHEELDOWNMOUSE", "WHEELINMOUSE", "WHEELOUTMOUSE", "TRACKPADPAN",
              "TRACKPADZOOM", "MOUSESMARTZOOM", "NDOF_MOTION", "NUMPAD_PLUS", "NUMPAD_MINUS", "NUMPAD_0", "HOME"}
KEYS_TEXT = "Click: place   Left / Right: previous / next   Delete: remove   Enter or Esc: finish"
NO_VIEWPORT = ("Place Points takes clicks in a 3D Viewport. From a script, call photo_match.set_points, then "
               "Solve Camera (mfb.photo_solve)")


def frame(context, region, rv3d, cam):
    """(left, bottom, right, top) of the camera frame in the region, in pixels; None outside the camera view."""
    if rv3d is None or rv3d.view_perspective != "CAMERA" or context.scene.camera != cam:
        return None
    m = cam.matrix_world
    xy = [view3d_utils.location_3d_to_region_2d(region, rv3d, m @ v) for v in cam.data.view_frame(scene=context.scene)]
    if any(p is None for p in xy):
        return None
    xs, ys = [p.x for p in xy], [p.y for p in xy]
    return min(xs), min(ys), max(xs), max(ys)


def to_photo(box, size, x, y) -> tuple[float, float]:
    """A region pixel (x, y) as a pixel of the photo filling the frame `box`: from its top-left corner, v down."""
    left, bottom, right, top = box
    return (x - left) / (right - left) * size[0], (top - y) / (top - bottom) * size[1]


def to_region(box, size, uv) -> tuple[float, float]:
    left, bottom, right, top = box
    return left + uv[0] / size[0] * (right - left), top - uv[1] / size[1] * (top - bottom)


class MFB_OT_photo_place(bpy.types.Operator):
    """Place points on the photo, one click each, in the camera view: the eye corners, the tip of the nose, the
    mouth corners and more. Skip those the photo doesn't show with the arrow keys. Once there are enough, the
    camera is solved again after each click. Enter or Esc finishes"""
    bl_idname = "mfb.photo_place"
    bl_label = "Place Points"
    bl_options = {"UNDO"}

    @classmethod
    def poll(cls, context):
        return active_photo(context) is not None

    def invoke(self, context, event):
        if context.area is None or context.area.type != "VIEW_3D":      # a script's INVOKE_DEFAULT, say
            self.report({"ERROR"}, NO_VIEWPORT)
            return {"CANCELLED"}
        self.cam = active_photo(context)
        why = _frame_problem(self.cam)
        if why:
            self.report({"ERROR"}, why)
            return {"CANCELLED"}
        switch(context, self.cam)
        self.size = photo_size(self.cam)
        self.placed = points(self.cam)
        self.at = next((i for i, k in enumerate(P.KEYS) if k not in self.placed), 0)
        self.area = context.area
        self.message = ""
        self.shown = self._head_shown(context)
        self.handle = bpy.types.SpaceView3D.draw_handler_add(_draw, (self,), "WINDOW", "POST_PIXEL")
        context.workspace.status_text_set(f"Points on {self.cam.name}:   {KEYS_TEXT}")
        context.window_manager.modal_handler_add(self)
        self.area.tag_redraw()
        return {"RUNNING_MODAL"}

    def execute(self, context):     # called with no mouse event: from a script, or in background mode (blender -b)
        self.report({"ERROR"}, NO_VIEWPORT)
        return {"CANCELLED"}

    def modal(self, context, event):
        try:
            return self._event(context, event)
        except ReferenceError:                              # the camera or the viewport is gone
            self._close(context)
            return {"CANCELLED"}
        except BaseException:
            self._close(context)
            raise

    def cancel(self, context):                              # Blender ends it: another file, quitting
        self._close(context)

    def _event(self, context, event):
        if event.type in NAVIGATION or event.type in {"MOUSEMOVE", "TIMER", "WINDOW_DEACTIVATE"}:
            self.area.tag_redraw()
            return {"PASS_THROUGH"}
        if event.value not in {"PRESS", "DOUBLE_CLICK"}:
            return {"RUNNING_MODAL"}
        if event.type in {"ESC", "RET"}:
            self._close(context)
            st = context.scene.mfb_photo
            st.status = self.message or f"{self.cam.name}: {len(self.placed)} points placed"
            return {"FINISHED"}
        if event.type == "LEFTMOUSE" and not event.alt:
            region = next((r for r in self.area.regions if r.type == "WINDOW" and r.x <= event.mouse_x < r.x + r.width
                           and r.y <= event.mouse_y < r.y + r.height), None)
            box = frame(context, region, region.data, self.cam) if region is not None else None
            if box is None:
                self.message = "Look through the photo's camera to place points (Numpad 0)"
            else:
                u, v = to_photo(box, self.size, event.mouse_x - region.x, event.mouse_y - region.y)
                if 0 <= u <= self.size[0] and 0 <= v <= self.size[1]:
                    self.place(context, (u, v))
        elif event.type in {"RIGHT_ARROW", "DOWN_ARROW", "TAB"}:
            self.at = (self.at + 1) % len(P.KEYS)
        elif event.type in {"LEFT_ARROW", "UP_ARROW"}:
            self.at = (self.at - 1) % len(P.KEYS)
        elif event.type in {"DEL", "BACK_SPACE", "X"}:
            if self.placed.pop(P.KEYS[self.at], None) is not None:
                _store(self.cam, self.placed)
                self._solve(context)
        self.area.tag_redraw()
        return {"RUNNING_MODAL"}

    def place(self, context, uv) -> None:
        """Put the current point at a pixel of the photo, solve when there are enough, and go to the next one not
        placed yet."""
        self.placed[P.KEYS[self.at]] = np.array(uv, np.float64)
        _store(self.cam, self.placed)
        n = len(P.KEYS)
        self.at = next((i % n for i in range(self.at + 1, self.at + n) if P.KEYS[i % n] not in self.placed), self.at)
        self._solve(context)

    def _solve(self, context) -> None:
        least = P.MIN_POINTS_LENS if context.scene.mfb_photo.lens == "KEEP" else P.MIN_POINTS
        if len(self.placed) < least:
            self.message = f"{len(self.placed)} points placed: the camera is solved from {least}"
            return
        try:
            said, warn = solve(context, self.cam)
            self.message = f"{said}. {warn}" if warn else said
        except P.Refused as exc:
            self.message = str(exc)
        self.shown = self._head_shown(context)

    def _head_shown(self, context) -> dict:
        """The head's points in world space, to show where the solved camera sees them; {} without a fit."""
        if self.cam.get(PROP_FIT) is None:
            return {}
        try:
            head = _head(context)
            return dict(zip(P.KEYS, head_points(context, head, P.KEYS)))
        except P.Refused:
            return {}

    def _close(self, context) -> None:
        if self.handle is None:
            return
        bpy.types.SpaceView3D.draw_handler_remove(self.handle, "WINDOW")
        self.handle = None
        context.workspace.status_text_set(None)
        try:
            self.area.tag_redraw()
        except ReferenceError:
            pass


def _draw(op) -> None:
    """The points placed, where the solved camera shows the head's, the current point and what to click, over the
    viewport."""
    import blf
    import gpu
    from gpu_extras.batch import batch_for_shader
    from gpu_extras.presets import draw_circle_2d
    context = bpy.context
    try:
        if context.area != op.area:
            return
        region, rv3d = context.region, context.region_data
        box = frame(context, region, rv3d, op.cam)
        key = P.KEYS[op.at]
        if box is not None:
            lines = []
            for k, uv in op.placed.items():
                xy = to_region(box, op.size, uv)
                for r in (2.0, 5.0):
                    draw_circle_2d(xy, CURRENT if k == key else PLACED, r, segments=20)
                if k in op.shown:
                    at = view3d_utils.location_3d_to_region_2d(region, rv3d, Vector(op.shown[k]))
                    if at is not None:
                        lines += [xy, tuple(at)]
            if key not in op.placed and key in op.shown:            # where the head has it: about where it goes
                at = view3d_utils.location_3d_to_region_2d(region, rv3d, Vector(op.shown[key]))
                if at is not None:
                    draw_circle_2d(tuple(at), CURRENT, 14.0, segments=24)
            if lines:
                shader = gpu.shader.from_builtin("UNIFORM_COLOR")
                shader.uniform_float("color", HEAD)
                batch_for_shader(shader, "LINES", {"pos": lines}).draw(shader)
                for a in lines[1::2]:
                    draw_circle_2d(a, HEAD, 2.0, segments=12)
        scale = context.preferences.system.ui_scale
        left = 20.0 * scale + next((r.width for r in op.area.regions if r.type == "TOOLS"), 0)
        least = P.MIN_POINTS_LENS if context.scene.mfb_photo.lens == "KEEP" else P.MIN_POINTS
        texts = ((P.LABEL[key], 20, CURRENT),
                 (f"{op.at + 1} of {len(P.KEYS)}, {'placed' if key in op.placed else 'click it on the photo'}. "
                  f"Placed: {len(op.placed)} (the camera is solved from {least})", 13, (1, 1, 1, 1)),
                 (SIDES, 13, (1, 1, 1, 0.7)),
                 (op.message or ("Look through the photo's camera to place points (Numpad 0)" if box is None else ""),
                  13, (1, 1, 1, 1)),
                 (KEYS_TEXT, 13, (1, 1, 1, 0.7)))
        y = 130.0 * scale
        for text, size, colour in texts:
            blf.size(0, size * scale)
            blf.color(0, *colour)
            blf.position(0, left, y, 0)
            blf.draw(0, text)
            y -= (size + 8) * scale
    except ReferenceError:
        return


# --------------------------------------------------------------------------- panel


class MFB_PT_photo_match(bpy.types.Panel):
    bl_label = "Photo Match"
    bl_idname = "MFB_PT_photo_match"
    bl_ui_units_x = 16          # width when opened as a floating panel from the menu
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "MetaHuman"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        st = context.scene.mfb_photo
        layout = self.layout
        layout.prop(st, "head")
        if st.head is None:
            found = find_head(context)
            layout.label(text=f"Uses {found.name}" if found else "Pick the head's LOD 0 mesh", icon="INFO")
        col = layout.column(align=True)
        for cam in photos(context.scene):
            row = col.row(align=True)
            op = row.operator("mfb.photo_switch", text=cam.name, icon="IMAGE_REFERENCE",
                              depress=context.scene.camera == cam)
            op.name = cam.name
            row.label(text=fit_line(cam) or f"{len(cam.get(PROP_POINTS) or {})} points")
        layout.operator("mfb.photo_add", icon="FILE_IMAGE")
        cam = active_photo(context)
        if cam is not None:
            box = layout.box()
            box.label(text=cam.name, icon="CAMERA_DATA")
            row = box.row(align=True)
            row.operator("mfb.photo_place", icon="CURSOR")
            row.operator("mfb.photo_clear", text="", icon="X")
            row = box.row(align=True)
            row.prop(st, "lens", text="")
            sub = row.row(align=True)
            sub.active = st.lens == "KEEP"
            sub.prop(cam.data, "lens", text="")
            box.operator("mfb.photo_solve", icon="CON_CAMERASOLVER")
            bg = background(cam)
            if bg is not None:
                row = box.row(align=True)
                row.prop(bg, "alpha", text="Opacity", slider=True)
                row.prop(bg, "display_depth", text="")
        if st.status:
            layout.label(text=st.status, icon="INFO")
        layout.label(text=RIGHTS, icon="LOCKED")


CLASSES = (MFB_PhotoState, MFB_OT_photo_add, MFB_OT_photo_switch, MFB_OT_photo_solve, MFB_OT_photo_clear,
           MFB_OT_photo_place, MFB_PT_photo_match)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.mfb_photo = PointerProperty(type=MFB_PhotoState)


def unregister():
    del bpy.types.Scene.mfb_photo
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
