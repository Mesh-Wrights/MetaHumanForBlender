"""Hairstyle Library: save hair Curves objects as a style file, and put a style on any MetaHuman head.

Save Style reads the selected hair (at rest: surface deform modifiers off), finds where each strand grows on its
character's head mesh (the nearest point of the head at rest, from its Basis shape) and stores the strands in the
skin's frame there, by UV, in metres (core/hair_style.py). A thumbnail is rendered with Workbench in a scene of its
own, from a copy of the head and the strands, so nothing of the user's scene is changed. The file goes to the styles
folder set in the preferences (or Blender's user folder for the add-on).

Add rebuilds each strand on the chosen character's head: at its UV's place, turned with the skin there, in the head's
units, then fitted to the head's shape. Each part of the style becomes a hair Curves object, a child of the head,
with the head as its surface (Blender's hair Surface setting, its UV map and each strand's surface_uv_coordinate),
as Blender's hair tools set it.
"""
from __future__ import annotations

import datetime
import os
import shutil
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import bpy
import bpy.utils.previews
import numpy as np
from bpy.props import BoolProperty, EnumProperty, FloatProperty, PointerProperty, StringProperty
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

from ..blender import meshio as MIO
from ..blender.bind import character_mesh
from ..blender.build import FOLLOW, PROP_ROLE
from ..blender.menu import PACKAGE, _prefs, addon_version
from ..blender.refit import units_per_metre
from ..core import hair_style as HS
from ..core.bind import barycentric
from . import export as gexport, guides as gguides

DEFORM_NODE = "GeometryNodeDeformCurvesOnSurface"
PROP_STYLE = "mfb_hair_style"           # on a hair object made by Add: the style's name
UV_ATTR = "surface_uv_coordinate"
# Not kept as attributes: the points are the strands, the root UVs are made again on the new head, and the curve
# type settings are Blender's own (a style's strands are points: Bezier handles would need moving with them). Guide
# weights name the strands of a guides object the style doesn't hold.
SKIP_ATTRS = {"position", UV_ATTR, "curve_type", "handle_left", "handle_right", "handle_type_left",
              "handle_type_right", "nurbs_weight", "nurbs_order", "knots_mode", "normal_mode", "resolution", "cyclic",
              gguides.IDS_ATTR, gguides.WEIGHTS_ATTR}
OFF_HEAD = 0.01                         # metres: a root further than this from the head doesn't grow on it
RENDER_SIZE = 256                       # pixels: the thumbnail is rendered at this size, then halved
HAIR_COLOUR = (0.23, 0.14, 0.08, 1.0)
SKIN_COLOUR = (0.8, 0.62, 0.52, 1.0)
FIT_MAX_MM = HS.REACH * 1000.0


class Refused(Exception):
    """Why the style can't be saved or added; nothing is changed."""


# --------------------------------------------------------------------------- the styles folder


def default_folder() -> Path | None:
    """The add-on's own user folder for styles: in its extension folder, or Blender's config folder."""
    for make in (lambda: bpy.utils.extension_path_user(PACKAGE, path="styles", create=True),
                 lambda: bpy.utils.user_resource("CONFIG", path=os.path.join("mfb", "styles"), create=True)):
        try:
            path = make()
        except Exception:
            continue
        if isinstance(path, str) and path and os.path.isabs(path):
            return Path(path)
    return None


def folder_of(s) -> Path | None:
    """The styles folder: the one set (preferences, or this scene when the add-on has no preferences), else
    default_folder."""
    chosen = bpy.path.abspath(s.folder) if s.folder else ""
    return Path(chosen) if chosen else default_folder()


def _get_folder(self) -> str:
    prefs = _prefs()
    return prefs.styles_dir if prefs is not None and hasattr(prefs, "styles_dir") else self.get("folder_dir", "")


def _set_folder(self, value: str) -> None:
    prefs = _prefs()
    if prefs is not None and hasattr(prefs, "styles_dir"):
        prefs.styles_dir = value
    self["folder_dir"] = value


def _folder_update(self, context):
    entries = library(self, refresh=True)
    if entries and self.style not in {e.path for e in entries}:
        self.style = entries[0].path


# --------------------------------------------------------------------------- the gallery


@dataclass
class Entry:
    path: str
    name: str
    strands: int
    parts: list
    info: dict


_previews = None
_library = {"dir": None, "entries": [], "items": [], "icons": {}}


def _no_icon() -> int:
    return bpy.types.UILayout.bl_rna.functions["prop"].parameters["icon"].enum_items["CURVES_DATA"].value


def library(s, refresh: bool = False) -> list[Entry]:
    """The styles in the styles folder, by name, cached per folder with their thumbnails loaded as icons. A file
    that isn't a readable style is left out."""
    folder = folder_of(s)
    key = str(folder) if folder else ""
    if refresh or key != _library["dir"]:
        entries = []
        if folder is not None and folder.is_dir():
            for path in sorted(folder.glob("*" + HS.EXTENSION), key=lambda p: p.name.lower()):
                try:
                    meta, thumb = HS.read_summary(path)
                except HS.StyleError:
                    continue
                entries.append((Entry(str(path), str(meta.get("name") or path.stem), int(meta.get("strands", 0)),
                                      [p.get("name", "") for p in meta.get("parts", [])], dict(meta.get("info", {}))),
                                thumb))
        icons = {}
        if _previews is not None:
            _previews.clear()
            for e, thumb in entries:
                if thumb is None:
                    continue
                try:
                    pv = _previews.new(e.path)
                    pv.image_size = (thumb.shape[1], thumb.shape[0])
                    pv.image_pixels_float = (thumb.astype(np.float32) / 255.0).ravel()
                    icons[e.path] = pv.icon_id
                except (KeyError, RuntimeError, AttributeError, ValueError):
                    pass
        found = [e for e, _ in entries]
        items = [(e.path, e.name, f"{e.name}: {e.strands} strands", i) for i, e in enumerate(found)]
        _library.update(dir=key, entries=found, items=items, icons=icons)
    return _library["entries"]


def _style_items(self, context):
    library(self)
    return _library["items"]


# The chosen style is kept as its file's path. Blender would keep an item's number, which here is the style's place
# in the folder's list: a style added to the folder, or taken out of it, before the chosen one would make another
# style the chosen one, on Refresh Styles or when the file is opened again.
def _get_style(self) -> int:
    paths = [e.path for e in library(self)]
    chosen = self.get("style_path", "")
    return paths.index(chosen) if chosen in paths else 0     # the first one, as long as the chosen one is not there


def _set_style(self, value: int) -> None:
    entries = library(self)
    if 0 <= value < len(entries):
        self["style_path"] = entries[value].path


class MFB_StyleSettings(bpy.types.PropertyGroup):
    folder: StringProperty(name="Styles Folder", subtype="DIR_PATH", get=_get_folder, set=_set_folder,
                           update=_folder_update,
                           description="Folder where hairstyles are saved and found. Empty: the add-on's own user "
                                       "folder. Remembered between sessions (Preferences)")
    filter: StringProperty(name="Filter", options={"TEXTEDIT_UPDATE"},
                           description="Show only styles whose name contains this text")
    style: EnumProperty(name="Style", items=_style_items, get=_get_style, set=_set_style,
                        description="The style to add")
    fit_within_mm: FloatProperty(
        name="Fit Within (mm)", default=HS.FIT_WITHIN * 1000.0, min=0.0, max=FIT_MAX_MM,
        description="Hair this close to the skin keeps its height above the new head's skin, and the rest of the "
                    "strand follows. 0: the strands keep their shape exactly, turned with the skin at their roots")


def _settings(context) -> MFB_StyleSettings:
    return context.scene.mfb_hair_styles


# --------------------------------------------------------------------------- characters and heads


def _partners(arm) -> list:
    """`arm` and the other skeleton of its character when it was assembled with split skeletons."""
    found = [arm]
    for obj in bpy.data.objects:
        if obj.type != "ARMATURE" or obj is arm:
            continue
        linked = any(c.name.startswith(FOLLOW) and getattr(c, "target", None) == obj
                     for pb in arm.pose.bones for c in pb.constraints) or any(
            c.name.startswith(FOLLOW) and getattr(c, "target", None) == arm
            for pb in obj.pose.bones for c in pb.constraints)
        if linked:
            found.append(obj)
    return found


def head_of(arm):
    """(the character's head mesh, the armature it is skinned to), or (None, None)."""
    for a in _partners(arm):
        head = character_mesh(a, "head")
        if head is not None:
            return head, a
    return None, None


def _character_of(obj):
    """The armature of the character `obj` belongs to (its rig, one of its meshes, or hair on its head), or None."""
    seen = 0
    while obj is not None and seen < 8:
        if obj.type == "ARMATURE" and head_of(obj)[0] is not None:
            return obj
        if obj.type == "CURVES" and obj.data.surface is not None and obj.data.surface.get(PROP_ROLE) == "head":
            obj = obj.data.surface
        else:
            obj = obj.parent
        seen += 1
    return None


def _scene_characters(scene) -> list:
    """The scene's characters with a head, one armature each, by name."""
    out, heads = [], set()
    for obj in sorted((o for o in scene.objects if o.type == "ARMATURE"), key=lambda o: o.name):
        head, _ = head_of(obj)
        if head is not None and head.name not in heads:
            heads.add(head.name)
            out.append(obj)
    return out


def pick_character(context, name: str = "", hairs=()):
    """The character to save from or add to: the armature named `name`; else the one the hair grows on (its surface
    or parent); else the one selected (its rig or one of its meshes); else the scene's only one. Raises Refused."""
    if name:
        arm = context.scene.objects.get(name)
        if arm is None or _character_of(arm) is None:
            raise Refused(f"{name} is not the rig of an assembled character with a head in this scene")
        return arm
    for group in ([h for h in hairs], [o for o in context.selected_objects if o.type != "CURVES"]):
        found = {}
        for obj in group:
            arm = _character_of(obj)
            if arm is not None:
                found.setdefault(head_of(arm)[0].name, arm)
        if len(found) > 1:
            raise Refused("The selection is on several characters: " + ", ".join(sorted(found)) +
                          ". Select hair and characters of one character")
        if found:
            return next(iter(found.values()))
    chars = _scene_characters(context.scene)
    if len(chars) == 1:
        return chars[0]
    if not chars:
        raise Refused("No assembled character with a head in this scene: assemble a MetaHuman first "
                      "(Character Assembler)")
    raise Refused("Several characters in this scene: also select the one to use (its rig or its head)")


def _rig_matrix(obj, arm) -> np.ndarray:
    return np.array(arm.matrix_world.inverted() @ obj.matrix_world, np.float64)


def _apply(m: np.ndarray, co: np.ndarray) -> np.ndarray:
    return np.asarray(co, np.float64) @ m[:3, :3].T + m[:3, 3]


@dataclass
class _Head:
    obj: object
    arm: object
    verts: np.ndarray           # (V, 3) at rest (Basis), in the rig's space
    tris: np.ndarray            # (T, 3)
    corner_uvs: np.ndarray      # (T, 3, 2)
    normals: np.ndarray
    tangents: np.ndarray
    bvh: BVHTree
    uv_map: str
    units: float                # units per metre


def _head_data(head, arm) -> _Head:
    me = head.data
    if not len(me.uv_layers):
        raise Refused(f"{head.name} has no UV map: the style is placed by the MetaHuman head's UVs")
    me.calc_loop_triangles()
    tris = MIO.triangles(me)
    if not len(tris):
        raise Refused(f"{head.name} has no faces")
    verts = _apply(_rig_matrix(head, arm), MIO.basis_positions(me, np.float64))
    uv_layer = me.uv_layers.active or me.uv_layers[0]
    uv = MIO.read(uv_layer.data, "uv", 2, np.float64)
    corner_uvs = uv[MIO.read(me.loop_triangles, "loops", 3, np.int64)]
    bvh = BVHTree.FromPolygons(verts.tolist(), tris.tolist(), all_triangles=True)
    return _Head(head, arm, verts, tris, corner_uvs, HS.vertex_normals(verts, tris),
                 HS.vertex_tangents(verts, tris, corner_uvs), bvh, uv_layer.name, units_per_metre(arm))


class _Progress:
    """The window manager's progress (the cursor) over long loops, and a line in the console once it is slow."""

    def __init__(self, context, total: int, what: str):
        self.wm, self.total, self.what = context.window_manager, max(int(total), 1), what
        self.start, self.said = time.monotonic(), False
        self.wm.progress_begin(0, self.total)

    def update(self, done: int) -> None:
        self.wm.progress_update(min(done, self.total))
        if not self.said and time.monotonic() - self.start > 2.0:
            print(f"[mfb] {self.what}: {self.total} points, please wait")
            self.said = True

    def end(self) -> None:
        self.wm.progress_end()


def _nearest(bvh, points, reach=None, progress=None, done=0):
    """(found (N,) bool, location (N, 3), normal (N, 3), triangle (N,), distance (N,)): each point's nearest point on
    the BVH's triangles, within `reach` (None: any distance)."""
    n = len(points)
    found = np.zeros(n, bool)
    loc, nrm = np.zeros((n, 3)), np.zeros((n, 3))
    tri, dist = np.zeros(n, np.int64), np.full(n, np.inf)
    find = bvh.find_nearest
    for i, p in enumerate(np.asarray(points, np.float64).tolist()):
        hit = find(p) if reach is None else find(p, reach)
        if hit[0] is not None:
            found[i] = True
            loc[i], nrm[i], tri[i], dist[i] = hit[0], hit[1], hit[2], hit[3]
        if progress is not None and not i % 20000:
            progress.update(done + i)
    return found, loc, nrm, tri, dist


# --------------------------------------------------------------------------- hair objects


def _attr_key(data_type: str) -> str:
    if data_type in {"FLOAT_COLOR", "BYTE_COLOR"}:
        return "color"
    if data_type in {"FLOAT2", "FLOAT_VECTOR"}:
        return "vector"
    return "value"


def _read_attr(a, count: int) -> np.ndarray:
    dtype, width = HS.DATA_TYPES[a.data_type]
    buf = np.zeros(count * width, dtype)
    a.data.foreach_get(_attr_key(a.data_type), buf)
    return buf.reshape(count, width) if width > 1 else buf


def read_hair(obj, depsgraph):
    """(sizes (S,), points (P, 3) in the object's space, attributes kept, names of attributes left out) of a hair
    Curves object as evaluated."""
    c = obj.evaluated_get(depsgraph).data
    n_curves, n_points = len(c.curves), len(c.points)
    offsets = np.zeros(n_curves + 1, np.int32)
    if n_curves:
        c.curve_offset_data.foreach_get("value", offsets)
    sizes = np.diff(offsets).astype(np.int64)
    pts = np.zeros(n_points * 3, np.float32)
    if n_points:
        c.position_data.foreach_get("vector", pts)
    attrs, left = [], []
    for a in c.attributes:
        if a.name.startswith(".") or a.name in SKIP_ATTRS or a.domain not in HS.DOMAINS:
            continue
        if a.data_type not in HS.DATA_TYPES:
            left.append(a.name)
            continue
        count = n_points if a.domain == "POINT" else n_curves
        attrs.append(HS.Attribute(a.name, a.domain, a.data_type, _read_attr(a, count)))
    return sizes, pts.reshape(-1, 3).astype(np.float64), attrs, left


def selected_hair(context) -> list:
    """The selected hair Curves objects, the active one first."""
    hairs = [o for o in context.selected_objects if o.type == "CURVES"]
    active = context.active_object
    if active in hairs:
        hairs.remove(active)
        hairs.insert(0, active)
    return hairs


# --------------------------------------------------------------------------- save


def make_style(context, hairs, name: str, arm) -> tuple[HS.Style, _Head, list, list[str]]:
    """(the style, the head it was made on, [(sizes, points in rig space)] per part, notes) from hair objects on
    `arm`'s character. Raises Refused."""
    head, skin_arm = head_of(arm)
    hd = _head_data(head, skin_arm)
    upm = hd.units
    parts, shown, notes = [], [], []
    rig_of = np.array(skin_arm.matrix_world.inverted(), np.float64)
    with gexport.as_made(hairs):
        depsgraph = context.evaluated_depsgraph_get()
        read = [(obj, *read_hair(obj, depsgraph)) for obj in hairs]
    empty = [obj.name for obj, sizes, *_ in read if not len(sizes)]
    if empty:
        raise Refused(f"{', '.join(empty)} has no strands")
    progress = _Progress(context, sum(len(p) for _, _, p, _, _ in read), "Saving the hairstyle")
    try:
        for obj, sizes, pts, attrs, left in read:
            _save_part(hd, obj, sizes, pts, attrs, left, rig_of, parts, shown, notes, progress)
    finally:
        progress.end()
    info = {"tool": f"MetaHuman for Blender {addon_version()}", "blender": bpy.app.version_string,
            "saved": datetime.datetime.now().isoformat(timespec="seconds"),
            "head": {"mesh": head.data.name, "vertices": len(head.data.vertices), "uv_map": hd.uv_map},
            "units_per_metre": hd.units}
    return HS.Style(name, parts, None, info), hd, shown, notes


def _scale_radius(attrs: list, factor: float) -> list:
    """The attributes, with the strands' width in other units."""
    return [HS.Attribute(a.name, a.domain, a.data_type, np.asarray(a.values) * factor)
            if a.name == "radius" and a.data_type == "FLOAT" else a for a in attrs]


def _scale_of(m) -> float:
    return float(np.cbrt(abs(np.linalg.det(np.asarray(m, np.float64)[:3, :3])))) or 1.0


def _save_part(hd, obj, sizes, pts, attrs, left, rig_of, parts, shown, notes, progress) -> None:
    """Add one hair object's strands to `parts` (and, in the rig's space, to `shown`; what to say to `notes`)."""
    upm = hd.units
    done = sum(p.points for p in parts)
    to_rig = rig_of @ np.array(obj.matrix_world, np.float64)
    pts, attrs = _apply(to_rig, pts), _scale_radius(attrs, _scale_of(to_rig))
    roots = pts[HS.root_indices(sizes)]
    _, foot, _, tri, dist = _nearest(hd.bvh, roots)
    bary = barycentric(foot, *(hd.verts[hd.tris[tri, k]] for k in range(3)))
    foot = HS.at_bary(hd.verts, tri, bary, hd.tris)
    frame = HS.frames(tri, bary, hd.tris, hd.normals, hd.tangents)
    local = HS.encode(pts, sizes, foot, frame, 1.0 / upm)
    found, loc, nrm, _, _ = _nearest(hd.bvh, pts, HS.REACH * upm, progress, done)
    height = np.full(len(pts), np.inf)
    height[found] = HS.heights(pts[found], loc[found], nrm[found]) / upm
    off = int(np.count_nonzero(dist > OFF_HEAD * upm))
    if off:
        notes.append(f"{obj.name}: {off} of {len(sizes)} strands start more than {OFF_HEAD * 100:.0f} cm from "
                     f"the head; they are kept, placed from the nearest point of the head")
    if left:
        notes.append(f"{obj.name}: attributes not kept: {', '.join(sorted(left))}")
    mats = [m.name for m in obj.data.materials if m is not None]
    parts.append(HS.Part(obj.name, sizes, HS.uv_at(tri, bary, hd.corner_uvs), local, height, attrs, mats))
    shown.append((sizes, pts))


def render_thumbnail(hd: _Head, strands) -> np.ndarray:
    """(THUMB_SIZE, THUMB_SIZE, 4) uint8: the strands on the head at rest, rendered with Workbench from the front,
    a little to the side, in a scene made for it and removed after. Raises RuntimeError if it can't render."""
    scene = bpy.data.scenes.new("_mfb_style_thumbnail")
    had_result = bpy.data.images.get("Render Result") is not None
    folder = Path(tempfile.mkdtemp(prefix="mfb_style_"))
    objs, hair_data, cam_data, image = [], [], None, None
    try:
        r = scene.render
        r.engine = "BLENDER_WORKBENCH"
        r.resolution_x = r.resolution_y = RENDER_SIZE
        r.resolution_percentage = 100
        r.film_transparent = True
        r.image_settings.file_format = "PNG"
        r.image_settings.color_mode = "RGBA"
        r.filepath = str(folder / "thumb.png")
        if hasattr(r, "hair_type"):
            r.hair_type = "STRIP"
        shading = scene.display.shading
        shading.light = "STUDIO"
        shading.color_type = "OBJECT"
        head = bpy.data.objects.new("_mfb_thumb_head", hd.obj.data)        # the head's own mesh, not a copy
        head.matrix_world = Matrix(_rig_matrix(hd.obj, hd.arm).tolist())
        head.color = SKIN_COLOUR
        objs.append(head)
        allpts = np.concatenate([p for _, p in strands] + [hd.verts])
        size = float(np.linalg.norm(allpts.max(axis=0) - allpts.min(axis=0))) or 1.0
        for sizes, pts in strands:
            cd = bpy.data.hair_curves.new("_mfb_thumb_hair")
            hair_data.append(cd)
            cd.add_curves(np.asarray(sizes).tolist())
            cd.position_data.foreach_set("vector", pts.astype(np.float32).ravel())
            rad = cd.attributes.get("radius") or cd.attributes.new("radius", "FLOAT", "POINT")
            rad.data.foreach_set("value", np.full(len(pts), size / 1500.0, np.float32))
            obj = bpy.data.objects.new("_mfb_thumb_hair", cd)
            obj.color = HAIR_COLOUR
            objs.append(obj)
        towards = Vector((0.55, -1.0, 0.2)).normalized()          # the character faces -Y: front, a little right
        cam_data = bpy.data.cameras.new("_mfb_thumb_camera")
        cam_data.type = "ORTHO"
        cam = bpy.data.objects.new("_mfb_thumb_camera", cam_data)
        cam.rotation_euler = (-towards).to_track_quat("-Z", "Y").to_euler()
        axes = np.array(cam.rotation_euler.to_matrix(), np.float64)      # columns: the camera's x, y, z
        seen = allpts @ axes                                             # x, y on the picture; z towards the camera
        s_lo, s_hi = seen.min(axis=0), seen.max(axis=0)
        mid = (s_lo + s_hi) / 2.0
        cam.location = Vector((axes @ np.array([mid[0], mid[1], s_hi[2] + 0.5 * size])).tolist())
        cam_data.ortho_scale = float((s_hi[:2] - s_lo[:2]).max() * 1.1)
        cam_data.clip_start, cam_data.clip_end = size * 0.01, size * 3.0
        objs.append(cam)
        for o in objs:
            scene.collection.objects.link(o)
        scene.camera = cam
        bpy.ops.render.render(write_still=True, scene=scene.name)
        png = folder / "thumb.png"
        if not png.exists():
            raise RuntimeError("the render wrote no picture")
        image = bpy.data.images.load(str(png))
        image.scale(HS.THUMB_SIZE, HS.THUMB_SIZE)
        px = np.zeros(HS.THUMB_SIZE * HS.THUMB_SIZE * 4, np.float32)
        image.pixels.foreach_get(px)
        return np.clip(np.rint(px * 255.0), 0, 255).astype(np.uint8).reshape(HS.THUMB_SIZE, HS.THUMB_SIZE, 4)
    finally:
        if image is not None:
            bpy.data.images.remove(image)
        for o in objs:
            bpy.data.objects.remove(o)
        for cd in hair_data:
            bpy.data.hair_curves.remove(cd)
        if cam_data is not None:
            bpy.data.cameras.remove(cam_data)
        bpy.data.scenes.remove(scene)
        if not had_result and bpy.data.images.get("Render Result") is not None:
            bpy.data.images.remove(bpy.data.images["Render Result"])
        shutil.rmtree(folder, ignore_errors=True)


def save_style(context, hairs, name: str, folder: Path, replace: bool = False, armature: str = "",
               thumbnail: str = "AUTO") -> tuple[Path, HS.Style, list[str]]:
    """Save `hairs` as the style `name` in `folder`. (its file, the style, notes). Raises Refused; nothing is written
    then."""
    name = name.strip()
    if not hairs:
        raise Refused("Select the hair (Curves objects) to save as a style")
    if not name:
        raise Refused("Give the style a name")
    if folder is None:
        raise Refused("No styles folder: set one in the add-on's preferences")
    path = folder / HS.file_name(name)
    if path.exists() and not replace:
        raise Refused(f"A style named {path.stem} is already in the styles folder: choose another name, or tick "
                      "Replace")
    arm = pick_character(context, armature, hairs)
    style, hd, shown, notes = make_style(context, hairs, name, arm)
    if thumbnail == "AUTO" and bpy.app.background:
        notes.append("No thumbnail: Blender runs without a window, where it may have no graphics to render with")
    elif thumbnail != "NONE":
        try:
            style.thumbnail = render_thumbnail(hd, shown)
        except Exception as exc:                    # a style without a picture is still a style
            notes.append(f"No thumbnail: it couldn't be rendered ({exc})")
    try:
        folder.mkdir(parents=True, exist_ok=True)
        HS.write_style(path, style)
    except (OSError, HS.StyleError) as exc:
        raise Refused(f"Couldn't save the style: {exc}") from exc
    return path, style, notes


# --------------------------------------------------------------------------- add


def _uv_bvh(hd: _Head) -> BVHTree:
    corners = hd.corner_uvs.reshape(-1, 2)
    flat = np.concatenate([corners, np.zeros((len(corners), 1))], axis=1)
    return BVHTree.FromPolygons(flat.tolist(), np.arange(len(corners)).reshape(-1, 3).tolist(), all_triangles=True)


def place_part(hd: _Head, part: HS.Part, fit_within: float, uv_tree=None, progress=None, done: int = 0):
    """(points (P, 3) in the rig's space, root UVs (S, 2)) of a style's part on the head `hd`, fitted to its shape
    within `fit_within` metres of the skin (0: not fitted)."""
    uv_tree = uv_tree or _uv_bvh(hd)
    uv = np.asarray(part.root_uv, np.float64)
    _, at, _, tri, _ = _nearest(uv_tree, np.concatenate([uv, np.zeros((len(uv), 1))], axis=1))
    corners = hd.corner_uvs[tri]
    bary = HS.barycentric_2d(at[:, :2], corners[:, 0], corners[:, 1], corners[:, 2])
    foot = HS.at_bary(hd.verts, tri, bary, hd.tris)
    frame = HS.frames(tri, bary, hd.tris, hd.normals, hd.tangents)
    pts = HS.place(part.local, part.sizes, foot, frame, hd.units)
    if fit_within > 0.0:
        height = np.asarray(part.height, np.float64) * hd.units
        within = fit_within * hd.units
        need = np.isfinite(height) & (height < within)
        idx = np.flatnonzero(need)
        height = np.where(need, height, np.inf)
        for step in (HS.fit, HS.settle):            # settle: from where fit put them, nearest found again
            nearest, normal = np.zeros_like(pts), np.zeros_like(pts)
            _, loc, nrm, _, _ = _nearest(hd.bvh, pts[idx], None, progress, done)
            nearest[idx], normal[idx] = loc, nrm
            pts = HS.fit(pts, part.sizes, height, nearest, normal, within) if step is HS.fit else \
                HS.settle(pts, height, nearest, normal, within)
    return pts, HS.uv_at(tri, bary, hd.corner_uvs)


def _write_attr(cd, a: HS.Attribute, notes: list, label: str) -> None:
    have = cd.attributes.get(a.name)
    if have is not None and (have.domain != a.domain or have.data_type != a.data_type):
        notes.append(f"{label}: attribute {a.name} left out (Blender has its own of another type)")
        return
    try:
        attr = have or cd.attributes.new(a.name, a.data_type, a.domain)
        values = np.asarray(a.values)
        attr.data.foreach_set(_attr_key(a.data_type), values.astype(HS.DATA_TYPES[a.data_type][0]).ravel())
    except (RuntimeError, TypeError, ValueError) as exc:
        notes.append(f"{label}: attribute {a.name} left out ({exc})")


def make_hair(context, hd: _Head, part: HS.Part, pts_rig, root_uv, style_name: str, collection, notes: list,
              made_units: float):
    """A hair Curves object for a style's part: a child of the head, with the head as its surface. `made_units`: the
    units per metre of the character the style was saved from, which its widths are in."""
    label = style_name if part.name == style_name else f"{style_name} - {part.name}"
    cd = bpy.data.hair_curves.new(label)
    cd.add_curves(np.asarray(part.sizes, np.int64).tolist())
    to_head = np.linalg.inv(_rig_matrix(hd.obj, hd.arm))
    cd.position_data.foreach_set("vector", _apply(to_head, pts_rig).astype(np.float32).ravel())
    for a in _scale_radius(part.attributes, _scale_of(to_head) * hd.units / made_units):
        if a.name not in SKIP_ATTRS:                # styles saved before guide weights were left out have them
            _write_attr(cd, a, notes, label)
    uv = cd.attributes.get(UV_ATTR) or cd.attributes.new(UV_ATTR, "FLOAT2", "CURVE")
    uv.data.foreach_set("vector", np.asarray(root_uv, np.float32).ravel())
    cd.surface = hd.obj
    cd.surface_uv_map = hd.uv_map
    missing = []
    for name in part.materials:
        mat = bpy.data.materials.get(name)
        if mat is None:
            missing.append(name)
        else:
            cd.materials.append(mat)
    if missing:
        notes.append(f"{label}: material {', '.join(missing)} not in this file")
    obj = bpy.data.objects.new(label, cd)
    obj[PROP_STYLE] = style_name
    collection.objects.link(obj)
    obj.parent = hd.obj
    obj.matrix_parent_inverse = Matrix.Identity(4)
    obj.matrix_basis = Matrix.Identity(4)
    return obj


def add_style(context, style: HS.Style, arm, fit_within: float) -> tuple[list, list[str]]:
    """Put `style` on `arm`'s character's head: (the hair objects made, notes). Raises Refused before making any."""
    head, skin_arm = head_of(arm)
    hd = _head_data(head, skin_arm)
    notes = []
    made_on = style.info.get("head", {}).get("vertices")
    if made_on and made_on != len(head.data.vertices):
        notes.append(f"The style was made on a head of {made_on} vertices, {head.name} has "
                     f"{len(head.data.vertices)}: placed by its UVs, check the fit")
    uv_tree = _uv_bvh(hd)
    collection = head.users_collection[0] if head.users_collection else context.scene.collection
    total = sum(p.points for p in style.parts)
    progress = _Progress(context, total, "Adding the hairstyle")
    placed, done = [], 0
    try:
        for part in style.parts:
            placed.append(place_part(hd, part, fit_within, uv_tree, progress, done))
            done += part.points
    finally:
        progress.end()
    made_units = float(style.info.get("units_per_metre") or 1.0)
    objs = [make_hair(context, hd, part, pts, uv, style.name, collection, notes, made_units)
            for part, (pts, uv) in zip(style.parts, placed)]
    return objs, notes


# --------------------------------------------------------------------------- operators


def _say(op, notes, text: str) -> None:
    for n in notes:
        op.report({"WARNING"}, n)
    op.report({"INFO"}, text)


class MFB_OT_hair_style_save(bpy.types.Operator):
    """Save the selected hair as a style in the styles folder, with a thumbnail: its strands are kept by where they
    grow on the MetaHuman head, so the style can go on any MetaHuman"""
    bl_idname = "mfb.hair_style_save"
    bl_label = "Save Style"
    bl_options = {"REGISTER"}

    name: StringProperty(name="Name", description="The style's name, also its file's name")
    replace: BoolProperty(name="Replace", default=False, options={"SKIP_SAVE"},
                          description="Replace a style of the same name in the styles folder")
    armature: StringProperty(name="Rig", options={"SKIP_SAVE", "HIDDEN"},
                             description="The character's armature. Empty: the one the hair grows on")
    thumbnail: EnumProperty(
        name="Thumbnail", default="AUTO", options={"SKIP_SAVE", "HIDDEN"},
        items=(("AUTO", "Auto", "Render one when Blender has a window. Blender without one (background mode) may have "
                                "no graphics to render with, and rendering there can stop Blender"),
               ("ALWAYS", "Always", "Render one, also in background mode"),
               ("NONE", "None", "Save the style without a thumbnail")))

    @classmethod
    def poll(cls, context):
        return any(o.type == "CURVES" for o in context.selected_objects)

    def invoke(self, context, event):
        hairs = selected_hair(context)
        if not self.name and hairs:
            self.name = hairs[0].name
        return context.window_manager.invoke_props_dialog(self)

    def execute(self, context):
        hairs = selected_hair(context)
        try:
            path, style, notes = save_style(context, hairs, self.name, folder_of(_settings(context)), self.replace,
                                            self.armature, self.thumbnail)
        except Refused as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        s = _settings(context)
        library(s, refresh=True)
        s.style = str(path)
        size = path.stat().st_size / 1e6
        _say(self, notes, f"Saved style {style.name}: {style.strands} strands from {len(style.parts)} hair "
                          f"object{'s' if len(style.parts) > 1 else ''}, {size:.1f} MB, in {path.parent}")
        return {"FINISHED"}


class MFB_OT_hair_style_add(bpy.types.Operator):
    """Put the chosen style on the selected character's head (or the scene's only character): its strands grow from
    the same places on this head, fitted to its shape"""
    bl_idname = "mfb.hair_style_add"
    bl_label = "Add"
    bl_options = {"REGISTER", "UNDO"}

    filepath: StringProperty(name="Style", subtype="FILE_PATH", options={"SKIP_SAVE"},
                             description="The style file. Empty: the one chosen in the gallery")
    armature: StringProperty(name="Rig", options={"SKIP_SAVE"},
                             description="The character's armature. Empty: the selected character, or the scene's "
                                         "only one")
    fit_within_mm: FloatProperty(name="Fit Within (mm)", default=-1.0, min=-1.0, max=FIT_MAX_MM,
                                 options={"SKIP_SAVE"},
                                 description="Hair this close to the skin keeps its height above it. -1: the "
                                             "panel's setting")

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT"

    def execute(self, context):
        s = _settings(context)
        path = bpy.path.abspath(self.filepath) if self.filepath else s.style
        if not path:
            self.report({"ERROR"}, "Choose a style first: none in the styles folder yet? Save one with Save Style")
            return {"CANCELLED"}
        fit = s.fit_within_mm if self.fit_within_mm < 0 else self.fit_within_mm
        try:
            style = HS.read_style(path)
            arm = pick_character(context, self.armature)
            objs, notes = add_style(context, style, arm, fit / 1000.0)
        except (HS.StyleError, Refused) as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        for o in context.selected_objects:
            o.select_set(False)
        try:                                        # not where the head's collection is hidden from the view layer
            for o in objs:
                o.select_set(True)
            context.view_layer.objects.active = objs[0]
        except RuntimeError:
            pass
        _say(self, notes, f"Added {style.name} to {head_of(arm)[0].name}: {style.strands} strands in "
                          f"{', '.join(o.name for o in objs)}")
        return {"FINISHED"}


class MFB_OT_hair_style_refresh(bpy.types.Operator):
    """Look for styles in the styles folder again"""
    bl_idname = "mfb.hair_style_refresh"
    bl_label = "Refresh Styles"

    def execute(self, context):
        s = _settings(context)
        entries = library(s, refresh=True)
        if entries and s.style not in {e.path for e in entries}:
            s.style = entries[0].path
        self.report({"INFO"}, f"{len(entries)} style{'s' if len(entries) != 1 else ''} in {folder_of(s)}")
        return {"FINISHED"}


class MFB_OT_hair_style_open_folder(bpy.types.Operator):
    """Open the styles folder in the file browser: copy styles there from others, or share yours"""
    bl_idname = "mfb.hair_style_open_folder"
    bl_label = "Open Styles Folder"

    def execute(self, context):
        folder = folder_of(_settings(context))
        if folder is None:
            self.report({"ERROR"}, "No styles folder: set one in the add-on's preferences")
            return {"CANCELLED"}
        folder.mkdir(parents=True, exist_ok=True)
        bpy.ops.wm.path_open(filepath=str(folder))
        return {"FINISHED"}


class MFB_PT_hair_styles(bpy.types.Panel):
    bl_label = "Hairstyle Library"
    bl_idname = "MFB_PT_hair_styles"
    bl_parent_id = "MFB_PT_groom"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "MetaHuman"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        s = _settings(context)
        layout = self.layout
        col = layout.column(align=True)
        col.label(text="Styles Folder:")
        row = col.row(align=True)
        row.prop(s, "folder", text="")
        row.operator("mfb.hair_style_open_folder", text="", icon="FILE_FOLDER")
        row = layout.row(align=True)
        row.prop(s, "filter", text="", icon="VIEWZOOM")
        row.operator("mfb.hair_style_refresh", text="", icon="FILE_REFRESH")
        self.draw_gallery(layout.box(), s)
        layout.operator("mfb.hair_style_save", icon="FILE_TICK")
        box = layout.box()
        box.prop(s, "fit_within_mm")
        row = box.row()
        row.scale_y = 1.3
        row.enabled = bool(_library["entries"])
        row.operator("mfb.hair_style_add", icon="ADD")

    @staticmethod
    def draw_gallery(box, s):
        entries = library(s)
        if not entries:
            box.label(text="No styles yet: select hair and click Save Style", icon="INFO")
            return
        text = s.filter.strip().lower()
        shown = [e for e in entries if text in e.name.lower()]
        if not shown:
            box.label(text="No names match the filter", icon="VIEWZOOM")
            return
        icons = _library["icons"]
        grid = box.grid_flow(row_major=True, columns=0, even_columns=True, even_rows=True, align=False)
        for e in shown:
            cell = grid.column(align=True)
            cell.template_icon(icon_value=icons.get(e.path) or _no_icon(), scale=5.0)
            cell.prop_enum(s, "style", e.path, text=e.name)
        chosen = next((e for e in entries if e.path == s.style), None)
        if chosen is not None:
            box.label(text=f"{chosen.strands} strands in {len(chosen.parts)} part"
                           f"{'s' if len(chosen.parts) != 1 else ''}", icon="CURVES_DATA")


CLASSES = (MFB_StyleSettings, MFB_OT_hair_style_save, MFB_OT_hair_style_add, MFB_OT_hair_style_refresh,
           MFB_OT_hair_style_open_folder, MFB_PT_hair_styles)


def register():
    global _previews
    _previews = bpy.utils.previews.new()
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.mfb_hair_styles = PointerProperty(type=MFB_StyleSettings)


def unregister():
    global _previews
    del bpy.types.Scene.mfb_hair_styles
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
    _library.update(dir=None, entries=[], items=[], icons={})
    if _previews is not None:
        bpy.utils.previews.remove(_previews)
        _previews = None
