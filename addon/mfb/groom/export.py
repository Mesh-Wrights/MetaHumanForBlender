"""Export Blender hair (Curves objects) as an Alembic groom for Unreal Engine.

Follows Epic's "Alembic for Grooms" schema (version 1.5) as read by UE 5.7's
AlembicHairTranslator:
  - curve shape from the Alembic ICurves schema; width (diameter) from Blender's radius
  - per-strand groom_group_id, groom_group_name, groom_guide, groom_id, groom_root_uv (uniform scope);
    groom_group_name is the group's name, or its ID when it has none (as Epic's exporter does)
  - per-vertex groom_color (vertex scope), when the hair has a 'color' attribute (a per-strand colour is
    written per vertex too: Unreal's groom builder reads colour per vertex only)
  - per-vertex groom_roughness from a 'roughness' attribute, per-strand groom_clumpid from a 'clump_id'
    attribute (Strand Look, strand_look.py, sets all of these)
  - per-strand groom_closest_guides and groom_guide_weights (uniform scope, 3 floats), for hair with guide weights
    (Physics Guides, guides.py)
  - groom-level groom_version_major/minor, groom_tool, groom_properties as user
    properties on the first Alembic xform

Blender's own Alembic exporter does the writing: point-domain attributes become
vertex-scope geom params and curve-domain attributes become uniform-scope geom params.
We build temporary Curves objects that already hold Unreal's units and attributes,
export only those, then remove them.
"""
from __future__ import annotations

import json
from contextlib import contextmanager
from dataclasses import dataclass, field, replace

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.interpolate import poly_3d_calc

from . import attach

GROOM_VERSION = (1, 5)
TOOL_NAME = "MetaHuman for Blender - Groom Exporter"
DEFAULT_RADIUS_M = 0.00005          # used when the hair has no radius attribute (0.1 mm wide)
# On a node group that shows only a share of the strands in the viewport (Grow Hair, grow.py): its modifiers are
# turned off while the export reads the hair, so every strand is written.
SHARE_TAG = "mfb_viewport_share"


@dataclass
class GroomEntry:
    obj: bpy.types.Object
    group_id: int = 0
    group_name: str = ""
    guides: bool = False


@dataclass
class ExportOptions:
    up_axis: str = "Y"              # "Y": Unreal's default groom import settings; "Z": keep Blender's Z-up
    scale: float = 100.0            # Blender metres -> Unreal centimetres
    root_uv: bool = True
    color: bool = True
    strand_ids: bool = True
    roughness: bool = True          # groom_roughness from a 'roughness' attribute
    clump_ids: bool = True          # groom_clumpid from a 'clump_id' attribute
    default_radius: float = DEFAULT_RADIUS_M
    frame: int | None = None


@dataclass
class ExportReport:
    filepath: str
    grooms: list[dict] = field(default_factory=list)
    strands: int = 0
    points: int = 0
    warnings: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------- reading hair


def _attr(curves, name, domain=None):
    a = curves.attributes.get(name)
    if a is None or (domain and a.domain != domain):
        return None
    return a


def _read(a, width):
    n = len(a.data)
    out = np.zeros(n * width, np.float32)
    key = "value" if width == 1 and a.data_type in {"FLOAT", "INT", "BOOLEAN", "INT8"} else \
        ("color" if a.data_type in {"FLOAT_COLOR", "BYTE_COLOR"} else "vector")
    if a.data_type in {"INT", "INT8", "BOOLEAN"}:
        tmp = np.zeros(n, np.int64 if a.data_type != "BOOLEAN" else bool)
        a.data.foreach_get("value", tmp)
        return tmp.astype(np.float32)
    if key == "color":
        out = np.zeros(n * 4, np.float32)
        a.data.foreach_get("color", out)
        return out.reshape(n, 4)
    a.data.foreach_get(key, out)
    return out.reshape(n, width) if width > 1 else out


def surface_root_uvs(curves_obj: bpy.types.Object, roots_world: np.ndarray, depsgraph) -> np.ndarray | None:
    """Root UVs by projecting each strand root onto the hair's surface mesh (nearest point)."""
    surf = curves_obj.data.surface
    if surf is None or surf.type != "MESH":
        return None
    surf_eval = surf.evaluated_get(depsgraph)
    me = surf_eval.to_mesh()
    try:
        uv_name = curves_obj.data.surface_uv_map or (me.uv_layers.active.name if me.uv_layers.active else "")
        uv_layer = me.uv_layers.get(uv_name) if uv_name else None
        if uv_layer is None:
            return None
        me.calc_loop_triangles()
        verts = [v.co.copy() for v in me.vertices]
        tris = [tuple(lt.vertices) for lt in me.loop_triangles]
        tri_loops = [tuple(lt.loops) for lt in me.loop_triangles]
        if not tris:
            return None
        tree = BVHTree.FromPolygons(verts, tris)
        to_local = surf_eval.matrix_world.inverted()
        uvs = np.zeros((len(roots_world), 2), np.float32)
        for i, p in enumerate(roots_world):
            loc, _n, idx, _d = tree.find_nearest(to_local @ Vector(p))
            if idx is None:
                continue
            tri = tris[idx]
            w = poly_3d_calc([verts[k] for k in tri], loc)
            uv = sum((Vector(uv_layer.data[l].uv) * wk for l, wk in zip(tri_loops[idx], w)), Vector((0.0, 0.0)))
            uvs[i] = (uv.x, uv.y)
        return uvs
    finally:
        surf_eval.to_mesh_clear()


@dataclass
class _HairData:
    sizes: np.ndarray
    positions: np.ndarray       # world space, metres
    radius: np.ndarray          # per point, metres (world scale applied)
    root_uv: np.ndarray | None
    color: np.ndarray | None    # (P, 3)
    roughness: np.ndarray | None = None     # (P,)
    clump_id: np.ndarray | None = None      # (C,)


def read_hair(obj: bpy.types.Object, depsgraph, opts: ExportOptions, report: ExportReport) -> _HairData:
    from ..core import strand_look as SL        # Strand Look's helpers: colour per point, clump IDs
    ev = obj.evaluated_get(depsgraph)
    c = ev.data
    n_curves, n_points = len(c.curves), len(c.points)
    offsets = np.zeros(n_curves + 1, np.int32)
    if n_curves:
        c.curve_offset_data.foreach_get("value", offsets)
    sizes = np.diff(offsets).astype(np.int32)
    local = np.zeros(n_points * 3, np.float32)
    c.position_data.foreach_get("vector", local)
    local = local.reshape(-1, 3)
    mw = np.array(ev.matrix_world, dtype=np.float64)
    world = local @ mw[:3, :3].T + mw[:3, 3]
    obj_scale = float(np.cbrt(abs(np.linalg.det(mw[:3, :3])))) or 1.0

    ra = _attr(c, "radius", "POINT")
    if ra is not None:
        radius = _read(ra, 1) * obj_scale
    else:
        radius = np.full(n_points, opts.default_radius / metres_per_unit(), np.float32)
        report.warnings.append(f"{obj.name}: no radius attribute, using {opts.default_radius * 2000:.2f} mm")

    root_uv = None
    if opts.root_uv and n_curves:
        sa = _attr(c, "surface_uv_coordinate", "CURVE")
        if sa is not None:
            root_uv = _read(sa, 2)
        else:
            starts = np.concatenate(([0], np.cumsum(sizes)[:-1])).astype(np.intp)
            root_uv = surface_root_uvs(obj, world[starts], depsgraph)
            if root_uv is None:
                root_uv = np.zeros((n_curves, 2), np.float32)
                report.warnings.append(f"{obj.name}: no surface with UVs, root UVs set to 0 "
                                       "(Unreal falls back to its own spherical mapping only when the attribute is absent)")

    color = None
    if opts.color:
        ca = c.attributes.get("color")
        if ca is not None and ca.domain in {"POINT", "CURVE"}:
            if ca.data_type in {"FLOAT_COLOR", "BYTE_COLOR"}:
                color = SL.to_points(_read(ca, 4)[:, :3], sizes, ca.domain)
            elif ca.data_type == "FLOAT_VECTOR":
                color = SL.to_points(_read(ca, 3), sizes, ca.domain)

    rough = None
    if opts.roughness:
        rg = c.attributes.get("roughness")
        if rg is not None and rg.domain in {"POINT", "CURVE"} and rg.data_type == "FLOAT":
            rough = SL.to_points(np.clip(_read(rg, 1), 0.0, 1.0), sizes, rg.domain)

    clump = None
    if opts.clump_ids:
        cl = _attr(c, "clump_id", "CURVE")
        if cl is not None and cl.data_type in {"INT", "INT8"}:
            clump = SL.compact_ids(_read(cl, 1).astype(np.int64))
            if len(clump) and clump.max() > SL.MAX_CLUMP_ID:
                report.warnings.append(f"{obj.name}: {int(clump.max()) + 1} clumps; Unreal keeps clump IDs up to "
                                       f"{SL.MAX_CLUMP_ID}, higher ones become {SL.MAX_CLUMP_ID}")
    return _HairData(sizes, world, radius, root_uv, color, rough, clump)


# --------------------------------------------------------------------------- export


# Blender's Alembic exporter converts Blender's Z-up to Alembic's Y-up: positions AND every
# float3 vector attribute go through (x, y, z) -> (x, z, -y). Feeding it data multiplied by the
# inverse (x, y, z) -> (x, -z, y) cancels that conversion where we need the raw values.
_TO_YUP_INV = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], np.float64)


def _undo_yup(v: np.ndarray) -> np.ndarray:
    return np.asarray(v, np.float64) @ _TO_YUP_INV.T


def _make_export_object(name: str, hair: _HairData, entry: GroomEntry, opts: ExportOptions,
                        first_id: int, collection, groom_props: dict, guide_links=None) -> bpy.types.Object:
    cd = bpy.data.hair_curves.new(name)
    cd.add_curves(hair.sizes.tolist())
    # Unreal reads strands as polylines. Blender writes its default Catmull-Rom curves with a
    # knot vector whose length Unreal's hair importer rejects, so export linear (poly) curves.
    cd.set_types(type="POLY")
    pos = hair.positions * opts.scale
    if opts.up_axis == "Z":            # keep Blender's Z-up in the file
        pos = _undo_yup(pos)
    cd.position_data.foreach_set("vector", pos.astype(np.float32).ravel())
    r = cd.attributes.get("radius") or cd.attributes.new("radius", "FLOAT", "POINT")
    r.data.foreach_set("value", (hair.radius * opts.scale).astype(np.float32))   # exported as width = 2r
    n = len(hair.sizes)
    gid = cd.attributes.new("groom_group_id", "INT", "CURVE")
    gid.data.foreach_set("value", np.full(n, entry.group_id, np.int32))
    gname = cd.attributes.new("groom_group_name", "STRING", "CURVE")
    label = (entry.group_name or str(entry.group_id)).encode("utf-8")
    for item in gname.data:                      # string attributes have no foreach_set
        item.value = label
    guide = cd.attributes.new("groom_guide", "INT", "CURVE")
    guide.data.foreach_set("value", np.full(n, 1 if entry.guides else 0, np.int32))
    if opts.strand_ids:
        sid = cd.attributes.new("groom_id", "INT", "CURVE")
        sid.data.foreach_set("value", np.arange(first_id, first_id + n, dtype=np.int32))
    if guide_links is not None:                  # Physics Guides (guides.py): groom_id of the nearest guides, weights
        for attr_name, vals in zip(("groom_closest_guides", "groom_guide_weights"), guide_links):
            a = cd.attributes.new(attr_name, "FLOAT_VECTOR", "CURVE")
            a.data.foreach_set("vector", _undo_yup(vals).astype(np.float32).ravel())   # numbers, not axes
    if hair.root_uv is not None:
        uv = cd.attributes.new("groom_root_uv", "FLOAT2", "CURVE")
        uv.data.foreach_set("vector", hair.root_uv.astype(np.float32).ravel())
    if hair.color is not None:
        col = cd.attributes.new("groom_color", "FLOAT_VECTOR", "POINT")
        col.data.foreach_set("vector", _undo_yup(hair.color).astype(np.float32).ravel())   # colours are not axes
    if hair.roughness is not None:
        rough = cd.attributes.new("groom_roughness", "FLOAT", "POINT")
        rough.data.foreach_set("value", hair.roughness.astype(np.float32))
    if hair.clump_id is not None:
        clump = cd.attributes.new("groom_clumpid", "INT", "CURVE")
        clump.data.foreach_set("value", hair.clump_id.astype(np.int32))
    obj = bpy.data.objects.new(name, cd)
    for k, v in groom_props.items():
        obj[k] = v
    collection.objects.link(obj)
    return obj


def _safe_name(s: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "_-" else "_" for ch in s) or "groom"


def hide_viewport_share(objects) -> list:
    """Turn off the viewport-share modifiers (SHARE_TAG) of these hair objects; returns them, to turn back on."""
    mods = [m for o in objects if o is not None and o.type == "CURVES" for m in o.modifiers
            if m.type == "NODES" and m.show_viewport and m.node_group and m.node_group.get(SHARE_TAG)]
    for m in mods:
        m.show_viewport = False
    return mods


@contextmanager
def every_strand(objects):
    """While inside, the hair shows every strand, whatever share of them the viewport shows (Grow Hair's Viewport
    Share, Attach Hair's Viewport Strands): what reads the hair as evaluated reads all of it. Get the depsgraph
    inside."""
    objects = [o for o in objects if o is not None]
    held = [(m.id_data.name, m.name) for m in hide_viewport_share(objects)]
    shares = [(s, s.default_value) for s in attach.shares(objects) if s.default_value < 1.0]
    for socket, _share in shares:
        socket.default_value = 1.0
    try:
        yield
    finally:
        for socket, share in shares:
            socket.default_value = share
        for obj_name, mod_name in held:
            obj = bpy.data.objects.get(obj_name)
            mod = obj.modifiers.get(mod_name) if obj is not None else None
            if mod is not None:
                mod.show_viewport = True


@contextmanager
def as_made(objects):
    """While inside, the hair is what Export Groom writes: every strand, at rest where it is attached to a character
    (attach.py), whatever pose the face and body are in. Get the depsgraph inside."""
    objects = [o for o in objects if o is not None]
    with every_strand(objects), attach.at_rest(objects):
        yield


def follows_skin(objects) -> bool:
    """Whether any of these hair objects moves with a character's skin (Attach Hair, eyelashes, Blender's own)."""
    return any(m.show_viewport and attach.deforms_on_surface(m) for o in objects if o is not None
               for m in getattr(o, "modifiers", ()))


def shapers(obj) -> list[str]:
    """The names of the modifiers that shape this hair, without those that only show a share of it or move it with
    the skin: applying one of those would lose strands, or keep a pose."""
    return [m.name for m in obj.modifiers if m.show_viewport and not attach.deforms_on_surface(m)
            and not (m.type == "NODES" and m.node_group and m.node_group.get(SHARE_TAG))]


def metres_per_unit() -> float:
    return float(bpy.context.scene.unit_settings.scale_length) or 1.0


def not_evaluated(context, entries: list[GroomEntry]) -> str:
    """Why Export Groom can't read some of this hair as it shows, or "". Hair the view layer doesn't evaluate
    (disabled in viewports, or in a collection the view layer leaves out) comes from Blender without its modifiers
    and where it last was, or not at all: Export Groom and Groom Check refuse it, by name, and change nothing. Hair
    hidden with H or the eye is evaluated, and written as it shows."""
    from ..blender.fit_report import not_shown          # here: blender/hair_cards.py imports this module
    context.evaluated_depsgraph_get()                   # hair a script made just now: the view layer has it after this
    found = [why for e in entries if e.obj is not None and e.obj.type == "CURVES"
             and (why := not_shown(context, e.obj))]
    if not found:
        return ""
    return f"{'; '.join(found)}. Or untick {'it' if len(found) == 1 else 'them'} in the Groom Exporter"


def export_grooms(context, entries: list[GroomEntry], filepath: str, opts: ExportOptions) -> ExportReport:
    if not entries:
        raise ValueError("No grooms chosen for export")
    why = not_evaluated(context, entries)
    if why:
        raise ValueError(why)
    # Unreal's groom importer treats a file with a guides-only group as a guide cache and creates
    # no groom asset, so guides must share a group ID with the hair they guide.
    strand_groups = {e.group_id for e in entries if not e.guides}
    lonely = sorted({e.group_id for e in entries if e.guides} - strand_groups)
    if lonely:
        raise ValueError(f"Group ID {', '.join(map(str, lonely))} has only guide curves. Unreal cannot import "
                         "guides on their own: give the guides the same group ID as the hair they guide")
    report = ExportReport(filepath)
    scene = context.scene
    if opts.frame is not None:
        scene.frame_set(opts.frame)
    groom_props = {
        "groom_version_major": GROOM_VERSION[0],
        "groom_version_minor": GROOM_VERSION[1],
        "groom_tool": f"{TOOL_NAME} (Blender {bpy.app.version_string})",
        "groom_properties": json.dumps({"up_axis": opts.up_axis, "scale": opts.scale,
                                        "groups": [(e.group_id, e.group_name) for e in entries]}),
    }

    # Every strand is written, whatever share of them the viewport shows (Grow Hair). Hair attached to a character
    # (attach.py) is read at rest, as Unreal binds a groom: its surface deform modifiers are off while it is read,
    # whatever pose the face and body are in.
    with as_made([e.obj for e in entries]):
        depsgraph = context.evaluated_depsgraph_get()
        _export(context, entries, filepath, opts, report, depsgraph, groom_props)
    return report


def _export(context, entries, filepath, opts, report, depsgraph, groom_props) -> None:
    scene = context.scene
    temp_coll = bpy.data.collections.new("_mfb_groom_export")
    scene.collection.children.link(temp_coll)
    view_layer = context.view_layer
    prev_sel = [o for o in view_layer.objects if o.select_get()]
    prev_active = view_layer.objects.active
    made: list[bpy.types.Object] = []
    try:
        from . import guides as gguides
        links = gguides.export_links(entries, depsgraph)
        if links and not opts.strand_ids:
            opts = replace(opts, strand_ids=True)
            report.warnings.append("Strand IDs written anyway: the guide weights refer to them")
        next_id = 0
        for e in entries:
            if e.obj is None or e.obj.type != "CURVES":
                report.warnings.append(f"Skipped {getattr(e.obj, 'name', '?')}: not a hair Curves object")
                continue
            hair = read_hair(e.obj, depsgraph, opts, report)
            if not len(hair.sizes):
                report.warnings.append(f"Skipped {e.obj.name}: no strands")
                continue
            label = _safe_name(e.group_name or e.obj.name) + ("_guides" if e.guides else "")
            made.append(_make_export_object(label, hair, e, opts, next_id, temp_coll, groom_props,
                                            links.get(e.obj.name)))
            next_id += len(hair.sizes)
            report.grooms.append({"object": e.obj.name, "group_id": e.group_id, "group_name": e.group_name,
                                  "guides": e.guides, "strands": int(len(hair.sizes)),
                                  "points": int(hair.sizes.sum())})
            report.strands += int(len(hair.sizes))
            report.points += int(hair.sizes.sum())
        if not made:
            raise ValueError("Nothing to export: " + "; ".join(report.warnings))
        for o in view_layer.objects:
            o.select_set(False)
        for o in made:
            o.select_set(True)
        view_layer.objects.active = made[0]
        frame = scene.frame_current
        from ..blender.ctx import window_override
        with bpy.context.temp_override(**window_override()):      # works from scripts and timers too
            result = bpy.ops.wm.alembic_export(
                filepath=filepath, check_existing=False, selected=True, start=frame, end=frame,
                export_custom_properties=True, uvs=False, normals=False, vcolors=False, orcos=False,
                face_sets=False, export_hair=False, export_particles=False, curves_as_mesh=False,
                flatten=False, global_scale=1.0, as_background_job=False)
        if result != {"FINISHED"}:
            raise RuntimeError(f"Alembic export failed: {result}")
    finally:
        prev_names = {o.name for o in prev_sel}
        active_name = prev_active.name if prev_active else None
        for o in made:
            data = o.data
            bpy.data.objects.remove(o)
            bpy.data.hair_curves.remove(data)
        bpy.data.collections.remove(temp_coll)
        for o in view_layer.objects:
            if o is not None:
                o.select_set(o.name in prev_names)
        view_layer.objects.active = view_layer.objects.get(active_name) if active_name else None
