"""Headless test of the Hairstyle Library (groom/styles.py).

    blender -b --factory-startup --python-exit-code 1 --python tests/blender_hair_style_test.py -- <out>
        [<archetype DNA folder> <template head .dna>]

Part 1 needs no Epic data: two made-up characters stand in for MetaHumans (an armature with a head mesh child, marked
as the Character Assembler marks them), Ada in metres and Bo in centimetres, with a head of another shape, turned and
moved. Hair grown on Ada is saved as a style (file, thumbnail, gallery), refused where it should be, added back to Ada
(where it was) and to Bo (fitted to Bo's head, in centimetres), undone, and exported with the Groom Exporter.

Part 2, with the archetype folder and a template head: the style goes from the archetype head (metres) to the template
head (centimetres, another face), two real MetaHuman heads; a groom of 20 000 strands gives the times and the size.
"""
import os
import sys
import time
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "addon"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _testutil import reset_scene  # noqa: E402
import mfb  # noqa: E402
from mfb.blender import rig  # noqa: E402
from mfb.blender.build import PROP_MESH_INDEX, PROP_ROLE  # noqa: E402
from mfb.core import hair_style as HS  # noqa: E402
from mfb.groom import export as gexport  # noqa: E402
from mfb.groom import styles  # noqa: E402

args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
OUT = Path(args[0] if args else ROOT / "tests/out/hair_style").resolve()
ARCH, TEMPLATE = (args[1], args[2]) if len(args) >= 3 else ("", "")
OUT.mkdir(parents=True, exist_ok=True)
# GitHub's runners have no graphics: rendering there stops Blender, so the thumbnail is left to Save's AUTO (none
# without a window). Elsewhere it is rendered and checked.
RENDER = not os.environ.get("CI")
results = []


def check(label, cond, detail=""):
    results.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{(' - ' + str(detail)) if detail != '' else ''}")


def refused(op, text, **kw):
    """Run an operator that should refuse: (it was cancelled with `text` in its message, the message)."""
    try:
        r = op(**kw)
        return r == {"CANCELLED"} and not text, str(r)
    except RuntimeError as exc:                  # an operator that reports an error raises in background mode
        return text in str(exc), str(exc).strip()


# --------------------------------------------------------------------------- made-up characters


def scalp(radii, rows=18, cols=37):
    """(verts, faces, per-vertex UVs) of an ellipsoid closed at the top by a pole and all around (a UV seam where
    longitude 0 meets 360: the same places, two vertices), open below the neck."""
    lat = np.linspace(np.radians(-30), np.radians(80), rows)
    lon = np.linspace(0.0, 2 * np.pi, cols)
    la, lo = np.meshgrid(lat, lon, indexing="ij")
    verts = np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], -1).reshape(-1, 3)
    verts = np.concatenate([verts, [[0.0, 0.0, 1.0]]]) * radii
    uvs = np.stack([lo / lo.max(), (la - lat[0]) / (lat[-1] - lat[0]) * 0.7 + 0.1], -1).reshape(-1, 2)
    uvs = np.concatenate([uvs, [[0.5, 0.9]]])
    pole = len(verts) - 1
    faces = []
    for i in range(rows - 1):
        for j in range(cols - 1):
            faces.append((i * cols + j, i * cols + j + 1, (i + 1) * cols + j + 1, (i + 1) * cols + j))
    top = (rows - 1) * cols
    faces += [(top + j, top + j + 1, pole) for j in range(cols - 1)]
    return verts, faces, uvs


def character(name, radii, metres=True, matrix=Matrix.Identity(4)):
    """An armature with a head mesh child, as the Character Assembler marks them."""
    arm = bpy.data.objects.new(f"{name}_rig", bpy.data.armatures.new(f"{name}_rig"))
    bpy.context.scene.collection.objects.link(arm)
    arm[rig.PROP_METRES] = metres
    arm[rig.PROP_UNITS] = rig.UNITS_VERSION
    arm.matrix_world = matrix
    unit = 1.0 if metres else 100.0
    verts, faces, uvs = scalp(np.array(radii))
    verts = (verts + [0.0, 0.0, 1.6]) * unit
    me = bpy.data.meshes.new("head_lod0_mesh")
    me.from_pydata(verts.tolist(), [], faces)
    uv = me.uv_layers.new(name="UVMap")
    corner_verts = np.zeros(len(me.loops), np.int64)
    me.loops.foreach_get("vertex_index", corner_verts)
    uv.data.foreach_set("uv", uvs[corner_verts].astype(np.float32).ravel())
    head = bpy.data.objects.new(f"{name}_head", me)
    bpy.context.scene.collection.objects.link(head)
    head.parent = arm
    head[PROP_ROLE], head[PROP_MESH_INDEX] = "head", 0
    bpy.context.view_layer.update()
    return arm, head


def head_world(head):
    me = head.data
    co = np.zeros(len(me.vertices) * 3)
    me.vertices.foreach_get("co", co)
    m = np.array(head.matrix_world)
    me.calc_loop_triangles()
    tris = np.zeros(len(me.loop_triangles) * 3, np.int64)
    me.loop_triangles.foreach_get("vertices", tris)
    return co.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3], tris.reshape(-1, 3)


def tree_of(head):
    from mathutils.bvhtree import BVHTree
    v, t = head_world(head)
    return BVHTree.FromPolygons(v.tolist(), t.tolist(), all_triangles=True)


def heights(tree, pts):
    out = np.zeros(len(pts))
    for i, p in enumerate(pts.tolist()):
        loc, nrm, _, _ = tree.find_nearest(p)
        out[i] = np.dot(np.subtract(p, loc), nrm)
    return out


def world_points(obj):
    c = obj.data
    p = np.zeros(len(c.points) * 3)
    c.position_data.foreach_get("vector", p)
    m = np.array(obj.matrix_world)
    return p.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3]


def sizes_of(obj):
    off = np.zeros(len(obj.data.curves) + 1, np.int32)
    obj.data.curve_offset_data.foreach_get("value", off)
    return np.diff(off)


def grow_hair(name, head, count, points, seed=5, top=0.07, lie=6):
    """Strands on the top of `head` (world, metres or the head's units): along the skin for `lie` points, 1 mm above
    it, then out and down. A radius and a colour per strand, and a material."""
    v, t = head_world(head)
    unit = 100.0 if v[:, 2].max() > 50 else 1.0
    zmax = v[:, 2].max()
    ok = (v[t][:, :, 2] > zmax - top * unit).all(axis=1)
    rng = np.random.default_rng(seed)
    pick = rng.choice(np.flatnonzero(ok), count)
    w = rng.dirichlet((3, 3, 3), count)
    corners = v[t[pick]]
    root = (corners * w[:, :, None]).sum(1)
    n = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    back = np.array([0.0, 1.0, -0.3]) - n * (n @ np.array([0.0, 1.0, -0.3]))[:, None]
    back /= np.linalg.norm(back, axis=1, keepdims=True)
    pts = []
    for s in range(count):
        p = [root[s]]
        for k in range(1, points):
            if k < lie:
                p.append(root[s] + back[s] * 0.006 * unit * k + n[s] * 0.001 * unit)
            else:
                p.append(p[-1] + (back[s] * 0.004 + n[s] * 0.002 + [0, 0, -0.006]) * unit)
        pts += p
    cd = bpy.data.hair_curves.new(name)
    cd.add_curves([points] * count)
    cd.position_data.foreach_set("vector", np.array(pts, np.float32).ravel())
    rad = cd.attributes.get("radius") or cd.attributes.new("radius", "FLOAT", "POINT")
    rad.data.foreach_set("value", rng.uniform(3e-5, 6e-5, count * points).astype(np.float32) * unit)
    col = cd.attributes.new("color", "FLOAT_COLOR", "CURVE")
    col.data.foreach_set("color", rng.uniform(0, 1, count * 4).astype(np.float32))
    mat = bpy.data.materials.get("Hair_MAT") or bpy.data.materials.new("Hair_MAT")
    cd.materials.append(mat)
    obj = bpy.data.objects.new(name, cd)
    bpy.context.scene.collection.objects.link(obj)
    return obj, np.array(pts)


class Recorder:
    """Stands in for a UILayout: records the operators and the label texts a draw function adds."""

    def __init__(self, ops, labels):
        object.__setattr__(self, "ops", ops)
        object.__setattr__(self, "labels", labels)

    def __getattr__(self, name):
        def call(*args, **kw):
            if name == "operator":
                self.ops.append(args[0])
            elif name == "label":
                self.labels.append(kw.get("text", ""))
            return self
        return call

    def __setattr__(self, name, value):
        pass


def select(*objs, active=None):
    for o in bpy.context.view_layer.objects:
        o.select_set(False)
    for o in objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = active or (objs[0] if objs else None)


def counts():
    return {k: len(getattr(bpy.data, k)) for k in ("scenes", "objects", "meshes", "hair_curves", "cameras", "images",
                                                     "materials", "collections")}


try:
    reset_scene()
    mfb.register()
    s = bpy.context.scene.mfb_hair_styles
    folder = OUT / "styles"
    for f in folder.glob("*"):
        f.unlink()
    s.folder = str(folder)

    check("operators, settings and the Hairstyle Library panel inside the Groom Exporter are registered",
          {"hair_style_save", "hair_style_add", "hair_style_refresh", "hair_style_open_folder"} <= set(dir(bpy.ops.mfb))
          and getattr(bpy.types, "MFB_PT_hair_styles", None) is not None
          and bpy.types.MFB_PT_hair_styles.bl_parent_id == "MFB_PT_groom")
    check("the preferences have a hairstyles folder",
          "styles_dir" in mfb.blender.menu.MFB_AddonPreferences.__annotations__)
    check("an empty styles folder: an empty gallery", styles.library(s, refresh=True) == [])

    lone = bpy.data.objects.new("Lone", bpy.data.hair_curves.new("Lone"))
    bpy.context.scene.collection.objects.link(lone)
    lone.data.add_curves([4])
    select(lone)
    ok, msg = refused(bpy.ops.mfb.hair_style_save, "No assembled character", name="Lone")
    check("Save Style with no character in the scene: refused, saying to assemble one", ok
          and (not folder.exists() or not any(folder.glob("*"))), msg)

    ada, ada_head = character("Ada", (0.08, 0.1, 0.12))
    hair, made = grow_hair("Crop", ada_head, 300, 14)
    for name in ("mfb_closest_guides", "mfb_guide_weights"):     # as Write Guide Weights stores them
        weights = hair.data.attributes.new(name, "FLOAT_VECTOR", "CURVE")
        weights.data.foreach_set("vector", np.tile([1.0, 0.0, 0.0], 300).astype(np.float32))
    brows, brow_pts = grow_hair("Brows", ada_head, 40, 5, seed=9, top=0.03, lie=4)

    # --- Save: refusals first, nothing written
    select()
    check("Save Style needs hair selected", not bpy.ops.mfb.hair_style_save.poll())
    select(hair)
    ok, msg = refused(bpy.ops.mfb.hair_style_save, "Give the style a name", name="  ")
    check("Save Style without a name: refused", ok and not any(folder.glob("*")) if folder.exists() else ok, msg)

    # --- Save
    before = counts()
    select(hair, brows, active=hair)
    t0 = time.monotonic()
    r = bpy.ops.mfb.hair_style_save(name="Short Crop", thumbnail="ALWAYS" if RENDER else "AUTO")
    dt = time.monotonic() - t0
    path = folder / "Short Crop.mfbhair"
    check("Save Style writes the style file to the styles folder", r == {"FINISHED"} and path.exists(),
          f"{path.stat().st_size / 1000:.0f} kB in {dt:.2f} s" if path.exists() else r)
    check("saving leaves the scene and the file's data as they were (the thumbnail's scene is gone)",
          counts() == before and bpy.context.scene.name != "_mfb_style_thumbnail", (before, counts()))
    style = HS.read_style(path)
    check("the style holds the hair objects as parts, the active one first, with their strands",
          [p.name for p in style.parts] == ["Crop", "Brows"] and style.parts[0].strands == 300
          and style.parts[1].strands == 40 and style.parts[0].points == 300 * 14)
    check("the style keeps the strand attributes and the material names, not the guide weights",
          {a.name for a in style.parts[0].attributes} >= {"radius", "color"}
          and not any("guide" in a.name for a in style.parts[0].attributes)
          and style.parts[0].materials == ["Hair_MAT"])
    check("the style says where it was made", style.info.get("head", {}).get("vertices") == len(ada_head.data.vertices)
          and style.info.get("units_per_metre") == 1.0 and "MetaHuman for Blender" in style.info.get("tool", ""))
    th = style.thumbnail
    if not RENDER:
        check("without a window (CI): saved without a thumbnail, Save's AUTO doesn't render", th is None)
    elif th is not None:
        alpha = th[:, :, 3] > 0
        hairish = (np.abs(th[:, :, :3].astype(int) - [np.rint(c * 255) for c in styles.HAIR_COLOUR[:3]]).sum(-1)
                   < 150) & alpha
        check("a thumbnail is rendered: the head and the hair on a clear background",
              th.shape == (HS.THUMB_SIZE, HS.THUMB_SIZE, 4) and 0.05 < alpha.mean() < 0.95 and hairish.sum() > 20,
              f"{alpha.mean():.0%} covered, {hairish.sum()} hair-coloured pixels")
        try:
            img = bpy.data.images.new("thumb_check", HS.THUMB_SIZE, HS.THUMB_SIZE, alpha=True)
            img.pixels.foreach_set((th.astype(np.float32) / 255).ravel())
            img.filepath_raw = str(OUT / "thumbnail.png")
            img.file_format = "PNG"
            img.save()
            bpy.data.images.remove(img)
        except Exception as exc:
            print("thumbnail not saved for a look:", exc)
    else:
        check("a thumbnail is rendered", False, "none (see the warnings above)")

    entries = styles.library(s, refresh=True)
    pictured = str(path) in styles._library["icons"] and tuple(styles._previews[str(path)].image_size) == (
        HS.THUMB_SIZE, HS.THUMB_SIZE) if RENDER else str(path) not in styles._library["icons"]
    check("the gallery lists the style, with its thumbnail as an icon (none without one), and it is chosen",
          [e.name for e in entries] == ["Short Crop"] and entries[0].strands == 340 and pictured
          and s.style == str(path), (entries, styles._library["icons"]))

    drawn, labels = [], []
    panel = bpy.types.MFB_PT_hair_styles
    fake = type("P", (), {"layout": Recorder(drawn, labels), "draw_gallery": staticmethod(panel.draw_gallery)})
    panel.draw(fake(), bpy.context)
    check("the panel draws: folder, gallery, Save Style and Add", drawn == [
        "mfb.hair_style_open_folder", "mfb.hair_style_refresh", "mfb.hair_style_save", "mfb.hair_style_add"]
        and any("340 strands in 2 parts" in t for t in labels), (drawn, labels))

    stamp = path.stat().st_mtime_ns
    ok, msg = refused(bpy.ops.mfb.hair_style_save, "already in the styles folder", name="Short Crop")
    check("saving under a name in use: refused, the file kept", ok and path.stat().st_mtime_ns == stamp, msg)
    r = bpy.ops.mfb.hair_style_save(name="Short Crop", replace=True, thumbnail="NONE")
    check("with Replace it is saved again", r == {"FINISHED"} and HS.read_style(path).thumbnail is None)
    r = bpy.ops.mfb.hair_style_save(name="Short Crop", replace=True, thumbnail="ALWAYS" if RENDER else "AUTO")

    # --- Add: back on Ada, where it was
    select(ada)
    bpy.ops.ed.undo_push(message="before Add")
    names_before = {o.name for o in bpy.data.objects}
    r = bpy.ops.mfb.hair_style_add(fit_within_mm=20.0)
    added = [o for o in bpy.data.objects if o.name not in names_before]
    bpy.ops.ed.undo_push(message="Add")
    crop = next((o for o in added if o.name.endswith("Crop")), None)
    check("Add makes one hair object per part, selected", r == {"FINISHED"} and len(added) == 2 and crop is not None
          and all(o.select_get() for o in added), [o.name for o in added])
    got = world_points(crop)
    check("on the head it was saved from, the strands come back where they were",
          np.abs(got - made).max() < 2e-6, f"{np.abs(got - made).max() * 1e6:.2f} um")
    check("the hair is a child of the head, with the head as its surface and UV map",
          crop.parent == ada_head and crop.data.surface == ada_head and crop.data.surface_uv_map == "UVMap"
          and crop.get(styles.PROP_STYLE) == "Short Crop")
    uv = np.zeros(len(crop.data.curves) * 2, np.float32)
    crop.data.attributes[styles.UV_ATTR].data.foreach_get("vector", uv)
    uv_err = np.abs(uv.reshape(-1, 2) - HS.read_style(path).parts[0].root_uv).max(axis=1)
    check("each strand's surface UV is its root's UV on the head (to Blender's single-precision UV lookup)",
          uv_err.max() < 1e-5, f"worst {uv_err.max():.1e}")
    rad = np.zeros(len(crop.data.points), np.float32)
    crop.data.attributes["radius"].data.foreach_get("value", rad)
    src = np.zeros(len(hair.data.points), np.float32)
    hair.data.attributes["radius"].data.foreach_get("value", src)
    check("attributes and materials come back", np.allclose(rad, src) and "color" in crop.data.attributes
          and [m.name for m in crop.data.materials] == ["Hair_MAT"])
    rep = gexport.export_grooms(bpy.context, [gexport.GroomEntry(crop)], str(OUT / "added.abc"),
                                gexport.ExportOptions())
    check("the added hair exports with the Groom Exporter, its root UVs from the head",
          rep.strands == 300 and (OUT / "added.abc").exists() and not any("root UVs set to 0" in w
                                                                          for w in rep.warnings), rep.warnings)

    bpy.ops.ed.undo()
    check("Ctrl+Z takes the added hair away", not any(o.name not in names_before for o in bpy.data.objects),
          [o.name for o in bpy.data.objects if o.name not in names_before])
    s = bpy.context.scene.mfb_hair_styles
    ada, ada_head, hair = (bpy.data.objects[n] for n in ("Ada_rig", "Ada_head", "Crop"))   # undo made them anew

    # --- Add: on Bo, in centimetres, another shape, turned and moved
    turn = Matrix.Translation((2.0, -1.0, 0.0)) @ Matrix.Rotation(0.6, 4, "Z")
    bo, bo_head = character("Bo", (0.09, 0.105, 0.115), metres=False, matrix=turn)
    hair_h = heights(tree_of(ada_head), made)
    select()
    ok, msg = refused(bpy.ops.mfb.hair_style_add, "Several characters")
    check("two characters, none selected: Add refused, saying to select one", ok, msg)
    old = HS.read_style(path)                      # as saved before guide weights were left out
    old.parts[0].attributes += [HS.Attribute(n, "CURVE", "FLOAT_VECTOR", np.zeros((300, 3), np.float32))
                                for n in ("mfb_closest_guides", "mfb_guide_weights")]
    objs, _notes = styles.add_style(bpy.context, old, bo, 0.0)
    crop = next(o for o in objs if o.name.endswith("Crop"))
    wide = [max(p.radius for p in o.data.points) for o in (crop, hair)]
    check("in Bo's centimetres the strands are as wide: 100 times in its units", abs(wide[0] / wide[1] - 100) < 0.01,
          wide)
    rep = gexport.export_grooms(bpy.context, [gexport.GroomEntry(crop)], str(OUT / "old_style.abc"),
                                gexport.ExportOptions(scale=1.0))
    check("a style saved with guide weights before: added without them, and it exports",
          not any("guide" in a.name for a in crop.data.attributes) and rep.strands == 300)
    for o in objs:
        bpy.data.objects.remove(o)
    for fit in (0.0, 20.0):
        select(bo_head)
        names_before = {o.name for o in bpy.data.objects}
        r = bpy.ops.mfb.hair_style_add(fit_within_mm=fit)
        new = next(o for o in bpy.data.objects if o.name not in names_before
                   and o.name.startswith("Short Crop - Crop"))
        p = world_points(new)
        ht = heights(tree_of(bo_head), p)
        starts = HS.root_indices(sizes_of(new))
        lying = hair_h < 0.002
        errs = np.abs(ht / 100.0 - hair_h)[lying]
        err, err99 = errs.max(), np.percentile(errs, 99)
        under = int(np.count_nonzero(ht[hair_h > 0.0005] < -0.01))       # more than 0.1 mm under the skin
        length_new = HS.segment_lengths(p, sizes_of(new)).sum()
        length_old = HS.segment_lengths(made, sizes_of(hair)).sum() * 100.0
        if fit == 0.0:
            rigid_err, rigid_err99, rigid_under = err, err99, under
            check("on Bo (centimetres, turned and moved), the roots grow from Bo's head",
                  r == {"FINISHED"} and np.abs(ht[starts]).max() < 1e-3 and new.parent == bo_head,
                  f"roots within {np.abs(ht[starts]).max() * 10:.4f} mm")
            check("in Bo's centimetres: the strands are 100 times as long in its units",
                  abs(length_new / length_old - 1.0) < 1e-4, f"{length_new:.2f} cm, {length_old:.2f} cm")
        else:
            check("fitted to Bo's head: hair that lay on the skin keeps its height above Bo's skin (99 % of it "
                  "within 0.1 mm)", err99 < 0.1e-3 and err99 < rigid_err99,
                  f"99 % within {err99 * 1000:.3f} mm, worst {err * 1000:.3f} mm; unfitted {rigid_err99 * 1000:.3f}"
                  f" mm, worst {rigid_err * 1000:.3f} mm")
            check("fitted: no strand that was above the skin goes under Bo's", under == 0 and under <= rigid_under,
                  f"{under} points; {rigid_under} unfitted")
            seg = np.abs(HS.segment_lengths(p, sizes_of(new)) / 100.0 - HS.segment_lengths(made, sizes_of(hair)))
            check("fitted: the strands keep their lengths (in all within 0.2 %, 99 % of the segments within 0.5 mm)",
                  abs(length_new / length_old - 1.0) < 2e-3 and np.percentile(seg, 99) < 0.5e-3,
                  f"{length_new:.2f} cm, {length_old:.2f} cm; 99 % of the segments within "
                  f"{np.percentile(seg, 99) * 1000:.3f} mm, worst {seg.max() * 1000:.3f} mm")

    # --- what isn't a style
    (folder / "junk.mfbhair").write_bytes(b"not a style")
    check("a file in the folder that isn't a style is left out of the gallery",
          [e.name for e in styles.library(s, refresh=True)] == ["Short Crop"])
    select(bo_head)
    ok, msg = refused(bpy.ops.mfb.hair_style_add, "not a hairstyle file", filepath=str(folder / "junk.mfbhair"))
    check("Add with a file that isn't a style: refused, saying so", ok, msg)
    n_before = len(list(folder.glob("*")))
    for o in [o for o in bpy.data.objects if o.name.startswith("Bo") or o.parent == bo_head]:
        bpy.data.objects.remove(o)                 # one character with a head left: Ada
    empty = bpy.data.objects.new("Empty hair", bpy.data.hair_curves.new("Empty hair"))
    bpy.context.scene.collection.objects.link(empty)
    select(empty)
    ok, msg = refused(bpy.ops.mfb.hair_style_save, "has no strands", name="Nothing")
    check("hair without strands: refused, nothing written", ok and len(list(folder.glob("*"))) == n_before, msg)

    # --- the chosen style stays the chosen one when the styles in the folder change
    shelf = OUT / "styles_shelf"
    shelf.mkdir(exist_ok=True)
    for f in shelf.glob("*"):
        f.unlink()

    def tiny(name):
        """A style file of one strand, as copied into the folder from someone else."""
        part = HS.Part(name, np.array([2]), np.zeros((1, 2), np.float32), np.array([[0, 0, 0], [0, 0, 0.01]]),
                       np.array([0.0, 0.01]))
        HS.write_style(shelf / HS.file_name(name), HS.Style(name, [part]))

    def chosen():
        return Path(s.style).stem if s.style else ""

    tiny("Bob"), tiny("Curly")
    s.folder = str(shelf)
    bpy.ops.mfb.hair_style_refresh()
    s.style = str(shelf / "Curly.mfbhair")
    tiny("Afro")                                   # its name sorts before the others
    bpy.ops.mfb.hair_style_refresh()
    check("a style added to the folder: after Refresh Styles the chosen style is still the chosen one",
          chosen() == "Curly" and [e.name for e in styles.library(s)] == ["Afro", "Bob", "Curly"], chosen())
    s.style = str(shelf / "Curly.mfbhair")
    (shelf / "Afro.mfbhair").unlink()
    (shelf / "Bob.mfbhair").unlink()
    bpy.ops.mfb.hair_style_refresh()
    check("styles taken out of the folder: the chosen style is still the chosen one", chosen() == "Curly", chosen())
    tiny("Bob")
    (shelf / "Curly.mfbhair").unlink()
    bpy.ops.mfb.hair_style_refresh()
    check("the chosen style itself taken out: the first one is chosen", chosen() == "Bob", chosen())
    s.folder = str(folder)
    check("back in the first folder: one of its styles is chosen", chosen() == "Short Crop", chosen())
except Exception:
    import traceback
    traceback.print_exc()
    check("part 1 ran to the end", False)


# --------------------------------------------------------------------------- part 2: real MetaHuman heads

if ARCH and TEMPLATE:
    try:
        from mfb.blender.assemble import AssembleOptions, assemble
        reset_scene()
        mfb.unregister()
        mfb.register()
        s = bpy.context.scene.mfb_hair_styles
        s.folder = str(folder)
        res = assemble(AssembleOptions(head_dna=str(Path(ARCH) / "SKM_Face.dna"), name="Arch", materials=False,
                                       blend_shapes=False, face_board=False))
        arch = res["armatures"]["head"]
        arch_head = styles.head_of(arch)[0]
        res = assemble(AssembleOptions(head_dna=TEMPLATE, name="Tmpl", materials=False, blend_shapes=False,
                                       face_board=False, metres=False))
        tmpl = res["armatures"]["head"]
        tmpl_head = styles.head_of(tmpl)[0]
        check("two MetaHuman heads: the archetype in metres, the template in centimetres",
              arch_head is not None and tmpl_head is not None and styles.units_per_metre(tmpl) == 100.0,
              f"{arch_head.name if arch_head else None}, {tmpl_head.name if tmpl_head else None}")
        big, big_pts = grow_hair("Scalp", arch_head, 20000, 24, top=0.09)
        select(big, arch, active=big)               # two characters: the hair's is selected too
        t0 = time.monotonic()
        r = bpy.ops.mfb.hair_style_save(name="Real Scalp", replace=True)
        t_save = time.monotonic() - t0
        bpath = folder / "Real Scalp.mfbhair"
        check("20 000 strands of 24 points saved from the archetype head", r == {"FINISHED"},
              f"{t_save:.1f} s, {bpath.stat().st_size / 1e6:.2f} MB ({bpath.stat().st_size / big_pts.shape[0]:.1f}"
              " bytes a point)")
        src_h = heights(tree_of(arch_head), big_pts)
        for fit in (0.0, 20.0):
            select(tmpl)
            names_before = {o.name for o in bpy.data.objects}
            t0 = time.monotonic()
            r = bpy.ops.mfb.hair_style_add(filepath=str(bpath), fit_within_mm=fit)
            t_add = time.monotonic() - t0
            new = next(o for o in bpy.data.objects if o.name not in names_before)
            p = world_points(new)
            ht = heights(tree_of(tmpl_head), p) / 100.0
            starts = HS.root_indices(sizes_of(new))
            lying = src_h < 0.002
            err = np.abs(ht - src_h)[lying]
            under = int(np.count_nonzero(ht[src_h > 0.0005] < -0.0001))
            print(f"    fit {fit} mm: add {t_add:.1f} s; lying points height error median "
                  f"{np.median(err) * 1e3:.3f} mm, 99.9% {np.percentile(err, 99.9) * 1e3:.3f} mm,"
                  f" worst {err.max() * 1e3:.3f} mm; {under} points under the skin")
            bad = np.flatnonzero((src_h > 0.0005) & (ht < -0.0001))
            if len(bad):
                k = bad[np.argsort(ht[bad])[:8]]
                print("    the deepest: height before", np.round(src_h[k] * 1e3, 2), "mm, after",
                      np.round(ht[k] * 1e3, 2), "mm, point", k % 24)
            if fit == 0.0:
                rigid = (err.max(), under, np.percentile(err, 99.9))
                check("on the template head (centimetres) the roots grow from its skin",
                      r == {"FINISHED"} and np.abs(ht[starts]).max() < 1e-5, f"{t_add:.1f} s")
            else:
                check("fitted to the template's head: hair lying on the skin keeps its height (99.9 % within "
                      "0.5 mm), none goes under", np.percentile(err, 99.9) < 0.5e-3 and under == 0
                      and np.percentile(err, 99.9) < rigid[2],
                      f"worst {err.max() * 1e3:.3f} mm, {under} under; unfitted {rigid[0] * 1e3:.3f} mm, "
                      f"{rigid[1]} under; {t_add:.1f} s")
                seg = np.abs(HS.segment_lengths(p, sizes_of(new)) / 100.0
                             - HS.segment_lengths(big_pts, sizes_of(big)))
                total = HS.segment_lengths(p, sizes_of(new)).sum() / (
                    HS.segment_lengths(big_pts, sizes_of(big)).sum() * 100.0)
                check("fitted: the strands keep their lengths (in all within 0.2 %, 99.9 % of the segments "
                      "within 1 mm)", abs(total - 1.0) < 2e-3 and np.percentile(seg, 99.9) < 1e-3,
                      f"total {(total - 1.0) * 100:+.3f} %, segments within {seg.max() * 1000:.3f} mm, "
                      f"99.9 % within {np.percentile(seg, 99.9) * 1000:.3f} mm")
    except Exception:
        import traceback
        traceback.print_exc()
        check("part 2 ran to the end", False)
else:
    print("Part 2 skipped: give the archetype DNA folder and a template head .dna to run it")

mfb.unregister()
print(f"\n{sum(results)}/{len(results)} checks passed")
sys.exit(0 if all(results) else 1)
