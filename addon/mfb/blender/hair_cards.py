"""Hair Cards from Strands: game hair cards made from a hair Curves object (the maths: core/hair_cards.py).

Make Cards reads the hair as the Groom Exporter does (groom/export.read_hair: world space, radius, colour, root UVs),
takes each root's scalp normal from the hair's surface mesh when it has one, and builds one mesh object per LOD
(`<hair>_Cards_LOD<n>`, next to the hair) with one UV map, a `hair` vertex group over every vertex (for Bind to Body's
hair handover to the head joint), and the LOD's texture atlas as images packed into the .blend file, shown through a
preview material. Making cards again for the same hair replaces them.

Export Cards writes, per LOD, the cards as an FBX static mesh in centimetres (the same units and axes as Export to
Unreal's character FBX), one PNG per texture slot of Unreal's "Card Default" layout, and a JSON file with what Unreal's
Cards panel needs.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import bpy
import numpy as np
from bpy.props import EnumProperty, FloatProperty, IntProperty, PointerProperty, StringProperty
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

from ..core import hair_cards as HC
from ..groom import export as gexport
from . import meshio as MIO
from .ctx import window_override

PROP_HAIR = "mfb_cards_hair"        # card object: the hair object it was made from
PROP_LOD = "mfb_cards_lod"          # card object: its LOD
PROP_INFO = "mfb_cards_info"        # card object: JSON, what Export Cards writes next to the FBX
PROP_FOR = "mfb_cards_for"          # image or material: the card object it belongs to
PROP_SLOT = "mfb_cards_slot"        # image: its texture slot (core.hair_cards.SLOTS)
HAIR_GROUP = "hair"                 # Bind to Body's default hair group
PRESETS = {"HIGH": (1200, 3, "4096"), "MEDIUM": (600, 3, "2048"), "LOW": (250, 2, "1024")}


class Refused(Exception):
    pass


class MFB_HairCardsSettings(bpy.types.PropertyGroup):
    cards: IntProperty(name="Cards", default=400, min=1, max=20000,
                       description="Cards at LOD 0, one per clump of strands. Each lower LOD has half as many")
    lods: IntProperty(name="LODs", default=1, min=1, max=HC.MAX_LODS,
                      description="Levels of detail: each has half the cards of the one before, wider, and a "
                                  "texture of its own")
    segments: IntProperty(name="Segments", default=8, min=2, max=32,
                          description="Quads along each card: more follow curly hair better")
    width_mm: FloatProperty(name="Width (mm)", default=0.0, min=0.0, soft_max=50.0,
                            description="Card width. 0: each card as wide as its clump of strands")
    width_scale: FloatProperty(name="Width Scale", default=1.0, min=0.1, max=5.0,
                               description="Multiplies the width taken from the clumps")
    texture_size: EnumProperty(name="Texture Size", default="2048",
                               items=[(str(s), f"{s} x {s}", f"Each LOD's atlas is {s} x {s} texels")
                                      for s in HC.TEXTURE_SIZES])
    clump_attribute: StringProperty(
        name="Clump Attribute", default="",
        description="Optional: an integer attribute on the hair's curves (per strand). Strands with one value make "
                    "one card at LOD 0, and Cards is not used. Empty: strands are grouped by shape and place")
    seed: IntProperty(name="Seed", default=0, min=0, description="Another seed groups the strands another way")
    directory: StringProperty(name="Folder", subtype="DIR_PATH", default="",
                              description="Where Export Cards writes. Empty: a folder next to the .blend file")


def settings(context) -> MFB_HairCardsSettings:
    return context.scene.mfb_hair_cards


def options_from(s: MFB_HairCardsSettings) -> HC.CardOptions:
    return HC.CardOptions(cards=s.cards, lods=s.lods, segments=s.segments, width=s.width_mm / 1000.0,
                          width_scale=s.width_scale, texture_size=int(s.texture_size), seed=s.seed)


# --------------------------------------------------------------------------- finding things


def hair_of(obj):
    """The hair a card object was made from, or the object itself if it is hair."""
    if obj is None:
        return None
    if obj.type == "CURVES":
        return obj
    hair = obj.get(PROP_HAIR)
    return hair if isinstance(hair, bpy.types.Object) and hair.type == "CURVES" else None


def cards_of(hair) -> list:
    """The card objects made from `hair`, LOD 0 first."""
    found = [o for o in bpy.data.objects if o.get(PROP_HAIR) == hair and o.type == "MESH"]
    return sorted(found, key=lambda o: int(o.get(PROP_LOD, 0)))


def images_of(card) -> dict:
    return {img[PROP_SLOT]: img for img in bpy.data.images if img.get(PROP_FOR) == card and PROP_SLOT in img}


def _remove_cards(hair) -> None:
    for card in cards_of(hair):
        for img in list(images_of(card).values()):
            bpy.data.images.remove(img)
        for mat in [m for m in bpy.data.materials if m.get(PROP_FOR) == card]:
            bpy.data.materials.remove(mat)
        me = card.data
        bpy.data.objects.remove(card)
        if me.users == 0:
            bpy.data.meshes.remove(me)


# --------------------------------------------------------------------------- reading the hair


def _root_normals(obj, roots: np.ndarray, depsgraph, rest: bool) -> np.ndarray | None:
    """The normal of the hair's surface mesh nearest each root (world space), or None without a surface. `rest`: of
    the surface as it was made, where hair that moves with it was read."""
    surf = obj.data.surface
    if surf is None or surf.type != "MESH":
        return None
    ev = surf.evaluated_get(depsgraph)
    tree = BVHTree.FromPolygons(MIO.basis_positions(surf.data).tolist(),
                                [tuple(p.vertices) for p in surf.data.polygons]) if rest else \
        BVHTree.FromObject(ev, depsgraph)
    if tree is None:
        return None
    to_local = ev.matrix_world.inverted()
    to_world_n = ev.matrix_world.inverted().transposed().to_3x3()
    out = np.zeros((len(roots), 3))
    for i, p in enumerate(roots):
        _loc, n, _idx, _d = tree.find_nearest(to_local @ Vector(p))
        if n is not None:
            out[i] = (to_world_n @ n).normalized()
    return out if np.abs(out).sum() > 0 else None


def read_strands(obj, depsgraph, clump_attribute: str = "", rest: bool = False) -> tuple[HC.HairStrands, list[str]]:
    """The hair as core.hair_cards takes it, in metres, and notes for the user. `rest`: it moves with its surface and
    is read as it was made (make_cards)."""
    if obj is None or obj.type != "CURVES":
        raise Refused("Select a hair Curves object first")
    rep = gexport.ExportReport("")
    hair = gexport.read_hair(obj, depsgraph, gexport.ExportOptions(root_uv=True, color=True), rep)
    if not len(hair.sizes):
        raise Refused(f"{obj.name} has no strands")
    notes = [w for w in rep.warnings if "root UVs" not in w]
    starts = np.concatenate(([0], np.cumsum(hair.sizes)[:-1])).astype(np.int64)
    color = hair.color                      # per point (P, 3): read_hair spreads a per-strand colour over its points
    clumps = None
    if clump_attribute:
        a = obj.evaluated_get(depsgraph).data.attributes.get(clump_attribute)
        if a is None or a.domain != "CURVE" or a.data_type not in {"INT", "INT8", "FLOAT", "BOOLEAN"}:
            raise Refused(f"{obj.name} has no per-strand (Curve domain) number attribute named "
                          f"'{clump_attribute}': clear Clump Attribute to group the strands by shape")
        clumps = np.round(gexport._read(a, 1)).astype(np.int64)
    normals = _root_normals(obj, hair.positions[starts], depsgraph, rest)
    if normals is None:
        notes.append(f"{obj.name} has no surface mesh: cards face away from the middle of the roots")
    metres = gexport.metres_per_unit()
    return HC.HairStrands(hair.sizes, hair.positions * metres, hair.radius * metres, color, hair.root_uv, normals,
                          clumps), notes


# --------------------------------------------------------------------------- building the cards


def _image(name: str, pixels: np.ndarray, colour: bool, card) -> bpy.types.Image:
    """A packed byte image from (size, size, channels) uint8, row 0 at the bottom."""
    h, w, ch = pixels.shape
    rgba = np.ones((h, w, 4), np.float32)
    px = pixels.astype(np.float32) / 255.0
    if ch == 1:
        rgba[..., :3] = px
    else:
        rgba[..., :ch] = px
    img = bpy.data.images.new(name, w, h, alpha=True)
    img.colorspace_settings.name = "sRGB" if colour else "Non-Color"
    img.alpha_mode = "STRAIGHT"
    img.pixels.foreach_set(rgba.ravel())
    img.pack()
    img.use_fake_user = True                # the material shows only some: keep the others when the file is saved
    img[PROP_FOR] = card
    return img


def _material(name: str, images: dict, card) -> bpy.types.Material:
    """A preview material: the coverage as alpha, the colour texture or a brown."""
    mat = bpy.data.materials.new(name)
    mat[PROP_FOR] = card
    mat.use_nodes = True
    if hasattr(mat, "surface_render_method"):
        mat.surface_render_method = "DITHERED"
    if hasattr(mat, "blend_method"):
        try:
            mat.blend_method = "HASHED"
        except TypeError:
            pass
    mat.use_backface_culling = False
    nt = mat.node_tree
    bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    bsdf.inputs["Roughness"].default_value = 0.45
    cov = nt.nodes.new("ShaderNodeTexImage")
    cov.image = images["Coverage"]
    cov.location = (-400, -200)
    nt.links.new(cov.outputs["Color"], bsdf.inputs["Alpha"])
    if "Material" in images:
        col = nt.nodes.new("ShaderNodeTexImage")
        col.image = images["Material"]
        col.location = (-400, 200)
        nt.links.new(col.outputs["Color"], bsdf.inputs["Base Color"])
    else:
        bsdf.inputs["Base Color"].default_value = (0.09, 0.055, 0.035, 1.0)
    return mat


def _card_object(name: str, lod: HC.CardLOD, collection) -> bpy.types.Object:
    me = bpy.data.meshes.new(name)
    me.from_pydata((lod.vertices / gexport.metres_per_unit()).tolist(), [], lod.faces.tolist())
    uv = me.uv_layers.new(name="UVMap")
    loop_v = np.zeros(len(me.loops), np.int64)
    me.loops.foreach_get("vertex_index", loop_v)
    uv.data.foreach_set("uv", lod.uvs[loop_v].astype(np.float32).ravel())
    card_id = me.attributes.new("mfb_card", "INT", "FACE")
    card_id.data.foreach_set("value", lod.card_of_vertex[lod.faces[:, 0]].astype(np.int32))
    me.validate()
    obj = bpy.data.objects.new(name, me)
    collection.objects.link(obj)
    vg = obj.vertex_groups.new(name=HAIR_GROUP)
    vg.add(list(range(len(me.vertices))), 1.0, "REPLACE")
    return obj


def make_cards(context, hair, opts: HC.CardOptions, clump_attribute: str = "", progress=None) -> tuple[list, list]:
    """Build the cards of `hair`, replacing any it had. Returns (card objects, notes). Nothing changes on refusal."""
    rest = gexport.follows_skin([hair])
    with gexport.as_made([hair]):           # every strand, at rest, as Export Groom writes the hair
        strands, notes = read_strands(hair, context.evaluated_depsgraph_get(), clump_attribute, rest)
    try:
        lods, warns = HC.make_cards(strands, opts, progress)
    except HC.CardsError as e:
        raise Refused(str(e)) from e
    notes += warns
    _remove_cards(hair)
    collection = hair.users_collection[0] if hair.users_collection else context.scene.collection
    made = []
    for lod in lods:
        name = f"{hair.name}_Cards_LOD{lod.lod}"
        obj = _card_object(name, lod, collection)
        obj[PROP_HAIR] = hair
        obj[PROP_LOD] = lod.lod
        obj[PROP_INFO] = HC.info_json(lod, opts, hair.name)
        images = {slot: _image(f"{name}_{slot}", px, slot == "Material", obj) for slot, px in lod.textures.items()}
        for slot, img in images.items():
            img[PROP_SLOT] = slot
        obj.data.materials.append(_material(f"M_{name}", images, obj))
        made.append(obj)
    for obj in made[1:]:
        obj.hide_set(True)
    return made, notes


# --------------------------------------------------------------------------- export


def _safe(name: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "_-" else "_" for ch in name) or "cards"


def image_pixels(img, channels: int) -> np.ndarray:
    """(h, w, channels) uint8 of a cards image, row 0 at the bottom."""
    w, h = img.size
    px = np.empty(w * h * 4, np.float32)
    img.pixels.foreach_get(px)
    return np.round(px.reshape(h, w, 4)[..., :channels] * 255.0).astype(np.uint8)


def _write_fbx(path: Path, card) -> None:
    """The card mesh as it is, in centimetres, as Export to Unreal writes the character's meshes."""
    scene = bpy.context.scene
    me = card.data.copy()
    me.transform(Matrix.Scale(100.0 * gexport.metres_per_unit(), 4) @ card.matrix_world)
    tmp = bpy.data.objects.new(card.name, me)
    coll = bpy.data.collections.new("_mfb_cards_export")
    scene.collection.children.link(coll)
    coll.objects.link(tmp)
    unit_keep = scene.unit_settings.scale_length
    try:
        scene.unit_settings.scale_length = 0.01       # 1 unit = 1 cm, so the file's unit is cm
        with bpy.context.temp_override(**window_override(), selected_objects=[tmp], active_object=tmp):
            done = bpy.ops.export_scene.fbx(filepath=str(path), use_selection=True, object_types={"MESH"},
                                            apply_unit_scale=True, global_scale=1.0,
                                            apply_scale_options="FBX_SCALE_NONE", mesh_smooth_type="FACE",
                                            use_tspace=True, use_mesh_modifiers=False, bake_anim=False,
                                            add_leaf_bones=False)
        if "FINISHED" not in done or not path.is_file():
            raise Refused(f"Blender's FBX exporter didn't write {path.name}")
    finally:
        scene.unit_settings.scale_length = unit_keep
        bpy.data.objects.remove(tmp)
        bpy.data.meshes.remove(me)
        bpy.data.collections.remove(coll)


def export_cards(cards: list, directory: str) -> list[Path]:
    """Write each card object's FBX, PNG textures and JSON into `directory`. Returns the files written."""
    if not cards:
        raise Refused("No cards to export: click Make Cards first")
    missing = [c.name for c in cards if not set(HC.SLOTS[:4]) <= set(images_of(c))]
    if missing:
        raise Refused(f"{', '.join(missing)} lost its textures: click Make Cards again")
    folder = Path(bpy.path.abspath(directory))
    try:
        folder.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        raise Refused(f"Can't make the folder {folder}: {e.strerror or e}") from e
    written = []
    for card in cards:
        base = _safe(card.name)
        fbx = folder / f"{base}.fbx"
        _write_fbx(fbx, card)
        written.append(fbx)
        for slot, img in sorted(images_of(card).items(), key=lambda kv: HC.SLOTS.index(kv[0])):
            png = folder / f"{base}_{slot}.png"
            png.write_bytes(HC.png_bytes(image_pixels(img, HC.CHANNELS[slot])))
            written.append(png)
        meta = json.loads(card.get(PROP_INFO, "{}") or "{}")
        meta["fbx"] = fbx.name
        meta["textures"] = {slot: f"{base}_{slot}.png" for slot in images_of(card)}
        js = folder / f"{base}.json"
        js.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        written.append(js)
    return written


# --------------------------------------------------------------------------- operators and panel


class MFB_OT_hair_cards_make(bpy.types.Operator):
    """Group the active hair's strands into clumps and make one textured card per clump, for each LOD"""
    bl_idname = "mfb.hair_cards_make"
    bl_label = "Make Cards"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        if hair_of(context.active_object) is None:
            cls.poll_message_set("Select a hair (Curves) object")
            return False
        return True

    def execute(self, context):
        hair = hair_of(context.active_object)
        s = settings(context)
        wm = context.window_manager
        start = time.monotonic()
        wm.progress_begin(0, 100)
        last = [""]

        def progress(f, text):
            wm.progress_update(int(f * 100))
            if text != last[0]:
                print(f"Hair Cards: {text}")
                last[0] = text

        try:
            made, notes = make_cards(context, hair, options_from(s), s.clump_attribute.strip(), progress)
        except Refused as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        finally:
            wm.progress_end()
        for n in notes:
            self.report({"WARNING"}, n)
        counts = ", ".join(str(int(json.loads(o[PROP_INFO])["cards"])) for o in made)
        self.report({"INFO"}, f"Made {len(made)} LOD{'s' if len(made) > 1 else ''} of cards for {hair.name} "
                              f"({counts} cards) in {time.monotonic() - start:.1f} s")
        return {"FINISHED"}


class MFB_OT_hair_cards_preset(bpy.types.Operator):
    """Set the card count, LODs and texture size for a level of quality"""
    bl_idname = "mfb.hair_cards_preset"
    bl_label = "Card Preset"
    bl_options = {"REGISTER", "UNDO"}

    preset: EnumProperty(items=(("HIGH", "High", "1200 cards, 3 LODs, 4096 texture"),
                                ("MEDIUM", "Medium", "600 cards, 3 LODs, 2048 texture"),
                                ("LOW", "Low", "250 cards, 2 LODs, 1024 texture")))

    def execute(self, context):
        s = settings(context)
        s.cards, s.lods, s.texture_size = PRESETS[self.preset]
        return {"FINISHED"}


class MFB_OT_hair_cards_export(bpy.types.Operator):
    """Write the active hair's cards for Unreal: an FBX static mesh, PNG textures and a JSON file per LOD"""
    bl_idname = "mfb.hair_cards_export"
    bl_label = "Export Cards"

    directory: StringProperty(subtype="DIR_PATH")
    filter_folder: bpy.props.BoolProperty(default=True, options={"HIDDEN"})

    @classmethod
    def poll(cls, context):
        hair = hair_of(context.active_object)
        if hair is None or not cards_of(hair):
            cls.poll_message_set("Select hair with cards (Make Cards first), or one of its cards")
            return False
        return True

    def invoke(self, context, event):
        s = settings(context)
        hair = hair_of(context.active_object)
        self.directory = bpy.path.abspath(s.directory or f"//{_safe(hair.name)}_cards/")
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context):
        hair = hair_of(context.active_object)
        s = settings(context)
        directory = self.directory or s.directory or f"//{_safe(hair.name)}_cards/"
        if directory.startswith("//") and not bpy.data.filepath:
            self.report({"ERROR"}, "Save the .blend file first, or choose a folder")
            return {"CANCELLED"}
        try:
            written = export_cards(cards_of(hair), directory)
        except Refused as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        s.directory = directory
        fbx = sum(1 for p in written if p.suffix == ".fbx")
        self.report({"INFO"}, f"Wrote {fbx} card FBX file{'s' if fbx > 1 else ''} and their textures to "
                              f"{Path(bpy.path.abspath(directory))}")
        return {"FINISHED"}


class MFB_PT_hair_cards(bpy.types.Panel):
    bl_label = "Hair Cards"
    bl_idname = "MFB_PT_hair_cards"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "MetaHuman"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        s = settings(context)
        layout = self.layout
        hair = hair_of(context.active_object)
        layout.label(text=hair.name if hair else "Select a hair (Curves) object", icon="CURVES_DATA")
        row = layout.row(align=True)
        for key, label in (("HIGH", "High"), ("MEDIUM", "Medium"), ("LOW", "Low")):
            row.operator(MFB_OT_hair_cards_preset.bl_idname, text=label).preset = key
        col = layout.column(align=True)
        col.prop(s, "cards")
        col.prop(s, "lods")
        col.prop(s, "segments")
        col = layout.column(align=True)
        col.prop(s, "width_mm")
        sub = col.row()
        sub.enabled = s.width_mm == 0.0
        sub.prop(s, "width_scale")
        layout.prop(s, "texture_size")
        layout.prop(s, "clump_attribute")
        layout.prop(s, "seed")
        layout.operator(MFB_OT_hair_cards_make.bl_idname, icon="OUTLINER_OB_CURVES")
        cards = cards_of(hair) if hair else []
        if cards:
            box = layout.box()
            for c in cards:
                n = json.loads(c.get(PROP_INFO, "{}") or "{}").get("cards", "?")
                box.label(text=f"{c.name}: {n} cards", icon="MESH_GRID")
            layout.prop(s, "directory")
            layout.operator(MFB_OT_hair_cards_export.bl_idname, icon="EXPORT")


CLASSES = (MFB_HairCardsSettings, MFB_OT_hair_cards_make, MFB_OT_hair_cards_preset, MFB_OT_hair_cards_export,
           MFB_PT_hair_cards)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.mfb_hair_cards = PointerProperty(type=MFB_HairCardsSettings)


def unregister():
    del bpy.types.Scene.mfb_hair_cards
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
