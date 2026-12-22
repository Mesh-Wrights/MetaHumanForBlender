"""Neck Seam Match (Expression Editor, Neutral Pose tab, under Transfer Texture): make the head's and the body's base
colour meet at the neck without a line.

The seam is the one Keep Seam keeps (expression_ui._neck_seam): the head LOD 0's open neck edge, paired vertex by
vertex with the body mesh's, as the DNA files the character was assembled from have them. Each seam edge is read in
both images, through the UV map each material reads (the active render one), and core.neck_match works out the gain
per colour channel that makes them meet, and the band around the seam it fades over.

- Check paints the difference on both meshes, in a colour attribute of its own (`MFB Neck Seam Difference`, the
  band's vertices coloured by the difference at the seam vertex nearest them: blue none, red FULL_LEVELS of 255),
  and reports the largest. Export to Unreal leaves the attribute out.
- Match makes a copy of the texture of each side that changes (the body's by default, so a painted head stays),
  saves it next to the .blend (textures/, a new file name: no file is overwritten) or packs it into an unsaved one,
  and puts it in the material's image node in place of the original, marking the node with both images' names. On
  the head, the image is the one its Base Color shows: Transfer Texture's when it has one, else the base colour
  texture, whose wrinkle colour maps (when the material blends them over it) get the same change, so a wrinkle
  doesn't bring the old tone back. Match always starts from the original images, so matching again (another band,
  another side) replaces the earlier match.
- Restore Neck Textures puts the original images back in the marked nodes. The matched images stay in the file.
- What Hand Detail or the Wrinkle Map Baker baked into a texture, and the nails and palms painted on it, stay in both
  cases: the bakes go over the new texture (texture_marks), the nails are painted again on it.

Only the base colour changes. A normal map's colours are directions in each mesh's own tangent space, and the two
UV layouts turn those spaces differently at the seam: the same colour on both sides is not the same normal, and a
gain would turn the normals. Roughness and specular maps stay too.
"""
from __future__ import annotations

import os

import bpy
import numpy as np

from . import expression_ui as XU
from . import fit_report as FR
from . import meshio as MIO
from . import nails as NA
from . import texture_marks as TM
from . import texture_transfer as TT
from .look import own_material
from ..core import fit as F
from ..core import neck_match as N
from ..core import texture as T

Refused = TT.Refused
PROP_FROM = TM.NECK_FROM   # on an image node Match changed: the name of the image it showed before
PROP_TO = TM.NECK_TO       # and of the matched image Match put there
SUFFIX = "_neck_matched"
SIDE_NAMES = {"BODY": "the body's", "HEAD": "the head's", "BOTH": "the head's and the body's"}


# --------------------------------------------------------------------------- the meshes


class _Mesh:
    """What the maths needs of a mesh object: its Basis in world space (cm), its faces' corners and UVs (the UV map
    the material reads), its triangles and edges."""

    def __init__(self, obj, cm_per_unit: float):
        me = obj.data
        if not me.uv_layers:
            raise Refused(f"{obj.name} has no UV map: its texture can't be read")
        layer = next((uv for uv in me.uv_layers if uv.active_render), me.uv_layers[0])
        self.obj = obj
        self.pos = XU._world(obj, XU._basis_coords(obj)) * cm_per_unit
        self.start = MIO.read(me.polygons, "loop_start", dtype=np.int64)
        self.total = MIO.read(me.polygons, "loop_total", dtype=np.int64)
        self.vert = MIO.read(me.loops, "vertex_index", dtype=np.int64)
        self.uv = N.in_tile(self.start, self.total, MIO.read(layer.data, "uv", 2, np.float64))
        me.calc_loop_triangles()
        tris = MIO.read(me.loop_triangles, "loops", 3, np.int64)
        self.tri_uv, self.tri_vert = self.uv[tris], self.vert[tris]
        self.edges = MIO.edges(me)

    def open_edges(self):
        return N.open_edges(self.start, self.total, self.vert, self.uv)


def _seam(arm):
    """(head LOD 0 object, body object it meets, head seam vertices, the body vertex each meets). Raises Refused."""
    head, mesh = FR._head_and_mesh(arm)
    if head is None:
        raise Refused(mesh)
    mi = int(head["mfb_mesh_index"])
    dna = XU._dna(arm)
    found, why = XU._neck_seam(arm, dna, XU._space(arm, dna), [mi])
    if why:
        raise Refused(f"Can't find the neck seam: {why}")
    if mi not in found:
        raise Refused(f"{arm.name} has no body: Neck Seam Match needs the character assembled with its body")
    seam = found[mi]
    owner, body_dna = XU._body_owner(arm), XU._body_dna(arm)
    try:
        body = XU._assembled_mesh(owner, body_dna, seam.mesh, "body", "Assemble the body again")
    except XU._Refused as exc:
        raise Refused(str(exc)) from exc
    if body is None:
        raise Refused(f"{owner.name} has no {body_dna.definition.mesh_names[seam.mesh]} in the scene: assemble the "
                      f"body's LOD 0 too")
    if body.mode == "EDIT" or body.data.is_editmode:
        raise Refused(f"{body.name} is in Edit Mode: switch to Object Mode first")
    return head, body, np.asarray(seam.verts, np.int64), np.asarray(seam.partners, np.int64)


# --------------------------------------------------------------------------- the materials


def _wrinkle_nodes(end, base) -> list:
    """The image nodes of the wrinkle colour maps blended over the base colour, as materials.build_skin wires them:
    from the blend's last Add back to the base texture, each Add's second input is a Scale of (wrinkle map - colour).
    Empty for anything else."""
    out = []
    node = end.node if end is not None else None
    seen = set()
    while node is not None and node != base and node.type == "VECT_MATH" and node.operation == "ADD":
        if node.as_pointer() in seen:
            break
        seen.add(node.as_pointer())
        scl = TT._from(node.inputs[1])
        sub = TT._from(scl.node.inputs[0]) if scl is not None and scl.node.type == "VECT_MATH" \
            and scl.node.operation == "SCALE" else None
        tex = TT._from(sub.node.inputs[0]) if sub is not None and sub.node.type == "VECT_MATH" \
            and sub.node.operation == "SUBTRACT" else None
        if tex is not None and tex.node.type == "TEX_IMAGE" and tex.node.image is not None:
            out.append(tex.node)
        src = TT._from(node.inputs[0])
        node = src.node if src is not None else None
    return out


def _image_nodes(obj) -> tuple:
    """(material, image node of its base colour, image nodes of its wrinkle colour maps) of a mesh object: the image
    its Base Color shows (Transfer Texture's when it has one: then the wrinkle maps are left, they show over the
    original), or the one under the painted nails. Raises Refused when it can't tell."""
    mat = obj.active_material
    if mat is None:
        raise Refused(f"{obj.name} has no material: assemble it with Materials on")
    if TM.preview_problem(mat):
        raise Refused(TM.preview_problem(mat))
    state = TT._state(mat)
    if state == "broken":
        raise Refused(TT._broken(mat))
    if state == "valid":
        p = TT._parts(mat)
        if not TT._wired(mat, p):
            raise Refused(f"{mat.name}'s Base Color no longer comes from the nodes Transfer Texture added as they were "
                          f"wired: wire them again, or Restore Base Colour")
        return mat, p["base"] if mat.get(TM.NAILS) is not None else p["owned"]["image"], []
    _bsdf, end, _to, base = TT._chain(mat)
    if base is None:
        raise Refused(f"{mat.name} has no base colour texture: assemble the character with its textures folder")
    if base.image.source == "TILED":
        raise Refused(f"{mat.name}: its base colour texture ({base.image.name}) is a UDIM tile set; Neck Seam Match "
                      f"reads one image")
    if TT._from(base.inputs["Vector"]) is not None:
        raise Refused(f"{mat.name}: its base colour texture ({base.name}) reads mapped coordinates; Neck Seam Match "
                      f"reads the mesh's UVs as they are")
    return mat, base, _wrinkle_nodes(end, base)


def _before(mat, node):
    """The image a node showed before Match."""
    img = TM.before_match(mat, node)
    if img is None:
        raise Refused(f"{mat.name}: the image {node.name} showed before Neck Seam Match ({node.get(PROP_FROM)}) is "
                      f"gone; pick the original in the node by hand")
    return img


def _original(mat, node):
    """The image a node shows without what Neck Seam Match and the bakes made of it: what Match starts from."""
    prop = TM.bake_mark(node)
    if TM.is_matched(node) and not TM.match_on_top(node):
        return _before(mat, node)
    if prop:
        img = bpy.data.images.get(node[prop])
        if img is None:
            raise Refused(f"{mat.name}: the image {node.name} showed before {TM.BAKES[prop]} ({node[prop]}) is gone; "
                          f"pick the original in the node by hand")
        return img
    return node.image


def _unmark(node):
    for key in (PROP_FROM, PROP_TO, TM.NECK_PATH):
        if key in node:
            del node[key]


def _marked(mat) -> list:
    """The image nodes of a material Match changed."""
    if mat is None or mat.node_tree is None:
        return []
    return [n for n in mat.node_tree.nodes if n.type == "TEX_IMAGE" and n.get(PROP_TO) is not None]


class _Change:
    """The images to show in a material's nodes (`set`), worked out first (raising Refused, with nothing changed),
    then shown at once (`show`)."""

    def __init__(self):
        self.made, self.steps, self.done = [], [], 0

    def set(self, node, original, matched=None) -> None:
        """Show `matched` in a node, or with none its original image, under its bakes when it has any. `original` None:
        the user put another image in the node since, which stays, and the marks go."""
        prop = TM.bake_mark(node)
        new = matched or original
        images = TM.over_new_base(node, prop, new, self.made) if prop and new is not None else {}
        self.steps.append((node, original, matched, prop, images))

    def restore(self, mat, but=()) -> None:
        """Give the nodes Match changed (not those in `but`) their original images."""
        for node in _marked(mat):
            if node in but:
                continue
            self.done += TM.is_matched(node)
            if TM.match_on_top(node):               # an older version's: the baked image under it is still there
                self.steps.append((node, _before(mat, node), None, "", {}))
            else:
                self.set(node, _original(mat, node) if TM.is_matched(node) else None)

    def nails(self, mat) -> None:
        """Paint the nails of a material again, when the base colour under them changes."""
        for node, original, matched, _, images in [s for s in self.steps if not callable(s)]:
            new = images.get(node.image.name) or matched or original
            if new is not None and TM.under_nails(mat, node):
                self.steps.append(NA.repaint(mat, new, self.made))

    def drop(self) -> None:
        for img in self.made:
            bpy.data.images.remove(img)

    def show(self) -> None:
        for step in self.steps:
            if callable(step):
                step()
                continue
            node, original, matched, prop, images = step
            _unmark(node)
            if original is None:
                continue
            if prop:
                TM.put_over(node, prop, images)
            else:
                node.image = matched or original
            if matched is not None:
                if not prop:                        # the marks of bakes the user has put another image over
                    for old in TM.BAKES:
                        node.pop(old, None)
                TM.keep(original)                   # no node shows it now: kept in the file for Restore
                node[PROP_FROM], node[PROP_TO], node[TM.NECK_PATH] = original.name, matched.name, original.filepath
        for step in self.steps:
            if not callable(step) and step[1] is not None:
                TM.release(step[1])


def restore(*mats) -> int:
    """Put back the original image in each node of the materials Match changed (one the user has changed since keeps
    theirs, and loses the mark only), what was baked or painted over it kept. How many nodes were given back. Raises
    Refused, changing nothing, when an original is gone."""
    change = _Change()
    try:
        for mat in mats:
            change.restore(mat)
        for mat in mats:
            change.nails(mat)
    except BaseException:
        change.drop()
        raise
    change.show()
    return change.done


def _pixels(img) -> np.ndarray:
    """(h, w, channels) an image's pixels as Blender stores them (rows from the bottom)."""
    w, h = img.size
    if not w or not h:
        raise Refused(f"{img.name} has no pixels (its file is missing?)")
    px = np.empty(w * h * img.channels, np.float32)
    img.pixels.foreach_get(px)
    return px.reshape(h, w, img.channels)


def _srgb(img) -> bool:
    """Whether an image's stored values are sRGB (a byte image in sRGB); a float image holds linear values."""
    return not img.is_float and img.colorspace_settings.name == "sRGB"


def _matched(img, px, field) -> bpy.types.Image:
    """A new image: `img`'s pixels `px` with the change `field` (core.neck_match.correction) applied; the same size,
    kind (byte or float) and colour space."""
    h, w, c = px.shape
    stem = os.path.splitext(img.name)[0] if os.path.splitext(img.name)[1].lower() in (
        ".png", ".tga", ".tif", ".tiff", ".exr", ".jpg", ".jpeg", ".bmp", ".dds") else img.name
    if stem.endswith(SUFFIX):
        stem = stem[:-len(SUFFIX)]
    new = bpy.data.images.new(stem + SUFFIX, w, h, alpha=c in (2, 4), float_buffer=img.is_float)
    if not img.is_float:
        new.colorspace_settings.name = img.colorspace_settings.name
    out = np.ones((h, w, 4), np.float32)
    out[..., :3] = px[..., :3] if c >= 3 else px[..., :1]
    if c in (2, 4):
        out[..., 3] = px[..., c - 1]
    if field is not None:
        y0, x0, change, changed = field
        region = out[y0:y0 + change.shape[0], x0:x0 + change.shape[1]]
        rgb = region[changed][:, :3]
        if _srgb(img):
            rgb = T.linear_to_srgb(N.apply(T.srgb_to_linear(rgb), change[changed]))
        else:
            rgb = N.apply(rgb, change[changed])
            if not img.is_float:
                rgb = np.clip(rgb, 0.0, 1.0)
        region[changed, :3] = rgb
    new.pixels.foreach_set(out.ravel())
    new.update()
    return new


# --------------------------------------------------------------------------- measuring


class _Seam:
    """The seam of a character and what both sides show along it (from the original images)."""

    def __init__(self, context, arm):
        if context.mode != "OBJECT":
            raise Refused("Switch to Object Mode first")
        self.head, self.body, self.hv, self.bv = _seam(arm)
        for o in (self.head, self.body):
            why = FR.not_shown(context, o)
            if why:
                raise Refused(why)
        self.hmat, self.hnode, self.hwrinkles = _image_nodes(self.head)
        self.bmat, self.bnode, _ = _image_nodes(self.body)
        if self.hmat == self.bmat:
            raise Refused(f"The head and the body share the material {self.hmat.name}: give each its own")
        cm = FR.metres_per_unit(context) * 100.0
        self.hm, self.bm = _Mesh(self.head, cm), _Mesh(self.body, cm)
        self.edges = N.seam_edges(self.hm.open_edges(), self.bm.open_edges(), self.hv, self.bv)
        if not len(self.edges["ends"]):
            raise Refused(f"The neck seam of {self.head.name} has no edge open on both meshes: their faces were "
                          f"changed. Assemble the character again")
        self.himg, self.bimg = _original(self.hmat, self.hnode), _original(self.bmat, self.bnode)
        self.hpx, self.bpx = _pixels(self.himg), _pixels(self.bimg)
        lin = {True: T.srgb_to_linear, False: None}
        self.points, hc, bc = N.samples(self.edges, self.hm.pos[self.hv], self.hpx, self.bpx,
                                        lin[_srgb(self.himg)], lin[_srgb(self.bimg)])
        self.head_colour, self.body_colour = N.seam_colours(self.points, hc, bc, self.hm.pos[self.hv])
        self.levels = N.levels(self.head_colour, self.body_colour)

    def distance(self, mesh, seam, band):
        return N.seam_distance(mesh.pos, mesh.edges, seam, band)

    def summary(self) -> str:
        worst = self.levels.max(1)
        ch = "red green blue".split()[int(np.unravel_index(self.levels.argmax(), self.levels.shape)[1])]
        return (f"up to {worst.max():.0f} of 255 levels ({ch}), {worst.mean():.1f} on average, along "
                f"{len(self.hv)} seam vertices")


def _paint(obj, rgba) -> None:
    me = obj.data
    _unpaint(obj)
    attr = me.color_attributes.new(N.COLOUR_ATTR, "FLOAT_COLOR", "POINT")    # unique: another of the name stays
    me[N.PROP_COLOURS] = attr.name
    MIO.set_colours(attr, rgba)
    me[N.PROP_COLOURS_SUM] = F.colours_digest(attr)
    me.color_attributes.active_color = attr
    me.update()


def _unpaint(obj) -> None:
    """Remove the colours Check painted on a mesh (only that attribute), and its record."""
    me = obj.data
    if me.get(N.PROP_COLOURS) is None:
        return
    attr = N.owned_colours(me)
    if attr is not None:
        me.color_attributes.remove(attr)
    del me[N.PROP_COLOURS]
    me.pop(N.PROP_COLOURS_SUM, None)
    me.update()


def check(context, arm, band_cm: float) -> str:
    """Measure the seam, paint the difference on both meshes over the band. The status line."""
    s = _Seam(context, arm)
    worst = s.levels.max(1)
    for mesh, seam in ((s.hm, s.hv), (s.bm, s.bv)):
        dist, near = s.distance(mesh, seam, band_cm)
        d = np.full(len(dist), np.nan)
        on = near >= 0
        d[on] = worst[near[on]]
        _paint(mesh.obj, F.ramp(d, N.FULL_LEVELS))
    return (f"Neck seam: the head and the body differ by {s.summary()}. The colours show it on both meshes (red: "
            f"{N.FULL_LEVELS:.0f} levels or more; Viewport Shading > Color > Attribute)")


# --------------------------------------------------------------------------- matching


def match(context, arm, side: str, band_cm: float) -> dict:
    """Match the side(s) of the seam `side` says, over `band_cm`. Returns what to report. Raises Refused, with
    nothing changed, when it can't."""
    if band_cm <= 0:
        raise Refused("Set a band wider than 0 cm")
    wm = context.window_manager
    wm.progress_begin(0, 4)
    made, saved, change = [], [], _Change()
    try:
        s = _Seam(context, arm)
        for mat in (s.hmat, s.bmat):
            for node in _marked(mat):
                TM.settle(node)
        wm.progress_update(1)
        head_gain, body_gain = N.gains(s.head_colour, s.body_colour, side)
        jobs = []                                   # (mesh, seam vertices, gains, [(node, original image, pixels)])
        if side in ("HEAD", "BOTH"):
            wrinkles = [(n, _original(s.hmat, n), None) for n in s.hwrinkles]
            jobs.append((s.hm, s.hv, head_gain, [(s.hnode, s.himg, s.hpx), *wrinkles]))
        if side in ("BODY", "BOTH"):
            jobs.append((s.bm, s.bv, body_gain, [(s.bnode, s.bimg, s.bpx)]))
        changed_nodes = []
        for mesh, seam, gain, nodes in jobs:
            dist, near = s.distance(mesh, seam, band_cm)
            values = N.band_values(dist, near, gain, band_cm)
            fields, images = {}, {}
            for node, img, px in nodes:
                if img.name not in images:
                    px = _pixels(img) if px is None else px
                    h, w = px.shape[:2]
                    if (h, w) not in fields:
                        fields[(h, w)] = N.correction(h, w, mesh.tri_uv, mesh.tri_vert, values, band_cm,
                                                        max(2, max(h, w) // 256))
                    images[img.name] = _matched(img, px, fields[(h, w)])
                    made.append(images[img.name])
                    del px
                changed_nodes.append((node, img, images[img.name]))
        s.hpx = s.bpx = None
        wm.progress_update(2)
        for img in made:
            saved.append(TT._save(img, file_format="OPEN_EXR" if img.is_float else "PNG"))
        wm.progress_update(3)
        for node, img, new in changed_nodes:
            change.set(node, img, new)
        for mat in (s.hmat, s.bmat):                # matching again starts from the originals
            change.restore(mat, [node for node, _, _ in changed_nodes])
            change.nails(mat)
    except Refused:
        change.made += made
        change.drop()
        raise
    except (OSError, RuntimeError) as exc:
        change.made += made
        change.drop()
        raise Refused(f"Couldn't save the matched texture: {exc}") from exc
    finally:
        wm.progress_end()
    change.show()
    for o in (s.head, s.body):
        _unpaint(o)
    return {"side": side, "images": [i.name for i in made], "where": saved, "summary": s.summary(),
            "wrinkles": len(s.hwrinkles) if side != "BODY" else 0, "seam": len(s.hv)}


# --------------------------------------------------------------------------- operators


class MFB_OT_neck_check(bpy.types.Operator):
    """Measure how far the head's and the body's base colour differ along the neck seam, and show it on both meshes
    in a colour attribute (MFB Neck Seam Difference) over the band"""
    bl_idname = "mfb.expr_neck_check"
    bl_label = "Check"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return XU._arm(context) is not None

    def execute(self, context):
        st = XU._st(context)
        try:
            st.status = check(context, XU._arm(context), st.seam_match_band_cm)
        except Refused as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        self.report({"INFO"}, st.status)
        return {"FINISHED"}


class MFB_OT_neck_match(bpy.types.Operator):
    """Make the head's and the body's base colour meet at the neck: a copy of the texture that changes (the body's
    by default) takes the other's colour at the seam, fading out over the band, and the material shows it. The
    originals stay as they are"""
    bl_idname = "mfb.expr_neck_match"
    bl_label = "Match"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return XU._arm(context) is not None

    def execute(self, context):
        st = XU._st(context)
        try:
            r = match(context, XU._arm(context), st.seam_match_side, st.seam_match_band_cm)
        except Refused as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        also = f" and {r['wrinkles']} wrinkle colour maps" if r["wrinkles"] else ""
        st.status = (f"Matched {SIDE_NAMES[r['side']]} base colour{also} over {st.seam_match_band_cm:g} cm from the "
                     f"neck seam, which differed by {r['summary']}. Saved: {', '.join(r['where'])}")
        self.report({"INFO"}, st.status)
        return {"FINISHED"}


class MFB_OT_neck_restore(bpy.types.Operator):
    """Show the original head and body textures again, in place of those Neck Seam Match made. The matched textures
    stay in the file"""
    bl_idname = "mfb.expr_neck_restore"
    bl_label = "Restore"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return XU._arm(context) is not None

    def execute(self, context):
        arm = XU._arm(context)
        head, why = FR._head_and_mesh(arm)
        if head is None:
            self.report({"ERROR"}, why)
            return {"CANCELLED"}
        mats = [own_material(head)]
        owner = XU._body_owner(arm)
        if owner is not None:
            mats += [own_material(o) for o in owner.children if o.type == "MESH" and o.get("mfb_role") == "body"]
        try:
            done = restore(*dict.fromkeys(m for m in mats if m is not None))
        except Refused as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        if not done:
            self.report({"ERROR"}, f"No texture of {arm.name}'s head or body was changed by Neck Seam Match")
            return {"CANCELLED"}
        XU._st(context).status = f"Neck Seam Match: {done} original texture{'s' if done > 1 else ''} shown again"
        self.report({"INFO"}, XU._st(context).status)
        return {"FINISHED"}


CLASSES = (MFB_OT_neck_check, MFB_OT_neck_match, MFB_OT_neck_restore)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
