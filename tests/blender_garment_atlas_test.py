"""Headless test of Garment Atlas and Restore Materials (blender/garment_atlas.py), and of the atlas UV map in Export to
Unreal's FBX.

blender -b --factory-startup --python tests/blender_garment_atlas_test.py [-- <out folder>]

On garments and textures made here, so it needs no Epic data. Checks: two garments that both fill the 0-1 square, one
red and one blue, keep their colours and share no texel, and so do two slots of one mesh; Keep Stacked Islands keeps
the two halves of a mirrored garment on the same texels, and off, it doesn't; a smooth normal map on an island the
packer turns by 45 degrees shades as before (Cycles bakes of the object-space normals, within 1 degree away from the
borders), with the image written green up and green down; a 1 m square with a 1024 px image repeated 10 times,
packed into 2048 px, is named in the report (about 2040 texels per metre, instead of 10,240); a see-through garment
is left out unless Opacity is ticked; the exported FBX, read back, has the atlas as its first UV map while the
scene's mesh keeps its order, and so has a LOD of it, restored garment or not; packing or restoring a garment that has
LODs says to make them again; every refusal (a Mix Shader, a Noise Texture, a Subdivision modifier, a shared mesh, a
character's mesh, a garment packed already, an image that can't be saved halfway) changes nothing; Restore Materials
after saving and reopening gives back the slots, the object's own slot, each face's slot and the active UV maps.
"""
import math
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import bpy
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "addon"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _testutil import reset_scene  # noqa: E402
import mfb  # noqa: E402
from mfb.blender import export_ue, garment_atlas as GA, garment_lod as GL  # noqa: E402
from mfb.blender.build import PROP_ROLE  # noqa: E402
from mfb.core import atlas as A  # noqa: E402
from mfb.core import texture as T  # noqa: E402

args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
OUT = Path(args[0]) if args else Path(tempfile.mkdtemp(prefix="mfb_atlas_"))
OUT.mkdir(parents=True, exist_ok=True)
FAILS = 0


def check(label, cond, detail=""):
    global FAILS
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{'' if isinstance(detail, str) and not detail else ' - ' + str(detail)}")
    FAILS += 0 if cond else 1


# ---------------------------------------------------------------- helpers

def image(name, px, colorspace="sRGB"):
    """A generated image holding `px` ((h, w, 3 or 4) values as stored)."""
    px = np.asarray(px, np.float32)
    h, w = px.shape[:2]
    img = bpy.data.images.new(name, w, h, alpha=True)
    img.colorspace_settings.name = colorspace
    rgba = np.ones((h, w, 4), np.float32)
    rgba[..., :px.shape[2]] = px
    img.pixels.foreach_set(rgba.ravel())
    img.update()
    return img


def solid(name, rgb, size=8):
    return image(name, np.broadcast_to(np.asarray(rgb, np.float32), (size, size, 3)))


def pixels(img):
    w, h = img.size
    px = np.empty(w * h * 4, np.float32)
    img.pixels.foreach_get(px)
    return px.reshape(h, w, 4)


def bsdf_of(mat):
    return next(n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")


def principled(name, base=(0.8, 0.8, 0.8), normal=None, alpha=1.0, repeat=None):
    """A Principled BSDF material: base an image or a colour, a normal map image (tangent space), alpha a value."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = bsdf_of(mat)
    if isinstance(base, bpy.types.Image):
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = base
        nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
        if repeat is not None:
            uvn = nt.nodes.new("ShaderNodeUVMap")
            mp = nt.nodes.new("ShaderNodeMapping")
            mp.inputs["Scale"].default_value = (repeat, repeat, 1.0)
            nt.links.new(uvn.outputs["UV"], mp.inputs["Vector"])
            nt.links.new(mp.outputs["Vector"], tex.inputs["Vector"])
    else:
        bsdf.inputs["Base Color"].default_value = (*base, 1.0)
    if normal is not None:
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = normal
        nm = nt.nodes.new("ShaderNodeNormalMap")
        nt.links.new(tex.outputs["Color"], nm.inputs["Color"])
        nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])
    bsdf.inputs["Alpha"].default_value = alpha
    return mat


def sheet(name, x0, y0, w, h, n, uv_of, mats=(), slot_of=None):
    """An n x n grid of quads from (x0, y0), w x h metres, UVs uv_of(x, y) per corner (x, y in 0..1 across the
    sheet), materials `mats`, face slot slot_of(i, j)."""
    verts = [(x0 + w * i / n, y0 + h * j / n, 0.0) for j in range(n + 1) for i in range(n + 1)]
    faces = [(j * (n + 1) + i, j * (n + 1) + i + 1, (j + 1) * (n + 1) + i + 1, (j + 1) * (n + 1) + i)
             for j in range(n) for i in range(n)]
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, [], faces)
    uv = me.uv_layers.new(name="UVMap")
    for f, poly in enumerate(me.polygons):
        for li, vi in zip(poly.loop_indices, poly.vertices):
            i, j = vi % (n + 1), vi // (n + 1)
            uv.data[li].uv = uv_of(i / n, j / n, f)
    for m in mats:
        me.materials.append(m)
    if slot_of is not None:
        for f, poly in enumerate(me.polygons):
            poly.material_index = slot_of(f % n, f // n)
    obj = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def select(objs):
    for o in bpy.context.view_layer.objects:
        o.select_set(o in objs)
    bpy.context.view_layer.objects.active = objs[-1] if objs else None


def op(fn, objs, **kw):
    """Run an operator on `objs` selected (the last one active)."""
    act = objs[-1] if objs else None
    select(objs)
    with bpy.context.temp_override(selected_objects=list(objs), selected_editable_objects=list(objs),
                                   active_object=act, object=act):
        return fn(**kw)


def atlas_tris(obj):
    """(T, 3, 2) a garment's triangles in its atlas UV map."""
    me = obj.data
    me.calc_loop_triangles()
    loops = np.array([lt.loops[:] for lt in me.loop_triangles])
    uv = np.array([d.uv[:] for d in me.uv_layers[GA.UV_NAME].data])
    return uv[loops]


def texels(obj, size):
    """The atlas texels a garment's triangles hold, as a set of flat indices."""
    owner = A.rasterize(atlas_tris(obj), size)
    return set(np.flatnonzero(owner.ravel() >= 0).tolist())


def state(objs):
    """What a refusal must leave as it was: each mesh's slots, materials, face slots and UV maps, and the file's
    materials and images."""
    out = {"materials": sorted(m.name for m in bpy.data.materials), "images": sorted(i.name for i in bpy.data.images)}
    for o in objs:
        me = o.data
        out[o.name] = ([(s.link, s.material.name if s.material else None) for s in o.material_slots],
                       [p.material_index for p in me.polygons], [l.name for l in me.uv_layers],
                       me.uv_layers.active.name, GA.PROP in o)
    return out


def refused(objs, label, want, **kw):
    """pack() refuses with a message holding `want`, changing nothing."""
    before = state(objs)
    try:
        GA.pack(bpy.context, objs, **kw)
        check(f"refused: {label}", False, "it packed")
    except GA.Refused as e:
        check(f"refused: {label}", want in str(e), str(e))
    check(f"... {label}: nothing changed", state(objs) == before)


def full(u, v, f):
    return (u, v)


reset_scene()
mfb.register()
bpy.context.scene.render.engine = "CYCLES"

# ---------------------------------------------------------------- red and blue, both filling 0-1
red, blue = solid("Red", (1, 0, 0)), solid("Blue", (0, 0, 1))
a = sheet("Shirt", 0, 0, 1, 1, 4, full, [principled("ShirtMat", red)])
b = sheet("Trousers", 2, 0, 1, 2, 4, full, [principled("TrousersMat", blue)])
done = op(bpy.ops.mfb.garment_atlas, [a, b], size="512", normal=False, roughness=True, margin=4)
check("Garment Atlas on two garments", done == {"FINISHED"})
mat = a.material_slots[0].material if a.material_slots else None
check("both have one slot, the atlas material", len(a.material_slots) == len(b.material_slots) == 1
      and mat is not None and b.material_slots[0].material == mat and mat.name.startswith(GA.MATERIAL))
check("each mesh got the atlas UV map last, active and rendered",
      all([l.name for l in o.data.uv_layers] == ["UVMap", GA.UV_NAME] and o.data.uv_layers.active.name == GA.UV_NAME
          and o.data.uv_layers[GA.UV_NAME].active_render for o in (a, b)))
base = next(n.image for n in mat.node_tree.nodes if n.type == "TEX_IMAGE" and n.image.name.endswith("basecolor"))
rough = next((n.image for n in mat.node_tree.nodes if n.type == "TEX_IMAGE" and n.image.name.endswith("roughness")),
             None)
check("the atlas has a base colour (sRGB) and a roughness (Non-Color) image, 512 px",
      base.size[:] == (512, 512) and base.colorspace_settings.name == "sRGB" and rough is not None
      and rough.colorspace_settings.name == "Non-Color")
px = pixels(base).reshape(-1, 4)
ta, tb = texels(a, 512), texels(b, 512)
check("no texel is held by both garments", ta and tb and not (ta & tb), len(ta & tb))
ia, ib = np.array(sorted(ta)), np.array(sorted(tb))
check("the shirt's texels are red", np.allclose(px[ia, :3], [1, 0, 0], atol=2e-3), px[ia, :3].mean(0))
check("the trousers' texels are blue", np.allclose(px[ib, :3], [0, 0, 1], atol=2e-3), px[ib, :3].mean(0))
dens = [math.sqrt(A.uv_areas(atlas_tris(o)).sum() / A.surface_areas(
    np.array([[o.data.vertices[i].co[:] for i in lt.vertices] for lt in o.data.loop_triangles])).sum())
    for o in (a, b)]
check("the same texels per metre on both (the trousers are twice the area)", abs(dens[0] / dens[1] - 1) < 1e-6, dens)
check("the roughness image holds Principled's 0.5", np.allclose(pixels(rough).reshape(-1, 4)[ia, 0], 0.5, atol=3e-3))
old_mats = [m for m in bpy.data.materials if m.name in ("ShirtMat", "TrousersMat")]
check("the old materials are kept, held by the record", len(old_mats) == 2 and all(m.users >= 1 for m in old_mats))

# ---------------------------------------------------------------- export: the atlas is the first UV map in the FBX
arm_data = bpy.data.armatures.new("Rig")
arm = bpy.data.objects.new("Rig", arm_data)
bpy.context.scene.collection.objects.link(arm)
select([arm])
op(bpy.ops.object.mode_set, [arm], mode="EDIT")
bone = arm_data.edit_bones.new("root")
bone.head, bone.tail = (0, 0, 0), (0, 0, 1)
op(bpy.ops.object.mode_set, [arm], mode="OBJECT")
vg = a.vertex_groups.new(name="root")
vg.add(list(range(len(a.data.vertices))), 1.0, "REPLACE")
a.modifiers.new("Armature", "ARMATURE").object = arm
atlas_uv = np.array([d.uv[:] for d in a.data.uv_layers[GA.UV_NAME].data])
fbx = OUT / "atlas.fbx"
export_ue.export_character_fbx(fbx, arm, [a])
check("the scene's mesh keeps its UV maps in their order", [l.name for l in a.data.uv_layers] == ["UVMap", GA.UV_NAME])
before = set(bpy.data.objects)
bpy.ops.import_scene.fbx(filepath=str(fbx))
back = [o for o in bpy.data.objects if o not in before and o.type == "MESH"]
first = back[0].data.uv_layers[0] if back and len(back[0].data.uv_layers) else None
check("the FBX, read back: the atlas is its first UV map", first is not None and first.name == GA.UV_NAME,
      [l.name for l in back[0].data.uv_layers] if back else "no mesh")
if first is not None:
    got = np.array([d.uv[:] for d in first.data])
    check("... with the atlas UVs", len(got) == len(atlas_uv) and np.allclose(np.sort(got, 0), np.sort(atlas_uv, 0),
                                                                              atol=1e-5))
for o in [o for o in bpy.data.objects if o not in before]:
    bpy.data.objects.remove(o)

# ---------------------------------------------------------------- LODs of a packed garment
def lod_of(garment, atlas=True):
    """What Make Garment LODs leaves: a copy with the garment's UV maps and material, its record on it."""
    lod = bpy.data.objects.new(garment.name + "_LOD1", garment.data.copy())
    bpy.context.scene.collection.objects.link(lod)
    lod[GL.PROP_LOD] = {"source": garment, "lod": 1, "ratio": 0.5, **({"uv_atlas": GA.UV_NAME} if atlas else {})}
    return lod


def said(ob_op, objs, **kw) -> list:
    """What an operator reports, by its own report()."""
    heard = []
    me = SimpleNamespace(report=lambda level, text: heard.append(text), **kw)
    with bpy.context.temp_override(selected_objects=list(objs), active_object=objs[0]):
        ob_op.execute(me, bpy.context)
    return heard


layered = sheet("Layered", 0, 0, 1, 1, 2, full, [principled("LayeredCloth")])
early = lod_of(layered, atlas=False)
packing = dict(size="512", normal=False, roughness=False, metallic=False, opacity=False, margin=4, keep_stacked=False,
               directx=True)
heard = said(GA.MFB_OT_garment_atlas, [layered], **packing)
check("packing a garment that has LODs says to make them again", any(
    "Layered" in t and "Make Garment LODs again" in t for t in heard), heard)
bpy.data.objects.remove(early)
lod, plain = lod_of(layered), lod_of(layered, atlas=False)


def first_uv(obj):
    copy = obj.data.copy()
    GA.atlas_first(obj, copy)
    return copy.uv_layers[0].name


check("the atlas is first on the export's copy of a packed garment and of its LODs",
      [first_uv(o) for o in (layered, lod, plain)] == [GA.UV_NAME] * 3, [first_uv(o) for o in (layered, lod, plain)])
heard = said(GA.MFB_OT_garment_atlas_restore, [layered])
check("restoring it says the same", any("Make Garment LODs again" in t for t in heard), heard)
check("... and the LOD, still under the atlas material, has the atlas first yet", first_uv(lod) == GA.UV_NAME
      and first_uv(layered) == "UVMap", (first_uv(lod), first_uv(layered)))
for o in (lod, plain, layered):
    bpy.data.objects.remove(o)
alone = sheet("NoLods", 0, 0, 1, 1, 2, full, [principled("NoLodsCloth")])
check("without LODs, neither says so", not any("LOD" in t for t in said(GA.MFB_OT_garment_atlas, [alone], **packing)
                                               + said(GA.MFB_OT_garment_atlas_restore, [alone])))
bpy.data.objects.remove(alone)

# ---------------------------------------------------------------- restore
done = op(bpy.ops.mfb.garment_atlas_restore, [a, b])
check("Restore Materials", done == {"FINISHED"} and [s.material.name for s in a.material_slots] == ["ShirtMat"]
      and [s.material.name for s in b.material_slots] == ["TrousersMat"]
      and [l.name for l in a.data.uv_layers] == ["UVMap"] and GA.PROP not in a)

# ---------------------------------------------------------------- two slots of one mesh, both filling 0-1
reset_scene()
red, blue = solid("Red", (1, 0, 0)), solid("Blue", (0, 0, 1))
two = sheet("Dress", 0, 0, 2, 1, 4, full, [principled("Left", red), principled("Right", blue)],
            slot_of=lambda i, j: 0 if i < 2 else 1)
# give each half the whole 0-1 square: two islands lying over each other, one per slot (the UVs part at x = 1)
uvl = two.data.uv_layers[0]
for poly in two.data.polygons:
    for li, vi in zip(poly.loop_indices, poly.vertices):
        x = two.data.vertices[vi].co.x
        u = x if poly.material_index == 0 else x - 1.0
        uvl.data[li].uv = (u, uvl.data[li].uv[1])
two.data.calc_loop_triangles()
slot = np.array([two.data.polygons[lt.polygon_index].material_index for lt in two.data.loop_triangles])
r = GA.pack(bpy.context, [two], size=256, maps=("base",), margin=4)
check("two slots of one mesh: two islands", r.islands == 2, r.islands)
base = next(n.image for n in r.material.node_tree.nodes if n.type == "TEX_IMAGE")
tri = atlas_tris(two)
held = [set(np.flatnonzero(A.rasterize(tri[slot == s], 256).ravel() >= 0).tolist()) for s in (0, 1)]
px = pixels(base).reshape(-1, 4)
check("... no texel shared", not (held[0] & held[1]) and all(held))
check("... each keeps its colour", np.allclose(px[sorted(held[0]), :3], [1, 0, 0], atol=2e-3)
      and np.allclose(px[sorted(held[1]), :3], [0, 0, 1], atol=2e-3))

# ---------------------------------------------------------------- Keep Stacked Islands: a mirrored garment
reset_scene()
ramp = np.zeros((32, 32, 3), np.float32)
ramp[..., 0] = (np.arange(32) + 0.5)[None, :] / 32
ramp[..., 1] = (np.arange(32) + 0.5)[:, None] / 32
grad = image("Gradient", ramp, "Non-Color")
cape = []
for side, x0 in ((0, -1.0), (1, 0.0)):        # two halves, the right one's UVs mirrored onto the left one's
    cape.append(sheet(f"Cape{side}", x0, 0, 1, 1, 4, (lambda u, v, f: (u, v)) if side == 0 else
                      (lambda u, v, f: (1.0 - u, v)), [principled("CapeMat", grad)] if side == 0 else []))
cape[1].data.materials.append(cape[0].data.materials[0])
op(bpy.ops.object.join, [cape[1], cape[0]])
mirrored = cape[0]
src_uv = np.array([d.uv[:] for d in mirrored.data.uv_layers[0].data])
r = GA.pack(bpy.context, [mirrored], size=256, maps=("base",), margin=4, keep_stacked=True)
check("Keep Stacked Islands: the two halves are packed as one", r.islands == 1, r.islands)
new_uv = np.array([d.uv[:] for d in mirrored.data.uv_layers[GA.UV_NAME].data])
same = {}
for o_uv, n_uv in zip(map(tuple, src_uv.round(6)), map(tuple, new_uv.round(6))):
    same.setdefault(o_uv, set()).add(n_uv)
check("... the same old UV gets the same atlas UV on both halves", all(len(v) == 1 for v in same.values()))
base = next(n.image for n in r.material.node_tree.nodes if n.type == "TEX_IMAGE")
inner = (src_uv > 0.1).all(1) & (src_uv < 0.9).all(1)
want = A.sample(ramp, src_uv[inner])
got = A.sample(T.srgb_to_linear(pixels(base)[..., :3]), new_uv[inner])
check("... and looks the same as before (the gradient at each corner)", np.abs(got - want).max() < 0.02,
      float(np.abs(got - want).max()))
GA.restore(mirrored)
r = GA.pack(bpy.context, [mirrored], size=256, maps=("base",), margin=4, keep_stacked=False)
tri = atlas_tris(mirrored)
half = np.array([mirrored.data.vertices[lt.vertices[0]].co.x + mirrored.data.vertices[lt.vertices[1]].co.x
                 + mirrored.data.vertices[lt.vertices[2]].co.x > 0 for lt in mirrored.data.loop_triangles])
held = [set(np.flatnonzero(A.rasterize(tri[half == s], 256).ravel() >= 0).tolist()) for s in (0, 1)]
check("off: two islands, no texel shared", r.islands == 2 and not (held[0] & held[1]), r.islands)

# ---------------------------------------------------------------- a normal map on an island the packer turns 45 deg
reset_scene()
scene = bpy.context.scene
scene.render.engine = "CYCLES"
scene.cycles.samples = 1
scene.cycles.device = "CPU"
n_src = 128
u = (np.arange(n_src) + 0.5) / n_src
U, V = np.meshgrid(u, u)
k = 0.35                                                    # tilt: up to about 19 degrees
nx = -k * np.cos(2 * np.pi * U) * np.sin(2 * np.pi * V)
ny = -k * np.sin(2 * np.pi * U) * np.cos(2 * np.pi * V)
nvec = np.stack([nx, ny, np.ones_like(nx)], -1)
nvec /= np.linalg.norm(nvec, axis=-1, keepdims=True)
nmap = image("Bumps", nvec * 0.5 + 0.5, "Non-Color")
c45 = math.cos(math.radians(45)) * 0.6
s45 = math.sin(math.radians(45)) * 0.6
diamond = sheet("Panel", 0, 0, 1, 1, 8,
                lambda x, y, f: (0.5 + c45 * (x - 0.5) - s45 * (y - 0.5), 0.5 + s45 * (x - 0.5) + c45 * (y - 0.5)),
                [principled("PanelMat", (0.5, 0.5, 0.5), normal=nmap)])
old_tris = None


def bake_normals(obj, mat, size=256):
    """The object-space shading normals, baked by Cycles into the mesh's old UV map."""
    me = obj.data
    old = me.uv_layers["UVMap"]
    me.uv_layers.active = old
    old.active_render = True
    img = bpy.data.images.new("MFB Test Bake", size, size, float_buffer=True)
    node = mat.node_tree.nodes.new("ShaderNodeTexImage")
    node.image = img
    for n in mat.node_tree.nodes:
        n.select = n == node
    mat.node_tree.nodes.active = node
    op(bpy.ops.object.bake, [obj], type="NORMAL", normal_space="OBJECT", margin=0, use_clear=True,
       target="IMAGE_TEXTURES", use_selected_to_active=False)
    out = pixels(img)[..., :3] * 2 - 1
    mat.node_tree.nodes.remove(node)
    bpy.data.images.remove(img)
    return out


atlas_bakes, written = [], []
for dx in (False, True):
    r = GA.pack(bpy.context, [diamond], size=512, maps=("base", "normal"), margin=4, directx=dx)
    nimg = next(n.image for n in r.material.node_tree.nodes if n.type == "TEX_IMAGE" and n.image.name.endswith("normal"))
    written.append(pixels(nimg))
    if not dx:
        tri = atlas_tris(diamond)
        e = tri[0, 1] - tri[0, 0]
        mesh_e = np.array(diamond.data.vertices[diamond.data.loop_triangles[0].vertices[1]].co[:2]) \
            - np.array(diamond.data.vertices[diamond.data.loop_triangles[0].vertices[0]].co[:2])
        ang = math.degrees(math.atan2(e[1], e[0]) - math.atan2(mesh_e[1], mesh_e[0])) % 90
        check("the packer turned the diamond island upright (an edge at 0 or 90 degrees in the atlas)",
              min(ang, 90 - ang) < 1e-3, ang)
        per_m = A.texels_per_length(A.uv_areas(tri) * 512 ** 2, np.full(len(tri), 1.0 / len(tri)))
        check("... with more texels than its source (texels per metre)", per_m >= 128 * 0.6, (per_m, 128 * 0.6))
    atlas_bakes.append(bake_normals(diamond, r.material))
    GA.restore(diamond)
orig = bake_normals(diamond, diamond.material_slots[0].material)
uvs = np.array([d.uv[:] for d in diamond.data.uv_layers[0].data])
diamond.data.calc_loop_triangles()
old_tris = uvs[np.array([lt.loops[:] for lt in diamond.data.loop_triangles])]
mask = A.rasterize(old_tris, 256) >= 0
for _ in range(4):                                           # away from the borders
    mask[1:] &= mask[:-1].copy()
    mask[:-1] &= mask[1:].copy()
    mask[:, 1:] &= mask[:, :-1].copy()
    mask[:, :-1] &= mask[:, 1:].copy()


def angle(p, q):
    p = p / np.linalg.norm(p, axis=-1, keepdims=True)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    return np.degrees(np.arccos(np.clip((p * q).sum(-1), -1, 1)))


bumpy = angle(orig[mask], np.array([0.0, 0.0, 1.0]))
check("the source normal map tilts the shading (else this test proves nothing)", bumpy.max() > 10, bumpy.max())
for dx, baked in zip((False, True), atlas_bakes):
    d = angle(baked[mask], orig[mask])
    check(f"normal map {'green down (DirectX)' if dx else 'green up'}: shading normals within 1 degree of the "
          f"garment's own", mask.sum() > 1000 and d.max() < 1.0, f"max {d.max():.3f}, mean {d.mean():.4f} degrees, "
                                                                  f"{int(mask.sum())} texels")
g_up, g_down = written[0][..., 1], written[1][..., 1]
check("the DirectX image is the other one with green flipped", np.allclose(g_down, 1 - g_up, atol=2.5 / 255)
      and np.allclose(written[0][..., [0, 2]], written[1][..., [0, 2]], atol=1.5 / 255))

# ---------------------------------------------------------------- detail lost: a 1 m square, 1024 px repeated 10 times
reset_scene()
big = image("Fabric", np.random.default_rng(3).random((1024, 1024, 3)).astype(np.float32))
square = sheet("Tablecloth", 0, 0, 1, 1, 2, lambda x, y, f: (x, y), [principled("Cloth", big, repeat=10.0)])
r = GA.pack(bpy.context, [square], size=2048, maps=("base",), margin=8)
named = dict((n, (b_, a_)) for n, b_, a_ in r.detail)
check("detail lost: the square is named", "Tablecloth" in named, r.detail)
if "Tablecloth" in named:
    b_, a_ = named["Tablecloth"]
    check("... 10,240 texels per metre before, about 2048 after", abs(b_ - 10240) < 1 and 2030 < a_ <= 2048, (b_, a_))
    msg = " ".join(GA.warnings(r))
    check("... the report says so", "Tablecloth (2,040 texels per metre, instead of 10,240)" in msg, msg)

# ---------------------------------------------------------------- see-through garments
reset_scene()
red = solid("Red", (1, 0, 0))
solid_g = sheet("Coat", 0, 0, 1, 1, 2, full, [principled("CoatMat", red)])
veil = sheet("Veil", 2, 0, 1, 1, 2, full, [principled("VeilMat", (0, 1, 0), alpha=0.5)])
r = GA.pack(bpy.context, [solid_g, veil], size=256, maps=("base",), margin=4)
check("see-through: left out and named without Opacity", r.left_out == ["Veil"] and r.garments == [solid_g]
      and GA.PROP not in veil and "Veil" in " ".join(GA.warnings(r)), r.left_out)
GA.restore(solid_g)
r = GA.pack(bpy.context, [solid_g, veil], size=256, maps=("base", "opacity"), margin=4)
op_img = next(n.image for n in r.material.node_tree.nodes
              if n.type == "TEX_IMAGE" and n.image.name.endswith("opacity"))
tv = texels(veil, 256)
check("with Opacity: packed, its opacity 0.5 in the atlas", veil in r.garments and
      np.allclose(pixels(op_img).reshape(-1, 4)[sorted(tv), 0], 0.5, atol=3e-3))
check("... and the atlas material reads it", bsdf_of(r.material).inputs["Alpha"].is_linked)

# ---------------------------------------------------------------- refusals change nothing
reset_scene()
red = solid("Red", (1, 0, 0))
ok = sheet("Jacket", 0, 0, 1, 1, 2, full, [principled("JacketMat", red)])
mix = bpy.data.materials.new("Layered")
mix.use_nodes = True
nt = mix.node_tree
for n in list(nt.nodes):
    if n.type != "OUTPUT_MATERIAL":
        nt.nodes.remove(n)
shader = nt.nodes.new("ShaderNodeMixShader")
nt.links.new(shader.outputs[0], next(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL").inputs["Surface"])
bad = sheet("Scarf", 2, 0, 1, 1, 2, full, [mix])
refused([ok, bad], "a material that isn't one Principled BSDF", "Layered")
noise = principled("Noisy")
tex = noise.node_tree.nodes.new("ShaderNodeTexNoise")
noise.node_tree.links.new(tex.outputs["Color"], bsdf_of(noise).inputs["Base Color"])
bad.data.materials[0] = noise
refused([ok, bad], "a Noise Texture for the base colour, named", tex.name)
bad.data.materials[0] = principled("Plain")
bad.modifiers.new("Subdivision", "SUBSURF")
refused([ok, bad], "a Subdivision modifier", "Subdivision")
bad.modifiers.clear()
twin = bpy.data.objects.new("Twin", bad.data)
bpy.context.scene.collection.objects.link(twin)
refused([ok, bad], "a shared mesh", "shares its mesh")
bpy.data.objects.remove(twin)
bad[PROP_ROLE] = "body"
refused([ok, bad], "a character's mesh", "mesh of a character")
del bad[PROP_ROLE]
calls = []
real_save = GA._save


def failing_save(img, blend=None):
    calls.append(img.name)
    if len(calls) == 2:
        raise OSError("disk full")
    return real_save(img, blend)


GA._save = failing_save
try:
    refused([ok, bad], "an atlas image that can't be saved, the second of three", "disk full",
            maps=("base", "normal", "roughness"), size=256)
finally:
    GA._save = real_save
check("... the first image, saved, was removed too", len(calls) == 2 and not any(
    i.name.startswith(GA.MATERIAL) for i in bpy.data.images), calls)
r = GA.pack(bpy.context, [ok, bad], size=256, maps=("base",), margin=4)
refused([ok], "a garment packed already", "packed already")
check("Restore Materials on the packed garment", op(bpy.ops.mfb.garment_atlas_restore, [ok]) == {"FINISHED"}
      and GA.PROP not in ok)
try:
    op(bpy.ops.mfb.garment_atlas_restore, [])
    check("Restore with nothing selected is refused", False)
except RuntimeError as e:
    check("Restore with nothing selected is refused", "Select garments packed" in str(e), str(e))

# ---------------------------------------------------------------- restore after saving and reopening
reset_scene()
mats = [principled(n, c) for n, c in (("Only", (1, 0, 0)), ("Lining", (0, 1, 0)), ("Pocket", (0, 0, 1)),
                                      ("ObjectOwn", (1, 1, 0)))]
coat = sheet("Overcoat", 0, 0, 1, 1, 3, full, mats[:3], slot_of=lambda i, j: (i + j) % 3)
coat.data.uv_layers.new(name="Second")
coat.data.uv_layers.active = coat.data.uv_layers["Second"]
coat.data.uv_layers["UVMap"].active_render = True
coat.material_slots[1].link = "OBJECT"
coat.material_slots[1].material = mats[3]
want = state([coat])["Overcoat"]
faces = [p.material_index for p in coat.data.polygons]
done = op(bpy.ops.mfb.garment_atlas, [coat], size="512", normal=False, roughness=False, margin=4)
check("packed: three slots (one the object's own) into one", done == {"FINISHED"} and len(coat.material_slots) == 1
      and coat.material_slots[0].link == "DATA")
check("'Only' has no user but the record, and is kept", mats[0].users == 1 and not any(
    s.material == mats[0] for o in bpy.data.objects for s in o.material_slots))
blend = OUT / "atlas_restore.blend"
bpy.ops.wm.save_as_mainfile(filepath=str(blend))
bpy.ops.wm.open_mainfile(filepath=str(blend))
coat = bpy.data.objects["Overcoat"]
check("reopened: the old materials are still in the file", all(n in bpy.data.materials for n in
                                                              ("Only", "Lining", "Pocket", "ObjectOwn")))
done = op(bpy.ops.mfb.garment_atlas_restore, [coat])
got = state([coat])["Overcoat"]
check("Restore Materials after reopening: the same slots, the object's own slot, each face's slot, the UV maps",
      done == {"FINISHED"} and got == want and [p.material_index for p in coat.data.polygons] == faces, (got, want))
check("... the render UV map is the old one", coat.data.uv_layers["UVMap"].active_render)

print(f"\n{'ALL PASS' if not FAILS else f'{FAILS} FAILED'}")
sys.stdout.flush()
import os  # noqa: E402
os._exit(1 if FAILS else 0)
