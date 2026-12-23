"""Headless test of the Wrinkle Map Baker (Expression Editor, Expression Poses tab).

blender -b --factory-startup --python tests/blender_wrinkle_baker_test.py -- <head.dna> <out_dir>

The head is assembled with stand-in textures: flat wrinkle normal maps, grey wrinkle colour maps, and masks that are
black but for jawOpen's (head_wm1_msk_03, red), which covers the left half of the UV square. jawOpen drives
head_wm1_normal and head_cm1_color through that region, so a bake of it may change those two textures in the left
half only. The sculpt is a ripple pressed into the copy along its normals.
"""
import json
import shutil
import sys
import traceback
from pathlib import Path

import bpy
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "addon"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _testutil import reset_scene  # noqa: E402
import mfb  # noqa: E402
from mfb.blender import expression_ui as XU, meshio as MIO, wrinkle_baker as WB  # noqa: E402
from mfb.blender.assemble import AssembleOptions, assemble  # noqa: E402

head_path, out = sys.argv[sys.argv.index("--") + 1:][:2]
out = Path(out)
shutil.rmtree(out, ignore_errors=True)
out.mkdir(parents=True)
N = 256
GREY = 0.5

tex = out / "stand_in_textures"
tex.mkdir()


def save_png(name, px):
    img = bpy.data.images.new(name, N, N, alpha=True)
    img.pixels.foreach_set(np.asarray(px, np.float32).ravel())
    img.filepath_raw = str(tex / f"{name}.png")
    img.file_format = "PNG"
    img.save()
    bpy.data.images.remove(img)


def solid(rgba):
    return np.broadcast_to(np.float32(rgba), (N, N, 4))


for name, rgba in (("head_color", (0.62, 0.45, 0.38, 1)), ("head_normal", (0.5, 0.5, 1, 1))):
    save_png(name, solid(rgba))
for n in (1, 2, 3):
    save_png(f"head_cm{n}_color", solid((GREY, GREY, GREY, 1)))
    save_png(f"head_wm{n}_normal", solid((0.5, 0.5, 1, 1)))
masks = {m for m, _ in json.loads((ROOT / "addon/mfb/data/wrinkle_masks.json").read_text()).values()}
for m in masks:
    px = np.zeros((N, N, 4), np.float32)
    px[..., 3] = 1.0
    if m == "head_wm1_msk_03":
        px[:, :N // 2, 0] = 1.0
    save_png(m, px)

reset_scene()
bpy.ops.wm.save_as_mainfile(filepath=str(out / "wrinkle_test.blend"))
mfb.register()
res = assemble(AssembleOptions(head_dna=head_path, textures=str(tex), name="W"))
arm = res["armatures"]["head"]
arm_name = arm.name
st = bpy.context.scene.mfb_expr
wst = bpy.context.scene.mfb_wrinkles
ctx = bpy.context
results = []


def check(label, cond, detail=""):
    results.append(bool(cond))
    text = str(detail)
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{' - ' + text if text else ''}")


def run(op, **kw):
    try:
        return op(**kw)
    except RuntimeError as exc:                     # an operator's ERROR report raises in background mode
        return str(exc)


def pick(name):
    st.expr_index = [e.name for e in st.expressions].index(name)


def pixels(img):
    w, h = img.size
    px = np.empty(w * h * 4, np.float32)
    img.pixels.foreach_get(px)
    return px.reshape(h, w, 4)


try:
    st.armature = arm
    st.mode = "EXPRESSION"
    bpy.ops.mfb.expr_refresh()
    head = XU._head_mesh(arm)
    mat = head.active_material
    layers = WB.layer_nodes(mat)
    check("the head material's wrinkle textures are found by their nodes",
          {"head_wm1_normal", "head_cm1_color", "head_wm3_normal"} <= set(layers), sorted(layers))
    original = {t: n.image for t, n in layers.items()}
    before = {t: pixels(img).copy() for t, img in original.items()}
    check("the Wrinkle Maps panel shows in Expression Poses", WB.MFB_PT_wrinkle_baker.poll(ctx))

    # --- refusals
    plain = bpy.data.materials.new("plain")
    head.data.materials[0] = plain
    pick("jawOpen")
    r = run(bpy.ops.mfb.wrinkle_sculpt)
    check("Sculpt Wrinkles refuses a head without wrinkle textures", "no wrinkle textures" in str(r), r)
    head.data.materials[0] = mat
    quiet = None
    for name in ("tongueOut", "tongueUp", "jawFwd", "jawLeft", "eyeLookDownL", "mouthPress_L"):
        if name in [e.name for e in st.expressions]:
            pick(name)
            bpy.ops.mfb.expr_preview()
            if max((v for k, v in head.items() if k.startswith("wm_")), default=0.0) < 0.05:
                quiet = name
                break
    check("an expression that drives no wrinkle map is found", quiet is not None)
    if quiet:
        pick(quiet)
        r = run(bpy.ops.mfb.wrinkle_sculpt)
        check(f"Sculpt Wrinkles refuses an expression that drives no wrinkle map ({quiet})", "drives no" in str(r), r)
    check("nothing made by a refusal", not [o for o in bpy.data.objects if o.name.startswith(WB.PREFIX)])

    # --- sculpt
    pick("jawOpen")
    wst.levels = 1
    r = run(bpy.ops.mfb.wrinkle_sculpt)
    obj = ctx.active_object
    check("Sculpt Wrinkles makes the copy to sculpt, active and selected",
          r == {"FINISHED"} and obj is not None and obj.name == "WRINKLES_jawOpen" and obj.select_get(), r)
    rec = obj[WB.PROP_SCULPT]
    check("it records the wrinkle maps jawOpen drives",
          "head_wm1_normal.head_wm1_jawOpen" in rec["maps"] and "head_cm1_color.head_wm1_jawOpen" in rec["maps"],
          list(rec["maps"]))
    check("the copy is the head subdivided once (four times the faces)",
          len(obj.data.polygons) == 4 * len(head.data.polygons) and len(obj.data.uv_layers) == len(head.data.uv_layers))
    hco = XU._world(head, XU._evaluated_coords(ctx, head))
    posed = np.asarray(obj[WB.PROP_POSED], np.float64).reshape(-1, 3)
    check("the copy is in the pose: the jaw open, the head's points as the face shows them",
          np.abs(posed - hco).max() < 1e-5 and np.abs(posed - XU._world(head, XU._basis_coords(head))).max() > 1e-3)
    check("the head is hidden while the copy lies on it", head.hide_get())

    # --- bake with nothing sculpted: the textures barely move
    wst.size = "1024"
    r = run(bpy.ops.mfb.wrinkle_bake)
    check("Bake finishes", r == {"FINISHED"}, r)
    new = layers["head_wm1_normal"].image
    check("the material shows a new image for the normal wrinkle map, remembering the first",
          new is not original["head_wm1_normal"] and layers["head_wm1_normal"][WB.PROP_ORIGINAL] == original[
              "head_wm1_normal"].name)
    check("Darken Colour off: the colour wrinkle map is left alone", layers["head_cm1_color"].image is original["head_cm1_color"])
    diff = np.abs(pixels(new)[..., :3] - before["head_wm1_normal"][..., :3])
    check("nothing sculpted: the normal map barely changes", np.percentile(diff, 99.5) < 3 / 255,
          f"99.5th percentile {np.percentile(diff, 99.5) * 255:.1f}/255, max {diff.max() * 255:.0f}/255")
    check("the head shows again after the bake", not head.hide_get())
    check("the baked texture is saved next to the .blend", bool(new.filepath) and
          Path(bpy.path.abspath(new.filepath)).exists(), new.filepath)
    check("no temporary objects, meshes or materials left",
          not [d.name for d in (*bpy.data.objects, *bpy.data.meshes, *bpy.data.materials) if "(temporary)" in d.name])

    r = run(bpy.ops.mfb.wrinkle_restore)
    check("Restore Wrinkle Maps puts the first images back",
          r == {"FINISHED"} and layers["head_wm1_normal"].image is original["head_wm1_normal"]
          and WB.PROP_ORIGINAL not in layers["head_wm1_normal"], r)

    # --- a ripple pressed into the copy
    me = obj.data
    co = MIO.positions(me, np.float64)
    nor = MIO.vertex_normals(me, np.float64)
    co_world = co @ np.array(obj.matrix_world.to_3x3()).T
    height = co_world[:, 2]
    unit = float(np.ptp(hco[:, 2]))                 # the head's height, in scene units
    ripple = 0.004 * unit * np.sin(2 * np.pi * height / (0.03 * unit))
    MIO.set_positions(me, co + nor * ripple[:, None])
    me.update()
    wst.colour = True
    wst.green = "OPENGL"
    r = run(bpy.ops.mfb.wrinkle_bake)
    check("Bake of the ripple finishes", r == {"FINISHED"}, r)
    gl = pixels(layers["head_wm1_normal"].image)[..., :3]
    d = np.abs(gl - before["head_wm1_normal"][..., :3]).max(axis=2)
    check("outside jawOpen's mask (the right half) the normal map is exactly as it was",
          np.array_equal(gl[:, N // 2:], before["head_wm1_normal"][:, N // 2:, :3]))
    moved = float((d[:, :N // 2] > 6 / 255).mean())
    check("inside it, the ripple is in the normal map", moved > 0.05, f"{moved:.1%} of the left half moved")
    others = [t for t in ("head_wm2_normal", "head_wm3_normal", "head_cm2_color") if layers[t].image is not original[t]]
    check("textures jawOpen doesn't drive are left alone", not others, others)
    col = pixels(layers["head_cm1_color"].image)[..., :3]
    before_col = before["head_cm1_color"][..., :3]
    check("Darken Colour: the colour map darkens in the creases, inside the mask only",
          np.array_equal(col[:, N // 2:], before_col[:, N // 2:]) and (col[:, :N // 2] < before_col[:, :N // 2]
                                                                       - 4 / 255).any()
          and not (col > before_col + 1 / 255).any())

    # --- the same bake over a 16-bit PNG of that colour map, which Blender reads as linear floats
    r = run(bpy.ops.mfb.wrinkle_restore)
    deep = bpy.data.images.new("deep", N, N, alpha=True, float_buffer=True)
    grey = GREY / 12.92 if GREY <= 0.04045 else ((GREY + 0.055) / 1.055) ** 2.4
    deep.pixels.foreach_set(solid((grey, grey, grey, 1)).ravel())
    settings = bpy.context.scene.render.image_settings
    bpy.context.scene.view_settings.view_transform = "Standard"
    settings.file_format, settings.color_mode, settings.color_depth = "PNG", "RGBA", "16"
    deep.save_render(str(tex / "deep.png"))
    bpy.data.images.remove(deep)
    layers["head_cm1_color"].image = bpy.data.images.load(str(tex / "deep.png"))
    is_deep = layers["head_cm1_color"].image.is_float
    r = run(bpy.ops.mfb.wrinkle_bake)
    from_deep = pixels(layers["head_cm1_color"].image)[..., :3]
    from_deep = np.where(from_deep <= 0.0031308, from_deep * 12.92, 1.055 * from_deep ** (1 / 2.4) - 0.055)
    check("the same colours from a 16-bit colour map, in 16 bits", is_deep and r == {"FINISHED"}
          and layers["head_cm1_color"].image.is_float
          and np.abs(from_deep - col).max() < 3 / 255, f"off by {np.abs(from_deep - col).max() * 255:.1f}/255")

    r = run(bpy.ops.mfb.wrinkle_restore)
    layers["head_cm1_color"].image = original["head_cm1_color"]
    wst.colour = False
    wst.green = "DIRECTX"
    r = run(bpy.ops.mfb.wrinkle_bake)
    dx = pixels(layers["head_wm1_normal"].image)[..., :3]
    sel = d > 6 / 255
    flip = np.corrcoef(gl[..., 1][sel] - 0.5, dx[..., 1][sel] - 0.5)[0, 1]
    same = np.abs(gl[..., 0][sel] - dx[..., 0][sel]).max()
    check("Unreal's green channel: the same detail with its green turned over",
          r == {"FINISHED"} and flip < -0.95 and same < 2 / 255, f"green correlation {flip:.3f}, red off {same * 255:.1f}")

    # --- whatever axes the scene's own bakes use
    bpy.context.scene.render.bake.normal_g = "NEG_Y"
    r = run(bpy.ops.mfb.wrinkle_bake)
    swizzled = pixels(layers["head_wm1_normal"].image)[..., :3]
    check("the scene's bake Swizzle on -Y: the same normal map, and the setting stays", r == {"FINISHED"}
          and np.abs(swizzled - dx).max() < 2 / 255 and bpy.context.scene.render.bake.normal_g == "NEG_Y",
          f"off by {np.abs(swizzled - dx).max() * 255:.0f}/255")
    bpy.context.scene.render.bake.normal_g = "POS_Y"

    # --- a later bake doesn't depend on the face's pose
    bpy.ops.mfb.expr_neutral()
    r = run(bpy.ops.mfb.wrinkle_bake)
    again = pixels(layers["head_wm1_normal"].image)[..., :3]
    check("baking again with the face at neutral gives the same map (the pose is the recorded one)",
          r == {"FINISHED"} and np.abs(again - dx).max() < 2 / 255, f"{np.abs(again - dx).max() * 255:.1f}/255")
    check("Restore keeps the very first image", run(bpy.ops.mfb.wrinkle_restore) == {"FINISHED"}
          and layers["head_wm1_normal"].image is original["head_wm1_normal"])

    # --- a head that changed under the sculpt
    obj[WB.PROP_POSED] = list(obj[WB.PROP_POSED])[:-3]
    r = run(bpy.ops.mfb.wrinkle_bake)
    check("Bake refuses when the head no longer matches the sculpt", "Sculpt Wrinkles again" in str(r), r)
    obj[WB.PROP_POSED] = posed.astype(np.float32).ravel().tolist()

    # --- saved and opened again: the first image is still there for Restore
    first = original["head_wm1_normal"].name
    check("bake again", run(bpy.ops.mfb.wrinkle_bake) == {"FINISHED"})
    bpy.ops.wm.save_mainfile()
    bpy.ops.wm.open_mainfile(filepath=str(out / "wrinkle_test.blend"))
    arm = bpy.data.objects[arm_name]
    mat = XU._head_mesh(arm).active_material
    node = WB.layer_nodes(mat)["head_wm1_normal"]
    baked_name = node.image.name
    restored = WB.restore(mat)
    check("after saving and opening the .blend, Restore still finds the first image",
          restored >= 1 and node.image.name == first and baked_name != first, f"{baked_name} -> {node.image.name}")
except Exception:
    traceback.print_exc()
    results.append(False)
print(f"RESULT {sum(results)}/{len(results)} passed")
sys.exit(0 if results and all(results) else 1)
