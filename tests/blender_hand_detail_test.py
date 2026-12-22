"""Headless test of the Hand Detail Baker (Body Shape > Hand Detail).

blender -b --factory-startup --python tests/blender_hand_detail_test.py -- <archetype folder with SKM_Body.dna> <out>

The archetype body is assembled with stand-in textures: a skin-tone base colour with a gradient, a flat normal map
(Unreal's green convention) and a three-channel cavity map. Sculpt Hands makes the copy; a ripple pressed into the left
hand along its normals is the sculpt; a red patch on the left hand's colour attribute is the paint. Texels outside
the hands' UV islands (and the bake's border of PAD texels) must stay bit for bit.
"""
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
from mfb.blender import hand_detail as HDB, meshio as MIO, penetration  # noqa: E402
from mfb.blender.assemble import AssembleOptions, assemble  # noqa: E402
from mfb.core import hand_detail as HD  # noqa: E402

folder, out = sys.argv[sys.argv.index("--") + 1:][:2]
out = Path(out)
shutil.rmtree(out, ignore_errors=True)
out.mkdir(parents=True)
N = 512
tex = out / "maps"
tex.mkdir()
results = []


def check(label, cond, detail=""):
    results.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{' - ' + str(detail) if str(detail) != '' else ''}")


def run(op, **kw):
    """(result, message): an operator that reports an error raises in background mode."""
    try:
        return op(**kw), ""
    except RuntimeError as exc:
        return {"CANCELLED"}, str(exc)


def save_png(name, px):
    img = bpy.data.images.new(name, N, N, alpha=True)
    img.pixels.foreach_set(np.asarray(px, np.float32).ravel())
    img.filepath_raw = str(tex / f"{name}.png")
    img.file_format = "PNG"
    img.save()
    bpy.data.images.remove(img)


def pixels(img):
    w, h = img.size
    px = np.empty(w * h * 4, np.float32)
    img.pixels.foreach_get(px)
    return px.reshape(h, w, 4)


def temporary():
    return [d.name for coll in (bpy.data.objects, bpy.data.meshes, bpy.data.materials, bpy.data.images)
            for d in coll if "(temporary)" in d.name]


yy, xx = np.mgrid[0:N, 0:N] / N
colour = np.ones((N, N, 4), np.float32)
colour[..., 0], colour[..., 1], colour[..., 2] = 0.6 + 0.1 * xx, 0.42 + 0.05 * yy, 0.35
save_png("body_color", colour)
save_png("body_normal", np.broadcast_to(np.float32([0.5, 0.5, 1.0, 1.0]), (N, N, 4)))
save_png("body_cavity", np.broadcast_to(np.float32([0.2, 0.3, 0.6, 1.0]), (N, N, 4)))

reset_scene()
bpy.ops.wm.save_as_mainfile(filepath=str(out / "hands.blend"))
mfb.register()
ctx = bpy.context
try:
    res = assemble(AssembleOptions(body_dna=str(Path(folder) / "SKM_Body.dna"), textures=str(tex), name="HD",
                                   lights=False))
    arm = res["armatures"].get("body") or next(iter(res["armatures"].values()))
    body, why = penetration._lod0([arm], "body")
    mat = body.active_material
    st = ctx.scene.mfb_hands
    ctx.scene.mfb_body.armature = arm
    nodes = HDB.texture_nodes(mat)
    check("the body material's normal, cavity and base colour textures are found by their wiring",
          set(nodes) == {"normal", "cavity", "colour"}
          and nodes["cavity"].image.name.lower().startswith("body_cavity"), {k: n.image.name for k, n in nodes.items()})
    original = {k: n.image for k, n in nodes.items()}
    before = {k: pixels(img).copy() for k, img in original.items()}
    check("the Hand Detail panel is under Body Shape and shows for the character",
          HDB.MFB_PT_hand_detail.bl_parent_id == "MFB_PT_body" and HDB.MFB_PT_hand_detail.poll(ctx))

    # --- refusals change nothing
    plain = bpy.data.materials.new("plain")
    body.data.materials[0] = plain
    r, msg = run(bpy.ops.mfb.hands_sculpt)
    check("Sculpt Hands refuses a body material without a normal map", r == {"CANCELLED"} and "normal map" in msg,
          msg.strip())
    body.data.materials[0] = mat
    check("nothing made by a refusal", not [o for o in bpy.data.objects if o.name.startswith(HDB.PREFIX)]
          and not body.hide_get())

    # --- the hands' faces, from the skin weights (the archetype's)
    names = [b.name for b in arm.data.bones]
    weights = HDB._weights(body, HD.hand_joints(names))
    hw = HD.hand_weight(weights, len(body.data.vertices))
    faces = [p.vertices[:] for p in body.data.polygons]
    keep = HD.region_faces(faces, hw)
    check("the hands are a part of the body: thousands of faces, not all",
          2000 < len(keep) < len(faces) // 2, f"{len(keep)} of {len(faces)}")

    # --- Sculpt Hands
    st.levels, st.hands = 1, "BOTH"
    r, msg = run(bpy.ops.mfb.hands_sculpt)
    obj = ctx.active_object
    check("Sculpt Hands makes HANDS_<character>, active and selected",
          r == {"FINISHED"} and obj is not None and obj.name == f"HANDS_{arm.name}" and obj.select_get(),
          msg or (obj.name if obj else None))
    rec = obj[HDB.PROP_SCULPT]
    check("the copy is the hands' faces subdivided once (four times the faces), with the body's UV maps",
          len(obj.data.polygons) == 4 * len(keep) and list(rec["faces"]) == keep.tolist()
          and [u.name for u in obj.data.uv_layers] == [u.name for u in body.data.uv_layers],
          (len(obj.data.polygons), len(keep)))
    mw = np.array(body.matrix_world)
    world = MIO.basis_positions(body.data, np.float64) @ mw[:3, :3].T + mw[:3, 3]
    rest = np.asarray(obj[HDB.PROP_REST], np.float64).reshape(-1, 3)
    check("it lies on the body at rest, in world space",
          np.abs(rest - world[np.asarray(rec["vertices"])]).max() < 1e-6)
    check("the reach is a few millimetres (2% of a hand)", 0.002 < rec["reach"] < 0.008, rec["reach"])
    paint = obj.data.color_attributes.get(HDB.PAINT)
    check("it has an empty colour attribute to paint on, the active one",
          paint is not None and obj.data.color_attributes.active_color_name == HDB.PAINT
          and float(MIO.colours(paint).max()) == 0.0)
    check("its material shows the body's base colour", obj.active_material.name.startswith(HDB.PREVIEW) and any(
        n.type == "TEX_IMAGE" and n.image == original["colour"] for n in obj.active_material.node_tree.nodes))
    check("the body is hidden while the copy lies on it", body.hide_get())

    # --- a bake with nothing sculpted changes nothing
    st.size = "TEXTURE"
    r, msg = run(bpy.ops.mfb.hands_bake)
    check("Bake finishes", r == {"FINISHED"}, msg or st.status)
    nodes = HDB.texture_nodes(mat)
    flat_n = pixels(nodes["normal"].image)
    check("nothing sculpted: the normal map is unchanged (0/255)",
          np.abs(flat_n - before["normal"]).max() < 0.5 / 255, np.abs(flat_n - before["normal"]).max() * 255)
    check("nothing sculpted: the cavity map is unchanged",
          np.abs(pixels(nodes["cavity"].image) - before["cavity"]).max() < 0.5 / 255)
    check("nothing painted: the base colour isn't baked", nodes["colour"].image == original["colour"])
    check("the body shows again, the copy is hidden", not body.hide_get() and obj.hide_get())
    check("no temporary data is left", not temporary(), temporary())

    # --- sculpt a ripple into the left hand (+X)
    r, msg = run(bpy.ops.mfb.hands_show)
    check("Sculpt More shows the copy and hides the body", r == {"FINISHED"} and not obj.hide_get()
          and body.hide_get() and ctx.active_object == obj, msg)
    me = obj.data
    co = MIO.positions(me, np.float64)
    nor = MIO.vertex_normals(me, np.float64)
    left = co[:, 0] > 0.0
    bump = np.where(left, 0.0006 * np.sin(co[:, 1] * 2 * np.pi / 0.006) * np.sin(co[:, 2] * 2 * np.pi / 0.006), 0.0)
    MIO.set_positions(me, co + nor * bump[:, None])
    me.update()
    r, msg = run(bpy.ops.mfb.hands_bake)
    check("Bake of the sculpt finishes", r == {"FINISHED"}, msg or st.status)
    print("   ", st.status)
    nodes = HDB.texture_nodes(mat)
    baked = {k: n.image for k, n in nodes.items()}
    new_n, new_c = pixels(baked["normal"]), pixels(baked["cavity"])
    check("the normal map node shows a new image, saved next to the .blend",
          baked["normal"] != original["normal"] and baked["normal"].name.startswith("body_normal_hands")
          and Path(bpy.path.abspath(baked["normal"].filepath)).parent == out / "textures"
          and Path(bpy.path.abspath(baked["normal"].filepath)).is_file(), baked["normal"].filepath)
    changed_n = np.abs(new_n - before["normal"]).max(axis=2) > 0.5 / 255
    check("the ripple is in the normal map", changed_n.sum() > 200, int(changed_n.sum()))
    changed_c = np.abs(new_c - before["cavity"]).max(axis=2) > 0.5 / 255
    check("its creases and ridges are in the cavity map (R and G), its B stays",
          changed_c.sum() > 50 and np.array_equal(new_c[..., 2], before["cavity"][..., 2]), int(changed_c.sum()))

    # where may a texel change: the left hand's faces in UV, and PAD + 1 texels round them
    uv = MIO.read(body.data.uv_layers.active.data, "uv", 2)
    starts = MIO.read(body.data.polygons, "loop_start", dtype=np.int64)
    totals = MIO.read(body.data.polygons, "loop_total", dtype=np.int64)
    allowed = np.zeros((N, N), bool)
    lw = HD.hand_weight({j: weights[j] for j in HD.hand_joints(list(weights), ("l",))}, len(body.data.vertices))
    for f in keep:
        if lw[list(faces[f])].max() <= 0.0:
            continue
        u = HD.first_tile(uv[starts[f]:starts[f] + totals[f]], [totals[f]])
        x0, y0 = np.floor(u.min(axis=0) * N).astype(int) - HDB.PAD - 1
        x1, y1 = np.ceil(u.max(axis=0) * N).astype(int) + HDB.PAD + 1
        allowed[max(y0, 0):min(y1, N), max(x0, 0):min(x1, N)] = True
    check("texels outside the left hand stay bit for bit (normal and cavity maps)",
          not (changed_n & ~allowed).any() and not (changed_c & ~allowed).any(),
          f"{int((changed_n & ~allowed).sum())} normal, {int((changed_c & ~allowed).sum())} cavity texels outside")
    check("the original images are kept (fake user) and unchanged",
          original["normal"].use_fake_user and np.array_equal(pixels(original["normal"]), before["normal"]))

    # --- baking the same copy again starts from the same image: the detail isn't added twice
    r, msg = run(bpy.ops.mfb.hands_bake)
    again = pixels(HDB.texture_nodes(mat)["normal"].image)
    check("baking again gives the same normal map, not the detail twice", r == {"FINISHED"}
          and np.abs(again - new_n).max() < 1.5 / 255, np.abs(again - new_n).max() * 255)

    # --- whatever axes the scene's own bakes use
    ctx.scene.render.bake.normal_g = "NEG_Y"
    r, msg = run(bpy.ops.mfb.hands_bake)
    swizzled = pixels(HDB.texture_nodes(mat)["normal"].image)
    check("the scene's bake Swizzle on -Y: the same normal map, and the setting stays", r == {"FINISHED"}
          and np.abs(swizzled - new_n).max() < 1.5 / 255 and ctx.scene.render.bake.normal_g == "NEG_Y",
          f"off by {np.abs(swizzled - new_n).max() * 255:.0f}/255")
    ctx.scene.render.bake.normal_g = "POS_Y"

    # --- paint the left hand's back red
    attr = obj.data.color_attributes[HDB.PAINT]
    rgba = np.zeros((len(obj.data.vertices), 4), np.float32)
    rgba[left] = (0.6, 0.0, 0.0, 1.0)
    MIO.set_colours(attr, rgba)
    r, msg = run(bpy.ops.mfb.hands_bake)
    check("Bake with paint finishes", r == {"FINISHED"}, msg or st.status)
    painted = HDB.texture_nodes(mat)["colour"].image
    new_col = pixels(painted)
    changed_col = np.abs(new_col - before["colour"]).max(axis=2) > 0.5 / 255
    check("the base colour node shows a new image with the paint", painted != original["colour"]
          and changed_col.sum() > 200, int(changed_col.sum()))
    red = new_col[changed_col & allowed]
    check("the painted texels are red", red.size and float(np.median(red[:, 0])) > 0.7
          and float(np.median(red[:, 1])) < 0.1, red[:3] if red.size else None)
    check("texels outside the left hand keep their colour bit for bit", not (changed_col & ~allowed).any(),
          int((changed_col & ~allowed).sum()))

    # --- the paint wiped: baking again takes it out of the base colour
    MIO.set_colours(attr, np.zeros_like(rgba))
    r, msg = run(bpy.ops.mfb.hands_bake)
    wiped = pixels(HDB.texture_nodes(mat)["colour"].image)
    check("paint wiped and baked again: the base colour is back as it was", r == {"FINISHED"}
          and np.abs(wiped - before["colour"]).max() < 0.5 / 255, np.abs(wiped - before["colour"]).max() * 255)
    MIO.set_colours(attr, rgba)
    run(bpy.ops.mfb.hands_bake)

    # --- a bake refused when the body's topology changed
    r0 = dict(obj[HDB.PROP_SCULPT])
    obj[HDB.PROP_SCULPT]["body_vertices"] = r0["body_vertices"] + 1
    shown = {k: n.image for k, n in HDB.texture_nodes(mat).items()}
    r, msg = run(bpy.ops.mfb.hands_bake)
    check("Bake refuses when the body's vertices changed, and changes nothing", r == {"CANCELLED"}
          and "Sculpt Hands again" in msg and {k: n.image for k, n in HDB.texture_nodes(mat).items()} == shown,
          msg.strip())
    obj[HDB.PROP_SCULPT]["body_vertices"] = r0["body_vertices"]
    check("no temporary data is left", not temporary(), temporary())

    # --- Restore, after saving and opening the file again
    arm_name = arm.name
    bpy.ops.wm.save_mainfile()
    bpy.ops.wm.open_mainfile(filepath=str(out / "hands.blend"))
    ctx = bpy.context
    arm = bpy.data.objects[arm_name]
    body = penetration._lod0([arm], "body")[0]
    mat = body.active_material
    ctx.scene.mfb_body.armature = arm
    check("Restore is offered after reopening", HDB.MFB_OT_hands_restore.poll(ctx))
    r, msg = run(bpy.ops.mfb.hands_restore)
    nodes = HDB.texture_nodes(mat)
    check("Restore puts the original textures back", r == {"FINISHED"} and all(
        nodes[k].image.name == original_name for k, original_name in
        (("normal", "body_normal.png"), ("cavity", "body_cavity.png"), ("colour", "body_color.png"))),
        {k: n.image.name for k, n in nodes.items()})
    check("their pixels are the originals", np.array_equal(pixels(nodes["normal"].image), before["normal"])
          and np.array_equal(pixels(nodes["colour"].image), before["colour"]))
    check("Restore isn't offered once done", not HDB.MFB_OT_hands_restore.poll(ctx))

    # --- one hand
    ctx.scene.mfb_hands.hands = "LEFT"
    for o in ctx.view_layer.objects:
        o.select_set(o == arm)
    ctx.view_layer.objects.active = arm
    r, msg = run(bpy.ops.mfb.hands_sculpt)
    one = ctx.active_object
    check("Left only: a copy of about half the faces",
          r == {"FINISHED"} and 0.4 * len(keep) < len(one[HDB.PROP_SCULPT]["faces"]) < 0.6 * len(keep),
          (len(one[HDB.PROP_SCULPT]["faces"]), len(keep)))
    check("its points are all on the character's left (+X)",
          float(np.asarray(one[HDB.PROP_REST]).reshape(-1, 3)[:, 0].min()) > 0.0)
except Exception:
    traceback.print_exc()
    results.append(False)
finally:
    try:
        mfb.unregister()
    except Exception:
        traceback.print_exc()
        results.append(False)

print(f"{sum(results)} passed, {len(results) - sum(results)} failed")
sys.exit(0 if results and all(results) else 1)
