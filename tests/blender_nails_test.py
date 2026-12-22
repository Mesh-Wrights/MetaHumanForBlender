"""Headless test of Nails and Palms (Character Assembler):
blender -b --factory-startup --python tests/blender_nails_test.py -- <archetype folder with SKM_Body.dna> <out>

Assembles the archetype body with a made-up base colour texture, paints the nails and palms, checks the material,
the saved images, a second Apply, Restore, the refusals, and Export to Unreal's painted base colour and mask.
"""
import struct
import sys
import traceback
import zlib
from pathlib import Path

import bpy
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "addon"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _testutil import reset_scene  # noqa: E402
import mfb  # noqa: E402
from mfb.blender import nails, penetration  # noqa: E402
from mfb.blender import texture_transfer as TT  # noqa: E402
from mfb.blender.assemble import AssembleOptions, assemble  # noqa: E402
from mfb.core import nails as NL  # noqa: E402

folder, out = sys.argv[sys.argv.index("--") + 1:][:2]
out = Path(out)
out.mkdir(parents=True, exist_ok=True)
reset_scene()
mfb.register()
results = []


def check(label, cond, detail=""):
    results.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{' - ' + str(detail) if detail != '' else ''}")


def run(op, **kw):
    """(result, message): an operator that reports an error raises in background mode."""
    try:
        return op(**kw), ""
    except RuntimeError as exc:
        return {"CANCELLED"}, str(exc)


def pixels(img) -> np.ndarray:
    w, h = img.size
    px = np.empty(w * h * img.channels, np.float32)
    img.pixels.foreach_get(px)
    return px.reshape(h, w, img.channels)


def unpng(data):
    w, h, _, kind = struct.unpack(">IIBB", data[16:26])
    ch = 1 if kind == 0 else 3
    raw = np.frombuffer(zlib.decompress(data[41:-12]), np.uint8).reshape(h, w * ch + 1)[:, 1:]
    return raw.reshape(h, w, ch)[::-1]          # rows from the bottom, as Blender's


def base_link(mat):
    """The node whose output feeds the Principled BSDF's Base Color, through the Multiply mixes."""
    bsdf = TT._surface(mat)
    sock = TT._from(bsdf.inputs["Base Color"])
    while sock is not None and sock.node.type == "MIX":
        sock = TT._from(sock.node.inputs["A"])
    return sock.node if sock is not None else None


try:
    # a made-up body texture: a skin tone with a gradient, so a painted texel can be told from the original
    maps = out / "maps"
    maps.mkdir(exist_ok=True)
    size = 1024
    tex = bpy.data.images.new("body_color", size, size, alpha=False)
    yy, xx = np.mgrid[0:size, 0:size] / size
    px = np.ones((size, size, 4), np.float32)
    px[..., 0], px[..., 1], px[..., 2] = 0.6 + 0.1 * xx, 0.42 + 0.05 * yy, 0.35
    tex.pixels.foreach_set(px.ravel())
    tex.filepath_raw = str(maps / "body_color.png")
    tex.file_format = "PNG"
    tex.save()
    bpy.data.images.remove(tex)

    res = assemble(AssembleOptions(body_dna=str(Path(folder) / "SKM_Body.dna"), textures=str(maps), name="Nl",
                                   lights=False))
    arm = res["armatures"].get("body") or res["armatures"].get("combined") or next(iter(res["armatures"].values()))
    body, why = penetration._lod0([arm], "body")
    check("the archetype body is assembled with a material", body is not None and body.active_material is not None,
          why)
    mat = body.active_material
    original = base_link(mat)
    check("its Base Color comes from the body texture", original is not None and original.type == "TEX_IMAGE"
          and original.image.name.startswith("body_color"), original.name if original else None)
    orig_px = pixels(original.image).copy()
    bsdf = TT._surface(mat)
    rough0 = bsdf.inputs["Roughness"].default_value
    bpy.ops.wm.save_as_mainfile(filepath=str(out / "nails.blend"))
    bpy.context.view_layer.objects.active = arm
    for o in bpy.context.view_layer.objects:
        o.select_set(o == arm)
    st = bpy.context.scene.mfb_nails
    check("the panel is registered under the Character Assembler",
          getattr(bpy.types, "MFB_PT_nails", None) is not None
          and bpy.types.MFB_PT_nails.bl_parent_id == "MFB_PT_assembler")

    # --- refusals change nothing
    st.fingernails = st.toenails = st.palms = st.soles = False
    n_nodes, n_images = len(mat.node_tree.nodes), len(bpy.data.images)
    r, msg = run(bpy.ops.mfb.nails_apply)
    check("nothing picked: refused, nothing changed", r == {"CANCELLED"} and "Turn on" in msg
          and len(mat.node_tree.nodes) == n_nodes and len(bpy.data.images) == n_images, msg.strip())
    r, msg = run(bpy.ops.mfb.nails_restore)
    check("Restore with nothing applied: refused", r == {"CANCELLED"} and "No painted" in msg, msg.strip())

    # --- Apply: fingernails red, toenails too, palms tinted
    st.fingernails = st.toenails = st.palms = True
    st.style, st.colour, st.gloss = "PLAIN", (0.6, 0.0, 0.02), 0.9
    r, msg = run(bpy.ops.mfb.nails_apply)
    check("Apply finishes", r == {"FINISHED"}, msg or st.status)
    check("the status names the nails and where the texture went", "20 nails" in st.status
          and "textures" in st.status, st.status)
    shown = base_link(mat)
    check("the body material shows the painted texture", shown is not None and shown.label == nails.IMAGE_NODE
          and shown.image.name.startswith(f"{mat.name}_nails_basecolor"), shown.label if shown else None)
    painted = shown.image
    saved = Path(bpy.path.abspath(painted.filepath))
    check("the painted texture is saved next to the .blend, in textures/", saved.is_file()
          and saved.parent == out / "textures", painted.filepath)
    mask = bpy.data.images.get(mat[nails.PROP]["mask"])
    check("the nail mask is saved too, Non-Color", mask is not None and mask.colorspace_settings.name == "Non-Color"
          and Path(bpy.path.abspath(mask.filepath)).is_file(), mask.filepath if mask else None)
    check("the original texture's pixels are unchanged", np.array_equal(pixels(original.image), orig_px))
    check("the original texture node is still in the material", original.name in mat.node_tree.nodes)

    # where the nails are, from the same body: the painted texels are those, and red
    data = nails.body_data(arm, body)
    probe = NL.Settings(fingernails=True, toenails=True, nails={d.key: NL.Paint() for d in NL.digits()})
    _, cover, _ = NL.paint(np.zeros((size, size, 3), np.float32), data, probe)
    new = pixels(painted)[..., :3]
    old = pixels(original.image)[..., :3]
    on_nail = cover > 0.99
    check("the nails are painted red", on_nail.sum() > 200 and np.abs(new[on_nail] - [0.6, 0.0, 0.02]).max() < 0.25
          and (new[on_nail][:, 0] > new[on_nail][:, 1] + 0.3).all(), int(on_nail.sum()))
    changed = np.abs(new - old).max(axis=2) > 2 / 255
    check("most of the body is as it was (nails and palms only)", changed.mean() < 0.15, f"{changed.mean():.3f}")
    _, _, palm_stats = NL.paint(np.zeros((size, size, 3), np.float32), data, NL.Settings(fingernails=False,
                                                                                          palms=True))
    check("the palms were tinted", palm_stats["palms"] > 100 and changed.sum() > on_nail.sum() * 2,
          palm_stats["palms"])
    mix = TT._from(bsdf.inputs["Roughness"])
    check("Roughness: a mix of the material's own and the polish's, by the mask",
          mix is not None and mix.node.get(nails.PROP, "").endswith(":mix")
          and abs(mix.node.inputs["A"].default_value - rough0) < 1e-6
          and abs(mix.node.inputs["B"].default_value - 0.1) < 1e-6
          and TT._from(mix.node.inputs["Factor"]).node.image == mask)

    # --- a second Apply reuses the nodes and paints from the original, not over the first
    n_nodes = len(mat.node_tree.nodes)
    st.style, st.colour, st.palms = "FRENCH", (0.9, 0.7, 0.7), False
    st.colour2, st.gloss = (1.0, 1.0, 1.0), 0.5
    r, msg = run(bpy.ops.mfb.nails_apply)
    shown2 = base_link(mat)
    check("a second Apply: same nodes, a new image", r == {"FINISHED"} and len(mat.node_tree.nodes) == n_nodes
          and shown2 == shown and shown2.image != painted, msg)
    new2 = pixels(shown2.image)[..., :3]
    palm_only = changed & (cover < 0.01)
    check("a second Apply paints from the original texture (the palms tint is gone)",
          np.abs(new2[palm_only] - old[palm_only]).max() < 3 / 255 if palm_only.any() else False,
          int(palm_only.sum()))
    check("the gloss follows", abs(TT._from(bsdf.inputs["Roughness"]).node.inputs["B"].default_value - 0.5) < 1e-6)

    # --- Export to Unreal writes the painted base colour and the mask beside the FBX
    exp = out / "export"
    for p in exp.glob("*") if exp.exists() else []:
        p.unlink()
    r, msg = run(bpy.ops.mfb.export_unreal, directory=str(exp), armature=arm.name, dna=False, animation=False)
    files = sorted(p.name for p in exp.iterdir()) if exp.exists() else []
    check("Export to Unreal writes the painted body base colour and the nail mask", r == {"FINISHED"}
          and "Nl_body_basecolor.png" in files and "Nl_body_nail_mask.png" in files, ", ".join(files) or msg)
    if "Nl_body_basecolor.png" in files:
        img = unpng((exp / "Nl_body_basecolor.png").read_bytes())
        ref = np.round(np.clip(pixels(shown2.image)[..., :3], 0, 1) * 255)
        check("the exported base colour is the painted texture", img.shape[:2] == (size, size)
              and np.abs(img.astype(float) - ref).max() <= 1)
        m8 = unpng((exp / "Nl_body_nail_mask.png").read_bytes())[..., 0]
        check("the exported mask is white on the nails", m8[on_nail].mean() > 200 and m8[cover == 0].mean() < 5)

    # --- Restore
    r, msg = run(bpy.ops.mfb.nails_restore)
    check("Restore finishes", r == {"FINISHED"}, msg)
    check("Restore: Base Color from the original texture again", base_link(mat) == original)
    check("Restore: the nodes Apply added are gone", not any(n.get(nails.PROP) or n.get(TT.PROP)
                                                             for n in mat.node_tree.nodes)
          and nails.PROP not in mat and TT.PROP not in mat)
    check("Restore: Roughness unlinked, its own value", not bsdf.inputs["Roughness"].is_linked
          and abs(bsdf.inputs["Roughness"].default_value - rough0) < 1e-6)
    exp2 = out / "export2"
    r, msg = run(bpy.ops.mfb.export_unreal, directory=str(exp2), armature=arm.name, dna=False, animation=False)
    check("after Restore, Export to Unreal writes no painted texture",
          not any(p.name.endswith(nails.SUFFIX_COLOUR) for p in exp2.iterdir()))

    # --- Roughness fed by a node: Apply feeds it through the mix, Restore links it back
    val = mat.node_tree.nodes.new("ShaderNodeValue")
    val.outputs[0].default_value = 0.33
    mat.node_tree.links.new(val.outputs[0], bsdf.inputs["Roughness"])
    st.style = "CHIPPED"
    r, msg = run(bpy.ops.mfb.nails_apply)
    mixn = TT._from(bsdf.inputs["Roughness"]).node
    check("a linked Roughness goes into the mix", r == {"FINISHED"} and TT._from(mixn.inputs["A"]).node == val, msg)
    run(bpy.ops.mfb.nails_restore)
    check("and Restore links it back", TT._from(bsdf.inputs["Roughness"]).node == val
          and nails.FROM not in val)

    # --- the painted image node deleted by hand: the next Apply puts it back, Restore still gives the original
    run(bpy.ops.mfb.nails_apply)
    mat.node_tree.nodes.remove(base_link(mat))
    r, msg = run(bpy.ops.mfb.nails_apply)
    again = base_link(mat)
    check("the painted image node deleted: Apply puts one back", r == {"FINISHED"} and again is not None
          and again.label == nails.IMAGE_NODE, msg)
    r, msg = run(bpy.ops.mfb.nails_restore)
    check("Restore then gives the base colour back", r == {"FINISHED"} and base_link(mat) == original
          and not any(n.get(nails.PROP) for n in mat.node_tree.nodes), msg)

    # --- undo: an Apply undone shows the original texture again (references are stale after an undo)
    mat_name, original_name, arm_name, body_name = mat.name, original.name, arm.name, body.name
    bpy.ops.ed.undo_push(message="before Apply")
    run(bpy.ops.mfb.nails_apply)
    bpy.ops.ed.undo_push(message="Apply")
    bpy.ops.ed.undo()
    mat = bpy.data.materials[mat_name]
    check("undo after Apply: the original base colour again, no record",
          base_link(mat) is not None and base_link(mat).name == original_name and nails.PROP not in mat
          and not any(n.get(nails.PROP) for n in mat.node_tree.nodes))
    bpy.ops.ed.redo()
    mat = bpy.data.materials[mat_name]
    check("redo: the painted texture again", base_link(mat) is not None
          and base_link(mat).label == nails.IMAGE_NODE and nails.PROP in mat)
    run(bpy.ops.mfb.nails_restore)
    arm, body = bpy.data.objects[arm_name], bpy.data.objects[body_name]

    # --- Edit Mode: refused
    bpy.context.view_layer.objects.active = body
    bpy.ops.object.mode_set(mode="EDIT")
    r, msg = run(bpy.ops.mfb.nails_apply)
    bpy.ops.object.mode_set(mode="OBJECT")
    check("in Edit Mode: refused", r == {"CANCELLED"} and "Object Mode" in msg, msg.strip())
except Exception:
    traceback.print_exc()
    results.append(False)

passed = sum(results)
print(f"\n{passed}/{len(results)} passed")
sys.exit(0 if results and all(results) else 1)
