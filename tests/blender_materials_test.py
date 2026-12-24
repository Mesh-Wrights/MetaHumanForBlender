"""Headless test of materials + wrinkle maps with stand-in textures.

blender -b --factory-startup --python tests/blender_materials_test.py -- <head.dna> <masks_dir> <out_prefix>
cm1 = red, cm2 = green, cm3 = blue, so the render shows which wrinkle layer is active where.
"""
import shutil
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "addon"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _testutil import reset_scene  # noqa: E402
import mfb  # noqa: E402
from mfb.blender import rig  # noqa: E402
from mfb.blender.assemble import AssembleOptions, assemble  # noqa: E402

head, masks_dir, prefix = sys.argv[sys.argv.index("--") + 1:][:3]
reset_scene()
mfb.register()


results = []


def check(label, cond, detail="") -> None:
    results.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{f' - {detail}' if str(detail) else ''}")


tex = Path(prefix).parent / "stand_in_textures"
shutil.rmtree(tex, ignore_errors=True); tex.mkdir(parents=True)
for name, rgba in (("head_color", (0.62, 0.45, 0.38, 1)), ("head_cm1_color", (0.9, 0.05, 0.05, 1)),
                   ("head_cm2_color", (0.05, 0.8, 0.05, 1)), ("head_cm3_color", (0.05, 0.1, 0.9, 1)),
                   ("head_normal", (0.5, 0.5, 1, 1)), ("head_wm1_normal", (0.5, 0.5, 1, 1)),
                   ("head_wm2_normal", (0.5, 0.5, 1, 1)), ("head_wm3_normal", (0.5, 0.5, 1, 1)),
                   ("teeth_color", (0.9, 0.88, 0.8, 1)), ("eyeLeft_color", (0.3, 0.45, 0.6, 1)),
                   ("eyeRight_color", (0.3, 0.45, 0.6, 1))):
    img = bpy.data.images.new(name, 64, 64, alpha=True)
    img.pixels = list(rgba) * (64 * 64)
    img.filepath_raw = str(tex / f"{name}.png"); img.file_format = "PNG"; img.save()
for m in Path(masks_dir).glob("*.tga"):
    shutil.copy(m, tex / m.name)

res = assemble(AssembleOptions(head_dna=head, textures=str(tex), name="Mat", lights=True))
mats = res["materials"]
head_mat = mats["head"]
n_attr = sum(1 for n in head_mat.node_tree.nodes if n.type == "ATTRIBUTE")
n_mask = sum(1 for n in head_mat.node_tree.nodes if n.type == "TEX_IMAGE" and "msk" in (n.image.name if n.image else ""))
check("a material for the head, teeth and eyes", {"head", "teeth", "eyeLeft", "eyeRight"} <= set(mats), sorted(mats))
check("the head's reads the wrinkle weights and every mask", n_attr > 0
      and n_mask >= len(list(Path(masks_dir).glob("*.tga"))) > 0, f"{n_attr} weights, {n_mask} masks")
check("and the lights are there", len(res.get("lights", [])) > 0)

arm = res["armatures"]["head"]
board = bpy.data.objects[arm[rig.PROP_BOARD_NAME]]
u = board["mfb_board_unit"]
for ctrl in ("CTRL_L_brow_raiseIn", "CTRL_R_brow_raiseIn", "CTRL_L_mouth_cornerPull", "CTRL_R_mouth_cornerPull",
             "CTRL_L_nose", "CTRL_R_nose"):
    if ctrl in board.pose.bones:
        board.pose.bones[ctrl].location.y = u
rig._on_update()
head_obj = next(o for o in res["meshes"] if o.data.name.startswith("head_lod0"))
on = {k: round(v, 2) for k, v in head_obj.items() if k.startswith("wm_") and v > 0}
check("brows, mouth and nose give the head mesh wrinkle weights", len(on) > 0, on)

scene = bpy.context.scene
scene.render.engine = "BLENDER_EEVEE"
cam_data = bpy.data.cameras.new("cam"); cam_data.type = "ORTHO"; cam_data.ortho_scale = 0.34
cam = bpy.data.objects.new("cam", cam_data); scene.collection.objects.link(cam); scene.camera = cam
cam.location = (0, -2, 1.5); cam.rotation_euler = (1.5708, 0, 0)
scene.render.resolution_x = scene.render.resolution_y = 512
for o in bpy.data.objects:
    if o.type in {"ARMATURE", "FONT", "EMPTY"} or "_faceboard" in o.name:
        o.hide_render = True
scene.render.filepath = f"{prefix}.png"
bpy.ops.render.render(write_still=True)
img = bpy.data.images.load(scene.render.filepath)
px = np.array(img.pixels[:]).reshape(-1, 4)[:, :3]
check("the render shows the wrinkle layers (stand-in colours) on the skin", px.std(0).max() > 0.02, px.std(0).round(3))
bpy.ops.wm.save_as_mainfile(filepath=f"{prefix}.blend")


def lit(made) -> tuple[list, float, object]:
    """([(a light's offset from the face, its size, its power)], the skin's Subsurface Scale, the head mesh) of an
    assembled head."""
    rig_obj = made["armatures"]["head"]
    face = rig_obj.matrix_world @ rig_obj.data.bones[rig.FACE_ROOT].head_local
    skin = next(n for n in made["materials"]["head"].node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    return ([(o.location - face, o.data.size, o.data.energy) for o in made["lights"]],
            skin.inputs["Subsurface Scale"].default_value,
            next(o for o in made["meshes"] if o.data.name.startswith("head_lod0")))


# Units = Centimetres: the same Light Rig and skin as in metres, at 100 units per metre
metre_lights, metre_scale, _ = lit(res)
cm_lights, cm_scale, cm_head = lit(assemble(AssembleOptions(head_dna=head, textures=str(tex), name="MatCm",
                                                            lights=True, metres=False, face_board=False,
                                                            blend_shapes=False)))
corners = [cm_head.matrix_world @ Vector(c) for c in cm_head.bound_box]
low, high = (Vector(min(c[k] for c in corners) for k in range(3)), Vector(max(c[k] for c in corners) for k in range(3)))
inside = [o.name for o in bpy.data.objects if o.type == "LIGHT" and o.name.startswith("MFB_Lights")
          and o.users_collection and o.users_collection[0].name.startswith("MatCm")
          and all(low[k] <= o.location[k] <= high[k] for k in range(3))]
check("in centimetres, no light of the Light Rig is inside the head", not inside, inside)
far = [round(c[0].length / m[0].length, 2) for c, m in zip(cm_lights, metre_lights)]
check("the lights stand 100 times as many units from the face as in metres, are 100 times as large, and as bright "
      "on the face (10 000 times the power)", len(far) == len(metre_lights) > 0
      and all(abs(f - 100) < 0.01 for f in far)
      and all(abs(c[1] / m[1] - 100) < 0.01 and abs(c[2] / m[2] - 10000) < 1 for c, m in zip(cm_lights, metre_lights)),
      f"distance x{far}, size x{[round(c[1] / m[1], 2) for c, m in zip(cm_lights, metre_lights)]}, "
      f"power x{[round(c[2] / m[2], 2) for c, m in zip(cm_lights, metre_lights)]}")
check("and the skin scatters light as deep: its Subsurface Scale is 100 times the one in metres",
      abs(cm_scale / metre_scale - 100) < 0.01, f"{metre_scale:g} in metres, {cm_scale:g} in centimetres")
print(f"RESULT {sum(results)}/{len(results)} passed")
sys.exit(0 if all(results) else 1)
