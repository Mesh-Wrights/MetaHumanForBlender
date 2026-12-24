"""Headless test of the Character Assembler operator.

blender -b --factory-startup --python tests/blender_assemble_test.py -- <folder> <out_prefix> [split]
"""
import math
import shutil
import sys
import tempfile
import time
from pathlib import Path

import bpy
from mathutils import Vector

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "addon"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _testutil import reset_scene  # noqa: E402
import mfb  # noqa: E402
from mfb.blender import assemble as asm, rig  # noqa: E402

args = sys.argv[sys.argv.index("--") + 1:]
folder, prefix, split = args[0], args[1], "split" in args[2:]
Path(prefix).parent.mkdir(parents=True, exist_ok=True)


results = []


def check(label, cond, detail="") -> None:
    results.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{f' - {detail}' if str(detail) else ''}")


reset_scene()
mfb.register()
s = bpy.context.scene.mfb_assembler
scan = asm.scan_folder(folder)
print("scan:", scan.head, "|", scan.body, "| textures:", scan.textures or "-")

# a character's folder with the .blend file kept in it: DNA History's versions and Clean Up DNA Copies' Unused DNA are
# next to head.dna and body.dna, and so is a copy the user set aside in a folder of their own
kept = Path(tempfile.mkdtemp(dir=Path(prefix).parent, prefix="scan_")) / "Ada"
version = "DNA History/1c14ccd36a5c4fe0/20261224-142334"
for sub, head_name, body_name in (("", "head.dna", "body.dna"), (version, "head.dna", "body.dna"),
                                  ("Unused DNA", "head_edit.dna", "body_edit_2.dna"),
                                  ("Backup", "head.dna", "body.dna")):
    (kept / sub).mkdir(parents=True, exist_ok=True)
    shutil.copyfile(scan.head, kept / sub / head_name)
    shutil.copyfile(scan.body, kept / sub / body_name)
found = asm.scan_folder(kept)
check("Load MetaHuman Folder takes the folder's own head.dna and body.dna, not a DNA History version, an Unused DNA "
      "copy or a file in a sub-folder", (Path(found.head), Path(found.body)) == (kept / "head.dna", kept / "body.dna"),
      f"{Path(found.head).relative_to(kept)} | {Path(found.body).relative_to(kept)}")
own = sorted({Path(f).relative_to(kept).parts[0] for f in found.found} & {"DNA History", "Unused DNA"})
check("and it doesn't count the add-on's own folders among the DNA files found", not own, own)
listed = sorted(Path(e.path).relative_to(kept.parent).as_posix() for e in asm.scan_library(kept))
check("the library doesn't list Unused DNA as a character", listed == ["Ada", "Ada/Backup"], listed)
aside = asm.scan_folder(kept / "Unused DNA")
check("a folder of the add-on picked itself is still read", Path(aside.head).name == "head_edit.dna"
      and Path(aside.body).name == "body_edit_2.dna", f"{Path(aside.head).name} | {Path(aside.body).name}")
shutil.rmtree(kept.parent, ignore_errors=True)

s.head_dna, s.body_dna, s.name = scan.head, scan.body, "Archetype"
s.lods[1] = True
s.combine_skeletons = not split
bpy.ops.mfb.refresh_meshes()
check("the mesh list has both LODs of the head and the body", {"head_lod0_mesh", "head_lod1_mesh", "body_lod0_mesh",
      "body_lod1_mesh"} <= {m.name for m in s.meshes}, len(s.meshes))
t = time.perf_counter()
check("Assemble", bpy.ops.mfb.assemble() == {"FINISHED"}, f"{time.perf_counter() - t:.1f}s")

root = bpy.data.collections["Archetype"]
layers = bpy.context.view_layer.layer_collection.children["Archetype"].children
shown = {c.name: not layers[c.name].hide_viewport for c in root.children}
check("a collection per LOD, only LOD 0 shown", shown.get("Archetype_LOD0") and shown.get("Archetype_LOD1") is False,
      shown)
check("every mesh of the list is there", sum(1 for o in root.all_objects if "mfb_mesh_index" in o) == len(s.meshes),
      {c.name: len(c.objects) for c in root.children})
arms = [o for o in bpy.data.objects if o.type == "ARMATURE" and not o.get("mfb_gui_map")]
arms = {a.get("mfb_role"): a for a in arms if a.get("mfb_role")}
follows = {r: sum(1 for pb in a.pose.bones for c in pb.constraints if c.name == "mfb_follow_body")
           for r, a in arms.items()}
if split:
    check("two skeletons, the head's following the body's", set(follows) == {"head", "body"} and follows["head"] > 0
          and follows["body"] == 0, follows)
else:
    check("one skeleton", follows == {"combined": 0}, follows)

# pose the face through the board and render the whole character
arm = next(o for o in bpy.data.objects if o.get(rig.PROP_BOARD_NAME))
board = bpy.data.objects[arm[rig.PROP_BOARD_NAME]]
unit = board["mfb_board_unit"]
board.pose.bones["CTRL_L_mouth_cornerPull"].location.y = unit
board.pose.bones["CTRL_R_mouth_cornerPull"].location.y = unit
rig._on_update()
check("a smile on the face board drives the wrinkle maps", max(arm["mfb_wrinkle_maps"].values()) > 0.01)

scene = bpy.context.scene
cam_data = bpy.data.cameras.new("cam"); cam_data.type = "ORTHO"
cam = bpy.data.objects.new("cam", cam_data); scene.collection.objects.link(cam); scene.camera = cam
scene.render.engine = "BLENDER_WORKBENCH"; scene.display.shading.light = "STUDIO"
for o in bpy.data.objects:
    if o.type in {"ARMATURE", "CURVE", "FONT"} or "_faceboard" in o.name or any(
            k in o.name for k in ("eyeshell", "eyeEdge", "saliva", "cartilage")):
        o.hide_render = True
views = (("body", 2.0, (0, -3, 0.9), 512, 768), ("face", 0.34, (0, -3, 1.50), 512, 512))
for view, scale, loc, w, h in views:
    cam_data.ortho_scale = scale; cam.location = loc; cam.rotation_euler = (math.radians(90), 0, 0)
    scene.render.resolution_x, scene.render.resolution_y = w, h
    scene.render.filepath = f"{prefix}_{view}.png"
    bpy.ops.render.render(write_still=True)
    check(f"the {view} renders", Path(scene.render.filepath).stat().st_size > 1000)
bpy.ops.wm.save_as_mainfile(filepath=f"{prefix}.blend")
print(f"RESULT {sum(results)}/{len(results)} passed")
sys.exit(0 if all(results) else 1)
