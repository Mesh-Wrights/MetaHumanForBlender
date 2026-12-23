"""Headless test of live RigLogic: build a head, set GUI controls, render.

blender -b --factory-startup --python tests/blender_rig_test.py -- <file.dna> <out_prefix> CTRL=value ...
"""
import math
import sys
import time
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "addon"))

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _testutil import reset_scene  # noqa: E402
from mfb.blender import faceboard, rig  # noqa: E402
from mfb.blender.build import BuildOptions, build_armature, build_mesh  # noqa: E402
from mfb.core.space import Space  # noqa: E402
from mfb.dna.reader import read_dna  # noqa: E402

args = sys.argv[sys.argv.index("--") + 1:]
dna_path, prefix, sets = args[0], args[1], args[2:]
Path(prefix).parent.mkdir(parents=True, exist_ok=True)


results = []


def check(label, cond, detail="") -> None:
    results.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{f' - {detail}' if str(detail) else ''}")


reset_scene()
scene = bpy.context.scene
dna = read_dna(dna_path)
space = Space.for_dna(dna)
root = bpy.data.collections.new("head"); scene.collection.children.link(root)
arm = build_armature(dna, space, "head_rig", root)
heads = [build_mesh(dna, space, int(i), root, arm, BuildOptions()) for i in dna.definition.lod_meshes.for_lod(0)]
arm["mfb_head_dna"] = str(dna_path)                # as the assembler does: live RigLogic runs on this DNA
t = time.perf_counter()
board = rig.setup_rig(arm, root)
check("the face board has its knobs", len(board.pose.bones) > 50,
      f"{len(board.pose.bones)} in {time.perf_counter() - t:.2f}s")

names = dna.definition.gui_control_names
gui = faceboard.read_gui(board)
for s in sets:
    k, v = s.split("=")
    gui[names.index(k)] = float(v)
faceboard.write_gui(board, gui)
rest = {pb.name: pb.matrix_basis.copy() for pb in arm.pose.bones}
t = time.perf_counter()
rig.update_rig(arm, force=True)
ms = 1000 * (time.perf_counter() - t)
check("the board reads back the controls set on it", np.allclose(faceboard.read_gui(board), gui, atol=1e-5),
      f"update {ms:.1f} ms")
moved = [pb.name for pb in arm.pose.bones
         if max(abs(a - b) for x, y in zip(pb.matrix_basis, rest[pb.name]) for a, b in zip(x, y)) > 1e-4]
check("they move the face's joints", bool(moved) == bool(sets), f"{len(moved)} joints")
maps = {k: round(v, 2) for k, v in arm[rig.PROP_MAPS].items() if v > 0}
check("and drive its wrinkle maps", bool(maps) == bool(sets), maps)

head = heads[0]
lo, hi = Vector(head.bound_box[0]), Vector(head.bound_box[6])
centre = (lo + hi) / 2
cam_data = bpy.data.cameras.new("cam"); cam_data.type = "ORTHO"; cam_data.ortho_scale = 0.36
cam = bpy.data.objects.new("cam", cam_data); scene.collection.objects.link(cam); scene.camera = cam
scene.render.engine = "BLENDER_WORKBENCH"
scene.display.shading.light = "STUDIO"
scene.render.resolution_x = scene.render.resolution_y = 512
for o in (arm, board): o.hide_render = True
for o in bpy.data.objects:
    if o.name.startswith(board.name): o.hide_render = True
for o in heads:
    if any(k in o.name for k in ("eyeshell", "eyeEdge", "saliva", "cartilage")): o.hide_render = True
for view, loc, rot in (("front", (centre.x, lo.y - 1, centre.z + 0.03), (90, 0, 0)),
                       ("side", (hi.x + 1, centre.y, centre.z + 0.03), (90, 0, 90))):
    cam.location = loc; cam.rotation_euler = tuple(math.radians(a) for a in rot)
    scene.render.filepath = f"{prefix}_{view}.png"
    bpy.ops.render.render(write_still=True)
    check(f"the {view} renders", Path(scene.render.filepath).stat().st_size > 1000)
bpy.ops.wm.save_as_mainfile(filepath=f"{prefix}.blend")
print(f"RESULT {sum(results)}/{len(results)} passed")
sys.exit(0 if all(results) else 1)
