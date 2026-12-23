"""Headless test of Export to Unreal and Send to Unreal with garments, their LODs and extra bones together.

blender -b --factory-startup --python tests/blender_export_fixes_test.py -- <ArchetypeDNA folder> <out_dir> [case ...]

A tail on extra bones goes to Unreal with Send to Unreal; its LODs go with it, not in the character's LOD files;
exporting only the tail writes no empty character; the hidden skin mask counts a garment while an extra part is
exported; a packed garment's LOD keeps the atlas's UV map first; garment LODs made in a pose have no clothing
corrective in their rest shape. Each FBX is read back.
"""
import json
import sys
from pathlib import Path

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _character import (MIO, arguments, character, check, fresh, op, pose_joint, rig, run, select, shirt,  # noqa: E402
                        temp)
from mfb.blender import bind, export_ue, garment_atlas, garment_lod, hidden_skin, unreal_sync  # noqa: E402

(arch, out), only = arguments(2)
ctx = bpy.context
POSE = "lowerarm_l_in_90"


def build(**kw):
    fresh()
    return character(arch, **kw)["body"]


def tail(arm):
    """A mesh bound to a tail of extra bones."""
    op("add_extra_bones", armature=arm.name, preset="TAIL")
    at = arm.matrix_world @ arm.data.bones["tail_03"].head_local
    bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=24, radius=0.1, location=at)
    obj = ctx.object
    obj.name = obj.data.name = "TailMesh"
    obj.scale = (1, 3, 1)
    ctx.view_layer.update()
    select(obj)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    done, why = op("bind_extra_bones", armature=arm.name, chain="tail")
    check("a tail is bound to extra bones", done, why)
    return obj


def export(arm, **kw):
    folder = temp(out)
    export_ue.export_unreal(ctx, arm, folder, animation=False, dna=False, **kw)
    return folder


def read(path) -> tuple[dict, set]:
    """({mesh: its UV maps}, bone names) of an FBX file, imported and taken out again."""
    old, fps = set(bpy.data.objects), ctx.scene.render.fps
    bpy.ops.import_scene.fbx(filepath=str(path))
    new = [o for o in bpy.data.objects if o not in old]
    ctx.scene.render.fps = fps
    meshes = {o.name: [u.name for u in o.data.uv_layers] for o in new if o.type == "MESH"}
    bones = {b.name for o in new if o.type == "ARMATURE" for b in o.data.bones}
    for o in new:
        bpy.data.objects.remove(o)
    return meshes, bones


def has(names, text) -> bool:
    return any(text in n for n in names)


def send_to_unreal_with_a_tail():
    arm = build()
    tail(arm)
    project = str(temp(out))

    class Editor:
        project_root = project

        def label(self):
            return "test"
    find, unreal_sync.find_editor = unreal_sync.find_editor, lambda _st: Editor()
    try:
        job = unreal_sync.prepare(ctx, arm, ctx.scene.mfb_unreal_sync)
    finally:
        unreal_sync.find_editor = find
    manifest = json.loads((Path(job.staging) / unreal_sync.MANIFEST).read_text(encoding="utf-8"))
    part = manifest.get("extra_part")
    check("Send to Unreal names the extra part in its manifest", bool(part), sorted(manifest))
    meshes, bones = read(Path(job.staging) / part)
    check("and its file has the tail on its bones", has(meshes, "Tail") and "tail_03" in bones, sorted(meshes))


def lods_of_a_tail():
    arm = build(lods={0, 1})
    obj = tail(arm)
    garment_lod.make_lods(ctx, [obj], [0.5])
    folder = export(arm, lod_files=True)
    files = sorted(p.name for p in folder.glob("*.fbx"))
    whole, _ = read(next(p for p in folder.glob("*_LOD1.fbx") if "extra_part" not in p.name))
    check("the tail's LOD 1 isn't in the character's LOD 1 file, whose skeleton has no tail", not has(whole, "Tail"),
          sorted(whole))
    part = next(folder.glob("*_extra_part_LOD1.fbx"), None)
    meshes, bones = read(part) if part else ({}, set())
    check("it is in the extra part's own", has(meshes, "Tail") and "tail_03" in bones, files)


def only_the_tail():
    arm = build()
    folder = export(arm, selected=[tail(arm)])
    files = sorted(p.name for p in folder.glob("*.fbx"))
    check("with only the tail selected there is no character file, just the extra part",
          len(files) == 1 and "extra_part" in files[0], files)


def hidden_skin_with_a_tail():
    arm = build()
    garment, obj = shirt(arm), tail(arm)
    select(garment, obj)
    done, why = op("find_covered_skin")
    check("the skin the shirt covers is found", done and hidden_skin.mark_of(bind.character_mesh(arm, "body")), why)
    for on in (True, False):
        masks = [p.name for p in export(arm, extra_part=on).glob("*.png")]
        check(f"the hidden skin mask is written with Extra Part {'on' if on else 'off'}", len(masks) > 0, masks)


def lod_of_a_packed_garment():
    arm = build(lods={0, 1})
    garment = shirt(arm)
    cloth = bpy.data.materials.new("Cloth")
    cloth.use_nodes = True
    garment.data.materials.clear()
    garment.data.materials.append(cloth)
    garment_atlas.pack(ctx, [garment], size=512, maps=("base",))
    garment_lod.make_lods(ctx, [garment], [0.5])
    folder = export(arm, lod_files=True)
    first = {}
    for lod, path in ((0, next(p for p in folder.glob("*.fbx") if "LOD" not in p.name)),
                      (1, next(folder.glob("*_LOD1.fbx")))):
        first[lod] = next(uvs[0] for name, uvs in read(path)[0].items() if "Shirt" in name)
    check("a packed garment and its LOD 1 have the same UV map first", first[0] == first[1], first)


def lods_made_in_a_pose():
    arm = build(lods={0, 1})
    garment = shirt(arm)
    garment.shape_key_add(name="Basis")
    fix = garment.shape_key_add(name=POSE)
    elbow = np.array(arm.data.bones["lowerarm_l"].head_local)
    for i in np.flatnonzero(np.linalg.norm(MIO.positions(garment.data, np.float64) - elbow, axis=1) < 0.1):
        fix.data[i].co.z += 0.05
    garment[rig.PROP_CORRECTIVES] = [POSE]
    rig.update_rig(arm, force=True)
    made = {}
    for posed in (False, True):
        if posed:
            joint, turned = pose_joint(arm, POSE)
            arm.pose.bones[joint].rotation_mode = "QUATERNION"
            arm.pose.bones[joint].rotation_quaternion = turned
            ctx.view_layer.update()
            rig.update_rig(arm, force=True)
        weight = fix.value
        garment_lod.make_lods(ctx, [garment], [1.0], push_out=False)
        lod = next(o for o in bpy.data.objects if o.name.startswith("Shirt_LOD1"))
        made[posed] = MIO.positions(lod.data, np.float64).copy()
    apart = np.abs(made[True] - made[False]).max() * 1000 if made[True].shape == made[False].shape else np.inf
    check("a garment LOD made in a pose has the same rest shape as one made at rest", weight > 0.9 and apart < 0.1,
          f"corrective at {weight:.2f}, {apart:.2f} mm apart")


run((send_to_unreal_with_a_tail, lods_of_a_tail, only_the_tail, hidden_skin_with_a_tail, lod_of_a_packed_garment,
     lods_made_in_a_pose), only)
