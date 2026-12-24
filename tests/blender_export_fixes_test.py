"""Headless test of Export to Unreal and Send to Unreal with garments, their LODs and extra bones together.

blender -b --factory-startup --python tests/blender_export_fixes_test.py -- <ArchetypeDNA folder> <out_dir> [case ...]

A tail on extra bones goes to Unreal with Send to Unreal; its LODs go with it, not in the character's LOD files;
exporting only the tail writes no empty character; the hidden skin mask counts a garment while an extra part is
exported; a packed garment's LOD keeps the atlas's UV map first; garment LODs made in a pose have no clothing
corrective in their rest shape. A blend shape an edit added to the DNA has RigLogic's name in the FBX; an export from
Edit Mode holds the edit; a character keeps its size when the scene's unit scale is no longer the one it was assembled
in. Each FBX is read back.
"""
import json
import sys
from pathlib import Path

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _character import (MIO, arguments, character, check, fresh, key_turn, op, pose_joint, rig, run,  # noqa: E402
                        select, shirt, temp)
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


def span(path) -> tuple[float, float]:
    """(the lowest, the highest point) of what an FBX file holds, in the file's own units (Export to Unreal writes
    centimetres): of its meshes, or of its bones when it has none."""
    units = ctx.scene.unit_settings
    old, fps, keep = set(bpy.data.objects), ctx.scene.render.fps, units.scale_length
    units.scale_length = 1.0                # the importer scales by the scene's unit: every file is read the same way
    try:
        bpy.ops.import_scene.fbx(filepath=str(path), global_scale=100.0)    # takes back the importer's 0.01
    finally:
        units.scale_length = keep
    new = [o for o in bpy.data.objects if o not in old]
    ctx.scene.render.fps = fps
    ctx.view_layer.update()
    zs = [(o.matrix_world @ v.co).z for o in new if o.type == "MESH" for v in o.data.vertices]
    zs = zs or [(o.matrix_world @ b.head_local).z for o in new if o.type == "ARMATURE" for b in o.data.bones]
    for o in new:
        bpy.data.objects.remove(o)
    return min(zs), max(zs)


def height(path) -> float:
    low, high = span(path)
    return high - low


def shapes_an_edit_added():
    """Sculpt an expression that has no blend shape yet (the archetype's face has none): the edit adds its channel
    to the working copy of the DNA, which the mesh's own record of the file it was assembled from doesn't have."""
    from mfb.core.fbx_names import object_names
    from mfb.dna.reader import read_dna
    fresh()
    arm = character(arch, body=False, blend_shapes=True)["head"]
    head = next(o for o in bpy.data.objects if o.type == "MESH" and o.name.startswith("head_lod0"))
    select(arm)
    st = ctx.scene.mfb_expr
    st.armature = arm
    bpy.ops.mfb.expr_refresh()
    st.expr_index = [e.name for e in st.expressions].index("jawOpen")
    st.mode = "EXPRESSION"
    done, why = op("expr_sculpt")
    sculpt = next((o for o in ctx.scene.objects if o.get("mfb_sculpt_for") == st.expressions[st.expr_index].control),
                  None)
    check("Sculpt Expression makes a sculpt copy of the face", done and sculpt is not None, why)
    co = MIO.positions(sculpt.data)
    co[co[:, 2] < np.percentile(co[:, 2], 25), 1] -= 0.003
    MIO.set_positions(sculpt.data, co)
    sculpt.data.update()
    done, why = op("expr_apply_sculpt")
    keys = [k.name for k in head.data.shape_keys.key_blocks[1:]] if head.data.shape_keys else []
    check("Apply adds blend shapes to the working copy of the DNA, not to the file the head was assembled from",
          done and keys and arm["mfb_head_dna"] != head["mfb_dna_path"], why or f"{len(keys)} shape keys")
    folder = temp(out)
    export_ue.export_unreal(ctx, arm, folder, animation=False, dna=True)
    dna = read_dna(next(folder.glob("*_head.dna")))
    d = dna.definition
    want = {f"{d.mesh_names[mi]}__{d.blend_shape_channel_names[t.channel]}"
            for mi in d.lod_meshes.for_lod(0).tolist() for t in dna.meshes[mi].blend_shapes}
    morphs = {n for n, c in object_names(next(folder.glob("*.fbx"))) if c == "SubDeformer"}
    lost = sorted(want - morphs)
    check("the FBX has every morph target the exported DNA makes RigLogic look for (<mesh>__<channel>)",
          want and not lost, f"{len(lost)} of {len(want)} missing" + (f", such as {lost[:2]}" if lost else ""))


def export_from_edit_mode():
    import bmesh
    arm = build(head=False, lods={3})
    body = bind.character_mesh(arm, "body") or next(o for o in arm.children if o.type == "MESH")
    as_built = export(arm)
    select(body)
    bpy.ops.object.mode_set(mode="EDIT")
    bm = bmesh.from_edit_mesh(body.data)
    top = max(v.co.z for v in bm.verts)
    for v in bm.verts:
        if v.co.z > top - 0.10:
            v.co.z += 0.20                              # the top 10 cm of the body, 20 cm up
    bmesh.update_edit_mesh(body.data)
    in_edit = export(arm)
    mode = ctx.mode
    bpy.ops.object.mode_set(mode="OBJECT")
    left = export(arm)
    tops = [span(next(f.glob("*.fbx")))[1] for f in (as_built, in_edit, left)]
    check("an export from Edit Mode holds the edit, as one made after leaving it", abs(tops[2] - tops[0] - 20) < 0.5
          and abs(tops[1] - tops[2]) < 0.5, f"top of the body at {tops[0]:.1f} cm as assembled, {tops[1]:.1f} cm "
          f"exported in Edit Mode, {tops[2]:.1f} cm once left")
    check("and it leaves Edit Mode as it was", mode == "EDIT_MESH", mode)


def a_scene_in_other_units():
    for metres, other in ((True, 0.01), (False, 1.0)):
        arm = build(head=False, lods={3}, metres=metres)
        units = ctx.scene.unit_settings                 # of the scene build() starts
        own = units.scale_length
        key_turn(arm, "upperarm_l", (0.0, 0.5, 0.0))
        ctx.scene.frame_start, ctx.scene.frame_end = 1, 10
        sizes = {}
        for scale in (own, other):
            units.scale_length = scale
            folder = export(arm, body_animation=True)
            sizes[scale] = (height(next(p for p in folder.glob("*.fbx") if "body_anim" not in p.name)),
                            height(next(folder.glob("*_body_anim.fbx"))))
        what = "metres" if metres else "centimetres"
        check(f"a character assembled in {what} is as high in the FBX with the scene's Unit Scale at {other:g}",
              100 < sizes[own][0] < 250 and abs(sizes[other][0] - sizes[own][0]) < 0.01 * sizes[own][0],
              f"{sizes[own][0]:.1f} cm, then {sizes[other][0]:.1f} cm")
        check("and so is the skeleton of its body animation",
              50 < sizes[own][1] < 250 and abs(sizes[other][1] - sizes[own][1]) < 0.01 * sizes[own][1],
              f"{sizes[own][1]:.1f} cm, then {sizes[other][1]:.1f} cm")
    # a rig that doesn't say its units (assembled before they were recorded) is written in the scene's, as before:
    # the character in centimetres, read as metres
    del arm[rig.PROP_METRES]
    unrecorded = height(next(export(arm).glob("*.fbx")))
    check("a rig without its units recorded is exported in the scene's",
          abs(unrecorded - 100 * sizes[own][0]) < sizes[own][0], f"{sizes[own][0]:.1f} cm, {unrecorded:.1f} cm")


run((send_to_unreal_with_a_tail, lods_of_a_tail, only_the_tail, hidden_skin_with_a_tail, lod_of_a_packed_garment,
     lods_made_in_a_pose, shapes_an_edit_added, export_from_edit_mode, a_scene_in_other_units), only)
