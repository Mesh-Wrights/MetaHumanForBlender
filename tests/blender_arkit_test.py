"""Headless test of ARKit Face Shapes (Export for Other Apps):
blender -b --factory-startup --python tests/blender_arkit_test.py -- <archetype folder> <out> <template head .dna with blend shapes>

- Make ARKit Shapes on a head with blend shapes (LOD 0): a copy of each head mesh of the LOD (no helper meshes) with
  Basis and the 52 ARKit shape keys in Apple's order; each shape is the head as the live face rig poses it in Blender
  (raw controls, joints and blend shapes, the Armature modifier), the jaw and eyes included; the copy follows the
  head bone, not the face joints; the live face rig and Export to Unreal leave it alone; a second Make, and a LOD
  the head hasn't, are refused with nothing changed; undo takes the copy back.
- Export ARKit FBX writes the copies with their shape keys and a skeleton without face joints, and refuses a path
  that isn't .fbx; the scene is left as it was.
- On a character with a body (combined skeleton) at LOD 3 (joints only): the shapes move the face, and With Body
  writes the body too.
"""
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
from mfb.blender import arkit, export_ue, meshio as MIO, rig  # noqa: E402
from mfb.blender.assemble import AssembleOptions, assemble, scan_folder  # noqa: E402
from mfb.core import arkit as A  # noqa: E402

folder, out, template = sys.argv[sys.argv.index("--") + 1:][:3]
out = Path(out)
out.mkdir(parents=True, exist_ok=True)
reset_scene()
mfb.register()
results = []


def check(label, cond, detail=""):
    results.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{' - ' + detail if detail else ''}")


def refused(op) -> bool:
    try:
        return op() == {"CANCELLED"}
    except RuntimeError:                    # an operator reporting an error raises in a script
        return True


def world(obj) -> np.ndarray:
    """The object's points as the view layer evaluates them, in world space."""
    dg = bpy.context.evaluated_depsgraph_get()
    ev = obj.evaluated_get(dg)
    me = ev.to_mesh()
    co = MIO.positions(me, np.float64)
    ev.to_mesh_clear()
    m = np.array(obj.matrix_world)
    return co @ m[:3, :3].T + m[:3, 3]


def key_world(obj, name) -> np.ndarray:
    co = MIO.key_positions(obj.data.shape_keys.key_blocks[name]).astype(np.float64)
    m = np.array(obj.matrix_world)
    return co @ m[:3, :3].T + m[:3, 3]


def set_raw(arm, values: dict) -> None:
    """The face from raw attributes, each at its value, the others at 0."""
    rt = rig.runtime(arm, "head")
    root = arm.pose.bones[rig.FACE_ROOT]
    arm[rig.PROP_DRIVE] = "RAW"
    for attr in rt.raw_attrs:
        if "_q" not in attr:
            root[attr] = float(values.get(attr, 0.0))
    rig.update_rig(arm, force=True)
    bpy.context.view_layer.update()


def shape_raw(name) -> dict:
    return {c: w for c, w in A.MAPPING[name].items()}


def imported(path):
    """(meshes, armatures) an FBX file holds: read into the scene, then removed again."""
    before = set(bpy.data.objects)
    from mfb.blender.ctx import window_override
    with bpy.context.temp_override(**window_override()):
        bpy.ops.import_scene.fbx(filepath=str(path))
    new = [o for o in bpy.data.objects if o not in before]
    meshes = {o.name: ([k.name for k in o.data.shape_keys.key_blocks] if o.data.shape_keys else [],
                       MIO.basis_positions(o.data).copy(),
                       MIO.key_positions(o.data.shape_keys.key_blocks["jawOpen"]).copy()
                       if o.data.shape_keys and "jawOpen" in o.data.shape_keys.key_blocks else None,
                       {k.name: k.value for k in (o.data.shape_keys.key_blocks[1:] if o.data.shape_keys else ())
                        if k.value})
              for o in new if o.type == "MESH"}
    bones = {o.name: [b.name for b in o.data.bones] for o in new if o.type == "ARMATURE"}
    for o in new:
        bpy.data.objects.remove(o)
    return meshes, bones


TOL = 1e-5            # 0.01 mm, in metres
try:
    # ------------------------------------------------------------------ a head with blend shapes, LOD 0
    res = assemble(AssembleOptions(head_dna=template, name="T", materials=False))
    arm = res["armatures"]["head"]
    scene = bpy.context.scene
    heads = {o.data.name.split(".")[0]: o for o in arm.children if o.type == "MESH"}
    st = scene.mfb_arkit
    st.armature, st.lod = arm, 0
    objects_before = set(bpy.data.objects)
    done = bpy.ops.mfb.arkit_make()
    made = arkit.copies(arm, scene)
    parts = sorted(o[arkit.PROP_ARKIT_MESH] for o in made)
    check("Make ARKit Shapes makes a copy of each LOD 0 head mesh, without the helper meshes",
          done == {"FINISHED"} and parts == sorted(["head_lod0_mesh", "teeth_lod0_mesh", "eyeLeft_lod0_mesh",
                                                     "eyeRight_lod0_mesh", "eyelashes_lod0_mesh"]), str(parts))
    keys_ok = all([k.name for k in o.data.shape_keys.key_blocks] == ["Basis", *A.NAMES] for o in made)
    check("each copy has Basis and the 52 ARKit shape keys, named and ordered as Apple's", keys_ok)
    check("the shape keys are at 0: the copy at rest",
          all(k.value == 0.0 for o in made for k in o.data.shape_keys.key_blocks[1:]))
    copy = {o[arkit.PROP_ARKIT_MESH].split("_lod")[0]: o for o in made}
    check("the copies are in a collection of their own", all(o.users_collection[0].name == f"{arm.name} ARKit"
                                                            for o in made))
    check("the copies are parented to the rig and skinned to it by one Armature modifier",
          all(o.parent == arm and [m.object for m in o.modifiers if m.type == "ARMATURE"] == [arm] for o in made))
    check("the copies have no face joint weights: the face moves by the shape keys",
          not any(vg.name.startswith("FACIAL_") for o in made for vg in o.vertex_groups)
          and "head" in copy["head"].vertex_groups)
    check("the face rig leaves the copies alone", not set(made) & set(rig.face_meshes(arm)))
    check("Export to Unreal leaves the copies out", not set(made) & set(export_ue.export_meshes(arm, scene)[0]))
    check("the copies aren't taken for the character's own meshes",
          not any("mfb_mesh_index" in o or "mfb_dna_path" in o for o in made))
    check("the copy's Basis is the head at rest", float(np.abs(key_world(copy["head"], "Basis")
                                                             - world(heads["head_lod0_mesh"])).max()) < TOL)

    # each shape is the head as the live face rig poses it, joints and blend shapes
    for shape, mesh in (("jawOpen", "head"), ("jawOpen", "teeth"), ("eyeBlinkLeft", "head"),
                        ("mouthSmileRight", "head"), ("eyeLookInLeft", "eyeLeft"), ("eyeLookUpRight", "eyeRight"),
                        ("tongueOut", "teeth"), ("eyeBlinkLeft", "eyelashes"), ("cheekPuff", "head")):
        set_raw(arm, shape_raw(shape))
        live = world(heads[f"{mesh}_lod0_mesh"])
        gap = float(np.abs(key_world(copy[mesh], shape) - live).max())
        moved = float(np.abs(live - key_world(copy[mesh], "Basis")).max())
        check(f"{shape} on the {mesh} is the face the live rig poses", gap < TOL and moved > 1e-3,
              f"{gap * 1000:.4f} mm off, moves {moved * 1000:.1f} mm")
    set_raw(arm, {**shape_raw("jawOpen"), **shape_raw("mouthClose")})
    both = world(heads["head_lod0_mesh"])
    set_raw(arm, shape_raw("jawOpen"))
    jaw = world(heads["head_lod0_mesh"])
    gap = float(np.abs(key_world(copy["head"], "mouthClose") - key_world(copy["head"], "Basis") - (both - jaw)).max())
    check("mouthClose is what the lips-together controls add to jawOpen", gap < TOL
          and float(np.abs(both - jaw).max()) > 1e-3, f"{gap * 1000:.4f} mm off")

    # the live rig poses the face; the copy stays at rest, and follows the head bone
    set_raw(arm, shape_raw("jawOpen"))
    still = float(np.abs(world(copy["head"]) - key_world(copy["head"], "Basis")).max())
    check("the face rig posing the face doesn't move the copy", still < TOL, f"{still * 1000:.4f} mm")
    set_raw(arm, {})
    head_bone = arm.pose.bones["head"]
    head_bone.rotation_mode = "XYZ"
    head_bone.rotation_euler = (0.4, 0.2, -0.3)
    arm[rig.PROP_EDITING] = "head"          # the face rig held, so its neck correctives (RBF) leave the head be
    bpy.context.view_layer.update()
    gap = float(np.abs(world(copy["head"]) - world(heads["head_lod0_mesh"])).max())
    turned = float(np.abs(world(copy["head"]) - key_world(copy["head"], "Basis")).max())
    check("the copy follows the head bone as the head's skinning does", gap < TOL and turned > 0.01,
          f"{gap * 1000:.4f} mm off, turned {turned * 1000:.0f} mm")
    del arm[rig.PROP_EDITING]
    head_bone.rotation_euler = (0, 0, 0)
    rig.update_rig(arm, force=True)
    bpy.context.view_layer.update()

    # refused: nothing changes
    count = len(bpy.data.objects)
    check("Make again is refused while the copies are there", refused(bpy.ops.mfb.arkit_make)
          and len(bpy.data.objects) == count)

    # export
    fbx = out / "T_arkit.fbx"
    fbx.unlink(missing_ok=True)
    names_before = sorted(o.name for o in bpy.data.objects)
    slider = copy["head"].data.shape_keys.key_blocks["jawOpen"]
    slider.value = 1.0                              # left on after checking the shape: not in the file
    done = bpy.ops.mfb.arkit_export(filepath=str(fbx), with_body=True)
    check("Export ARKit FBX writes the file", done == {"FINISHED"} and fbx.is_file())
    check("the export leaves the scene as it was", sorted(o.name for o in bpy.data.objects) == names_before)
    meshes, bones = imported(fbx)
    on = {n: v[3] for n, v in meshes.items() if v[3]}
    check("a shape left on in Blender is off in the FBX, and still on in Blender", not on and slider.value == 1.0,
          f"{on}, {slider.value}")
    slider.value = 0.0
    head_fbx = [v for n, v in meshes.items() if "arkit_head" in n]
    check("the FBX holds the five copies, each with Basis and the 52 shapes",
          len(meshes) == 5 and all(v[0][1:] == list(A.NAMES) for v in meshes.values()), str(sorted(meshes)))
    if head_fbx:
        moved = float(np.abs(head_fbx[0][2] - head_fbx[0][1]).max())
        want = float(np.abs(key_world(copy["head"], "jawOpen") - key_world(copy["head"], "Basis")).max()) * 100
        check("the FBX's jawOpen moves the head as the copy's does (in centimetres)", abs(moved - want) < 1e-3,
              f"{moved:.4f} / {want:.4f} cm")
    data = fbx.read_bytes()
    check("the FBX names the meshes as the scene does", all(o.name.encode() in data for o in made)
          and b"_arkit_head.001" not in data and b"_mfb_hold" not in data)
    check("the scene's copies keep their names", sorted(o.name for o in arkit.copies(arm, scene))
          == sorted(o.name for o in made) and all(o.name.startswith("T_head_rig_arkit_") for o in made))
    skel = next(iter(bones.values()), [])
    check("the FBX's skeleton has the head and neck, and no face joints",
          len(bones) == 1 and "head" in skel and not any(b.startswith("FACIAL_") for b in skel),
          f"{len(skel)} bones")
    bad = out / "T_arkit.obj"
    check("a path that isn't .fbx is refused, nothing written",
          refused(lambda: bpy.ops.mfb.arkit_export(filepath=str(bad))) and not bad.exists())

    # undo takes the copies back
    if bpy.app.background:
        name = arm.name
        for o in made:
            bpy.data.objects.remove(o)
        bpy.data.collections.remove(bpy.data.collections[f"{name} ARKit"])
        bpy.ops.ed.undo_push(message="Before")
        done = bpy.ops.mfb.arkit_make()
        n = len(arkit.copies(bpy.data.objects[name], bpy.context.scene))
        bpy.ops.ed.undo_push(message="Make ARKit Shapes")
        bpy.ops.ed.undo()
        arm = bpy.data.objects[name]
        check("undo takes Make ARKit Shapes back", done == {"FINISHED"} and n == 5
              and not arkit.copies(arm, bpy.context.scene), str(n))

    # ------------------------------------------------------------------ a character with a body, LOD 3
    reset_scene()
    scan = scan_folder(folder)
    res = assemble(AssembleOptions(head_dna=scan.head, body_dna=scan.body, name="B", materials=False))
    arm = res["armatures"]["head"]
    scene = bpy.context.scene
    try:
        arkit.make(bpy.context, arm, 9)
        check("a LOD the head hasn't is refused, nothing made", False)
    except arkit.Refused as exc:
        check("a LOD the head hasn't is refused, nothing made", "LOD" in str(exc) and not arkit.copies(arm, scene)
              and f"{arm.name} ARKit" not in bpy.data.collections, str(exc))
    scene.mfb_arkit.lod = 3
    bpy.context.view_layer.objects.active = arm                   # Character left empty: the active object's
    done = bpy.ops.mfb.arkit_make()
    made = arkit.copies(arm, scene)
    parts = sorted(o[arkit.PROP_ARKIT_MESH] for o in made)
    check("at LOD 3: a copy of each LOD 3 head mesh", done == {"FINISHED"} and parts == sorted(
        ["head_lod3_mesh", "teeth_lod3_mesh", "eyeLeft_lod3_mesh", "eyeRight_lod3_mesh", "eyelashes_lod3_mesh"]),
        str(parts))
    head = next(o for o in made if o[arkit.PROP_ARKIT_MESH] == "head_lod3_mesh")
    moves = {n: float(np.abs(key_world(head, n) - key_world(head, "Basis")).max()) for n in A.NAMES}
    still = [n for n, v in moves.items() if v < 1e-4 and n not in ("tongueOut",)]
    check("at LOD 3 (joints only) the shapes move the face", not still and moves["jawOpen"] > 0.01,
          f"still: {still}, jawOpen {moves['jawOpen'] * 1000:.0f} mm")
    fbx = out / "B_arkit.fbx"
    fbx.unlink(missing_ok=True)
    done = bpy.ops.mfb.arkit_export(filepath=str(fbx), with_body=True)
    meshes, bones = imported(fbx)
    body = [n for n in meshes if "body" in n.lower()]
    check("With Body writes the body with the copies", done == {"FINISHED"} and len(meshes) == 5 + len(body)
          and body, str(sorted(meshes)))
    fbx2 = out / "B_arkit_head.fbx"
    fbx2.unlink(missing_ok=True)
    done = bpy.ops.mfb.arkit_export(filepath=str(fbx2), with_body=False)
    meshes, _ = imported(fbx2)
    check("without With Body, the copies only", done == {"FINISHED"} and len(meshes) == 5, str(sorted(meshes)))
except Exception:
    traceback.print_exc()
    results.append(False)
    print("[FAIL] the test raised")

print(f"\n{sum(results)}/{len(results)} passed")
sys.exit(0 if results and all(results) else 1)
