"""Headless test: Ctrl+Z gives back the DNA with the scene (#81).

blender -b --factory-startup --python tests/blender_undo_dna_test.py -- <head_with_blendshapes.dna> <out_dir>

Every edit writes a working copy of its own, so undo gives the armature back the path of the file it had before the
edit, and that file is as it was. Each case comes after a first edit, so the character already has a working copy:
  1. Apply Sculpt, Ctrl+Z, Apply Sculpt again on the same sculpt (Keep Combinations, then Carry Into Combinations),
     then on a corrected one: the face has the last sculpt, once, as the DNA file and the editors' DNA do;
  2. undo, then redo: the DNA file, the editors' DNA and the live rig give the face the scene shows;
  3. an undone edit that added a shape key: Sculpt Expression and Apply Sculpt still work;
  4. Run Joints Matching twice, then Ctrl+Z: the joints in the DNA and the bones are those of one run;
  5. Export to Unreal after Ctrl+Z of an Apply Sculpt: the exported DNA, the FBX morph target and the scene have the
     shape from before, and the DNA the joints of one run.
Undo would stop a test runner in a window, so this test runs in the background only.
"""
import sys
import tempfile
import traceback
from pathlib import Path

import bpy
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "addon"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _testutil import reset_scene  # noqa: E402
import mfb  # noqa: E402
from mfb.blender import export_ue, expression_ui as XU  # noqa: E402
from mfb.core import expression as X  # noqa: E402
from mfb.blender.assemble import AssembleOptions, assemble  # noqa: E402
from mfb.dna.reader import read_dna  # noqa: E402

head_path, out = sys.argv[sys.argv.index("--") + 1:][:2]
Path(out).mkdir(parents=True, exist_ok=True)
out = Path(tempfile.mkdtemp(dir=out, prefix="run_"))    # the .blend, its working copies and the export: this run's
ctx = bpy.context
results = []
TOL_MM = 0.05                                           # a face against its sculpt, as blender_expression_test


def check(label, cond, detail=""):
    results.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{' - ' + detail if detail else ''}")


# after an undo, every Python reference to Blender data is stale: these look everything up again
def arm():
    return bpy.data.objects[ARM]


def st():
    return ctx.scene.mfb_expr


def head():
    return XU._head_mesh(arm())


def path():
    return Path(arm()["mfb_head_dna"])


def pick(name):
    st().expr_index = [e.name for e in st().expressions].index(name)


def control(name):
    return next(e.control for e in st().expressions if e.name == name)


def face(name):
    """The head in an expression, in its own space (metres)."""
    head().hide_set(False)
    pick(name)
    bpy.ops.mfb.expr_preview()
    return XU._evaluated_coords(ctx, head())


def off_mm(a, b):
    return float(np.abs(a - b).max() * 1000)


def sculpt(name, move):
    """Sculpt Expression on `name`, then the lower quarter of the face `move` metres forward. Returns the sculpt
    mesh's name, its points and the points it started from."""
    pick(name)
    st().mode = "EXPRESSION"
    if bpy.ops.mfb.expr_sculpt() != {"FINISHED"}:
        raise RuntimeError(f"Sculpt Expression refused {name}")
    obj = next(o for o in ctx.scene.objects if o.get("mfb_sculpt_for") == control(name))
    base = np.zeros(len(obj.data.vertices) * 3, np.float32)
    obj.data.vertices.foreach_get("co", base)
    base = base.reshape(-1, 3)
    return obj.name, reshape(obj.name, base, move), base


def reshape(name, base, move):
    """Put a sculpt mesh's lower quarter `move` metres in front of `base`."""
    co = base.copy()
    co[co[:, 2] < np.percentile(co[:, 2], 25), 1] -= move
    obj = bpy.data.objects[name]
    obj.data.vertices.foreach_set("co", co.ravel())
    obj.data.update()
    return co


def shape(name, file=None):
    """An expression's first blend shape on the head LOD 0 mesh (cm), from a DNA file or the editors' DNA."""
    mi = int(head()["mfb_mesh_index"])
    dna = read_dna(file, meshes={mi}) if file else XU._dna(arm())
    return X.target_delta(dna, mi, X.channels_for(dna, control(name))[0])


def channels(file=None):
    dna = read_dna(file, geometry=False) if file else XU._dna(arm())
    return len(dna.definition.blend_shape_channel_names)


def joints(file=None):
    dna = read_dna(file, geometry=False) if file else XU._dna(arm())
    return np.asarray(dna.definition.neutral_translations, np.float64)


def bones():
    return np.array([b.head_local[:] for b in arm().data.bones])


def undo(message):
    bpy.ops.ed.undo_push(message=message)
    bpy.ops.ed.undo()


try:
    if not bpy.app.background:
        raise RuntimeError("run this test in the background (blender -b): undo stops a test runner in a window")
    reset_scene()
    bpy.ops.wm.save_as_mainfile(filepath=str(out / "undo_dna.blend"))     # working copies go next to it
    mfb.register()
    ARM = assemble(AssembleOptions(head_dna=head_path, name="U", materials=False))["armatures"]["head"].name
    st().armature = arm()
    bpy.ops.mfb.expr_refresh()
    graph = XU._graph(arm())
    names = {e.name: e for e in st().expressions}
    TARGET = next(n for n in ("mouthCornerPullL", "jawOpen") if n in names and X.channels_for(XU._dna(arm()),
                                                                                              names[n].control))
    BARE = next((e.name for e in sorted(st().expressions, key=lambda e: (e.name != "eyeLidPressL", e.is_psd))
                 if not X.channels_for(XU._dna(arm()), e.control) and XU._poseable(arm(), graph, e.control)), None)

    # a first edit: from here on the character has a working copy of its own
    sculpt("jawOpen", 0.001)
    bpy.ops.mfb.expr_apply_sculpt()
    check("a first edit makes a working copy", path().stem.endswith("_edit"), path().name)

    # ---------------------------------------------- 1, 2. Apply Sculpt, Ctrl+Z, Apply Sculpt again; undo and redo
    for propagation in ("KEEP", "CARRY"):
        st().propagation = propagation
        file0, shape0, face0 = path(), shape(TARGET, path()), face(TARGET)
        name, co, base = sculpt(TARGET, 0.01)
        bpy.ops.ed.undo_push(message="Sculpt")
        bpy.ops.mfb.expr_apply_sculpt()
        file1, shape1 = path(), shape(TARGET, path())
        off1 = off_mm(face(TARGET), co)
        check(f"{propagation}: Apply Sculpt gives the face its sculpt, in a working copy of its own, the one before "
              f"as it was", off1 < TOL_MM and file1 != file0 and np.array_equal(shape(TARGET, file0), shape0)
              and np.abs(shape1 - shape0).max() > 0.5, f"{off1:.3f} mm off, {file1.name}")
        undo("Apply Sculpt")
        back = face(TARGET)
        check(f"{propagation}: Ctrl+Z gives back the DNA too: the file from before, in the editors and the live rig",
              path() == file0 and np.array_equal(shape(TARGET), shape0) and off_mm(back, face0) < 1e-3,
              f"{path().name}, the face {off_mm(back, face0):.4f} mm from before")
        bpy.ops.mfb.expr_apply_sculpt()                 # on the same sculpt, back with the undo
        file2, shape2 = path(), shape(TARGET, path())
        off2 = off_mm(face(TARGET), co)
        twice = np.abs((shape2 - shape0) - 2 * (shape1 - shape0)).max()
        check(f"{propagation}: Apply Sculpt again on the same sculpt: the change is there once, not twice",
              off2 < TOL_MM and np.abs(shape2 - shape1).max() < 1e-4 and np.array_equal(shape(TARGET), shape2),
              f"{off2:.3f} mm off the sculpt; {np.abs(shape2 - shape1).max():.4f} cm from the first apply, "
              f"{twice:.4f} cm from twice the change")
        if propagation == "KEEP":
            bpy.ops.ed.undo_push(message="Apply Sculpt again")
            bpy.ops.ed.undo()
            bpy.ops.ed.redo()
            back = face(TARGET)
            check("redo: the edit is back, in the file, the editors and the live rig", path() == file2
                  and np.array_equal(shape(TARGET), shape2) and off_mm(back, co) < TOL_MM,
                  f"{path().name}, {off_mm(back, co):.3f} mm off the sculpt")
            continue
        undo("Apply Sculpt again")
        half = reshape(name, base, 0.005)                  # the sculpt corrected to half the move
        bpy.ops.mfb.expr_apply_sculpt()
        off3 = off_mm(face(TARGET), half)
        check("a corrected sculpt applied after Ctrl+Z: the face has the corrected sculpt, not both",
              off3 < TOL_MM and np.abs(shape(TARGET, path()) - shape0).max() < 0.75 * np.abs(shape1 - shape0).max(),
              f"{off3:.3f} mm off the sculpt")

    # -------------------------------------------------------------- 3. an undone edit that added a shape key
    if BARE is None:                                    # not a failure: the case can't happen with this head
        print("[INFO] not checked: an undone edit that added a shape key (every expression of this head has one)")
    else:
        n0, keys0 = channels(), len(head().data.shape_keys.key_blocks)
        name, _, _ = sculpt(BARE, 0.005)
        bpy.ops.ed.undo_push(message="Sculpt")
        bpy.ops.mfb.expr_apply_sculpt()
        added = channels() == n0 + 1 and len(head().data.shape_keys.key_blocks) == keys0 + 1
        undo("Apply Sculpt")
        check(f"Ctrl+Z after Apply Sculpt added a shape key ({BARE}): the DNA has no blend shape for it any more",
              added and channels() == n0 and channels(path()) == n0
              and len(head().data.shape_keys.key_blocks) == keys0, f"{channels()} channels, {n0} before")
        bpy.data.objects.remove(bpy.data.objects[name])
        try:
            _, co, _ = sculpt(TARGET, 0.002)
            done = bpy.ops.mfb.expr_apply_sculpt()
            why = ""
        except RuntimeError as exc:                     # an operator's ERROR report raises in the background
            done, why = None, str(exc)
        check("then Sculpt Expression and Apply Sculpt still work",
              done == {"FINISHED"} and off_mm(face(TARGET), co) < TOL_MM, why or f"{off_mm(face(TARGET), co):.3f} mm")

    # ----------------------------------------------------------- 4. Run Joints Matching twice, then Ctrl+Z
    bpy.ops.mfb.expr_neutral()
    st().mode, st().match_joints = "NEUTRAL", False
    XU._set_basis(head(), XU._basis_coords(head()) + np.float32([0, 0, 0.001]))   # the shape keys follow, as in Edit Mode
    bpy.ops.mfb.expr_apply_neutral()                    # the face 1 mm up, its joints where they were
    st().mode, st().match_joints = "JOINTS", True
    bpy.ops.mfb.expr_match_joints()
    once, once_bones, file1 = joints(path()), bones(), path()
    bpy.ops.ed.undo_push(message="Run Joints Matching")
    bpy.ops.mfb.expr_match_joints()
    moved = np.abs(joints(path()) - once).max()
    undo("Run Joints Matching again")
    check("Joints Matching twice, then Ctrl+Z: the joints in the DNA and the bones are those of one run",
          moved > 0.01 and path() == file1 and np.array_equal(joints(path()), once) and np.array_equal(joints(), once)
          and np.allclose(bones(), once_bones, atol=1e-7), f"the second run moved them {moved:.3f} cm more")

    # ------------------------------------------------- 5. Export to Unreal after Ctrl+Z of an Apply Sculpt
    name, _, _ = sculpt(TARGET, 0.01)
    bpy.ops.ed.undo_push(message="Sculpt")
    before, file5 = shape(TARGET), path()
    bpy.ops.mfb.expr_apply_sculpt()
    undone = np.abs(shape(TARGET) - before).max()       # what the undone apply changed, at its largest (cm)
    undo("Apply Sculpt")
    bpy.data.objects.remove(bpy.data.objects[name])
    folder, base = out / "export", ARM.removesuffix("_head_rig")
    bpy.ops.mfb.export_unreal(directory=str(folder), armature=ARM, character=True, animation=False, dna=True)
    mi = int(head()["mfb_mesh_index"])
    exported = read_dna(folder / f"{base}_head.dna", meshes={mi})
    channel = X.channels_for(exported, control(TARGET))[0]
    cm = XU._cm_per_unit(exported)
    in_dna = X.target_delta(exported, mi, channel)
    morph = export_ue.morph_target_name(exported.definition.mesh_names[mi],
                                        exported.definition.blend_shape_channel_names[channel])
    off = float(np.abs(in_dna - before).max() * cm)
    check("Export to Unreal after Ctrl+Z: the DNA has the shape from before at every vertex, and the joints of one run",
          path() == file5 and undone * cm > 0.5 and off < 1e-5
          and np.array_equal(joints(folder / f"{base}_head.dna"), once),
          f"{morph}: {off:.6f} cm from before, the undone apply changed it by up to {undone * cm:.3f} cm")
    reset_scene()                                       # last: the FBX read back in an empty scene
    bpy.ops.import_scene.fbx(filepath=str(folder / f"{base}.fbx"))
    found = [(o, kb) for o in bpy.data.objects if o.type == "MESH" and o.data.shape_keys
             for kb in o.data.shape_keys.key_blocks if kb.name == morph]
    apart, detail = None, f"{len(found)} morph targets named {morph}"
    if len(found) == 1 and len(found[0][1].data) == len(in_dna):
        o, kb = found[0]
        co, rest = (np.zeros(len(kb.data) * 3, np.float32) for _ in range(2))
        kb.data.foreach_get("co", co)
        kb.relative_key.data.foreach_get("co", rest)
        in_fbx = (co - rest).reshape(-1, 3) @ np.array(o.matrix_world.to_3x3()).T * 100   # world space, cm
        # each vertex's move, by length: the axes of the FBX and of the DNA differ, the lengths don't
        apart = float(np.abs(np.linalg.norm(in_fbx, axis=1) - np.linalg.norm(in_dna * cm, axis=1)).max())
        detail = f"{apart:.5f} cm apart at most, of {np.linalg.norm(in_dna * cm, axis=1).max():.3f} cm"
    check("and the FBX morph target moves each vertex as far as the DNA does", apart is not None and apart < 1e-3,
          detail)
except Exception:
    traceback.print_exc()
    results.append(False)
print(f"RESULT {sum(results)}/{len(results)} passed")
sys.exit(0 if results and all(results) else 1)
