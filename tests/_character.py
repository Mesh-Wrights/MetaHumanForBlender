"""Shared by the tests that build the archetype: a fresh character, posing it, reading its hair and its joints as
Blender shows them, and running one case after another."""
import math
import sys
import tempfile
import traceback
from pathlib import Path

import bpy
import numpy as np
from mathutils import Euler

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "addon"), str(ROOT / "tests")]
from _testutil import reset_scene  # noqa: E402
import mfb  # noqa: E402
from mfb.blender import bind, meshio as MIO, rig  # noqa: E402
from mfb.blender.assemble import AssembleOptions, assemble  # noqa: E402

results = []


def check(label, cond, detail="") -> None:
    results.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{f' - {detail}' if str(detail) else ''}", flush=True)


def arguments(count: int) -> tuple[list[str], list[str]]:
    """The first `count` arguments after --, and the names of the cases to run (none: all of them)."""
    args = sys.argv[sys.argv.index("--") + 1:]
    return args[:count], args[count:]


def run(cases, only) -> None:
    """Run the cases, each on its own: one that breaks fails and doesn't hide the others. Ends the test."""
    for case in cases:
        if only and case.__name__ not in only:
            continue
        print(f"-- {case.__name__}")
        try:
            case()
        except Exception:
            traceback.print_exc()
            check(f"{case.__name__} runs", False)
    print(f"RESULT {sum(results)}/{len(results)} passed")
    sys.stdout.flush()
    if not results or not all(results):
        sys.exit(1)


def fresh() -> None:
    """An empty scene, with the add-on on."""
    if hasattr(bpy.types.Scene, "mfb_expr"):
        mfb.unregister()
    reset_scene()
    mfb.register()


def character(folder, name="C", head=True, body=True, **options) -> dict:
    """An assembled archetype: its armatures {"head", "body"} (one armature twice, unless the skeletons are split)."""
    folder = Path(folder)
    options = {"materials": False, "blend_shapes": False, "lods": {0}, **options}
    arms = assemble(AssembleOptions(head_dna=str(folder / "SKM_Face.dna") if head else "",
                                    body_dna=str(folder / "SKM_Body.dna") if body else "", name=name,
                                    **options))["armatures"]
    bpy.context.view_layer.update()
    return arms


def temp(out) -> Path:
    Path(out).mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(dir=out))


def op(name, **kw) -> tuple[bool, str]:
    """(whether the operator finished, what it said when it was refused)."""
    try:
        return "FINISHED" in getattr(bpy.ops.mfb, name)(**kw), ""
    except RuntimeError as exc:
        return False, str(exc).strip()


def select(*objects) -> None:
    """Select these objects only, the first one active, in Object Mode."""
    layer = bpy.context.view_layer
    if bpy.context.object is not None and bpy.context.object.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")
    for o in layer.objects:
        o.select_set(o in objects)
    layer.objects.active = objects[0] if objects else None


def turn(arm, bones: dict) -> None:
    """Turn joints by Euler angles in degrees."""
    for name, angles in bones.items():
        pb = arm.pose.bones[name]
        pb.rotation_mode = "XYZ"
        pb.rotation_euler = Euler([math.radians(a) for a in angles])
    bpy.context.view_layer.update()


def key_turn(arm, bone: str, angles, frames=(1, 10)) -> None:
    """Key a joint from rest at the first frame to Euler `angles` (radians) at the last."""
    pb = arm.pose.bones[bone]
    pb.rotation_mode = "XYZ"
    for frame, share in zip(frames, (0.0, 1.0)):
        pb.rotation_euler = [a * share for a in angles]
        pb.keyframe_insert("rotation_euler", frame=frame)


def shown(arm, bone: str) -> np.ndarray:
    """A joint's pose matrix as Blender shows it."""
    bpy.context.view_layer.update()
    return np.array(arm.evaluated_get(bpy.context.evaluated_depsgraph_get()).pose.bones[bone].matrix)


def strands(obj, evaluated=True) -> tuple[np.ndarray, np.ndarray]:
    """(points in world space, where each strand starts and the last ends) of a hair object."""
    ob = obj.evaluated_get(bpy.context.evaluated_depsgraph_get()) if evaluated else obj
    offsets = np.zeros(len(ob.data.curves) + 1, np.int64)
    ob.data.curve_offset_data.foreach_get("value", offsets)
    points = np.zeros(len(ob.data.points) * 3)
    ob.data.position_data.foreach_get("vector", points)
    world = np.array(ob.matrix_world)
    return points.reshape(-1, 3) @ world[:3, :3].T + world[:3, 3], offsets


def roots(obj, evaluated=True) -> np.ndarray:
    points, offsets = strands(obj, evaluated)
    return points[offsets[:-1]]


def shirt(arm, name="Shirt", gap=0.005):
    """A garment bound to the body: the body's own skin, `gap` further out."""
    body = bind.character_mesh(arm, "body")
    me = body.data.copy()
    obj = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(obj)
    obj.vertex_groups.clear()
    obj.matrix_world = body.matrix_world.copy()
    if me.shape_keys:
        obj.shape_key_clear()
    for key in list(me.keys()):
        del me[key]
    MIO.set_positions(me, MIO.positions(me, np.float64) + gap * MIO.vertex_normals(me, np.float64))
    me.update()
    bind.bind_meshes(arm, [obj])
    return obj


def pose_joint(arm, pose: str) -> tuple[str, tuple]:
    """(the joint that drives a corrective pose of the body, its rotation there as (w, x, y, z))."""
    dna = rig.runtime(arm, "body").dna
    names = [p.name for p in dna.rbf.poses]
    solver = next(s for s in dna.rbf.solvers if pose in [names[i] for i in s.pose_indices])
    n = len(solver.raw_control_indices)
    row = [names[i] for i in solver.pose_indices].index(pose)
    x, y, z, w = np.asarray(solver.raw_control_values).reshape(-1, n)[row][:4]
    return dna.definition.raw_control_names[solver.raw_control_indices[0]].split(".")[0], (w, x, y, z)
