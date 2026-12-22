"""Headless test of the Groom Binding Kit (Groom Exporter, Binding sub-panel):
blender -b --factory-startup --python tests/blender_groom_binding_test.py -- <MetaHuman folder> <out>

Assembles the archetype head, grows a small groom on its scalp and exports it with Binding on: checks the kit, the
script copy, the source FBX of a groom made on another head (a skinned mesh, where the head is, in centimetres),
that the scene is left as it was, the strand root check, how the Made On mesh is found, and that a kit that can't
be written leaves the groom exported and writes no kit.
"""
import json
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
from mfb.blender.assemble import AssembleOptions, assemble, scan_folder  # noqa: E402
from mfb.blender.bind import character_mesh  # noqa: E402
from mfb.groom import attach, binding  # noqa: E402
from mfb.groom.ui import entries_from_settings, refresh  # noqa: E402

folder, out = sys.argv[sys.argv.index("--") + 1:][:2]
out = Path(out); out.mkdir(parents=True, exist_ok=True)
reset_scene()
mfb.register()
results = []


def check(label, cond, detail=""):
    results.append(bool(cond)); print(f"[{'PASS' if cond else 'FAIL'}] {label}{' - ' + str(detail) if detail else ''}")


class Op:
    """Stands in for the operator after_export reports to."""
    def __init__(self):
        self.reports = []

    def report(self, kind, msg):
        self.reports.append((next(iter(kind)), msg))


def make_hair(name, head, count=40, surface=True):
    """Strands rooted on the head's highest vertices, 3 cm long, pointing up."""
    co = np.array([head.matrix_world @ v.co for v in head.data.vertices])
    roots = co[np.argsort(co[:, 2])[-count:]]
    cd = bpy.data.hair_curves.new(name)
    cd.add_curves([4] * len(roots))
    pts = np.repeat(roots, 4, axis=0) + np.tile(np.array([[0, 0, 0.01 * i] for i in range(4)]), (len(roots), 1))
    cd.position_data.foreach_set("vector", pts.astype(np.float32).ravel())
    if surface:
        cd.surface = head
    obj = bpy.data.objects.new(name, cd)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def counts():
    return (len(bpy.data.objects), len(bpy.data.meshes), len(bpy.data.armatures), len(bpy.data.collections),
            len(bpy.data.hair_curves))


try:
    scan = scan_folder(folder)
    res = assemble(AssembleOptions(head_dna=scan.head, name="BK", materials=False, blend_shapes=False,
                                   face_board=False, mesh_filter={"head_lod0_mesh"}))
    arm = res["armatures"]["head"]
    head = character_mesh(arm, "head")
    check("archetype head assembled", head is not None, head.name if head else "")
    hair = make_hair("Hair", head)
    ctx = bpy.context
    refresh(ctx)
    b = binding.settings(ctx)
    check("Binding settings on the scene, off by default", b is not None and not b.enabled and b.target == "FACE")
    check("Binding sub-panel under the Groom Exporter",
          getattr(bpy.types, "MFB_PT_groom_binding", None) is not None
          and bpy.types.MFB_PT_groom_binding.bl_parent_id == "MFB_PT_groom")
    entries = entries_from_settings(ctx.scene.mfb_groom)

    # --- off: only the groom ---
    tmp = tempfile.TemporaryDirectory(prefix="binding_", dir=out, ignore_cleanup_errors=True)
    d = Path(tmp.name)
    r = bpy.ops.mfb.groom_export(filepath=str(d / "Off.abc"))
    check("Binding off: only the groom", r == {"FINISHED"} and sorted(p.name for p in d.iterdir()) == ["Off.abc"],
          sorted(p.name for p in d.iterdir()))

    # --- on, made on this head ---
    b.enabled = True
    mesh, why = binding.made_on(ctx, b, entries)
    check("Made On: the hair's surface mesh", mesh == head and why == "", why)
    before = counts()
    r = bpy.ops.mfb.groom_export(filepath=str(d / "Hair.abc"))
    files = sorted(p.name for p in d.iterdir())
    check("writes the kit and the script next to the groom", r == {"FINISHED"} and {"Hair.abc", "Hair_binding.json",
          "mfb_make_groom_binding.py"} <= set(files) and "Hair_binding_source.fbx" not in files, files)
    kit = json.loads((d / "Hair_binding.json").read_text(encoding="utf-8"))
    check("kit: the groom, the face, no source", kit == {"format": "mfb_groom_binding", "version": 1,
          "groom": "Hair.abc", "target": "face", "source_fbx": None, "attribute": ""}, kit)
    check("the script is the add-on's", (d / "mfb_make_groom_binding.py").read_bytes()
          == (ROOT / "addon/mfb/ue/mfb_make_groom_binding.py").read_bytes())
    check("scene unchanged", counts() == before, f"{before} -> {counts()}")
    op = Op()
    binding.after_export(op, ctx, entries, str(d / "Hair.abc"))
    check("roots on the head: no warning, the files named",
          [k for k, _ in op.reports] == ["INFO"] and "Hair_binding.json" in op.reports[0][1], op.reports)

    # --- roots off the head ---
    hair.location.z += 0.02
    op = Op()
    binding.after_export(op, ctx, entries, str(d / "Hair.abc"))
    warn = [m for k, m in op.reports if k == "WARNING"]
    check("roots 2 cm off the head: warned, kit still written",
          len(warn) == 1 and "40 of 40 strand roots" in warn[0] and head.name in warn[0]
          and op.reports[-1][0] == "INFO", op.reports)
    hair.location.z -= 0.02

    # --- made on another head: the source FBX ---
    b.transfer, b.target = True, "BODY"
    sel = [o.name for o in ctx.view_layer.objects if o.select_get()]
    active = ctx.view_layer.objects.active
    before = counts()
    r = bpy.ops.mfb.groom_export(filepath=str(d / "Other.abc"))
    fbx = d / "Other_binding_source.fbx"
    kit = json.loads((d / "Other_binding.json").read_text(encoding="utf-8"))
    check("made on another mesh: writes <name>_binding_source.fbx, named in the kit",
          r == {"FINISHED"} and fbx.is_file() and kit["source_fbx"] == fbx.name and kit["target"] == "body", kit)
    check("scene, selection, active object and mode unchanged", counts() == before and ctx.mode == "OBJECT"
          and sorted(o.name for o in ctx.view_layer.objects if o.select_get()) == sorted(sel)
          and ctx.view_layer.objects.active == active, f"{before} -> {counts()}, mode {ctx.mode}")
    dg = ctx.evaluated_depsgraph_get()
    want = np.array([head.evaluated_get(dg).matrix_world @ v.co for v in head.evaluated_get(dg).data.vertices])
    names = set(bpy.data.objects.keys())
    bpy.ops.import_scene.fbx(filepath=str(fbx))
    new = [bpy.data.objects[n] for n in set(bpy.data.objects.keys()) - names]
    meshes = [o for o in new if o.type == "MESH"]
    arms = [o for o in new if o.type == "ARMATURE"]
    check("the FBX holds one mesh and a one-bone skeleton", len(meshes) == 1 and len(arms) == 1
          and [bn.name for bn in arms[0].data.bones] == ["root"], [o.name for o in new])
    if meshes:
        m = meshes[0]
        got = np.array([m.matrix_world @ v.co for v in m.data.vertices])
        skinned = any(md.type == "ARMATURE" for md in m.modifiers) and "root" in m.vertex_groups
        check("the mesh is skinned to it, every vertex", skinned and all(
            len(v.groups) == 1 and abs(v.groups[0].weight - 1) < 1e-6 for v in m.data.vertices))
        same = got.shape == want.shape
        scale = float(np.ptp(got[:, 2]) / np.ptp(want[:, 2])) if same and np.ptp(want[:, 2]) else 0.0
        err = float(np.abs(got / scale - want).max()) if same and scale else float("inf")
        check("the mesh is the head where it stands, every vertex", same and err < 1e-4,
              f"{len(got)} vs {len(want)} vertices, max {err * 1000:.4f} mm (read back at scale {scale:g})")
        check("written in centimetres (read back into metres unscaled, or as 100x)",
              abs(scale - 1) < 1e-3 or abs(scale - 100) < 1e-1, f"scale {scale:g}")
        uv = m.data.uv_layers[0].name if m.data.uv_layers else None
        check("the head's UVs come along (the binding matches through UV channel 0)",
              uv is not None and len(m.data.uv_layers) == len(head.data.uv_layers), uv)
    for o in new:
        data = o.data
        bpy.data.objects.remove(o)
        if isinstance(data, bpy.types.Mesh):
            bpy.data.meshes.remove(data)
        elif isinstance(data, bpy.types.Armature):
            bpy.data.armatures.remove(data)

    # --- hair attached to a posed face: the mesh is written at rest, as the groom is ---
    def source_points():
        names = set(bpy.data.objects.keys())
        bpy.ops.mfb.groom_export(filepath=str(d / "Rest.abc"))
        bpy.ops.import_scene.fbx(filepath=str(d / "Rest_binding_source.fbx"))
        new = [bpy.data.objects[n] for n in set(bpy.data.objects.keys()) - names]
        mesh = next(o for o in new if o.type == "MESH")
        co, keys = np.array([v.co[:] for v in mesh.data.vertices]), mesh.data.shape_keys
        for o in new:
            bpy.data.objects.remove(o)
        return co, keys
    head.shape_key_add(name="Basis")
    smile = head.shape_key_add(name="Smile")
    smile.data.foreach_set("co", (np.array([v.co[:] for v in head.data.vertices]) + [0, 0, 0.01]).ravel())
    smile.value = 0.0
    attach.attach(ctx, arm, [hair], "HEAD")
    at_rest, _ = source_points()
    smile.value = 1.0
    arm.pose.bones["head"].rotation_mode = "XYZ"
    arm.pose.bones["head"].rotation_euler.z = 0.6
    ctx.view_layer.update()
    posed, keys = source_points()
    check("attached hair on a posed face: the mesh is the one written at rest, without shape keys",
          posed.shape == at_rest.shape and np.abs(posed - at_rest).max() < 1e-6 and keys is None,
          f"{np.abs(posed - at_rest).max():.2e}")
    attach.detach([hair])
    smile.value = 0.0
    arm.pose.bones["head"].rotation_euler.z = 0.0
    ctx.view_layer.update()

    # --- how the Made On mesh is found ---
    hair.data.surface = None
    mesh, why = binding.made_on(ctx, b, entries)
    check("no surface, Body target: no assembled body, so it asks", mesh is None and "Made On" in why, why)
    b.target = "FACE"
    mesh, why = binding.made_on(ctx, b, entries)
    check("no surface, Face target: the scene's one assembled head", mesh == head, why)
    other = bpy.data.objects.new("Other", bpy.data.meshes.new("Other"))
    ctx.scene.collection.objects.link(other)
    hair.data.surface = head
    hair2 = make_hair("Hair2", head, 5)
    hair2.data.surface = other
    refresh(ctx)
    two = entries_from_settings(ctx.scene.mfb_groom)
    mesh, why = binding.made_on(ctx, b, two)
    check("hair on two meshes: asks which", mesh is None and "several meshes" in why and "Other" in why, why)
    b.mesh = head
    check("Made On set: that mesh", binding.made_on(ctx, b, two)[0] == head)
    b.mesh = None

    # --- a kit that can't be written: the groom is still exported, no kit ---
    d2 = Path(tempfile.mkdtemp(prefix="refused_", dir=out))
    op = Op()
    binding.after_export(op, ctx, two, str(d2 / "Two.abc"))
    check("transfer with no Made On: reported, nothing written", list(d2.iterdir()) == [] and op.reports
          and op.reports[0][0] == "WARNING" and "not its binding kit" in op.reports[0][1], op.reports)
    b.transfer, b.attribute = False, "None"
    op = Op()
    binding.after_export(op, ctx, entries, str(d2 / "Bad.abc"))
    check("attribute None: reported, nothing written", list(d2.iterdir()) == [] and "None" in op.reports[0][1],
          op.reports)
    b.attribute = "scalp"
    op = Op()
    binding.after_export(op, ctx, entries, str(d2 / "Attr.abc"))
    kit = json.loads((d2 / "Attr_binding.json").read_text(encoding="utf-8"))
    check("the binding attribute goes into the kit", kit["attribute"] == "scalp", kit)

    mfb.unregister()
    check("unregistered cleanly", not hasattr(bpy.types.Scene, "mfb_groom_binding"))
except Exception:
    traceback.print_exc()
    results.append(False)

print(f"\n{sum(results)}/{len(results)} passed")
sys.exit(0 if results and all(results) else 1)
