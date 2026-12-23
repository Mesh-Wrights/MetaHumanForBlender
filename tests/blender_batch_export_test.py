"""Headless test of Batch Export (#79). Needs no Epic data; with the ArchetypeDNA folder, it also exports real
characters and compares them with Export to Unreal.

    blender -b --factory-startup --python-exit-code 1 --python tests/blender_batch_export_test.py -- <out> [<arch>]

<arch>: the ArchetypeDNA folder, with SKM_Face.dna and SKM_Body.dna.

Builds .blend files with stand-in characters (armatures marked as assembled, with a skinned mesh), then runs the batch,
each file in a background Blender as in the window:
- the files that can be exported are, each in its folder, with the files Export to Unreal writes in the window;
- those that can't fail with their reason, and the others are exported: two rigs (Combine Skeletons off), several
  characters, none, a rig linked from another file (in the scene, or through a collection instance), a missing DNA
  file, a baked character, the rig in another scene than the one the file opens on, a file not found, not a .blend;
- a failure and a cancel over an earlier export leave its files as they were, and nothing behind;
- exported twice: the same files; a file of the folder this export didn't write is named;
- two files with the same folder, a folder name a folder can't have, nothing to write, End before Start: refused,
  nothing written;
- the open file in the list with unsaved changes: refused, unless saved first; the open file outside the list keeps its
  unsaved changes;
- the files move into the character's folder all or none;
- a Blender that hangs is stopped at the Time Limit, and the file fails; the exporting Blender runs below normal
  priority (Windows) and asks for one thread fewer than the processor has;
- an error while the timer moves the batch on stops it and cleans up;
- a Blender killed in the middle of a batch: the Blender exporting a file ends with it (with the Windows job object,
  and without it), and the next batch removes what it left, but nothing it can't tell is that: a backup, a name of
  another form, a folder without the note of who made it, another machine's, a Blender's that runs;
- a Blender that doesn't end when stopped: its staging folder is kept, and nothing starts until it ends; a status
  that can't be told: the batch still ends, cleaned up;
- only face curves for a character without a head: the file fails, with no folder; a file where a character's folder
  goes, an output folder relative to an unsaved file: refused; one relative to a saved file is kept as a full path;
- a file, an output folder and a temporary folder whose names aren't ASCII;
- the extension built and installed in a Blender of its own runs a batch from its preferences, and the list and the
  settings are still there in the next session.
The confirm dialog and the timer run in a window: tests/blender_batch_export_window_test.py.
With the ArchetypeDNA folder: two characters with their own frame ranges, then one range for all, and the same DNA,
face curves and Unreal script as Export to Unreal gives in the window, and an FBX that differs only in its time stamp.
"""
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

import bpy
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "addon"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _testutil import reset_scene  # noqa: E402
import mfb  # noqa: E402
from mfb.blender import batch_export, ctx, export_ue, hidden_skin, rig  # noqa: E402
from mfb.blender.build import follow_bones  # noqa: E402
from mfb.core import fbx_names  # noqa: E402

args = sys.argv[sys.argv.index("--") + 1:]
arch = args[1] if len(args) > 1 else ""
# Blender reads a relative library path from the drive's root. A folder of its own each run, so nothing of an earlier
# run counts
out = Path(args[0]).resolve() / "run"
shutil.rmtree(out, ignore_errors=True)
out.mkdir(parents=True, exist_ok=True)
reset_scene()
mfb.register()
results = []


def check(label, cond, detail=""):
    results.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{' - ' + str(detail) if detail != '' else ''}")


def clear():
    """Nothing left of the files built before: one empty scene."""
    sc = bpy.context.scene
    for s in list(bpy.data.scenes):
        if s != sc:
            bpy.data.scenes.remove(s)
    for coll in (bpy.data.objects, bpy.data.meshes, bpy.data.armatures, bpy.data.actions, bpy.data.collections,
                 bpy.data.materials, bpy.data.images, bpy.data.node_groups, bpy.data.shape_keys):
        for block in list(coll):
            try:
                coll.remove(block)
            except (TypeError, RuntimeError):
                pass
    for lib in list(bpy.data.libraries):
        bpy.data.libraries.remove(lib)
    sc.frame_start, sc.frame_end = 1, 250


def stand_in(name, role="combined", head_mesh=False, **props):
    """An armature marked as the Character Assembler marks its rigs, with a mesh skinned to it."""
    sc = bpy.context.scene
    arm = bpy.data.objects.new(name, bpy.data.armatures.new(name))
    sc.collection.objects.link(arm)
    arm["mfb_role"] = role
    for k, v in props.items():
        arm[k] = v
    bpy.context.view_layer.objects.active = arm
    ctx.set_mode(arm, "EDIT")
    root = arm.data.edit_bones.new("root")
    root.head, root.tail = (0, 0, 0), (0, 0, 0.2)
    spine = arm.data.edit_bones.new("spine_03")
    spine.head, spine.tail, spine.parent = (0, 0, 1), (0, 0, 1.2), root
    ctx.set_mode(arm, "OBJECT")
    me = bpy.data.meshes.new(f"{name}_skin")
    me.from_pydata([(0, 0, 1), (0.1, 0, 1), (0, 0.1, 1)], [], [(0, 1, 2)])
    ob = bpy.data.objects.new(f"{name}_skin", me)
    sc.collection.objects.link(ob)
    ob.parent = arm
    if head_mesh:
        ob["mfb_role"] = "head"
    ob.vertex_groups.new(name="spine_03").add([0, 1, 2], 1.0, "REPLACE")
    ob.modifiers.new("Armature", "ARMATURE").object = arm
    return arm


def with_selected(op, objs, **kw):
    """Run an operator with `objs` selected, the last one active."""
    with bpy.context.temp_override(selected_objects=list(objs), active_object=objs[-1], object=objs[-1]):
        return op(**kw)


def tube(xs, radius, sides=24):
    """An open tube along X, 1.4 m up."""
    verts = [(x, radius * np.cos(2 * np.pi * k / sides), 1.4 + radius * np.sin(2 * np.pi * k / sides))
             for x in xs for k in range(sides)]
    faces = [(r * sides + k, r * sides + (k + 1) % sides, (r + 1) * sides + (k + 1) % sides, (r + 1) * sides + k)
             for r in range(len(xs) - 1) for k in range(sides)]
    return verts, faces


def masked(name):
    """A character whose skin a sleeve covers, marked with Find Covered Skin: an arm, as in the Hidden Skin suite."""
    sc = bpy.context.scene
    arm = bpy.data.objects.new(name, bpy.data.armatures.new(name))
    sc.collection.objects.link(arm)
    bpy.context.view_layer.objects.active = arm
    ctx.set_mode(arm, "EDIT")
    upper = arm.data.edit_bones.new("upperarm")
    upper.head, upper.tail = (0, 0, 1.4), (0.45, 0, 1.4)
    lower = arm.data.edit_bones.new("lowerarm")
    lower.head, lower.tail, lower.parent = (0.45, 0, 1.4), (0.9, 0, 1.4), upper
    ctx.set_mode(arm, "OBJECT")
    arm["mfb_role"] = "body"
    xs = np.linspace(0.0, 0.9, 46)
    v, f = tube(xs, 0.05)
    me = bpy.data.meshes.new("body_lod0_mesh")
    me.from_pydata(v, [], f)
    body = bpy.data.objects.new("body_lod0_mesh", me)
    sc.collection.objects.link(body)
    low = np.clip((np.array(v)[:, 0] - 0.40) / 0.1, 0.0, 1.0)
    for group, weights in (("upperarm", 1 - low), ("lowerarm", low)):
        vg = body.vertex_groups.new(name=group)
        for i, w in enumerate(weights.tolist()):
            if w > 0:
                vg.add([i], w, "REPLACE")
    uvs = me.uv_layers.new(name="UVMap")
    for poly in me.polygons:                 # `side`: the seam's face ends at u = 1, not back at 0
        for loop, vert, side in zip(poly.loop_indices, poly.vertices, (0, 1, 1, 0)):
            uvs.data[loop].uv = ((poly.vertices[0] % 24 + side) / 24, 0.05 + 0.9 * v[vert][0] / 0.9)
    body["mfb_role"], body["mfb_mesh_index"] = "body", 0
    body.parent = arm
    body.modifiers.new("Armature", "ARMATURE").object = arm
    bpy.context.view_layer.update()
    sv, sf = tube(np.linspace(0.3, 0.6, 31), 0.06)
    sleeve_me = bpy.data.meshes.new("Sleeve")
    sleeve_me.from_pydata(sv, [], sf)
    sleeve = bpy.data.objects.new("Sleeve", sleeve_me)
    sc.collection.objects.link(sleeve)
    bound = with_selected(bpy.ops.mfb.bind_to_body, [sleeve], armature=arm.name)
    marked = with_selected(bpy.ops.mfb.find_covered_skin, [sleeve], armature=arm.name, margin=0.0, replace=True)
    return arm, body, bound == marked == {"FINISHED"}


def junction(link: Path, target: Path) -> bool:
    """A directory junction (Windows) or a symbolic link to a folder; False where neither can be made."""
    try:
        import _winapi
        _winapi.CreateJunction(str(target), str(link))
        return True
    except (ImportError, OSError):
        try:
            os.symlink(target, link, target_is_directory=True)
            return True
        except OSError:
            return False


def unlink_dir(link: Path) -> None:
    """Remove a junction or a symbolic link to a folder, never what it leads to."""
    if not os.path.lexists(link):
        return
    try:
        os.rmdir(link)                # a junction, or a link to a folder on Windows
    except OSError:
        os.unlink(link)               # a symbolic link elsewhere


def save(path: Path) -> Path:
    bpy.ops.wm.save_as_mainfile(filepath=str(path), copy=True)
    return path


def snapshot(folder: Path) -> dict:
    """{name: (content, time)} of what a folder holds."""
    if not folder.exists():
        return {}
    return {p.name: (hashlib.sha1(p.read_bytes()).hexdigest() if p.is_file() else "dir", p.stat().st_mtime_ns)
            for p in folder.iterdir()}


_TIMES = (b"Original|DateTime_GMT", b"LastSaved|DateTime_GMT")


def fbx_content(path: Path) -> list:
    """The nodes of an FBX, as (path, properties), but for what differs from one export to the next: the time stamps,
    and the ids, which Blender's exporter makes from Python's hash (another in each Blender). An id is numbered by
    where it first appears."""
    _, _, _, top = fbx_names._read(path)
    ids = {}
    for node in top:
        if node.name in (b"Objects", b"Documents"):
            for obj in node.children:
                if obj.props and obj.props[0][0] == ord("L"):
                    ids.setdefault(bytes(obj.props[0][1]), len(ids))
    out = []

    def walk(nodes, where):
        for n in nodes:
            here = f"{where}/{n.name.decode()}"
            if here.startswith("/FBXHeaderExtension/CreationTimeStamp/") or here == "/CreationTime":
                continue
            props = [(c, ids.get(bytes(raw), bytes(raw)) if c == ord("L") else bytes(raw)) for c, raw in n.props]
            if n.name == b"P" and props and any(props[0][1][4:] == t for t in _TIMES):
                props = props[:1]
            out.append((here, props))
            walk(n.children, here)
    walk(top, "")
    return out


def fbx_differ(a: Path, b: Path) -> list:
    """Where two FBX files differ, but for their time stamps and ids."""
    ca, cb = fbx_content(a), fbx_content(b)
    found = [x[0] for x, y in zip(ca, cb) if x != y]
    return found + (["(node count)"] if len(ca) != len(cb) else [])


def leftovers(folder: Path) -> list:
    return sorted(p.name for p in folder.iterdir() if p.name.startswith(batch_export.STAGING)) if folder.exists() \
        else []


def run(**kw):
    """Export All, as a script runs it: (operator result, the error it raised)."""
    try:
        return bpy.ops.mfb.batch_export(**kw), ""
    except RuntimeError as exc:   # an operator that reports an error raises in background mode
        return {"CANCELLED"}, str(exc)


def set_list(paths, directory, folders=None, **options):
    st = batch_export.settings()
    st.files.clear()
    batch_export.add_files(bpy.context, paths)
    for f, name in zip(st.files, folders or []):
        f.folder = name
    st.directory = str(directory)
    defaults = {"dna": True, "character": True, "animation": True, "skeleton": "FULL", "same_frames": False,
                "frame_start": 1, "frame_end": 250}
    for k, v in {**defaults, **options}.items():
        setattr(st, k, v)
    return st


def status(st, name):
    f = next(f for f in st.files if Path(f.path).name == name)
    return f.status, f.message


try:
    files = out / "files"
    files.mkdir(exist_ok=True)
    for p in files.iterdir():
        if p.is_file():
            p.unlink()

    # ------------------------------------------------------------ the files
    clear()
    stand_in("Ada_rig")
    bpy.context.scene.frame_start, bpy.context.scene.frame_end = 1, 10
    ada = save(files / "Ada.blend")
    bpy.ops.wm.open_mainfile(filepath=str(ada))     # the FBX names the file it comes from
    single = Path(tempfile.mkdtemp(prefix="single_", dir=out))
    r = bpy.ops.mfb.export_unreal(directory=str(single), armature="Ada_rig")   # the same file, in the window

    class NoFbx:
        @staticmethod
        def fbx(**kw):
            return {"CANCELLED"}
    nothing = Path(tempfile.mkdtemp(prefix="nofbx_", dir=out))
    bpy.ops.export_scene = NoFbx                     # an FBX exporter that ends without writing the file
    try:
        bpy.ops.mfb.export_unreal(directory=str(nothing), armature="Ada_rig")
        why = ""
    except RuntimeError as exc:
        why = str(exc)
    finally:
        del bpy.ops.export_scene
    check("an FBX exporter that writes nothing stops the export: the FBX is never reported as written",
          "didn't write Ada.fbx" in why and not (nothing / "Ada.fbx").exists(), why.strip()[-200:])
    rig_ada = bpy.data.objects["Ada_rig"]
    export_ue.export_character_fbx(str(nothing / "scripted.fbx"), rig_ada, [bpy.data.objects["Ada_rig_skin"]])
    check("export_character_fbx takes a path given as a str, as a script gives it",
          (nothing / "scripted.fbx").is_file())
    bpy.ops.wm.read_homefile(use_empty=True)
    clear()
    stand_in("Bea_rig")
    bpy.context.scene.frame_start, bpy.context.scene.frame_end = 5, 20
    stored = bpy.context.scene.mfb_unreal_check     # a Ready for Unreal Check run in the window, saved with the file
    stored.armature = stored.checked = bpy.data.objects["Bea_rig"]
    line = stored.lines.add()
    line.check, line.level, line.text = "DNA", "ERROR", "Missing: the head DNA"
    bea = save(files / "Bea.blend")
    stored.lines.clear()
    clear()
    body = stand_in("Sp_body_rig", role="body")
    head = stand_in("Sp_head_rig", role="head", mfb_head_dna=str(files / "head.dna"))
    follow_bones(head, body)
    split = save(files / "Split.blend")
    clear()
    stand_in("One_rig")
    stand_in("Two_rig")
    two = save(files / "Two.blend")
    clear()
    bpy.context.scene.collection.objects.link(bpy.data.objects.new("Cube", bpy.data.meshes.new("Cube")))
    empty = save(files / "Empty.blend")
    clear()
    with bpy.data.libraries.load(str(ada), link=True) as (src, dst):
        dst.objects = ["Ada_rig"]
    bpy.context.scene.collection.objects.link(dst.objects[0])
    linked = save(files / "Linked.blend")
    clear()
    holder = bpy.data.collections.new("Cast")
    bpy.context.scene.collection.children.link(holder)
    stand_in("Cy_rig")
    for o in list(bpy.context.scene.collection.objects):
        bpy.context.scene.collection.objects.unlink(o)
        holder.objects.link(o)
    cast = save(files / "Cast.blend")
    clear()
    with bpy.data.libraries.load(str(cast), link=True) as (src, dst):
        dst.collections = ["Cast"]
    inst = bpy.data.objects.new("Cast_instance", None)
    inst.instance_type, inst.instance_collection = "COLLECTION", dst.collections[0]
    bpy.context.scene.collection.objects.link(inst)
    instanced = save(files / "Instanced.blend")
    clear()
    stand_in("Nod_rig", mfb_dna_path=str(files / "moved_away.dna"))
    no_dna = save(files / "NoDna.blend")
    clear()
    stand_in("Bk_rig", head_mesh=True, mfb_head_dna=str(files / "head.dna"), mfb_bake={"strips": []})
    baked = save(files / "Baked.blend")
    clear()
    elsewhere = bpy.data.scenes.new("Second")
    arm = stand_in("Os_rig")
    for o in [arm] + list(arm.children):
        bpy.context.scene.collection.objects.unlink(o)
        elsewhere.collection.objects.link(o)
    other_scene = save(files / "OtherScene.blend")
    clear()
    stand_in("../Esc_rig")                     # a rig's name gives the files theirs: this one would leave the folder
    escape = save(files / "Escape.blend")
    clear()
    mask_rig, _, mask_ok = masked("Msk_rig")
    mask_file = save(files / "Mask.blend")
    clear()
    broken = files / "Broken.blend"
    broken.write_text("not a blend file", encoding="utf-8")
    missing = files / "Missing.blend"
    check("the files to export are written", all(p.exists() for p in (ada, bea, split, two, empty, linked, instanced,
                                                                         no_dna, baked, other_scene, broken))
          and r == {"FINISHED"})

    # ------------------------------------------------------------ one batch, every case
    exp = Path(tempfile.mkdtemp(prefix="batch_", dir=out))
    every = [ada, split, two, empty, linked, instanced, no_dna, baked, other_scene, broken, missing, escape, bea]
    st = set_list(every, exp)
    check("adding a file already in the list doesn't add it twice",
          batch_export.add_files(bpy.context, [ada, bea]) == (0, 2) and len(st.files) == len(every),
          f"{len(st.files)} files")   # Missing.blend too: it may be there by the time the batch runs
    r, msg = run()
    check("the batch runs to its end", r == {"FINISHED"}, msg)
    expect = {"Split.blend": "Combine Skeletons on", "Two.blend": "2 characters",
              "Empty.blend": "No assembled character",
              "Linked.blend": "is linked from", "Instanced.blend": "is linked from", "NoDna.blend": "moved_away.dna",
              "Baked.blend": rig.BAKED_NOTE, "OtherScene.blend": "scene Second", "Broken.blend": "can't open",
              "Missing.blend": "File not found", "Escape.blend": "rename the rig"}
    for name, why in expect.items():
        s, m = status(st, name)
        check(f"{name} fails, saying why", s == "FAILED" and why in m, f"{s}: {m}")
    s, m = status(st, "Linked.blend")
    check("a linked rig's reason names the file it comes from", "Ada.blend" in m, m)
    for name, rig_name in (("Ada.blend", "Ada"), ("Bea.blend", "Bea")):
        s, m = status(st, name)
        check(f"{name} is exported with a warning: face curves asked for a character without a head",
              s == "WARNINGS" and "has no head" in m and f"{rig_name}_rig: wrote {rig_name}.fbx" in m, f"{s}: {m}")
        check(f"{name}: the batch exports without the Ready for Unreal Check, and a check saved with the file "
              f"changes nothing", "Ready for Unreal Check" not in m, m)
    folders = sorted(p.name for p in exp.iterdir())
    check("only the characters exported have a folder, and nothing else is left behind", folders == ["Ada", "Bea"],
          folders)
    check("each folder holds what Export to Unreal writes for its character",
          sorted(p.name for p in (exp / "Ada").iterdir()) == sorted(p.name for p in single.iterdir()) == ["Ada.fbx"],
          f"{sorted(p.name for p in (exp / 'Ada').iterdir())} / {sorted(p.name for p in single.iterdir())}")
    differ = fbx_differ(exp / "Ada" / "Ada.fbx", single / "Ada.fbx")
    check("the FBX is the one Export to Unreal writes in the window, but for its time stamps and ids", not differ,
          differ[:5])
    check("a summary counts the outcomes", batch_export.summary(st) == "2 done with warnings, 11 failed",
          batch_export.summary(st))

    # ------------------------------------------------------------ again, over the earlier export
    st = set_list([ada, bea], exp, animation=False)
    before = snapshot(exp / "Ada")
    r, msg = run()
    s, m = status(st, "Ada.blend")
    after = snapshot(exp / "Ada")
    check("exported twice: the same files, written again, and nothing to warn about",
          r == {"FINISHED"} and s == "DONE" and after.keys() == before.keys()
          and all(after[n][1] != before[n][1] for n in after), f"{s}: {m}")
    (exp / "Ada" / "Ada_face_curves.json").write_text("{}", encoding="utf-8")
    run()
    s, m = status(st, "Ada.blend")
    check("a file of the folder this export didn't write is named, and left there",
          s == "WARNINGS" and "Ada_face_curves.json" in m and "don't use them" in m
          and (exp / "Ada" / "Ada_face_curves.json").exists(), f"{s}: {m}")
    (exp / "Ada" / "Ada_face_curves.json").unlink()

    # a folder where a file of the export goes: never replaced
    (exp / "Ada" / "Ada.fbx").unlink()
    (exp / "Ada" / "Ada.fbx").mkdir()
    (exp / "Ada" / "Ada.fbx" / "keep.txt").write_text("mine", encoding="utf-8")
    before = snapshot(exp / "Ada")
    run()
    s, m = status(st, "Ada.blend")
    check("a folder named like a file of the export is left, with what it holds, and the export fails",
          s == "FAILED" and "is a folder or a link" in m and snapshot(exp / "Ada") == before
          and (exp / "Ada" / "Ada.fbx" / "keep.txt").read_text(encoding="utf-8") == "mine" and not leftovers(exp),
          f"{s}: {m}")
    shutil.rmtree(exp / "Ada" / "Ada.fbx")
    run()

    # a Blender that ends badly after it wrote a result: its files aren't used
    before = snapshot(exp / "Ada")
    boot = batch_export._BOOT
    batch_export._BOOT = (
        "import json, os, sys\n"
        "job = json.load(open(sys.argv[sys.argv.index('--') + 1], encoding='utf-8'))\n"
        "open(os.path.join(job['staging'], 'Ada.fbx'), 'w').write('not the export')\n"
        "open(job['result'], 'w').write(json.dumps({'ok': True, 'armature': 'Ada_rig', 'written': ['Ada.fbx'], "
        "'warnings': []}))\n"
        "os._exit(3)\n")
    try:
        run()
    finally:
        batch_export._BOOT = boot
    s, m = status(st, "Ada.blend")
    check("a Blender that exits with an error after a result: its files aren't used, the folder is as it was",
          s == "FAILED" and "exit code 3" in m and snapshot(exp / "Ada") == before and not leftovers(exp), f"{s}: {m}")
    batch_export._BOOT = (
        "import json, os, sys\n"
        "job = json.load(open(sys.argv[sys.argv.index('--') + 1], encoding='utf-8'))\n"
        "open(os.path.join(job['staging'], 'Ada_head.dna'), 'w').write('not the export')\n"
        "open(job['result'], 'w').write(json.dumps({'ok': True, 'armature': 'Ada_rig', "
        "'written': ['Ada_head.dna', 'Ada.fbx'], 'files': ['Ada_head.dna', 'Ada.fbx'], 'warnings': []}))\n"
        "os._exit(0)\n")
    try:
        run()
    finally:
        batch_export._BOOT = boot
    s, m = status(st, "Ada.blend")
    check("a result that names a file the export didn't write: nothing is used, the folder is as it was",
          s == "FAILED" and "Ada.fbx wasn't written" in m and "left as it was" in m
          and snapshot(exp / "Ada") == before and not leftovers(exp), f"{s}: {m}")

    # one job that can't start: the others go on, and nothing is left behind
    jobs, where, options = batch_export.plan(bpy.context)
    batch = batch_export.Batch(jobs, where, options)
    shutil.rmtree(batch.work)                 # its settings can't be written for the Blender that exports a file
    batch.wait()
    check("a job that can't start fails with its reason, the batch goes on to its end, nothing left behind",
          [j.status for j in jobs] == ["FAILED", "FAILED"] and "Can't start" in jobs[0].message
          and not leftovers(exp), [(j.status, j.message) for j in jobs])

    # a failure over the earlier export
    before = snapshot(exp / "Ada")
    good = ada.read_bytes()
    ada.write_bytes(no_dna.read_bytes())     # Ada.blend now holds a character whose DNA is gone
    r, msg = run()
    s, m = status(st, "Ada.blend")
    check("a failed export leaves the files of the earlier one as they were, and nothing behind",
          s == "FAILED" and snapshot(exp / "Ada") == before and not leftovers(exp), f"{s}: {m}")
    s, m = status(st, "Bea.blend")
    check("one failure doesn't stop the others", s == "DONE", f"{s}: {m}")
    ada.write_bytes(good)

    # a cancel over the earlier export
    before = snapshot(exp / "Ada")
    jobs, where, options = batch_export.plan(bpy.context)
    seen = []
    batch = batch_export.Batch(jobs, where, options, on_change=lambda j: seen.append((Path(j.path).name, j.status)))
    batch.poll()
    proc = batch.proc
    running = proc is not None and proc.poll() is None and jobs[0].status == "RUNNING"
    batch.cancel()
    check("cancel stops the export running: its Blender ends", running and proc.poll() is not None,
          f"{running} {proc.poll() if proc else None}")
    check("cancel: the export running and those waiting are cancelled",
          [j.status for j in jobs] == ["CANCELLED", "CANCELLED"] and "left as it was" in jobs[0].message
          and "cancelled" in jobs[1].message, [(j.status, j.message) for j in jobs])
    check("a cancelled export leaves the files of the earlier one as they were, and nothing behind",
          not batch.poll() and snapshot(exp / "Ada") == before and not leftovers(exp), leftovers(exp))
    check("each change of status is told as it happens",
          seen[:3] == [("Ada.blend", "WAITING"), ("Bea.blend", "WAITING"), ("Ada.blend", "RUNNING")], seen)

    # ------------------------------------------------------------ a Blender that hangs: the Time Limit
    st = set_list([ada, bea], exp, animation=False)
    check("a file may take 30 minutes by default", abs(st.time_limit - batch_export.TIME_LIMIT) < 1e-6
          and batch_export.TIME_LIMIT == 1800.0, st.time_limit)
    before = snapshot(exp / "Ada")
    boot = batch_export._BOOT
    batch_export._BOOT = (                   # Ada's Blender hangs once it has started
        "import json, sys, time\n"
        "job = json.load(open(sys.argv[sys.argv.index('--') + 1], encoding='utf-8'))\n"
        "if job['blend'].endswith('Ada.blend'):\n"
        "    print('hanging', flush=True)\n"
        "    time.sleep(600)\n") + boot
    seen = {}

    def note(job):
        if job.status == "RUNNING" and Path(job.path).name == "Ada.blend":
            seen["pid"] = batch.proc.pid
            if os.name == "nt":
                import ctypes
                seen["priority"] = ctypes.windll.kernel32.GetPriorityClass(int(batch.proc._handle))
    try:
        jobs, where, options = batch_export.plan(bpy.context)
        batch = batch_export.Batch(jobs, where, options, on_change=note, time_limit=8.0)
        started = time.monotonic()
        batch.wait()
        took = time.monotonic() - started
    finally:
        batch_export._BOOT = boot
    check("a file still exporting after the Time Limit is stopped and fails, saying so, with its output kept",
          jobs[0].status == "FAILED" and "Time Limit" in jobs[0].message and "8 s" in jobs[0].message
          and ": hanging" in jobs[0].message and "Its output" in jobs[0].message, jobs[0].message)
    check("... its Blender ended, its folder is as it was, nothing is left in the output folder, and the next file "
          "is exported", seen.get("pid") and batch_export._alive(seen["pid"]) is False and jobs[1].status == "DONE"
          and snapshot(exp / "Ada") == before and not leftovers(exp) and took < 60, f"{took:.0f} s, {jobs[1].message}")
    check("the Blender that exports a file runs below normal priority (Windows), with one thread fewer than the "
          "processor has",
          (os.name != "nt" or seen.get("priority") == batch_export.BELOW_NORMAL_PRIORITY_CLASS)
          and batch_export.command("blender", Path("job.json"))[3:5]
          == ["--threads", str(max(1, (os.cpu_count() or 2) - 1))], seen.get("priority"))
    kept_log = batch.work
    limits = []

    class Spy(batch_export.Batch):
        def __init__(self, *a, **kw):
            limits.append(kw.get("time_limit"))
            super().__init__(*a, **kw)
    st.time_limit = 120.0
    batch_export.Batch = Spy
    try:
        r, msg = run()
    finally:
        batch_export.Batch = Spy.__mro__[1]
    check("Export All gives the batch the Time Limit of the settings", limits == [120.0] and r == {"FINISHED"},
          f"{limits} {msg}")
    check("the work folder a failure kept, with its output, is removed by the batch after it", not kept_log.exists(),
          kept_log)

    # ------------------------------------------------------------ an error while the batch runs from the timer
    st = set_list([ada, bea], exp, animation=False)
    jobs, where, options = batch_export.plan(bpy.context)
    batch = batch_export.Batch(jobs, where, options)

    def broken():
        raise RuntimeError("a fault in the batch")
    batch.poll = broken
    batch_export._active = batch
    quiet = batch_export.traceback
    batch_export.traceback = type("Quiet", (), {"print_exc": staticmethod(lambda: None)})
    try:
        again = batch_export._tick()
    finally:
        batch_export.traceback = quiet
        batch_export._active = None
    check("an error while the timer moves the batch on: it stops, its work folder is removed, nothing left behind",
          again is None and [j.status for j in jobs] == ["CANCELLED", "CANCELLED"] and not batch.work.exists()
          and not leftovers(exp), [(j.status, j.message) for j in jobs])

    # ------------------------------------------------------------ a Blender that crashed in the middle of a batch
    crash = Path(tempfile.mkdtemp(prefix="crash_", dir=out))
    temp = Path(tempfile.mkdtemp(prefix="temp_", dir=out))       # the temporary folder of these Blenders: the test's
    temp_env = dict(os.environ, TMPDIR=str(temp), TEMP=str(temp), TMP=str(temp))
    early = crash / "Ada"
    early.mkdir()
    (early / "Ada.fbx").write_text("the earlier export", encoding="utf-8")
    hang_boot = (
        "import importlib, json, sys, time\n"
        "with open(sys.argv[sys.argv.index('--') + 1], encoding='utf-8') as f:\n"
        "    job = json.load(f)\n"
        "sys.path.insert(0, job['addon_parent'])\n"
        "importlib.import_module(job['addon'] + '.blender.batch_export')._watch_parent(job)\n"
        "importlib.import_module(job['addon']).register()\n"
        "print('hanging', flush=True)\n"
        "time.sleep(600)\n")

    def killed_midway(tag, no_job=False):
        """A Blender that starts a batch and is killed (as a crash) while a file is exported: what it left."""
        info = crash / f"{tag}.json"
        script = crash / f"{tag}.py"
        script.write_text("\n".join([
            "import json, os, sys, time",
            "from pathlib import Path",
            f"sys.path.insert(0, {str(ROOT / 'addon')!r})",
            "import mfb",
            "mfb.register()",
            "from mfb.blender import batch_export as be",
            f"be._BOOT = {hang_boot!r}",
            "be._job_object = lambda: None" if no_job else "",
            f"batch = be.Batch([be.Job({str(ada)!r}, 'Ada')], Path({str(crash)!r}), {{'dna': False, 'character': True,"
            " 'animation': False, 'skeleton': 'FULL', 'frame_start': -1, 'frame_end': -1})",
            "batch.poll()",
            f"Path({str(info)!r}).write_text(json.dumps({{'child': batch.proc.pid, 'staging': str(batch.staging),"
            " 'work': str(batch.work), 'parent': os.getpid()}), encoding='utf-8')",
            "time.sleep(600)",
            ""]), encoding="utf-8")
        parent = subprocess.Popen([bpy.app.binary_path, "-b", "--factory-startup", "--python", str(script)],
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=temp_env)
        deadline = time.monotonic() + 120
        while not info.exists() and parent.poll() is None and time.monotonic() < deadline:
            time.sleep(0.2)
        left = json.loads(info.read_text(encoding="utf-8")) if info.exists() else {}
        time.sleep(3.0)                       # the exporting Blender is past its start, waiting
        parent.kill()                         # nothing of the add-on runs
        parent.wait(timeout=30)
        deadline = time.monotonic() + 20
        while left and batch_export._alive(left["child"]) is not False and time.monotonic() < deadline:
            time.sleep(0.2)
        return left

    left = killed_midway("killed")
    check("a Blender exporting a file ends when the Blender that started it is killed",
          left and batch_export._alive(left["child"]) is False, left)
    staging, work = Path(left.get("staging", "none")), Path(left.get("work", "none"))
    check("... and what it was working in is left behind, each folder holding a note of who made it",
          staging.exists() and work.exists() and (staging / batch_export.OWNER).exists(), left)
    note = (staging / batch_export.OWNER).read_text(encoding="utf-8") if staging.exists() else "{}"
    owner = json.loads(note).get("host", "")
    machine = batch_export._machine_id()
    check("... a note that names the machine by a digest, not by its name or its id",
          owner == batch_export._host() and len(owner) == 32 and machine and machine not in note.casefold()
          and platform.node().casefold() not in owner, note)
    lone = killed_midway("killed_no_job", no_job=True)          # its batch removes what the first one left
    check("... and without the Windows job object too: its own watch on that Blender ends it",
          lone and batch_export._alive(lone["child"]) is False and not staging.exists(), lone)
    staging, work = Path(lone.get("staging", "none")), Path(lone.get("work", "none"))
    pid = left.get("parent", 0)
    kept = []

    def made(where, name, owner=None, file=None):
        p = where / name
        p.mkdir()
        kept.append(p)
        if owner is not None:
            (p / batch_export.OWNER).write_text(json.dumps(owner), encoding="utf-8")
        if file:
            (p / file).write_text("keep me", encoding="utf-8")
        return p
    host = batch_export._host()
    here = {"format": 1, "host": host, "kind": batch_export.STAGING}
    was = tempfile.tempdir
    try:
        tempfile.tempdir = str(temp)
        made(crash, f"{batch_export.STAGING}{batch_export.BACKUP}{pid}_abcdefgh", file="Ada.fbx")    # a backup
        made(crash, f"{batch_export.STAGING}{batch_export.BACKUP}{pid}_hollow00")                    # an empty one
        made(crash, f"{batch_export.STAGING}0_abcdef", file="Ada.fbx")           # as tempfile named one before this
        made(crash, f"{batch_export.STAGING}{pid}_family00", file="photo.jpg")   # no note, though named as ours
        made(crash, f"{batch_export.STAGING}{pid}_another0", {**here, "host": host + "-other", "pid": pid},
             "Ada.fbx")                                                          # another machine's, shared folder
        made(crash, f"{batch_export.STAGING}{os.getppid()}_runs0000", {**here, "pid": os.getppid()}, "Ada.fbx")
        made(crash, f"{batch_export.STAGING}²_abcdefgh", file="x")               # names that aren't process ids
        made(crash, f"{batch_export.STAGING}{'9' * 25}_abcdefgh", file="x")
        made(temp, f"{batch_export.WORK}²_abcdefgh", file="x")
        made(temp, f"{batch_export.WORK}{'9' * 25}_abcdefgh", file="x")
        made(temp, f"{batch_export.WORK}0_family00", file="photo.jpg")
        made(crash, f"{batch_export.STAGING}{pid}_samename", {**here, "host": platform.node().casefold(), "pid": pid},
             "Ada.fbx")                                       # a machine with this one's name, but not its id
        st = set_list([bea], crash, animation=False)
        r, msg = run()
        check("the next batch removes what the killed one left: its staging and its work folders",
              r == {"FINISHED"} and lone and not staging.exists() and not work.exists(), msg)
        check("... but nothing it can't tell is a folder this machine's batches made for a Blender that has ended: "
              "backups, names of another form or without the note, another machine's (one with this one's name "
              "too), a Blender's that runs",
              all(p.exists() for p in kept) and all((p / "Ada.fbx").exists() for p in kept[:1] + kept[4:6])
              and (early / "Ada.fbx").read_text(encoding="utf-8") == "the earlier export",
              [p.name for p in kept if not p.exists()])
    finally:
        tempfile.tempdir = was
        for p in kept:
            shutil.rmtree(p, ignore_errors=True)
    ended = batch_export._mkdtemp(batch_export.STAGING, crash)           # a folder of a Blender that has ended
    note = json.loads((ended / batch_export.OWNER).read_text(encoding="utf-8"))
    batch_export._in_use.discard(str(ended))
    gone = ended.with_name(f"{batch_export.STAGING}{pid}_{ended.name[-8:]}")
    ended.rename(gone)
    (gone / batch_export.OWNER).write_text(json.dumps({**note, "pid": pid}), encoding="utf-8")
    host_was = batch_export._HOST
    try:
        batch_export._HOST = ""                   # a machine whose id can't be read
        batch_export.sweep(crash)
        unknown = gone.exists()
    finally:
        batch_export._HOST = host_was
    batch_export.sweep(crash)
    check("a machine whose id can't be read sweeps nothing: the folder of a Blender that has ended is kept, and "
          "removed once the id is known", unknown and not gone.exists(), gone.name)

    # ------------------------------------------------------------ a Blender that can't watch the one that started it
    boot_was = batch_export._BOOT
    batch_export._BOOT = boot_was.replace("    job = json.load(f)\n", "    job = json.load(f)\njob['parent'] = 0\n")
    try:
        st = set_list([bea], exp, animation=False)
        before = snapshot(exp / "Bea")
        r, msg = run()
    finally:
        batch_export._BOOT = boot_was
    s, m = status(st, "Bea.blend")
    check("a Blender that can't watch the Blender that started it doesn't export: the file fails, saying so, and "
          "its folder is as it was", s == "FAILED" and "wouldn't end with this one" in m
          and snapshot(exp / "Bea") == before and not leftovers(exp), f"{s}: {m}")

    # ------------------------------------------------------------ a Blender that doesn't stop when it is told to
    class Stubborn:
        """A process that outlives the kill until told otherwise."""
        pid = 4242
        ended = False

        def kill(self):
            pass

        def poll(self):
            return 0 if Stubborn.ended else None

        def wait(self, timeout=None):
            if not Stubborn.ended:
                raise subprocess.TimeoutExpired("blender", timeout)
            return 0
    st = set_list([ada, bea], exp, animation=False)
    jobs, where, options = batch_export.plan(bpy.context)
    batch = batch_export.Batch(jobs, where, options)
    wait_was, batch_export.STOP_WAIT = batch_export.STOP_WAIT, 0.1
    try:
        batch.current = 0
        batch.staging = batch_export._mkdtemp(batch_export.STAGING, exp)
        (batch.staging / "Ada.fbx").write_text("being written", encoding="utf-8")
        batch.proc = Stubborn()
        batch._set(0, "RUNNING")
        batch.cancel()
        held = batch.staging, batch.stopping[0][1] if batch.stopping else None
        waits = batch.poll()
        check("a Blender that hasn't ended once stopped: its staging folder is kept, and nothing else starts until "
              "it ends", waits and held[1] is not None and held[1].exists() and jobs[1].status == "CANCELLED"
              and batch.proc is None, [(j.status, j.message) for j in jobs])
        Stubborn.ended = True
        check("... then its folder is removed and the batch ends", not batch.poll() and held[1] is not None
              and not held[1].exists()
              and not leftovers(exp) and not batch.work.exists(), leftovers(exp))
        for count in (2, 1):           # the Time Limit reached, by a Blender that doesn't stop either
            Stubborn.ended = False
            st = set_list([ada, bea][:count], exp, animation=False)
            jobs, where, options = batch_export.plan(bpy.context)
            batch = batch_export.Batch(jobs, where, options, time_limit=0.5)
            batch.current = 0
            batch.staging = batch_export._mkdtemp(batch_export.STAGING, exp)
            (batch.staging / "Ada.fbx").write_text("being written", encoding="utf-8")
            batch.proc = Stubborn()
            batch.started = time.monotonic() - 1.0
            batch._set(0, "RUNNING")
            held = batch.stopping[0][1] if batch.poll() and batch.stopping else None
            check(f"the Time Limit reached by a Blender that doesn't stop ({count} file{'s' * (count > 1)}): the file "
                  "fails, its staging folder is kept, and nothing else starts and the batch doesn't end until it does",
                  held is not None and held.exists() and batch.poll() and batch.proc is None
                  and jobs[0].status == "FAILED" and all(j.status == "WAITING" for j in jobs[1:])
                  and batch.work.exists(), [(j.status, j.message[:60]) for j in jobs])
            Stubborn.ended = True
            batch.time_limit = 300.0           # the next file, a real export, has the time it needs
            batch.wait()
            check(f"... then its folder is removed and the batch goes on to its end ({count})",
                  held is not None and not held.exists() and all(j.status == "DONE" for j in jobs[1:])
                  and not leftovers(exp), [(j.status, j.message[:60]) for j in jobs])
            batch_export._remove(batch.work)
        give_was, batch_export.STOP_GIVE_UP = batch_export.STOP_GIVE_UP, 0.3
        try:
            for how in ("cancel", "abort"):       # a Blender that still runs once the batch gives up waiting for it
                Stubborn.ended = False
                st = set_list([ada], exp, animation=False)
                jobs, where, options = batch_export.plan(bpy.context)
                batch = batch_export.Batch(jobs, where, options)
                batch.current = 0
                batch.staging = batch_export._mkdtemp(batch_export.STAGING, exp)
                (batch.staging / "Ada.fbx").write_text("being written", encoding="utf-8")
                held = batch.staging
                batch.proc = Stubborn()
                batch._set(0, "RUNNING")
                if how == "cancel":
                    batch.cancel()
                    time.sleep(0.4)
                    ended = not batch.poll()
                else:
                    batch.abort()
                    ended = True
                watched = [entry for entry in batch_export._orphans if entry[1] == held]
                batch_export.sweep(exp)
                check(f"a Blender still running when the batch gives up waiting ({how}): the batch ends, the Blender "
                      "is still watched, and its staging folder kept, a sweep included",
                      ended and watched and held.exists() and str(held) in batch_export._in_use
                      and (how == "abort" or "didn't stop" in jobs[0].message), jobs[0].message[-160:])
                Stubborn.ended = True
                check(f"... then its folder is removed once it ends ({how})",
                      batch_export._reap_orphans() is None and not held.exists() and not batch_export._orphans
                      and str(held) not in batch_export._in_use and not leftovers(exp), leftovers(exp))
        finally:
            batch_export.STOP_GIVE_UP = give_was
        Stubborn.ended = False                    # one given up on that ends while the next file exports
        orphan = batch_export._mkdtemp(batch_export.STAGING, exp)
        batch_export._adopt(Stubborn(), orphan)
        st = set_list([bea], exp, animation=False)
        jobs, where, options = batch_export.plan(bpy.context)
        batch = batch_export.Batch(jobs, where, options)
        batch.poll()
        Stubborn.ended = True
        batch.poll()
        check("... and one that ends while the next file exports: its folder is removed then, not after",
              jobs[0].status == "RUNNING" and not orphan.exists() and not batch_export._orphans,
              [(j.status, j.message[:60]) for j in jobs])
        batch.wait()
    finally:
        batch_export.STOP_WAIT = wait_was

    # ------------------------------------------------------------ telling a status fails
    st = set_list([ada, bea], exp, animation=False)
    jobs, where, options = batch_export.plan(bpy.context)
    calls = []

    def fails(job):
        calls.append(job.status)
        if job.status != "WAITING":
            raise RuntimeError("the list can't be told")
    batch = batch_export.Batch(jobs, where, options, on_change=fails)
    batch_export._active = batch
    quiet = batch_export.traceback
    batch_export.traceback = type("Quiet", (), {"print_exc": staticmethod(lambda: None)})
    try:
        while batch_export._tick() is not None:
            time.sleep(0.1)
    finally:
        batch_export.traceback = quiet
    check("a status that can't be told, while the batch runs and again while it stops: the batch ends, cleaned up, "
          "and another can start", batch_export._active is None and not batch.work.exists() and not leftovers(exp)
          and "RUNNING" in calls and batch.proc is None, calls)
    batch_export._active = None

    # ------------------------------------------------------------ nothing to write, a file where a folder goes
    nothing = Path(tempfile.mkdtemp(prefix="nothing_", dir=out))
    st = set_list([ada], nothing, dna=False, character=False, animation=True)
    r, msg = run()
    s, m = status(st, "Ada.blend")
    check("only face curves, for a character without a head: the file fails, nothing written, no folder made",
          s == "FAILED" and "nothing was written" in m and "has no head" in m and not any(nothing.iterdir()),
          f"{s}: {m}")
    try:
        bpy.ops.mfb.batch_export()
        raised = ""
    except RuntimeError as exc:
        raised = str(exc)
    check("a script sees the batch fail when no file was exported: the operator raises, saying so",
          r == {"CANCELLED"} and "no file was exported" in raised, raised.strip())
    (nothing / "Cid").write_text("a file, not a folder", encoding="utf-8")
    st = set_list([ada], nothing, folders=["Cid"], animation=False)
    r, msg = run()
    check("a file where a character's folder goes: refused before the start, nothing written",
          r == {"CANCELLED"} and "is a file, where the folder Cid goes" in msg
          and sorted(p.name for p in nothing.iterdir()) == ["Cid"], msg.strip())

    # ------------------------------------------------------------ an output folder relative to the open file
    elsewhere = out / "elsewhere"
    elsewhere.mkdir(exist_ok=True)
    shutil.copyfile(bea, elsewhere / "Bea.blend")
    bpy.ops.wm.open_mainfile(filepath=str(ada))
    st = set_list([ada, bea], exp, animation=False)
    st.directory = "//exports"
    kept = st.directory
    st.directory = "//exports/"
    kept_slash = st.directory
    bpy.ops.wm.open_mainfile(filepath=str(elsewhere / "Bea.blend"))
    st = set_list([ada, bea], kept, animation=False)    # as the preferences keep it (this suite's list is the window's)
    _, where, _ = batch_export.plan(bpy.context)
    st.directory = "//exports"
    here = st.directory
    check("an output folder given relative to the open file is kept as the full path it names then, whichever file "
          "is open later", kept == str(files / "exports") and kept_slash == os.path.join(str(files / "exports"), "")
          and where == files / "exports" and here == str(elsewhere / "exports"), f"{kept} / {kept_slash} / {where}")
    bpy.ops.wm.read_homefile(use_empty=True)
    clear()
    st = set_list([ada, bea], exp, animation=False)
    st.directory = "//exports"
    r, msg = run()
    check("... and one set while the open file isn't saved stays relative, and is refused",
          st.directory == "//exports" and r == {"CANCELLED"} and "relative to a file" in msg, msg.strip())

    # ------------------------------------------------------------ names that aren't ASCII
    uni = out / "Dossier été ünï"
    uni.mkdir(exist_ok=True)
    clear()
    stand_in("Zoë_rig")
    zoe = save(uni / "Zoë Ann.blend")
    clear()
    exp_u = out / "Sortie ñ"
    temp_u = out / "Temp ø"
    temp_u.mkdir(exist_ok=True)
    was = tempfile.tempdir
    tempfile.tempdir = str(temp_u)            # the work folder, and the job file the Blender started is given
    try:
        st = set_list([zoe, bea], exp_u, animation=False)
        r, msg = run()
    finally:
        tempfile.tempdir = was
    s, m = status(st, "Zoë Ann.blend")
    check("a file and folders whose names aren't ASCII: exported to the folder named after the file",
          r == {"FINISHED"} and s == "DONE" and st.files[0].folder == "Zoë Ann"
          and sorted(p.name for p in (exp_u / "Zoë Ann").iterdir()) == ["Zoë.fbx"] and "Zoë_rig: wrote Zoë.fbx" in m
          and status(st, "Bea.blend")[0] == "DONE", f"{s}: {m}")
    check("... and nothing left behind, in the output folder or the temporary one",
          not leftovers(exp_u) and not any(temp_u.iterdir()), sorted(p.name for p in temp_u.iterdir()))

    # ------------------------------------------------------------ the body mask of Hidden Skin
    check("a character with covered skin marked is built", mask_ok)
    bpy.ops.wm.open_mainfile(filepath=str(mask_file))
    window = Path(tempfile.mkdtemp(prefix="window_", dir=out))
    r = bpy.ops.mfb.export_unreal(directory=str(window), armature="Msk_rig", dna=False, animation=False)
    bpy.ops.wm.read_homefile(use_empty=True)
    clear()
    st = set_list([mask_file], exp, dna=False, animation=False)
    run()
    s, m = status(st, "Mask.blend")
    names = sorted(p.name for p in (exp / "Mask").iterdir())
    check("the batch writes the body mask, as Export to Unreal does in the window",
          r == {"FINISHED"} and s == "DONE" and names == sorted(p.name for p in window.iterdir())
          == ["Msk.fbx", "Msk_body_hidden_faces.png"]
          and (exp / "Mask" / "Msk_body_hidden_faces.png").read_bytes()
          == (window / "Msk_body_hidden_faces.png").read_bytes(), f"{s}: {m} {names}")
    first_mask = (exp / "Mask" / "Msk_body_hidden_faces.png").read_bytes()
    bpy.ops.wm.open_mainfile(filepath=str(mask_file))
    body = bpy.data.objects["body_lod0_mesh"]
    group, _ = hidden_skin.mark_of(body)
    group.add([r * 24 + k for r in (21, 22, 23) for k in range(10, 15)], 0.0, "REPLACE")   # painted bare by hand
    bpy.ops.wm.save_mainfile()
    window2 = Path(tempfile.mkdtemp(prefix="window_", dir=out))
    r = bpy.ops.mfb.export_unreal(directory=str(window2), armature="Msk_rig", dna=False, animation=False)
    bpy.ops.wm.read_homefile(use_empty=True)
    clear()
    st = set_list([mask_file], exp, dna=False, animation=False)
    run()
    s, m = status(st, "Mask.blend")
    painted = (exp / "Mask" / "Msk_body_hidden_faces.png").read_bytes()
    check("a mark corrected by hand: the batch writes its mask, as the window does, and the note says so",
          r == {"FINISHED"} and s == "DONE" and "changed by hand since Find Covered Skin" in m
          and painted == (window2 / "Msk_body_hidden_faces.png").read_bytes() and painted != first_mask,
          f"{r} {s}: {m}; as the window's: {painted == (window2 / 'Msk_body_hidden_faces.png').read_bytes()}, "
          f"changed: {painted != first_mask}")
    bpy.ops.wm.open_mainfile(filepath=str(mask_file))
    body = bpy.data.objects["body_lod0_mesh"]
    group, _ = hidden_skin.mark_of(body)
    body.vertex_groups.remove(group)
    del body[hidden_skin.PROP_MARK]
    bpy.ops.wm.save_mainfile()
    bpy.ops.wm.read_homefile(use_empty=True)
    clear()
    st = set_list([mask_file], exp, dna=False, animation=False)
    run()
    s, m = status(st, "Mask.blend")
    check("the mark gone: the mask of the earlier export is left, and named for that character",
          s == "WARNINGS" and "Msk_body_hidden_faces.png" in m and "don't use them" in m
          and (exp / "Mask" / "Msk_body_hidden_faces.png").exists(), f"{s}: {m}")

    # ------------------------------------------------------------ refused before the start
    fresh = out / "refused"

    def refused(label, why, **kw):
        r, msg = run()
        check(label, r == {"CANCELLED"} and why in msg and not fresh.exists(), msg.strip())

    set_list([ada, bea], fresh, folders=["Ada", "ada"])
    refused("two files with the same folder (as Windows compares names): refused, nothing written", "same folder")
    set_list([ada, bea], fresh, folders=["Ada", "a/b"])
    refused("a folder name with a separator: refused", "can't name a folder")
    set_list([ada, bea], fresh, folders=["Ada", "CON"])
    refused("a folder name Windows keeps for itself: refused", "on Windows")
    set_list([ada, bea], fresh, folders=["Ada", "  "])
    refused("no folder name: refused", "no folder name")
    set_list([ada, bea], fresh, dna=False, character=False, animation=False)
    refused("nothing to write: refused", "Nothing to write")
    set_list([ada, bea], fresh, same_frames=True, frame_start=10, frame_end=5)
    refused("one range for all, End before Start: refused", "before Start")
    st = set_list([bea], exp, animation=False, same_frames=True, frame_start=10, frame_end=5)
    r, msg = run()
    check("End before Start, with face curves off: the range doesn't count", r == {"FINISHED"}
          and status(st, "Bea.blend")[0] == "DONE", msg)
    alias, outside = exp / "Alias", out / "outside"
    outside.mkdir(exist_ok=True)
    try:
        if junction(alias, exp / "Ada") and junction(exp / "Away", outside):
            set_list([ada, bea], exp, folders=["Ada", "Alias"])
            r, msg = run()
            check("two folder names that lead to one folder through a junction: refused", r == {"CANCELLED"}
                  and "through a link or a junction" in msg, msg.strip())
            before = snapshot(outside)
            set_list([ada], exp, folders=["Away"])
            r, msg = run()
            check("a folder that leads out of the output folder: refused, nothing written there", r == {"CANCELLED"}
                  and "outside" in msg and snapshot(outside) == before, msg.strip())
        else:
            print("(no junction or link can be made here: folders that lead elsewhere not checked)")
    finally:
        unlink_dir(alias)
        unlink_dir(exp / "Away")
    late = exp / "Late"
    set_list([ada, bea], exp, folders=["Ada", "Late"], animation=False)
    jobs, where, options = batch_export.plan(bpy.context)
    seen = {}

    def link_late(job):               # once Ada's files are in place, Bea's folder becomes a junction to Ada's
        if Path(job.path).name == "Ada.blend" and job.status in ("DONE", "WARNINGS") and not seen:
            seen["ada"] = snapshot(exp / "Ada")
            seen["made"] = junction(late, exp / "Ada")
    try:
        batch_export.Batch(jobs, where, options, on_change=link_late).wait()
        if seen.get("made"):
            check("a folder made a junction to another's during the batch: that file fails, the other's files stay",
                  jobs[1].status == "FAILED" and "leads to the folder of Ada.blend" in jobs[1].message
                  and snapshot(exp / "Ada") == seen["ada"] and not leftovers(exp),
                  [(j.status, j.message) for j in jobs])
    finally:
        unlink_dir(late)
    set_list([ada], "")
    r, msg = run()
    check("no output folder: refused", r == {"CANCELLED"} and "output folder" in msg, msg.strip())
    set_list([], fresh)
    refused("an empty list: refused", "Add .blend files")

    # ------------------------------------------------------------ the open file
    clear()
    stand_in("Ada_rig")
    bpy.context.scene.frame_start, bpy.context.scene.frame_end = 1, 10
    bpy.ops.wm.save_as_mainfile(filepath=str(ada))                  # Ada.blend is now the open file
    hat = bpy.data.objects.new("Hat", bpy.data.meshes.new("Hat"))
    bpy.context.scene.collection.objects.link(hat)
    hat.data.from_pydata([(0, 0, 1), (0.1, 0, 1), (0, 0.1, 1)], [], [(0, 1, 2)])
    hat.parent = bpy.data.objects["Ada_rig"]
    bpy.ops.ed.undo_push(message="Hat")                            # as an edit in the window: the file is changed
    st = set_list([ada], exp, animation=False)
    before = snapshot(exp / "Ada")
    r, msg = run()
    check("the open file in the list, with unsaved changes: refused, nothing written",
          r == {"CANCELLED"} and "unsaved changes" in msg and snapshot(exp / "Ada") == before and bpy.data.is_dirty,
          msg.strip())
    other_way = out / "files_alias"
    try:
        if junction(other_way, files):
            set_list([other_way / "Ada.blend"], exp, animation=False)
            r, msg = run()
            check("the open file listed through a junction to its folder, with unsaved changes: refused too",
                  r == {"CANCELLED"} and "unsaved changes" in msg, msg.strip())
    finally:
        unlink_dir(other_way)
    st = set_list([ada], exp, animation=False)
    r, msg = run(save_open=True)
    s, m = status(st, "Ada.blend")
    on_disk = out / "Ada_as_saved.blend"                  # Blender won't read the open file as a library
    shutil.copyfile(ada, on_disk)
    with bpy.data.libraries.load(str(on_disk)) as (saved_data, _):
        kept = list(saved_data.objects)
    check("saved first when asked, then exported as saved, the unsaved mesh included",
          r == {"FINISHED"} and s == "WARNINGS" and "skin weights" in m and "Hat" in m and "Hat" in kept
          and b"Hat" in (exp / "Ada" / "Ada.fbx").read_bytes(), f"{r} {s}: {m!r}, on disk {kept}")
    hat.location.x = 1.0                                           # unsaved, and Ada.blend out of the list
    bpy.ops.ed.undo_push(message="Move")
    names = sorted(o.name for o in bpy.data.objects)
    st = set_list([bea], exp, animation=False)
    r, msg = run()
    check("the open file outside the list keeps its unsaved changes",
          r == {"FINISHED"} and bpy.data.is_dirty and hat.location.x == 1.0 and bpy.data.filepath == str(ada)
          and sorted(o.name for o in bpy.data.objects) == names, msg)
    bpy.ops.wm.read_homefile(use_empty=True)
    clear()

    # ------------------------------------------------------------ all or none
    box = Path(tempfile.mkdtemp(prefix="commit_", dir=out))
    staging, final = box / ".mfb_batch_x", box / "Ada"
    staging.mkdir()
    final.mkdir()
    (staging / "a.fbx").write_text("new a", encoding="utf-8")
    (staging / "b.dna").write_text("new b", encoding="utf-8")
    (final / "a.fbx").write_text("old a", encoding="utf-8")
    (final / "c.json").write_text("old c", encoding="utf-8")
    real_replace = batch_export.os.replace

    class Locked:
        def replace(self, src, dst):
            if Path(src).name == "b.dna" and Path(src).parent == staging:
                raise PermissionError(13, "The file is open in another program", str(dst))
            real_replace(src, dst)

        def __getattr__(self, name):
            return getattr(os, name)
    batch_export.os = Locked()
    try:
        batch_export.commit(staging, final)
        raised = ""
    except OSError as exc:
        raised = str(exc)
    finally:
        batch_export.os = os
    check("a file that can't be moved: the folder is as it was, the new files still to commit",
          raised and {p.name: p.read_text() for p in final.iterdir()} == {"a.fbx": "old a", "c.json": "old c"}
          and sorted(p.name for p in staging.iterdir()) == ["a.fbx", "b.dna"]
          and sorted(p.name for p in box.iterdir()) == [".mfb_batch_x", "Ada"], raised)
    extra = batch_export.commit(staging, final)
    check("then committed: the new files in place of the old, and the file it didn't bring named",
          {p.name: p.read_text() for p in final.iterdir()} == {"a.fbx": "new a", "b.dna": "new b", "c.json": "old c"}
          and extra == ["c.json"] and sorted(p.name for p in box.iterdir()) == [".mfb_batch_x", "Ada"], extra)

    class Unlistable(type(final)):
        def iterdir(self):
            raise PermissionError(13, "Access is denied", str(self))
    (staging / "d.txt").write_text("new d", encoding="utf-8")
    extra = batch_export.commit(staging, Unlistable(final))
    check("the files in place, and the folder can't be listed then: the export stands, nothing named",
          extra is None and (final / "d.txt").read_text() == "new d", extra)

    (staging / "a.fbx").write_text("newer a", encoding="utf-8")
    (staging / "b.dna").write_text("newer b", encoding="utf-8")

    class Stuck:
        def replace(self, src, dst):
            src = Path(src)
            if src.name == "b.dna" and src.parent == staging:
                raise PermissionError(13, "The file is open in another program", str(dst))
            if src.parent.name.startswith(batch_export.STAGING) and src.parent != staging:
                raise PermissionError(13, "The file is open in another program", str(dst))   # from the backup
            real_replace(src, dst)

        def __getattr__(self, name):
            return getattr(os, name)
    batch_export.os = Stuck()
    try:
        batch_export.commit(staging, final)
        raised = None
    except batch_export.Stuck as exc:
        raised = exc
    except OSError as exc:
        raised = f"not Stuck: {exc}"
    finally:
        batch_export.os = os
    backups = [p for p in box.iterdir() if p.name.startswith(batch_export.STAGING) and p != staging]
    check("an earlier file that can't go back: the error says where it is, and it is kept there",
          isinstance(raised, batch_export.Stuck) and len(backups) == 1 and str(backups[0]) in str(raised)
          and (backups[0] / "a.fbx").read_text() == "new a", raised)

    box2 = Path(tempfile.mkdtemp(prefix="commit_", dir=out))
    staging2, final2 = box2 / ".mfb_batch_y", box2 / "Bea"
    staging2.mkdir()
    final2.mkdir()
    (staging2 / "a.fbx").write_text("new a", encoding="utf-8")         # a file the folder didn't hold
    (staging2 / "b.dna").write_text("new b", encoding="utf-8")
    (final2 / "b.dna").write_text("old b", encoding="utf-8")

    class Clinging:
        def replace(self, src, dst):
            src, dst = Path(src), Path(dst)
            if src.parent == staging2 and src.name == "b.dna":
                raise PermissionError(13, "The file is open in another program", str(dst))
            if src.parent == final2 and dst.parent == staging2:
                raise PermissionError(13, "The file is open in another program", str(src))
            real_replace(src, dst)

        def remove(self, path):
            raise PermissionError(13, "The file is open in another program", str(path))

        def __getattr__(self, name):
            return getattr(os, name)
    batch_export.os = Clinging()
    try:
        batch_export.commit(staging2, final2)
        raised = None
    except batch_export.Stuck as exc:
        raised = exc
    except OSError as exc:
        raised = f"not Stuck: {exc}"
    finally:
        batch_export.os = os
    check("a new file that can't be taken out again: the error names it, and the earlier files are back",
          isinstance(raised, batch_export.Stuck) and "the new a.fbx couldn't be taken out" in str(raised)
          and {p.name: p.read_text() for p in final2.iterdir()} == {"a.fbx": "new a", "b.dna": "old b"}
          and sorted(p.name for p in box2.iterdir()) == [".mfb_batch_y", "Bea"], raised)

    # ------------------------------------------------------------ the installed extension, in a Blender of its own
    ext = Path(tempfile.mkdtemp(prefix="extension_", dir=out))
    (ext / "user").mkdir()          # Blender uses the real user folder, preferences and all, when this one isn't there
    env = dict(os.environ, BLENDER_USER_RESOURCES=str(ext / "user"))
    exe = bpy.app.binary_path
    built = subprocess.run([exe, "--factory-startup", "--command", "extension", "build", "--source-dir",
                            str(ROOT / "addon" / "mfb"), "--output-dir", str(ext)], env=env, capture_output=True,
                           text=True, errors="replace")
    zips = sorted(ext.glob("mfb-*.zip"))
    installed = subprocess.run([exe, "--command", "extension", "install-file", "-r", "user_default", "-e",
                                str(zips[0]) if zips else "none"], env=env, capture_output=True, text=True,
                               errors="replace")
    check("the extension builds and installs in a user folder of its own", zips and installed.returncode == 0,
          (built.stdout + built.stderr + installed.stdout + installed.stderr)[-400:])
    session = ext / "session.py"
    session.write_text('''
import json, sys
import bpy
args = sys.argv[sys.argv.index("--") + 1:]
step, blend, where, report = args
name = "bl_ext.user_default.mfb"
info = {"enabled": name in bpy.context.preferences.addons}
be = sys.modules.get(name + ".blender.batch_export")
if be is not None:
    st = be.settings()
    info["in_preferences"] = be._prefs_batch() is not None and st == be._prefs_batch()
    if step == "1":
        st.files.clear()
        be.add_files(bpy.context, [blend])
        st.files[0].folder = "Kept"
        st.directory, st.dna, st.animation, st.skeleton = where, False, False, "FULL"
        bpy.ops.mfb.batch_export()
        bpy.ops.wm.save_userpref()
    info["files"] = [(f.path, f.folder, f.status, f.message) for f in st.files]
    info["settings"] = [st.directory, st.dna, st.animation]
open(report, "w", encoding="utf-8").write(json.dumps(info))
''', encoding="utf-8")
    reports = []
    for step in ("1", "2"):
        rep = ext / f"report{step}.json"
        ran = subprocess.run([exe, "-b", "--python-exit-code", "1", "--python", str(session), "--", step, str(bea),
                              str(ext / "out"), str(rep)], env=env, capture_output=True, text=True, errors="replace")
        reports.append(json.loads(rep.read_text(encoding="utf-8")) if rep.exists() else
                       {"error": (ran.stdout + ran.stderr)[-600:]})
    first, second = reports
    check("the installed extension is enabled, and keeps the list in its preferences",
          first.get("enabled") and first.get("in_preferences"), first)
    got = first.get("files", [[None] * 4])[0]
    check("the installed extension's batch exports the file, from a Blender of its own",
          got[2] == "DONE" and sorted(p.name for p in (ext / "out" / "Kept").iterdir()) == ["Bea.fbx"], got)
    check("the list and the settings are there in the next session",
          second.get("in_preferences") and [f[:3] for f in second.get("files", [])] == [[str(bea), "Kept", "DONE"]]
          and second.get("settings") == [str(ext / "out"), False, False], second)
    bpy.ops.wm.open_mainfile(filepath=str(bea))
    bea_window = Path(tempfile.mkdtemp(prefix="window_", dir=out))
    bpy.ops.mfb.export_unreal(directory=str(bea_window), armature="Bea_rig", dna=False, animation=False)
    bpy.ops.wm.read_homefile(use_empty=True)
    clear()
    kept = ext / "out" / "Kept" / "Bea.fbx"
    differ = fbx_differ(kept, bea_window / "Bea.fbx") if kept.exists() else ["no FBX"]
    check("the installed extension's FBX is the window's, but for its time stamps and ids", not differ, differ[:5])

    # ------------------------------------------------------------ real characters
    if arch:
        from mfb.blender.assemble import AssembleOptions, assemble, scan_folder
        clear()
        scan = scan_folder(arch)
        res = assemble(AssembleOptions(head_dna=scan.head, body_dna=scan.body, name="Real", materials=False))
        arm = res["armatures"]["head"]
        board = bpy.data.objects[arm[rig.PROP_BOARD_NAME]]
        sc = bpy.context.scene
        jaw = board.pose.bones["CTRL_C_jaw"]
        sc.frame_set(1)
        jaw.location.y = 0
        jaw.keyframe_insert("location", index=1, frame=1)
        sc.frame_set(10)
        jaw.location.y = board["mfb_board_unit"]
        jaw.keyframe_insert("location", index=1, frame=10)
        sc.frame_set(1)
        sc.frame_start, sc.frame_end = 1, 10
        real = save(files / "Real.blend")
        sc.frame_start, sc.frame_end = 5, 20
        real2 = save(files / "Real2.blend")
        bpy.ops.wm.open_mainfile(filepath=str(real))     # as the window has it: the FBX names the file
        window = Path(tempfile.mkdtemp(prefix="window_", dir=out))
        r = bpy.ops.mfb.export_unreal(directory=str(window), armature="Real_rig")
        real_rig = bpy.data.objects["Real_rig"]
        body_dna = real_rig[rig.PROP_BODY_DNA]
        real_rig[rig.PROP_BODY_DNA] = str(files / "moved_body.dna")      # the body rig's DNA, gone
        nobody = Path(tempfile.mkdtemp(prefix="nobody_", dir=out))
        try:
            r3, why = bpy.ops.mfb.export_unreal(directory=str(nobody), armature="Real_rig", dna=False), ""
        except RuntimeError as exc:
            r3, why = {"CANCELLED"}, str(exc)
        real_rig[rig.PROP_BODY_DNA] = body_dna
        check("face curves without the DNA files: a body DNA the body rig can't read stops the export first, with "
              "nothing written", r3 == {"CANCELLED"} and "moved_body.dna" in why and not any(nobody.iterdir()),
              why.strip())
        bpy.ops.wm.read_homefile(use_empty=True)        # the batch's Blenders hold the characters, not this one
        clear()
        exp = Path(tempfile.mkdtemp(prefix="real_", dir=out))
        st = set_list([real, real2], exp)
        r2, msg = run()
        got = {n: status(st, n) for n in ("Real.blend", "Real2.blend")}
        check("real characters: both exported", r == r2 == {"FINISHED"}
              and all(s == "DONE" for s, _ in got.values()), got)
        names = sorted(p.name for p in (exp / "Real").iterdir())
        check("the same files as Export to Unreal in the window", names == sorted(p.name for p in window.iterdir())
              == ["Real.fbx", "Real_body.dna", "Real_face_curves.json", "Real_head.dna", "mfb_import_face_curves.py"],
              names)
        same = [n for n in names if n != "Real.fbx" and (exp / "Real" / n).read_bytes() == (window / n).read_bytes()]
        check("the DNA files, the face curves and the Unreal script are the window's, byte for byte",
              len(same) == 4, same)
        differ = fbx_differ(exp / "Real" / "Real.fbx", window / "Real.fbx")
        check("the FBX is the window's, but for its time stamps and ids", not differ, differ[:5])

        def frames(folder):     # the files are named after the rig, in the folder named after the .blend file
            return json.loads((exp / folder / "Real_face_curves.json").read_text(encoding="utf-8"))

        f1, f2 = frames("Real"), frames("Real2")
        check("each file over its own frame range",
              (f1["frame_start"], f1["frame_end"], len(f1["times"])) == (1, 10, 10)
              and (f2["frame_start"], f2["frame_end"], len(f2["times"])) == (5, 20, 16),
              f"{f1['frame_start']}-{f1['frame_end']}, {f2['frame_start']}-{f2['frame_end']}")
        st = set_list([real, real2], exp, same_frames=True, frame_start=2, frame_end=4)
        run()
        f1, f2 = frames("Real"), frames("Real2")
        check("one range for all", all((f["frame_start"], f["frame_end"], len(f["times"])) == (2, 4, 3)
                                       for f in (f1, f2)), f"{f1['frame_start']}-{f1['frame_end']}")
    else:
        print("(no ArchetypeDNA folder: real characters not exported)")
except Exception:
    traceback.print_exc()
    check("no exception", False)

print(f"\n{sum(results)}/{len(results)} passed")
if not all(results):
    sys.exit(1)
