"""Headless test: every edit writes a working copy of its own, and no edit writes over a file in use.

blender -b --factory-startup --python tests/blender_working_copy_test.py -- <head_a.dna> <head_b.dna> <out_dir>

The Expression and Pose Editors write each edit to a new working copy of the DNA next to the .blend file, and
never write that file again. MetaHuman Creator names every head head.dna, so the two heads are copied in under
that name, in two folders. No edit may write over a file that an undo step, another .blend file, another armature
or an original uses:
  1. two .blend files in one folder, one character each, then another edit;
  2. a .blend file saved under another name;
  3. two characters in one .blend file;
  4. a character assembled from a DNA whose name already ends in _edit;
  5. undo and redo give back the DNA with the scene (in the background only: in a window, undo would stop the
     test runner);
  6. a .blend file saved with Save Copy keeps its DNA when the first file takes another edit;
  7. the working copy in use deleted while its DNA is in memory: no later edit takes its name again.
Each edit marks the DNA (its descriptor name), so a working copy shows whose edit it received.
"""
import shutil
import sys
import tempfile
from pathlib import Path

import bpy

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "addon"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _testutil import reset_scene  # noqa: E402
import mfb  # noqa: E402
from mfb.blender import pose_ui, rig  # noqa: E402
from mfb.blender.assemble import AssembleOptions, assemble  # noqa: E402
from mfb.dna.reader import read_dna  # noqa: E402

head_a, head_b, out = sys.argv[sys.argv.index("--") + 1:][:3]
Path(out).mkdir(parents=True, exist_ok=True)
out = Path(tempfile.mkdtemp(dir=out, prefix="run_"))    # the sources, .blend files and working copies: this run's
project = out / "project"
project.mkdir()
src = {}
for key, head, name in (("A", head_a, "head.dna"), ("B", head_b, "head.dna"), ("C", head_a, "head_edit.dna")):
    (out / f"src_{key}").mkdir(exist_ok=True)
    src[key] = out / f"src_{key}" / name
    shutil.copyfile(head, src[key])
results = []


def check(label, cond, detail=""):
    results.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{' - ' + detail if detail else ''}")


def build(key, blend=None):
    arm = assemble(AssembleOptions(head_dna=str(src[key]), name=key, materials=False,
                                   blend_shapes=False))["armatures"]["head"]
    if blend:
        bpy.ops.wm.save_as_mainfile(filepath=str(blend))
    return arm


def edit(arm, mark):
    """Change the working DNA and commit it, as any Pose or Expression Editor edit does."""
    pose_ui.working_dna(arm, "head").descriptor.name = mark
    pose = bpy.context.scene.mfb_pose
    pose.armature, pose.kind = arm, "head"
    pose_ui.commit(bpy.context, mark)
    path = Path(arm["mfb_head_dna"])
    check(f"'{mark}' reaches the live rig", Path(rig.runtime(arm).dna.path) == path
          and rig.runtime(arm).dna.descriptor.name == mark, path.name)
    return path


def mark(path):
    return read_dna(path, geometry=False).descriptor.name


try:
    reset_scene()
    mfb.register()

    # 1. two .blend files in one folder, both characters from a head.dna
    pa = edit(build("A", project / "a.blend"), "edit A")
    bpy.ops.wm.save_mainfile()
    reset_scene()
    pb = edit(build("B", project / "b.blend"), "edit B")
    bpy.ops.wm.save_mainfile()
    check("two .blend files in one folder: two working copies", pa != pb, f"{pa.name}, {pb.name}")
    check("a.blend's working copy keeps a.blend's edit", mark(pa) == "edit A", mark(pa))
    bpy.ops.wm.open_mainfile(filepath=str(project / "a.blend"))
    arm_a = bpy.data.objects["A_head_rig"]
    p = edit(arm_a, "edit A again")
    check("a.blend's next edit: a working copy of its own, the one before as it was",
          p not in (pa, pb) and mark(pa) == "edit A", p.name)
    check("b.blend's working copy keeps b.blend's edit", mark(pb) == "edit B", mark(pb))

    # 2. the .blend file saved under another name
    bpy.ops.wm.save_as_mainfile(filepath=str(project / "a_copy.blend"))
    pc = edit(arm_a, "edit in a_copy")
    check("saved under another name: its own working copy", pc not in (pa, pb, p), pc.name)
    check("a.blend's working copy keeps a.blend's edit", mark(p) == "edit A again", mark(p))
    pc2 = edit(arm_a, "edit in a_copy again")
    check("a_copy.blend's next edit: a working copy of its own", pc2 not in (pa, pb, p, pc)
          and mark(pc) == "edit in a_copy", pc2.name)

    # 3. a second character in the same .blend file, also from a head.dna
    pd = edit(build("B"), "edit B in a_copy")
    check("two characters in one .blend: two working copies", pd not in (pa, pb, p, pc, pc2), pd.name)
    check("the first character's working copy keeps its edit", mark(pc2) == "edit in a_copy again", mark(pc2))
    check("b.blend's working copy keeps b.blend's edit", mark(pb) == "edit B", mark(pb))

    # 4. an original DNA whose name ends in _edit
    original = src["C"].read_bytes()
    pe = edit(build("C"), "edit C")
    check("an original named *_edit.dna is not written", src["C"].read_bytes() == original and pe != src["C"],
          pe.name)
    check("its working copy goes next to the .blend", pe.parent == project, str(pe.parent))

    # 5. undo and redo: the armature names the file it had, which is as it was
    name = arm_a.name
    if bpy.app.background:
        bpy.ops.ed.undo_push(message="Before")
        pf = edit(arm_a, "edit to undo")
        bpy.ops.ed.undo_push(message="Edit")
        bpy.ops.ed.undo()
        arm_a = bpy.data.objects[name]
        check("undo: the file from before, as it was, in the editors and the live rig",
              Path(arm_a["mfb_head_dna"]) == pc2 and mark(pc2) == "edit in a_copy again"
              and pose_ui.working_dna(arm_a, "head").descriptor.name == "edit in a_copy again"
              and Path(rig.runtime(arm_a).dna.path) == pc2
              and rig.runtime(arm_a).dna.descriptor.name == "edit in a_copy again", Path(arm_a["mfb_head_dna"]).name)
        bpy.ops.ed.redo()
        arm_a = bpy.data.objects[name]
        check("redo: the edit is back", Path(arm_a["mfb_head_dna"]) == pf and mark(pf) == "edit to undo"
              and pose_ui.working_dna(arm_a, "head").descriptor.name == "edit to undo"
              and rig.runtime(arm_a).dna.descriptor.name == "edit to undo", Path(arm_a["mfb_head_dna"]).name)
        bpy.ops.ed.undo()
        arm_a = bpy.data.objects[name]
        pg = edit(arm_a, "edit after an undo")
        check("an edit after an undo: a working copy of its own, the undone one as it was",
              pg not in (pc2, pf) and mark(pf) == "edit to undo" and mark(pc2) == "edit in a_copy again", pg.name)

    # 6. Save Copy, then another edit in the first file
    held = Path(arm_a["mfb_head_dna"])
    held_bytes = held.read_bytes()
    bpy.ops.wm.save_as_mainfile(filepath=str(project / "a_saved_copy.blend"), copy=True)
    ph = edit(arm_a, "edit after Save Copy")
    check("Save Copy, then an edit: the copy's DNA is as it was saved", ph != held and held.read_bytes() == held_bytes,
          ph.name)
    bpy.ops.wm.open_mainfile(filepath=str(project / "a_saved_copy.blend"))
    check("the copy opened again names that DNA", Path(bpy.data.objects[name]["mfb_head_dna"]) == held)

    # 7. the working copy in use deleted meanwhile, its DNA in memory: no later edit takes its name
    arm_a = bpy.data.objects[name]
    pose_ui.working_dna(arm_a, "head")
    held.unlink()
    pi = edit(arm_a, "edit after its copy was deleted")
    check("the working copy in use deleted: the next edit takes another name", pi != held and not held.exists(),
          f"{pi.name}, {held.name} deleted")
    pj = edit(arm_a, "and another")
    check("nor does the edit after it, though nothing names the deleted file any more: an undo step still does",
          pj not in (held, pi) and not held.exists(), pj.name)
except Exception:
    import traceback
    traceback.print_exc()
    results.append(False)

print(f"\n{sum(results)}/{len(results)} checks passed")
sys.exit(0 if all(results) else 1)
