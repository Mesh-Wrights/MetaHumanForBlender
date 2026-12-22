"""Headless test of Clean Up DNA Copies (blender/dna_cleanup.py, core/dna_cleanup.py):

blender -b --factory-startup --python-exit-code 1 --python tests/blender_dna_cleanup_test.py --
    <out> [<archetype folder>]

1. Without Epic data: fake DNA files, and .blend files Blender saves itself, whose objects name them in the custom
   properties the editors use: a file, its backup (.blend1), a compressed copy (zstd) naming one in mfb_wrap_from, a
   copy in a sub-folder naming one by a relative path; what the open file names unsaved, and what undo can go back to
   (pose_ui._seen). Scan lists each with what uses it; Move Unused moves only the unused working copies, and refuses
   when a .blend file can't be read or has been saved since the scan. The panel, the menu entry, a new file and
   unregistering.
2. With the archetype folder: a character assembled and edited (real working copies, pose_ui.commit), saved twice:
   the copy the file uses, the one only its backup uses, and an edit never saved, which is in use until the session
   that made it ends, then moved.
"""
import shutil
import sys
import tempfile
import traceback
from pathlib import Path

import bpy

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "addon"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _testutil import reset_scene  # noqa: E402
import mfb  # noqa: E402
from mfb.blender import dna_cleanup as C, menu, pose_ui  # noqa: E402
from mfb.core import dna_cleanup as D  # noqa: E402

args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
out = Path(args[0] if args else tempfile.gettempdir()) / "dna_cleanup"
arch = Path(args[1]) if len(args) > 1 else None
out.mkdir(parents=True, exist_ok=True)
out = Path(tempfile.mkdtemp(dir=out, prefix="run_"))
results = []


def check(label, cond, detail=""):
    results.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{' - ' + str(detail) if detail != '' else ''}")


def st():
    return bpy.context.window_manager.mfb_dna_cleanup


def listed():
    return {f.name: (f.status, f.detail) for f in st().files}


def scan(folder="", subfolders=True):
    st().folder, st().subfolders = str(folder), subfolders
    return bpy.ops.mfb.dna_cleanup_scan()


def move():
    try:
        return bpy.ops.mfb.dna_cleanup_move(), ""
    except RuntimeError as exc:              # an operator's error report
        return {"CANCELLED"}, str(exc)


class Recorder:
    """Stands in for a UILayout: records operators, labels and icons a draw function adds."""

    def __init__(self, log):
        object.__setattr__(self, "log", log)

    def __getattr__(self, name):
        def call(*a, **kw):
            self.log.append((name, a[0] if a and isinstance(a[0], str) else kw.get("text", ""), kw.get("icon")))
            return self
        return call

    def __setattr__(self, name, value):
        pass


def drawn():
    log = []
    C.draw(Recorder(log), bpy.context)
    icons = set(bpy.types.UILayout.bl_rna.functions["label"].parameters["icon"].enum_items.keys())
    return log, [i for _, _, i in log if i and i not in icons]


def fake_dna(folder, names):
    for i, name in enumerate(names):
        (folder / name).write_bytes(b"DNA fake " + bytes(1000 * (i + 1)))


def part_one():
    project = out / "project"
    (project / "versions").mkdir(parents=True)
    names = ["a.dna", "a_edit.dna", "a_edit_2.dna", "a_edit_3.dna", "a_edit_4.dna", "a_edit_5.dna", "a_edit_6.dna",
             "b_edit.dna"]
    fake_dna(project, names)
    p = {n: str(project / n) for n in names}
    reset_scene()
    bpy.context.preferences.filepaths.save_version = 1
    rig = bpy.data.objects.new("Rig", None)
    bpy.context.scene.collection.objects.link(rig)
    rig["mfb_head_dna"] = p["a_edit_2.dna"]
    bpy.ops.wm.save_as_mainfile(filepath=str(project / "Hero.blend"))
    rig["mfb_head_dna"] = p["a_edit.dna"]
    bpy.ops.wm.save_mainfile()
    check("Blender saved Hero.blend and its backup", (project / "Hero.blend1").exists())
    rig["mfb_wrap_from"] = {"dna": p["a_edit_3.dna"], "was": "0" * 64}
    bpy.ops.wm.save_as_mainfile(filepath=str(project / "Old.blend"), copy=True, compress=True)
    del rig["mfb_wrap_from"]
    check("Old.blend is compressed (zstd)", (project / "Old.blend").read_bytes()[:4] == D.ZSTD_MAGIC)
    rig["mfb_body_dna"] = "//../b_edit.dna"
    bpy.ops.wm.save_as_mainfile(filepath=str(project / "versions" / "Hero_v2.blend"), copy=True)
    del rig["mfb_body_dna"]
    rig["mfb_head_dna_original"] = p["a_edit_4.dna"]        # named now, not saved
    pose_ui._seen.add(pose_ui._key(p["a_edit_5.dna"]))       # an undo step could go back to it
    check("the open file is still Hero.blend", Path(bpy.data.filepath) == project / "Hero.blend")

    log, bad = drawn()
    check("before a scan, the panel offers Scan, not Move Unused", ("operator", "mfb.dna_cleanup_scan", "VIEWZOOM")
          in log and not any(e[1] == "mfb.dna_cleanup_move" for e in log), log)
    check("an empty folder is the open file's", scan() == {"FINISHED"} and st().scanned == str(project), st().scanned)
    got = listed()
    print("   ", "\n    ".join(f"{n}: {s} - {d}" for n, (s, d) in sorted(got.items())))
    check("every DNA file is listed", sorted(got) == sorted(names), sorted(got))
    check("the copy the file uses: in use, by the open file, Hero.blend and the compressed copy",
          got["a_edit.dna"] == (D.IN_USE, "in use by the open file; also by Hero.blend, Old.blend, "
          "versions/Hero_v2.blend"), got["a_edit.dna"])
    check("the copy only the backup uses: kept as only by backups", got["a_edit_2.dna"] == (
        D.BACKUPS, "only by the backup Hero.blend1"), got["a_edit_2.dna"])
    check("a zstd .blend file's mfb_wrap_from counts", got["a_edit_3.dna"] == (D.IN_USE, "in use by Old.blend"),
          got["a_edit_3.dna"])
    check("a relative path from a sub-folder counts", got["b_edit.dna"] == (
        D.IN_USE, "in use by versions/Hero_v2.blend"), got["b_edit.dna"])
    check("what the open file names unsaved counts", got["a_edit_4.dna"] == (D.IN_USE, "in use by the open file"),
          got["a_edit_4.dna"])
    check("what undo can go back to counts, and says it is free after a restart", got["a_edit_5.dna"][0] == D.IN_USE
          and "restart" in got["a_edit_5.dna"][1], got["a_edit_5.dna"])
    check("the unused copy: not used", got["a_edit_6.dna"] == (D.UNUSED_STATUS, "not used by the files scanned"))
    check("the original is left alone", got["a.dna"][0] == D.NOT_COPY)
    check("the summary counts them", "5 in use, 1 only by backups, 1 not used" in st().summary, st().summary)
    log, bad = drawn()
    check("the panel: the list, Move Unused with how many and how much", any(
        e[0] == "template_list" for e in log) and any(e[1] == "mfb.dna_cleanup_move" for e in log), log)
    check("every icon the panel draws exists", not bad, bad)
    check("the panel says a .blend file elsewhere may still use one", any(
        "another" in e[1] for e in log if e[0] == "label"))

    scan(subfolders=False)
    check("without sub-folders, the copy only a sub-folder's file uses is not used",
          listed()["b_edit.dna"][0] == D.UNUSED_STATUS)

    # in a window, Scan reads from a timer (_tick): what the panel shows meanwhile, and Cancel
    C._scanner = D.Scanner(project, True)
    log, bad = drawn()
    check("while scanning: the progress and Cancel, not Scan", any(e[1] == "mfb.dna_cleanup_cancel" for e in log)
          and not any(e[1] == "mfb.dna_cleanup_scan" for e in log) and any(
              e[1].startswith("Reading ") for e in log if e[0] == "label") and not bad, log)
    check("Scan and Move Unused are greyed out while it reads", not bpy.ops.mfb.dna_cleanup_scan.poll()
          and not bpy.ops.mfb.dna_cleanup_move.poll())
    while C._tick() is not None:
        pass
    check("the timer reads the folder and fills the list", not C.scanning() and len(st().files) == len(names)
          and listed()["a_edit_6.dna"][0] == D.UNUSED_STATUS)
    C._scanner = D.Scanner(project, True)
    bpy.ops.mfb.dna_cleanup_cancel()
    while C._tick() is not None:
        pass
    done, why = move()
    check("cancelled: said so, and Move Unused moves nothing", st().summary.startswith("Scan cancelled")
          and done == {"CANCELLED"} and "cancelled" in why and not (project / D.UNUSED).exists(), why)

    (project / "Broken.blend").write_bytes(b"not a blend file at all")
    scan()
    done, why = move()
    check("a .blend file that can't be read: Move Unused refused, naming it, nothing moved", done == {"CANCELLED"}
          and "Broken.blend" in why and not (project / D.UNUSED).exists(), why)
    log, _ = drawn()
    check("the panel says why, in red", any("Broken.blend" in e[1] for e in log if e[0] == "label"))
    (project / "Broken.blend").unlink()

    scan()
    bpy.ops.wm.save_mainfile()
    done, why = move()
    check("Hero.blend saved since the scan: refused, nothing moved", done == {"CANCELLED"} and "Hero.blend" in why
          and "Scan again" in why and not (project / D.UNUSED).exists(), why)

    scan()
    got = listed()
    check("saved, the open file's name is in Hero.blend now", got["a_edit_4.dna"] == (
        D.IN_USE, "in use by the open file; also by Hero.blend"), got["a_edit_4.dna"])
    check("and the backup has what Hero.blend had", got["a_edit.dna"][1] == "in use by the open file; also by "
          "Hero.blend, Old.blend, versions/Hero_v2.blend; and by the backup Hero.blend1"
          and got["a_edit_2.dna"][0] == D.UNUSED_STATUS,
          (got["a_edit.dna"], got["a_edit_2.dna"]))
    before = {n: (project / n).read_bytes() for n in names}
    done, why = move()
    target = project / D.UNUSED
    check("Move Unused moves the unused copies to Unused DNA", done == {"FINISHED"}
          and sorted(p.name for p in target.iterdir()) == ["a_edit_2.dna", "a_edit_6.dna"]
          and (target / "a_edit_6.dna").read_bytes() == before["a_edit_6.dna"], why)
    check("and leaves every other DNA file", all((project / n).exists() for n in names
                                                 if n not in ("a_edit_2.dna", "a_edit_6.dna")))
    freed = D.size_text(len(before["a_edit_2.dna"]) + len(before["a_edit_6.dna"]))
    check("it says how much space that frees", f"{freed} to free" in st().message, st().message)
    check("the moved ones leave the list", "a_edit_6.dna" not in listed() and len(listed()) == len(names) - 2)
    check("nothing more to move: Move Unused is greyed out", not bpy.ops.mfb.dna_cleanup_move.poll())
    log, bad = drawn()
    check("the panel offers to open Unused DNA", any(e[1] == "mfb.dna_cleanup_open" for e in log) and not bad, bad)

    check("the menu has Clean Up DNA Copies", ("MFB_PT_dna_cleanup", "Clean Up DNA Copies", "TRASH") in menu.TOOLS)
    panel = getattr(bpy.types, "MFB_PT_dna_cleanup", None)
    check("its panel is in the 3D Viewport sidebar, tab MetaHuman", panel is not None and (
        panel.bl_space_type, panel.bl_region_type, panel.bl_category) == ("VIEW_3D", "UI", "MetaHuman"))

    bpy.ops.wm.open_mainfile(filepath=str(project / "Old.blend"))
    check("opening a file drops the list", len(st().files) == 0 and C.result() is None and not st().summary)
    check("the files stay where they are", (project / "a_edit_3.dna").exists())
    pose_ui._seen.clear()


def part_two():
    from mfb.blender import rig
    from mfb.blender.assemble import AssembleOptions, assemble
    hero = out / "hero"
    hero.mkdir()
    reset_scene()
    pose_ui._seen.clear()
    bpy.context.preferences.filepaths.save_version = 1
    arm = assemble(AssembleOptions(head_dna=str(arch / "SKM_Face.dna"), name="Hero", materials=False,
                                   blend_shapes=False))["armatures"]["head"]
    bpy.ops.wm.save_as_mainfile(filepath=str(hero / "Hero.blend"))

    def edit(mark):
        pose_ui.working_dna(arm, "head").descriptor.name = mark
        state = bpy.context.scene.mfb_pose
        state.armature, state.kind = arm, "head"
        pose_ui.commit(bpy.context, mark)
        return Path(arm["mfb_head_dna"]).name

    first = edit("one")
    bpy.ops.wm.save_mainfile()
    second = edit("two")
    bpy.ops.wm.save_mainfile()
    third = edit("three")                                   # never saved
    check("three edits, three working copies", [first, second, third] == [
        "SKM_Face_edit.dna", "SKM_Face_edit_2.dna", "SKM_Face_edit_3.dna"], [first, second, third])
    scan(hero)
    got = listed()
    print("   ", "\n    ".join(f"{n}: {s} - {d}" for n, (s, d) in sorted(got.items())))
    check("the edit saved: in use by Hero.blend", got[second][0] == D.IN_USE and "Hero.blend" in got[second][1])
    check("the edit before: in use by this session (undo)", got[first][0] == D.IN_USE and "restart" in got[first][1],
          got[first])
    check("the edit not saved: in use by the open file", got[third][0] == D.IN_USE and "the open file" in got[third][1],
          got[third])
    check("nothing to move", not bpy.ops.mfb.dna_cleanup_move.poll())

    name = arm.name
    bpy.ops.wm.open_mainfile(filepath=str(hero / "Hero.blend"))   # the edit not saved is dropped
    pose_ui._seen.clear()                                   # as in a Blender started again
    arm = bpy.data.objects[name]
    check("Hero.blend reopens on the edit it was saved with", Path(arm["mfb_head_dna"]).name == second)
    scan(hero)
    got = listed()
    check("in a new session, the copy only the backup names is kept", got[first] == (
        D.BACKUPS, "only by the backup Hero.blend1"), got[first])
    check("and the edit never saved is not used", got[third][0] == D.UNUSED_STATUS, got[third])
    size = (hero / third).stat().st_size
    done, why = move()
    check("Move Unused moves it, and only it", done == {"FINISHED"} and (hero / D.UNUSED / third).exists()
          and (hero / first).exists() and (hero / second).exists() and not (hero / third).exists(), why)
    check("it reports the size of a head DNA", D.size_text(size) in st().message, st().message)
    check("the rig still runs on its DNA", Path(rig.runtime(arm).dna.path).name == second)


try:
    reset_scene()
    mfb.register()
    part_one()
    if arch is not None:
        part_two()
    else:
        print("[SKIP] an assembled character's working copies: no archetype folder given")
    mfb.unregister()
    check("unregister leaves no panel, operator or property", not hasattr(bpy.types, "MFB_PT_dna_cleanup")
          and not hasattr(bpy.types.WindowManager, "mfb_dna_cleanup") and "dna_cleanup_scan" not in dir(bpy.ops.mfb)
          and C._on_load not in bpy.app.handlers.load_post)
except Exception:
    traceback.print_exc()
    results.append(False)
finally:
    shutil.rmtree(out, ignore_errors=True)

print(f"\n{sum(results)}/{len(results)} checks passed")
sys.exit(0 if all(results) else 1)
