"""Batch Export in a Blender window (#79): the confirm dialog and the timer, which the headless suite never runs.

    blender -b --factory-startup --python-exit-code 1 --python tests/blender_batch_export_window_test.py -- <out>

Needs a display, and no Epic data. Run in the background, this script is the driver: it builds three .blend files with
stand-in characters, then opens Blender windows of its own (--enable-event-simulate, so they take no input from you),
each running this script again, and checks what they leave:
- "dialog": the open file is in the list and changed. Export All asks to save it first: Escape closes the dialog with
  nothing saved or exported; Enter saves it and starts the batch, which the timer moves on while the window stays
  usable. Cancel halfway: the file exported is kept, the one running and the one waiting are cancelled, the earlier
  export of the one running is as it was, and nothing is left behind.
- "quit": Blender quits halfway through a batch. Once it has ended, the Blender that was exporting a file has ended
  too, and nothing of the batch is left in the output folder or the temporary folder.
Each run works in a new folder of its own in <out> (window_<random>), which it names, and deletes nothing else;
the screenshots of the dialog and of the panel while the batch runs are there.
"""
import json
import os
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

import bpy

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "addon"))
args = sys.argv[sys.argv.index("--") + 1:]
PHASE = args[1] if len(args) > 1 else ""
OUT = Path(args[0]).resolve()     # the driver: where it makes a folder of its own; a window: that folder
FILES = ["Ada", "Bea", "Cid"]


def stand_in(name):
    """An armature marked as the Character Assembler marks its rigs, with a mesh skinned to it."""
    sc = bpy.context.scene
    arm = bpy.data.objects.new(name, bpy.data.armatures.new(name))
    sc.collection.objects.link(arm)
    arm["mfb_role"] = "combined"
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="EDIT")
    root = arm.data.edit_bones.new("root")
    root.head, root.tail = (0, 0, 0), (0, 0, 0.2)
    bpy.ops.object.mode_set(mode="OBJECT")
    me = bpy.data.meshes.new(f"{name}_skin")
    me.from_pydata([(0, 0, 1), (0.1, 0, 1), (0, 0.1, 1)], [], [(0, 1, 2)])
    ob = bpy.data.objects.new(f"{name}_skin", me)
    sc.collection.objects.link(ob)
    ob.parent = arm
    ob.vertex_groups.new(name="root").add([0, 1, 2], 1.0, "REPLACE")
    ob.modifiers.new("Armature", "ARMATURE").object = arm
    return arm


# ---------------------------------------------------------------- in the window

def window_main():
    import mfb
    mfb.register()
    from mfb.blender import batch_export as be
    result = {"checks": [], "phase": PHASE}
    report = OUT / f"{PHASE}.json"

    def check(label, cond, detail=""):
        result["checks"].append([label, bool(cond), str(detail)])

    def override():
        win = bpy.context.window_manager.windows[0]
        area = next(a for a in win.screen.areas if a.type == "VIEW_3D")
        region = next(r for r in area.regions if r.type == "WINDOW")
        return {"window": win, "screen": win.screen, "area": area, "region": region}

    def key(name):
        win = bpy.context.window_manager.windows[0]
        win.event_simulate(type=name, value="PRESS")
        win.event_simulate(type=name, value="RELEASE")

    def screenshot(name):
        with bpy.context.temp_override(**override()):
            bpy.ops.screen.screenshot(filepath=str(OUT / f"{name}.png"))

    def show_panel():
        """The sidebar on its MetaHuman tab, with Export to Unreal and Batch Export open."""
        o = override()
        o["area"].spaces.active.show_region_ui = True
        for r in o["area"].regions:
            if r.type == "UI":
                try:
                    r.active_panel_category = "MetaHuman"
                except (AttributeError, TypeError):
                    pass

    def set_list():
        st = be.settings()
        st.files.clear()
        be.add_files(bpy.context, [OUT / f"{n}.blend" for n in FILES])
        st.directory = str(OUT / "exports")
        st.dna, st.character, st.animation = True, True, False
        return st

    def steps():
        win = bpy.context.window_manager.windows[0]
        win.event_simulate(type="MOUSEMOVE", value="NOTHING", x=win.width // 2, y=win.height // 2)
        yield 0.5
        if PHASE == "dialog":
            bpy.ops.wm.open_mainfile(filepath=str(OUT / "Ada.blend"))
            yield 1.0
            hat = bpy.data.objects.new("Hat", bpy.data.meshes.new("Hat"))
            bpy.context.scene.collection.objects.link(hat)
            bpy.ops.ed.undo_push(message="Hat")
            st = set_list()
            show_panel()
            win = bpy.context.window_manager.windows[0]
            win.event_simulate(type="MOUSEMOVE", value="NOTHING", x=win.width // 2, y=win.height // 2)
            yield 0.5
            with bpy.context.temp_override(**override()):
                asked = bpy.ops.mfb.batch_export("INVOKE_DEFAULT")
            yield 1.0
            screenshot("dialog")
            key("ESC")
            yield 1.0
            check("Export All with the open file in the list and changed asks first", asked == {"RUNNING_MODAL"}
                  or asked == {"INTERFACE"}, asked)
            check("Escape closes the dialog: nothing saved, nothing exported", be.active() is None
                  and bpy.data.is_dirty and not (OUT / "exports" / "Ada").exists(),
                  f"{be.active()} {bpy.data.is_dirty}")
            with bpy.context.temp_override(**override()):
                bpy.ops.mfb.batch_export("INVOKE_DEFAULT")
            yield 1.0
            key("RET")
            yield 0.3
            batch = be.active()
            check("Enter saves the open file and starts the batch, which runs from the timer",
                  batch is not None and not bpy.data.is_dirty and bpy.app.timers.is_registered(be._tick),
                  f"{batch} {bpy.data.is_dirty}")
            if batch is None:
                return
            jobs = batch.jobs
            deadline = time.monotonic() + 120
            while jobs[1].status != "RUNNING" and be.active() is not None and time.monotonic() < deadline:
                yield 0.1
            check("the window stays usable while the batch runs: the timer moved it to the second file",
                  jobs[0].status in ("DONE", "WARNINGS") and jobs[1].status == "RUNNING",
                  [(j.status, j.message) for j in jobs])
            try:                         # the panel, as a popup: the sidebar's tabs and panels can't be opened here
                with bpy.context.temp_override(**override()):
                    shown = bpy.ops.wm.call_panel(name=be.MFB_PT_batch_export.bl_idname, keep_open=True)
            except (RuntimeError, TypeError) as exc:
                shown = str(exc)
            yield 0.5
            screenshot("running")
            result["panel"] = str(shown)
            result["running"] = {"staging": str(batch.staging), "work": str(batch.work), "child": batch.proc.pid
                                 if batch.proc is not None else 0}
            with bpy.context.temp_override(**override()):
                bpy.ops.mfb.batch_cancel()
            yield 1.0
            check("Cancel halfway: the file exported is kept, the one running and the one waiting are cancelled",
                  be.active() is None and [j.status for j in jobs] == ["DONE", "CANCELLED", "CANCELLED"]
                  and not bpy.app.timers.is_registered(be._tick), [(j.status, j.message) for j in jobs])
            st = be.settings()
            check("the list shows each file's status", [f.status for f in st.files] == ["DONE", "CANCELLED",
                                                                                        "CANCELLED"],
                  [f.status for f in st.files])
        elif PHASE == "quit":
            set_list()
            with bpy.context.temp_override(**override()):
                bpy.ops.mfb.batch_export()
            batch = be.active()
            check("Export All starts the batch from the timer", batch is not None)
            if batch is None:
                return
            deadline = time.monotonic() + 120
            while batch.jobs[1].status != "RUNNING" and be.active() is not None and time.monotonic() < deadline:
                yield 0.1
            check("the batch reached the second file", batch.jobs[1].status == "RUNNING",
                  [(j.status, j.message) for j in batch.jobs])
            result["running"] = {"staging": str(batch.staging), "work": str(batch.work), "child": batch.proc.pid
                                 if batch.proc is not None else 0}
        result["done"] = True

    gen = steps()

    def tick():
        try:
            return next(gen)
        except StopIteration:
            pass
        except Exception:
            result["error"] = traceback.format_exc()
        report.write_text(json.dumps(result), encoding="utf-8")
        bpy.ops.wm.quit_blender()
        return None

    bpy.app.timers.register(tick, first_interval=2.0, persistent=True)


# ---------------------------------------------------------------- the driver

def driver():
    results = []

    def check(label, cond, detail=""):
        results.append(bool(cond))
        print(f"[{'PASS' if cond else 'FAIL'}] {label}{' - ' + str(detail) if detail != '' else ''}")

    OUT.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix="window_", dir=OUT))      # the test's own: nothing else is touched
    print(f"working in {run}")
    for name in FILES:
        bpy.ops.wm.read_homefile(use_empty=True)
        stand_in(f"{name}_rig")
        bpy.ops.wm.save_as_mainfile(filepath=str(run / f"{name}.blend"))
    bpy.ops.wm.read_homefile(use_empty=True)
    earlier = run / "exports" / "Bea"
    sys.path.insert(0, str(ROOT / "addon"))
    from mfb.blender import batch_export as be

    def leftovers():
        here = [p.name for p in (run / "exports").iterdir() if p.name.startswith(be.STAGING)] \
            if (run / "exports").exists() else []
        return here

    for phase in ("dialog", "quit"):
        if phase == "dialog":
            earlier.mkdir(parents=True)
            (earlier / "Bea.fbx").write_text("the earlier export", encoding="utf-8")
        cmd = [bpy.app.binary_path, "--factory-startup", "--enable-event-simulate", "--window-geometry", "0", "0",
               "1280", "800", "--python", str(Path(__file__).resolve()), "--", str(run), phase]
        try:
            ran = subprocess.run(cmd, capture_output=True, text=True, errors="replace", timeout=300)
            printed, code = ran.stdout + ran.stderr, ran.returncode
        except subprocess.TimeoutExpired as exc:
            printed, code = f"timed out: {exc}", None
        check(f"{phase}: the window's Blender quit by itself, with exit code 0", code == 0, code)
        report = run / f"{phase}.json"
        got = json.loads(report.read_text(encoding="utf-8")) if report.exists() else {"error": printed[-800:]}
        if got.get("error"):
            check(f"{phase}: the window ran to its end", False, got["error"][-800:])
        at = printed.find("Traceback")
        check(f"{phase}: no Python error in the window (the panel drawn, the timer, quitting)", at < 0,
              printed[at:at + 800] if at >= 0 else got.get("panel", ""))
        for label, ok, detail in got.get("checks", []):
            check(f"{phase}: {label}", ok, detail)
        running = got.get("running", {})
        child = int(running.get("child", 0))
        deadline = time.monotonic() + 20
        while child and be._alive(child) is not False and time.monotonic() < deadline:
            time.sleep(0.2)
        if phase == "dialog":
            with bpy.data.libraries.load(str(run / "Ada.blend")) as (saved, _):
                names = list(saved.objects)
            check("dialog: the file saved by the dialog holds the change", "Hat" in names, names)
            check("dialog: the cancelled file's earlier export is as it was, nothing left behind",
                  (earlier / "Bea.fbx").read_text(encoding="utf-8") == "the earlier export" and not leftovers()
                  and running and not Path(running["work"]).exists() and child and be._alive(child) is False,
                  f"{leftovers()} {running}")
            check("dialog: the first file was exported", (run / "exports" / "Ada" / "Ada.fbx").exists())
            check("dialog: the panel was drawn while the batch ran (as a popup)", got.get("panel") == "{'INTERFACE'}",
                  got.get("panel"))
        else:
            check("quit: Blender quit halfway, and the Blender exporting a file has ended too",
                  got.get("done") and child and be._alive(child) is False, running)
            check("quit: nothing of the batch is left, in the output folder or the temporary one",
                  running and not leftovers() and not Path(running["staging"]).exists()
                  and not Path(running["work"]).exists(), f"{leftovers()} {running}")
            check("quit: the earlier export of the file it was exporting is as it was",
                  (earlier / "Bea.fbx").read_text(encoding="utf-8") == "the earlier export",
                  sorted(p.name for p in earlier.iterdir()))
    print(f"\n{sum(results)}/{len(results)} passed")
    if not all(results):
        sys.exit(1)


if bpy.app.background and not PHASE:
    driver()
elif not bpy.app.background and PHASE in ("dialog", "quit"):
    window_main()
else:
    print(__doc__)
    sys.exit(2)
