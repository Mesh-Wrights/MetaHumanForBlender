"""The Expression Contact Sheet in a Blender window: the modal run (a tile per timer tick, Esc to stop), which the
headless suite (blender_contact_sheet_test.py) never runs.

    blender --factory-startup --enable-event-simulate --python tests/blender_contact_sheet_window_test.py --
        <head_with_blendshapes.dna> <out_dir>

Needs a display. --enable-event-simulate keeps the window from taking input from you, and lets the test press Esc.
Each step runs from a timer, as a click would. Prints [PASS]/[FAIL] lines, then quits Blender.
"""
import json
import sys
import traceback
from pathlib import Path

import bpy

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "addon"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _testutil import reset_scene  # noqa: E402

head_path, out = sys.argv[sys.argv.index("--") + 1:][:2]
out = Path(out)
out.mkdir(parents=True, exist_ok=True)
for old in out.glob("*_contact_sheet*.png"):
    old.unlink()
results = []
steps = []
ctx = {}


def check(label, cond, detail=""):
    results.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{' - ' + detail if detail else ''}", flush=True)


def view3d():
    win = bpy.context.window_manager.windows[0]
    area = next(a for a in win.screen.areas if a.type == "VIEW_3D")
    return dict(window=win, area=area, region=next(r for r in area.regions if r.type == "WINDOW"))


def setup():
    import math
    import mfb
    from mfb.blender import expression_ui as XU, rig
    from mfb.blender.assemble import AssembleOptions, assemble
    reset_scene()
    mfb.register()
    arm = assemble(AssembleOptions(head_dna=head_path, name="CSW", materials=False))["armatures"]["head"]
    scene = bpy.context.scene
    st, cs = scene.mfb_expr, scene.mfb_contact_sheet
    st.armature = arm
    bpy.ops.mfb.expr_refresh()
    graph = XU._graph(arm)
    for name in ("jawOpen", "eyeBlinkL", "browRaiseInL"):
        c = next(c for c, e in graph.items() if e.name == name)
        b = st.bookmarks.add()
        b.name, b.values = name, json.dumps(XU._expression_values(arm, graph, c))
    cam = bpy.data.objects.new("SheetCam", bpy.data.cameras.new("SheetCam"))
    scene.collection.objects.link(cam)
    cam.location, cam.rotation_euler = (0.0, -1.2, 1.6), (math.pi / 2, 0.0, 0.0)
    cs.camera, cs.engine, cs.tile_size, cs.sides, cs.source = cam, "WORKBENCH", 96, "BOTH", "BOOKMARKS"
    bpy.ops.wm.save_as_mainfile(filepath=str(out / "csw.blend"))
    ctx.update(arm=arm, rig=rig, scene=scene, raw=dict(arm.pose.bones[rig.FACE_ROOT].items()),
               drive=arm.get(rig.PROP_DRIVE), engine=scene.render.engine, res=scene.render.resolution_x)


def unchanged():
    arm, rig, scene = ctx["arm"], ctx["rig"], ctx["scene"]
    return (dict(arm.pose.bones[rig.FACE_ROOT].items()) == ctx["raw"] and arm.get(rig.PROP_DRIVE) == ctx["drive"]
            and scene.render.engine == ctx["engine"] and scene.render.resolution_x == ctx["res"])


def start():
    with bpy.context.temp_override(**view3d()):
        ok = bpy.ops.mfb.expr_contact_sheet("INVOKE_DEFAULT")
    from mfb.blender import contact_sheet as CSB
    check("Render Contact Sheet, clicked: runs modal", ok == {"RUNNING_MODAL"} and CSB._running is not None, str(ok))
    ctx["ticks"] = 0


def wait_done():
    from mfb.blender import contact_sheet as CSB
    ctx["ticks"] += 1
    if CSB._running is not None and ctx["ticks"] < 600:
        return False                            # still rendering: ask again
    sheet = out / "csw_contact_sheet.png"
    check("the modal run ends, with the sheet saved next to the .blend file", CSB._running is None and sheet.is_file(),
          f"{ctx['ticks']} ticks")
    check("... and the face and the render settings are back as they were", unchanged())
    return True


def start_again():
    start()


def press_esc():
    from mfb.blender import contact_sheet as CSB
    s = CSB._running
    if s is None or s.done < 2:                 # an edited tile and, after it, the first original one
        return s is None
    view3d()["window"].event_simulate(type="ESC", value="PRESS")
    return True


def after_esc():
    from mfb.blender import contact_sheet as CSB
    check("Esc stops it: nothing saved, the face and the render settings back",
          CSB._running is None and not (out / "csw_contact_sheet_2.png").exists() and unchanged())
    return True


steps = [setup, start, wait_done, start_again, press_esc, after_esc]


def tick():
    try:
        while steps:
            if steps[0]() is False:
                return 0.2                      # the step waits: call it again
            steps.pop(0)
            return 0.5
    except Exception:
        traceback.print_exc()
        check("no exception", False)
    print(f"\n{sum(results)}/{len(results)} passed", flush=True)
    bpy.ops.wm.quit_blender()
    return None


bpy.app.timers.register(tick, first_interval=2.0, persistent=True)
