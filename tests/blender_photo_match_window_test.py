"""Place Points (Photo Match) in a Blender window: the clicks, which the headless suite can't give.

    blender --factory-startup --enable-event-simulate --python tests/blender_photo_match_window_test.py -- <head.dna> <out>

Needs a display. Opens a window (--enable-event-simulate: it takes no input from you), assembles the head, adds a
made-up photo and looks through its camera. Place Points is started in the 3D Viewport and given clicks where a known
camera shows the head's points on the photo, an arrow key to skip one, Delete to remove one, and Enter to finish.
Checks that the points land on the photo where clicked, that the camera is solved after each click once there are
enough, and that finishing leaves the viewport as it was. A screenshot of the overlay is saved in <out>. Blender quits
at the end, with exit code 1 when a check failed.
"""
import os
import sys
import traceback
from pathlib import Path

import bpy
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "addon"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import mfb  # noqa: E402
from mfb.blender import expression_ui as XU, photo_match as PM  # noqa: E402
from mfb.core import photo as P  # noqa: E402
from mfb.blender.assemble import AssembleOptions, assemble  # noqa: E402

head_path, out = sys.argv[sys.argv.index("--") + 1:][:2]
out = Path(out)
out.mkdir(parents=True, exist_ok=True)
results = []


def check(label, cond, detail=""):
    results.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{' - ' + str(detail) if detail != '' else ''}", flush=True)


def override():
    win = bpy.context.window_manager.windows[0]
    area = max((a for a in win.screen.areas if a.type == "VIEW_3D"), key=lambda a: a.width * a.height)
    region = next(r for r in area.regions if r.type == "WINDOW")
    return {"window": win, "screen": win.screen, "area": area, "region": region}


def press(name, **kw):
    win = bpy.context.window_manager.windows[0]
    win.event_simulate(type=name, value="PRESS", **kw)
    win.event_simulate(type=name, value="RELEASE", **kw)


def steps():
    o = override()
    win, area, region = o["window"], o["area"], o["region"]
    win.event_simulate(type="MOUSEMOVE", value="NOTHING", x=region.x + region.width // 2,
                       y=region.y + region.height // 2)
    press("ESC")                                            # the splash screen
    yield 0.3
    mfb.register()
    res = assemble(AssembleOptions(head_dna=head_path, name="F", materials=False, face_board=False,
                                   blend_shapes=False))
    head = XU._head_meshes(res["armatures"]["head"])[0]
    img = bpy.data.images.new("front", 1600, 1200)
    img.filepath_raw = str(out / "front.png")
    img.file_format = "PNG"
    img.save()
    bpy.data.images.remove(img)
    with bpy.context.temp_override(**o):
        cam = PM.add_photo(bpy.context, str(out / "front.png"), head)
        bpy.ops.view3d.view_center_camera()
    rv3d = area.spaces.active.region_3d
    check("Add Photo from the panel's viewport looks through the photo's camera", rv3d.view_perspective == "CAMERA")
    yield 0.5

    # where a known camera shows the head's points: the clicks to give
    size = (1600, 1200)
    middle, front, up, height = PM._facing(bpy.context, head)
    side = np.cross(up, front)
    eye = middle + (front * np.cos(0.5) + side * np.sin(0.5)) * 7 * height
    r = P.look_at(eye, middle, up)
    truth = P.Camera(r, -r @ eye, P.focal_px(45, size))
    want = dict(zip(P.KEYS, P.project(truth, PM.head_points(bpy.context, head, P.KEYS), size)))

    with bpy.context.temp_override(**o):
        started = bpy.ops.mfb.photo_place("INVOKE_DEFAULT")
    check("Place Points starts in the viewport", started == {"RUNNING_MODAL"}, started)
    yield 0.3

    def click(key):
        box = PM.frame(bpy.context, region, rv3d, cam)
        x, y = PM.to_region(box, size, want[key])
        win.event_simulate(type="MOUSEMOVE", value="NOTHING", x=region.x + round(x), y=region.y + round(y))
        press("LEFTMOUSE", x=region.x + round(x), y=region.y + round(y))

    order = ["eye_out_r", "eye_in_r", "eye_in_l", "eye_out_l", "nose_tip", "mouth_r", "mouth_l", "chin"]
    lens = []
    for i, key in enumerate(order):
        click(key)
        yield 0.2
        lens.append(cam.data.lens)
        if i == 3:
            check("4 points: not solved yet", PM.PROP_FIT not in cam)
    check("5 points and more: solved after each click", PM.PROP_FIT in cam and len(set(lens[4:])) > 1, lens)
    press("RIGHT_ARROW")                                    # skip the bridge of the nose
    yield 0.1
    click("nose_base")
    yield 0.2
    placed = PM.points(cam)
    check("the arrow key skips a point: the next click is the one after it", "nose_bridge" not in placed
          and "nose_base" in placed, sorted(placed))
    box = PM.frame(bpy.context, region, rv3d, cam)
    px = (box[2] - box[0]) and size[0] / (box[2] - box[0])     # photo pixels per screen pixel
    off = max(np.abs(placed[k] - want[k]).max() for k in placed)
    check("each point is on the photo where it was clicked (to a screen pixel)", off <= px * 0.75 + 1e-6,
          f"{off:.2f} photo px, {px:.2f} per screen pixel")
    with bpy.context.temp_override(**o):
        bpy.ops.screen.screenshot_area(filepath=str(out / "place_points.png"))
    press("LEFT_ARROW")                                     # back to the base of the nose, placed: Delete removes it
    yield 0.1
    press("DEL")
    yield 0.2
    check("Delete removes the current point", "nose_base" not in PM.points(cam)
          and len(PM.points(cam)) == len(order), sorted(PM.points(cam)))
    press("RET")
    yield 0.3
    found = P.from_blender(np.array(cam.matrix_world), PM._focal(cam, size))
    turn = np.degrees(np.arccos(np.clip((np.trace(found.rotation @ truth.rotation.T) - 1) / 2, -1, 1)))
    spread = cam[PM.PROP_FIT]["lens_spread"]
    check("Enter finishes: the camera solved from the clicks, near the known one (the lens within 4 times the spread "
          "said)", turn < 1.0 and abs(np.log(cam.data.lens / 45)) < max(0.05, 4 * spread),
          f"{turn:.2f} deg, {cam.data.lens:.1f} mm, spread {spread:.2f}")
    check("the status line says the fit", "px off on average" in bpy.context.scene.mfb_photo.status,
          bpy.context.scene.mfb_photo.status)
    press("LEFTMOUSE", x=region.x + 10, y=region.y + 10)
    yield 0.2
    check("after Enter, clicks are the viewport's again", len(PM.points(cam)) == len(order))


def main():
    gen = steps()

    def tick():
        try:
            return next(gen)
        except StopIteration:
            pass
        except Exception:
            traceback.print_exc()
            results.append(False)
        print(f"\n{sum(results)} passed, {len(results) - sum(results)} failed", flush=True)
        (out / "results.txt").write_text(f"{sum(results)} {len(results) - sum(results)}\n")
        sys.stdout.flush()
        os._exit(0 if results and all(results) else 1)     # from a timer, sys.exit wouldn't end Blender
    bpy.app.timers.register(tick, first_interval=1.0)


main()
