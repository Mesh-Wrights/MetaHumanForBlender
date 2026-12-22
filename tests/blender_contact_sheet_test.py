"""Headless test of the Expression Contact Sheet (blender/contact_sheet.py).

blender -b --factory-startup --python tests/blender_contact_sheet_test.py -- <head_with_blendshapes.dna> <out_dir>

Renders small Workbench sheets (and one EEVEE tile) of a template head whose jawOpen is sculpted, and checks: the
original tile of jawOpen is the head as it was before the sculpt, the edited one isn't; an expression the sculpt
didn't change looks the same on both sides; each tile has its caption; the scene, the face, the shape keys, the live
rig and the render settings are back as they were afterwards, also when a render fails; refusals change nothing.
"""
import hashlib
import json
import math
import struct
import sys
import tempfile
import traceback
import zlib
from pathlib import Path

import bpy
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "addon"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _testutil import reset_scene  # noqa: E402
import mfb  # noqa: E402
from mfb.blender import contact_sheet as CSB, expression_ui as XU, meshio as MIO, rig  # noqa: E402
from mfb.blender.assemble import AssembleOptions, assemble  # noqa: E402
from mfb.core import contact_sheet as CS  # noqa: E402

head_path, out = sys.argv[sys.argv.index("--") + 1:][:2]
out = Path(out)
out.mkdir(parents=True, exist_ok=True)
for old in out.glob("*_contact_sheet*.png"):
    old.unlink()
reset_scene()
mfb.register()
res = assemble(AssembleOptions(head_dna=head_path, name="CS", materials=False))
arm = res["armatures"]["head"]
scene = bpy.context.scene
st = scene.mfb_expr
cs = scene.mfb_contact_sheet
results = []
TILE = 160


def check(label, cond, detail=""):
    results.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{' - ' + detail if detail else ''}")


def run(**kw):
    """The operator's result and its error message ("" when it finished)."""
    try:
        return bpy.ops.mfb.expr_contact_sheet(**kw), ""
    except RuntimeError as exc:                 # an ERROR report raises in the background
        return {"CANCELLED"}, str(exc)


def read_png(path: Path) -> np.ndarray:
    """A sheet as core/contact_sheet.py writes it (8-bit RGB, filter 0): (H, W, 3) uint8, top row first."""
    data, pos, idat = path.read_bytes(), 8, b""
    while pos < len(data):
        n = struct.unpack(">I", data[pos:pos + 4])[0]
        kind = data[pos + 4:pos + 8]
        if kind == b"IHDR":
            w, h = struct.unpack(">II", data[pos + 8:pos + 16])
        elif kind == b"IDAT":
            idat += data[pos + 8:pos + 8 + n]
        pos += 12 + n
    return np.frombuffer(zlib.decompress(idat), np.uint8).reshape(h, 1 + w * 3)[:, 1:].reshape(h, w, 3)


def tile_of(sheet: np.ndarray, cell: int, side: int, columns: int, per: int, size: int = TILE) -> np.ndarray:
    outer, inner = CS.gaps(size)
    cell_w = per * size + (per - 1) * inner
    r, k = divmod(cell, columns)
    y, x = outer + r * (size + outer), outer + k * (cell_w + outer) + side * (size + inner)
    return sheet[y:y + size, x:x + size].astype(np.int16)


def face(t):        # below the caption
    return t[int(TILE * 0.2):]


def caption(t):     # the stamp's band, at the top
    return t[:int(TILE * 0.12)]


def diff(a, b) -> float:
    return float(np.abs(a - b).mean())


def state():
    """What the sheet must give back: the face, its shape keys, the live rig's DNA and the render settings."""
    root = arm.pose.bones[rig.FACE_ROOT]
    keys = hashlib.sha1()
    weights = []
    for o in rig.face_meshes(arm):
        if o.data.shape_keys:
            for kb in o.data.shape_keys.key_blocks:
                keys.update(MIO.key_positions(kb).tobytes())
                weights.append(round(kb.value, 6))
    r = scene.render
    bones = np.array([rig.pose_transforms(pb) for pb in arm.pose.bones], np.float32)
    return {"drive": arm.get(rig.PROP_DRIVE), "raw": {k: root[k] for k in root.keys() if isinstance(root[k], float)},
            "keys": keys.hexdigest(), "weights": weights,
            "bones": hashlib.sha1(np.round(bones, 5).tobytes()).hexdigest(),
            "render": (scene.camera, r.engine, r.resolution_x, r.resolution_y, r.resolution_percentage, r.filepath,
                       r.use_stamp, r.use_stamp_note, r.stamp_note_text, r.use_stamp_date, r.stamp_font_size,
                       r.image_settings.file_format, r.image_settings.color_mode, tuple(r.stamp_background))}


def same(a, b) -> str:
    return ", ".join(k for k in a if a[k] != b[k]) or ""


def upcoming(count: int) -> list:
    """The sheets the next run writes."""
    return CS.sheet_paths(out, "cs_test", count, lambda f: f.exists())


def tmp_dirs() -> int:
    return len(list(Path(tempfile.gettempdir()).glob("mfb_contact_sheet_*")))


def bookmark(name: str) -> None:
    graph = XU._graph(arm)
    c = next(c for c, e in graph.items() if e.name == name)
    b = st.bookmarks.add()
    b.name, b.values = name, json.dumps(XU._expression_values(arm, graph, c))


try:
    st.armature = arm
    bpy.ops.mfb.expr_refresh()
    check("the Contact Sheet panel sits in the Expression Editor",
          getattr(bpy.types, "MFB_PT_expression_contact_sheet", None) is not None
          and CSB.MFB_PT_expression_contact_sheet.bl_parent_id == "MFB_PT_expression")
    check("this Blender has both render engines", CSB.engine_id("EEVEE") is not None
          and CSB.engine_id("WORKBENCH") == "BLENDER_WORKBENCH", f"EEVEE is {CSB.engine_id('EEVEE')}")

    # a camera in front of the face (the character faces -Y), its frame about the head's height
    head = XU._head_mesh(arm)
    corners = np.array([list(head.matrix_world @ __import__("mathutils").Vector(c)) for c in head.bound_box])
    lo, hi = corners.min(0), corners.max(0)
    centre, height = (lo + hi) / 2, float(hi[2] - lo[2])
    cam_data = bpy.data.cameras.new("SheetCam")
    cam = bpy.data.objects.new("SheetCam", cam_data)
    scene.collection.objects.link(cam)
    dist = height * 0.55 / math.tan(cam_data.angle / 2)
    cam.location = (centre[0], centre[1] - dist - (hi[1] - lo[1]) / 2, centre[2])
    cam.rotation_euler = (math.pi / 2, 0.0, 0.0)
    sun = bpy.data.objects.new("Sun", bpy.data.lights.new("Sun", "SUN"))
    scene.collection.objects.link(sun)
    sun.rotation_euler = (math.radians(60), 0.0, math.radians(20))
    cs.engine, cs.tile_size, cs.sides, cs.source = "WORKBENCH", TILE, "BOTH", "BOOKMARKS"
    bookmark("jawOpen")
    bookmark("eyeBlinkL")

    # --- refusals: nothing changes, nothing is written
    before = state()
    ok, msg = run()
    check("an unsaved .blend file: refused, saying the sheet goes next to it",
          ok == {"CANCELLED"} and "Save the .blend file" in msg and not same(before, state()), msg)
    bpy.ops.wm.save_as_mainfile(filepath=str(out / "cs_test.blend"))
    ok, msg = run()
    check("no camera picked and none in the scene: refused, asking for one",
          ok == {"CANCELLED"} and "Camera" in msg and not same(before, state()), msg)
    cs.camera = cam
    arm[rig.PROP_EDITING] = "head"
    ok, msg = run()
    del arm[rig.PROP_EDITING]
    check("the Pose Editor holding the head: refused", ok == {"CANCELLED"} and "Pose Editor" in msg, msg)
    cs.before, cs.before_file = "FILE", str(out / "not_there.dna")
    ok, msg = run()
    check("an original DNA that can't be read: refused, naming it",
          ok == {"CANCELLED"} and "not_there.dna" in msg and not same(before, state()), msg)
    cs.before = "ASSEMBLED"
    saved = st.bookmarks[0].values, st.bookmarks[1].values
    st.bookmarks.clear()
    ok, msg = run()
    check("Bookmarks with no bookmark: refused", ok == {"CANCELLED"} and "No bookmarks" in msg, msg)
    for n, v in zip(("jawOpen", "eyeBlinkL"), saved):
        b = st.bookmarks.add(); b.name, b.values = n, v
    check("refusals wrote no sheet and left no tiles' folder",
          not list(out.glob("*_contact_sheet*.png")) and tmp_dirs() == 0, str(list(out.glob("*.png"))))

    # --- the head before the sculpt, edited only: what the original tiles must show afterwards
    cs.sides = "EDITED"
    ok, msg = run()
    first = out / "cs_test_contact_sheet.png"
    check("Edited Only: finishes and saves <blend>_contact_sheet.png next to the .blend file",
          ok == {"FINISHED"} and first.is_file(), msg)
    sheet0 = read_png(first)
    outer, inner = CS.gaps(TILE)
    check("Edited Only, 2 bookmarks: one row of two tiles (about square)", CS.grid(2) == (2, 1)
          and sheet0.shape == (TILE + 2 * outer, 2 * TILE + 3 * outer, 3), str(sheet0.shape))
    jaw0, blink0 = tile_of(sheet0, 0, 0, 2, 1), tile_of(sheet0, 1, 0, 2, 1)
    check("the tiles show different expressions (jawOpen and eyeBlinkL differ)", diff(face(jaw0), face(blink0)) > 0.5,
          f"{diff(face(jaw0), face(blink0)):.2f}")
    check("the scene is back as it was after a sheet", not same(before, state()), same(before, state()))
    check("no tiles' folder left", tmp_dirs() == 0)

    # --- sculpt jawOpen: push the lower face 4 mm forward
    st.mode = "EXPRESSION"
    st.expr_index = [e.name for e in st.expressions].index("jawOpen")
    bpy.ops.mfb.expr_preview()
    bpy.ops.mfb.expr_sculpt()
    sculpt = next(o for o in scene.objects if "mfb_sculpt_for" in o)
    co = MIO.positions(sculpt.data)
    region = co[:, 2] < np.percentile(co[:, 2], 25)
    co[region, 1] -= 0.004
    MIO.set_positions(sculpt.data, co)
    sculpt.data.update()
    bpy.ops.mfb.expr_apply_sculpt()
    for o in [o for o in scene.objects if "mfb_sculpt_for" in o]:
        bpy.data.objects.remove(o)
    graph = XU._graph(arm)
    changed = XU._changed_expressions(arm, XU._dna(arm), int(head["mfb_mesh_index"]), graph)
    names = {graph[c].name for c in changed or []}
    check("the sculpt changed jawOpen, not eyeBlinkL", "jawOpen" in names and "eyeBlinkL" not in names,
          f"{len(names)} changed")
    bpy.ops.mfb.expr_neutral()
    before = state()

    # --- Original and Edited
    cs.sides = "BOTH"
    second = upcoming(1)[0]
    ok, msg = run()
    check("a second sheet takes the next name; the first stays", ok == {"FINISHED"} and second.is_file()
          and np.array_equal(read_png(first), sheet0), msg)
    sheet = read_png(second)
    check("Original and Edited, 2 bookmarks: one column of two pairs (about square)", CS.grid(2, pair=True) == (1, 2)
          and sheet.shape == (2 * TILE + 3 * outer, 2 * TILE + inner + 2 * outer, 3), str(sheet.shape))
    jaw_o, jaw_e = tile_of(sheet, 0, 0, 1, 2), tile_of(sheet, 0, 1, 1, 2)
    blink_o, blink_e = tile_of(sheet, 1, 0, 1, 2), tile_of(sheet, 1, 1, 1, 2)
    check("jawOpen original: the head as it was before the sculpt (the DNA it was assembled from)",
          diff(face(jaw_o), face(jaw0)) < 0.05, f"{diff(face(jaw_o), face(jaw0)):.3f}")
    check("jawOpen edited: the sculpt shows", diff(face(jaw_e), face(jaw0)) > 0.05,
          f"{diff(face(jaw_e), face(jaw0)):.3f}")
    check("eyeBlinkL, which the sculpt didn't change: the same on both sides, and as before",
          diff(face(blink_o), face(blink_e)) < 0.05 and diff(face(blink_e), face(blink0)) < 0.05,
          f"{diff(face(blink_o), face(blink_e)):.3f}, {diff(face(blink_e), face(blink0)):.3f}")
    check("each tile has its caption: the stamp's band differs between (original) and (edited), and from no caption",
          diff(caption(blink_o), caption(blink_e)) > 0.2 and diff(caption(blink0), caption(blink_e)) > 0.2,
          f"{diff(caption(blink_o), caption(blink_e)):.2f}, {diff(caption(blink0), caption(blink_e)):.2f}")
    after = state()
    check("the face, its shape keys, the live rig's pose and the render settings are back as they were",
          not same(before, after), same(before, after))
    rt = rig.runtime(arm, "head")
    check("the live rig runs the working copy again, not the original DNA",
          str(rt.dna.path) == arm["mfb_head_dna"] and len(rt.dna.definition.raw_control_names) > 0, str(rt.dna.path))
    check("no tiles' folder left", tmp_dirs() == 0)
    status = st.status
    check("the status names the sheet", "cs_test_contact_sheet_2.png" in status and "2 expressions" in status, status)

    # --- another DNA file as the original: the template itself gives the same tiles
    cs.before, cs.before_file = "FILE", head_path
    st.bookmarks.remove(1)
    third = upcoming(1)[0]
    ok, msg = run(); cs.before = "ASSEMBLED"
    sheet3 = read_png(third) if third.is_file() else None
    check("DNA File as the original: that file's shapes (here the one assembled from: as Assembled From)",
          ok == {"FINISHED"} and sheet3 is not None
          and diff(face(tile_of(sheet3, 0, 0, 1, 2)), face(jaw_o)) < 0.05, msg)

    # --- Changed: every expression that differs from the assembled DNA, by name
    cs.source, cs.sides, cs.tile_size = "CHANGED", "EDITED", 64
    n = len(changed)
    parts = CS.sheets(n)
    paths = upcoming(len(parts))
    ok, msg = run()
    o64 = CS.gaps(64)[0]
    shapes = [read_png(f).shape if f.is_file() else None for f in paths]
    want = [(r * 64 + (r + 1) * o64, c * 64 + (c + 1) * o64, 3) for c, r in (CS.grid(len(part)) for part in parts)]
    check(f"Changed: one tile per changed expression, at most {CS.CELLS_PER_SHEET} a sheet, every sheet saved",
          ok == {"FINISHED"} and shapes == want, f"{n} changed: {[f.name for f in paths]} {shapes}")
    cs.tile_size = TILE

    # --- a render that fails half way: nothing saved, everything back
    cs.source, cs.sides = "BOOKMARKS", "BOTH"
    before = state()
    step = CSB._Sheet.step
    calls = []

    def failing(self):
        calls.append(1)
        if len(calls) == 2:                     # the original tile: after the swap to the original DNA
            self._use_original() if not self._original else None
            raise RuntimeError("render failed (test)")
        return step(self)

    CSB._Sheet.step = failing
    files = sorted(out.glob("*.png"))
    try:
        ok, msg = run()
    finally:
        CSB._Sheet.step = step
    check("a failing render: cancelled, saying where, nothing saved",
          ok == {"CANCELLED"} and "nothing saved" in msg and "render failed" in msg
          and sorted(out.glob("*.png")) == files, msg)
    check("... and the shape keys, the face, the rig and the render settings are back",
          not same(before, state()) and tmp_dirs() == 0, same(before, state()))
    rt = rig.runtime(arm, "head")
    check("... the live rig runs the working copy", str(rt.dna.path) == arm["mfb_head_dna"])

    # --- EEVEE: one tile renders
    cs.engine, cs.sides, cs.tile_size = "EEVEE", "EDITED", 96
    fifth = upcoming(1)[0]
    ok, msg = run()
    ee = read_png(fifth) if fifth.is_file() else None
    check("EEVEE: the sheet renders", ok == {"FINISHED"} and ee is not None and ee.std() > 1.0,
          msg or (f"std {ee.std():.1f}" if ee is not None else "no file"))
    check("the scene is back as it was after the EEVEE sheet", not same(before, state()), same(before, state()))
except Exception:
    traceback.print_exc()
    check("no exception", False)

print(f"\n{sum(results)}/{len(results)} passed")
sys.exit(0 if all(results) else 1)
