"""Run every test suite inside a visible Blender window, one after another.

    blender --factory-startup --python tests/blender_visible_tests.py

After each suite the viewport frames what the suite built and a screenshot is saved to
tests/out/visible/. When all suites have run, the results open in a Text Editor and Blender
stays open so you can look around. Results: tests/out/visible/results.txt
"""
import contextlib
import io
import runpy
import sys
import time
import traceback
from pathlib import Path

import bpy

ROOT = Path(__file__).resolve().parents[1]
ADDON = ROOT / "addon"
OUT = ROOT / "tests" / "out"
VIS = OUT / "visible"
VIS.mkdir(parents=True, exist_ok=True)
ARCH = r"C:\Program Files\Epic Games\UE_5.7\Engine\Plugins\MetaHuman\MetaHumanCoreTechLib\Content\ArchetypeDNA"
TMPL = str(next((ROOT / "_reference").glob("**/mh_expression_editor/res/MH.6/template.dna"), ""))
# the archetype as Unreal exports it with the MetaHuman-compatible axes (Left, Down, Front), optional
LEFT = [ROOT / "_reference" / "left_handed" / f"SKM_{p}_left.dna" for p in ("Face", "Body")]
LEFT = [str(p) for p in LEFT] if all(p.exists() for p in LEFT) else []
DEFAULT = [ROOT / "_reference" / "left_handed" / f"SKM_{p}_default.dna" for p in ("Face", "Body")]
DEFAULT = [str(p) for p in DEFAULT] if all(p.exists() for p in DEFAULT) else []
sys.path.insert(0, str(ADDON))

SUITES = [
    ("DNA round trip", "dna_roundtrip.py", [f"{ARCH}\\SKM_Face.dna", f"{ARCH}\\SKM_Body.dna", TMPL]),
    ("Left-handed DNA", "dna_handedness_test.py", [f"{ARCH}\\SKM_Face.dna", f"{ARCH}\\SKM_Body.dna"]
     + [a for files in (LEFT, DEFAULT) if files
        for a in ("--pair", files[0], f"{ARCH}\\SKM_Face.dna", "--pair", files[1], f"{ARCH}\\SKM_Body.dna")]),
    ("DNA editing", "dna_edit_test.py", [f"{ARCH}\\SKM_Body.dna"]),
    ("Expression maths", "expression_core_test.py", [TMPL]),
    ("Keep Combinations", "keep_combinations_test.py", [TMPL]),
    ("Transfer maths", "transfer_core_test.py", [TMPL]),
    ("Face rig features", "blender_face_features_test.py", ["--", TMPL]),
    ("Body rig (RBF, twist)", "blender_body_rig_test.py", ["--", ARCH, str(OUT / "body_rig")]),
    ("Face Rig LOD", "blender_rig_lod_test.py", ["--", ARCH]),
    ("Pose Editor", "blender_pose_test.py", ["--", ARCH, str(OUT / "pose")]),
    ("Expression Editor", "blender_expression_test.py", ["--", TMPL, str(OUT / "expr")]),
    ("Sculpt owner", "blender_sculpt_owner_test.py", ["--", TMPL, str(OUT / "sculpt_owner")]),
    ("Keep My Edits maths", "keep_edits_core_test.py", [TMPL, str(OUT / "keep_edits_core"), f"{ARCH}\\SKM_Body.dna"]),
    ("Apply from mesh", "blender_apply_mesh_test.py", ["--", TMPL, str(OUT / "apply_mesh"),
                                                          f"{ARCH}\\SKM_Body.dna"]),
    ("Neck seam", "blender_neck_seam_test.py", ["--", f"{ARCH}\\SKM_Face.dna", f"{ARCH}\\SKM_Body.dna",
                                                str(OUT / "neck_seam")]),
    ("Body Shape", "blender_body_shape_test.py", ["--", f"{ARCH}\\SKM_Face.dna", f"{ARCH}\\SKM_Body.dna",
                                                  str(OUT / "body_shape")]),
    ("Wrap any topology", "blender_wrap_test.py", ["--", TMPL, str(OUT / "wrap"), f"{ARCH}\\SKM_Face.dna",
                                                    f"{ARCH}\\SKM_Body.dna"]),
    ("Centimetres", "blender_units_test.py", ["--", TMPL, str(OUT / "units")]),
    ("Metre DNA", "blender_metre_dna_test.py", ["--", TMPL, str(OUT / "metre_dna"), ARCH + r"\SKM_Body.dna"]),
    ("Face board units", "blender_faceboard_units_test.py", ["--", TMPL]),
    ("LOD reach", "lod_reach_test.py", [TMPL]),
    ("Game LOD preview", "blender_game_lod_test.py", ["--", TMPL, str(OUT / "game_lod")]),
    ("Groom Exporter", "blender_groom_test.py", ["--", str(OUT / "groom")]),
    ("Bake keys", "blender_bake_keys_test.py", ["--", str(OUT / "bake_keys")]),
    ("Bake Rig Animation", "blender_bake_test.py", ["--", ARCH, str(OUT / "bake")]),
    ("Bind maths", "bind_core_test.py", []),
    ("Bind to Body", "blender_bind_test.py", ["--", ARCH, str(OUT / "bind")]),
    ("Left-handed DNA (Blender)", "blender_handedness_test.py", ["--", ARCH, str(OUT / "handedness")] + LEFT + DEFAULT),
    ("Export to Unreal", "blender_export_test.py", ["--", ARCH, str(OUT / "ue_export")]),
    ("Ready for Unreal Check", "blender_unreal_check_test.py", ["--", ARCH, str(OUT / "unreal_check"), TMPL]),
    ("Pose Stress Test maths", "stress_core_test.py", [TMPL, f"{ARCH}\\SKM_Body.dna"]),
]
LOG = VIS / "results.txt"
LOG.write_text("", encoding="utf-8")
summary: list[str] = []
state = {"i": 0, "phase": "run"}


def log(line: str) -> None:
    print(line)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def unregister_all() -> None:
    mfb = sys.modules.get("mfb")
    if mfb is None:
        return
    for mod in reversed(mfb._MODULES):
        try:
            mod.unregister()
        except Exception:
            pass


def view3d():
    win = bpy.context.window_manager.windows[0]
    for area in win.screen.areas:
        if area.type == "VIEW_3D":
            region = next(r for r in area.regions if r.type == "WINDOW")
            return win, area, region
    return win, None, None


def frame_scene() -> None:
    win, area, region = view3d()
    if area is None:
        return
    area.spaces.active.shading.type = "SOLID"
    for o in bpy.context.view_layer.objects:
        if o.type == "MESH" and not o.hide_get():
            o.select_set(True)
    with bpy.context.temp_override(window=win, area=area, region=region):
        try:
            bpy.ops.view3d.view_selected()
        except Exception:
            bpy.ops.view3d.view_all()
    area.tag_redraw()


def shot(name: str) -> None:
    win, area, _ = view3d()
    with bpy.context.temp_override(window=win, area=area or win.screen.areas[0]):
        bpy.ops.screen.screenshot(filepath=str(VIS / f"{name}.png"), check_existing=False)


def run_suite() -> float:
    name, script, args = SUITES[state["i"]]
    log(f"=== {name}")
    sys.argv = [bpy.app.binary_path, *args]
    buf = io.StringIO()
    t = time.perf_counter()
    try:
        with contextlib.redirect_stdout(buf):
            runpy.run_path(str(ROOT / "tests" / script), run_name="__main__")
    except SystemExit:
        pass
    except Exception:
        buf.write("[FAIL] crashed\n" + traceback.format_exc())
    text = buf.getvalue()
    lines = [l for l in text.splitlines() if l.startswith(("[PASS]", "[FAIL]")) or "Traceback" in l or "Error:" in l]
    for l in lines:
        log("  " + l)
    passed = sum(l.startswith("[PASS]") for l in lines)
    failed = sum(l.startswith("[FAIL]") for l in lines)
    summary.append(f"{name:<24} {passed:3d} passed {failed:3d} failed   ({time.perf_counter() - t:.0f} s)")
    frame_scene()
    return 1.0


def finish() -> None:
    log("")
    log("SUMMARY")
    for s in summary:
        log("  " + s)
    total_p = sum(int(s.split()[-6]) for s in summary)
    total_f = sum(int(s.split()[-4]) for s in summary)
    log(f"  TOTAL {total_p} passed, {total_f} failed")
    log("ALL DONE")
    txt = bpy.data.texts.new("MFB Test Results")
    txt.write(LOG.read_text(encoding="utf-8"))
    win, area, _ = view3d()
    for a in win.screen.areas:
        if a.type == "PROPERTIES":
            a.type = "TEXT_EDITOR"
            a.spaces.active.text = txt
            a.spaces.active.show_word_wrap = True
            break


def runner():
    try:
        if state["phase"] == "run":
            if state["i"] >= len(SUITES):
                finish()
                state["phase"] = "done"
                return None
            unregister_all()
            delay = run_suite()
            state["phase"] = "shot"
            return delay
        if state["phase"] == "shot":
            name = SUITES[state["i"]][0]
            shot(f"{state['i'] + 1:02d}_{name.split(' (')[0].replace(' ', '_').lower()}")
            state["i"] += 1
            state["phase"] = "run"
            return 0.5
    except Exception:
        log("[FAIL] runner: " + traceback.format_exc())
        state["i"] += 1
        state["phase"] = "run"
        return 0.5
    return None


bpy.app.timers.register(runner, first_interval=3.0, persistent=True)
