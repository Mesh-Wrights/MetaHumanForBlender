"""Headless test of the add-on's registration and preferences. Needs no Epic data.

    blender -b --factory-startup --python-exit-code 1 --python tests/blender_prefs_test.py

Registers and unregisters the add-on twice and checks, each time: the top-bar MetaHuman menu and what it offers
(its tools, menu.TOOLS, as floating panels, Hand Poses, DNA History and Clean Up DNA Copies included, Documentation,
the licence, Check for Updates, About and the version; #43 brought them back after #23 removed them for the
extensions platform), the tool panels in the sidebar tab, the
four environment checks (no conflicting add-ons check), what Copy Details copies, what the preferences draw (the
daily update check on by default), and that unregistering leaves nothing behind. Then the manifest's permissions.
"""
import sys
from pathlib import Path

import bpy

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "addon"))

import mfb  # noqa: E402
from mfb.blender import menu  # noqa: E402

PANELS = ("MFB_PT_assembler", "MFB_PT_face", "MFB_PT_expression", "MFB_PT_body", "MFB_PT_retarget", "MFB_PT_hand_pose",
          "MFB_PT_pose", "MFB_PT_history", "MFB_PT_groom", "MFB_PT_hair_cards", "MFB_PT_export", "MFB_PT_dna_cleanup",
          "MFB_PT_photo_match")
ROWS = ["Blender version", "numpy", "Add-on data files", "Platform"]
results = []


def check(label, cond, detail=""):
    results.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{(' - ' + str(detail)) if detail != '' else ''}")


def topbar_callbacks():
    """Draw functions the add-on appended to Blender's top bar."""
    return [f for f in bpy.types.TOPBAR_MT_editor_menus._dyn_ui_initialize()
            if getattr(f, "__module__", "").startswith("mfb")]


class Recorder:
    """Stands in for a UILayout: records the operators and the label texts a draw function adds."""

    def __init__(self, ops, labels):
        object.__setattr__(self, "ops", ops)
        object.__setattr__(self, "labels", labels)

    def __getattr__(self, name):
        def call(*args, **kw):
            if name == "operator":
                self.ops.append(args[0])
            elif name == "label":
                self.labels.append(kw.get("text", ""))
            return self
        return call

    def __setattr__(self, name, value):
        pass                                     # operator properties (.doc, .url)


MENU_OPS = {"open_tool", "check_updates", "about", "update_notice", "update_install", "copy_about", "open_doc"}

for cycle in (1, 2):
    mfb.register()
    ops = set(dir(bpy.ops.mfb))
    check(f"#{cycle} the MetaHuman menu is in the top bar, once",
          hasattr(bpy.types, "MFB_MT_main") and len(topbar_callbacks()) == 1, topbar_callbacks())
    check(f"#{cycle} Open Tool, Check for Updates, the update notices, About, Copy Details and Documentation "
          "operators registered", MENU_OPS <= ops, sorted(MENU_OPS - ops))
    drawn, labels = [], []
    menu.MFB_MT_main.draw(type("M", (), {"layout": Recorder(drawn, labels)})(), bpy.context)
    check(f"#{cycle} the menu opens the {len(menu.TOOLS)} tools, then Documentation, the licence, Check for Updates "
          "and About", len(menu.TOOLS) >= 6 and drawn == ["mfb.open_tool"] * len(menu.TOOLS)
          + ["mfb.open_doc", "wm.url_open", "mfb.check_updates", "mfb.about"]
          and labels == [f"Version {menu.addon_version()}"], (drawn, labels))
    panels = [getattr(bpy.types, p, None) for p in PANELS]
    check(f"#{cycle} the tool panels are in the 3D Viewport sidebar, tab MetaHuman",
          all(p is not None and (p.bl_space_type, p.bl_region_type, p.bl_category) == ("VIEW_3D", "UI", "MetaHuman")
              for p in panels), [p for p, c in zip(PANELS, panels) if c is None])
    rows = [r[0] for r in menu.environment_report()]
    check(f"#{cycle} environment checks: Blender version, numpy, data files, platform", rows == ROWS, rows)
    lines = menu.about_lines()
    check(f"#{cycle} Copy Details: the version, then one line per check",
          lines[0] == f"MetaHuman for Blender {menu.addon_version()}" and [l.split(":")[0] for l in lines[1:]] == ROWS
          and "conflict" not in " ".join(lines).lower(), lines)
    drawn, labels = [], []
    menu.MFB_AddonPreferences.draw(type("Prefs", (), {"layout": Recorder(drawn, labels), "library": ""})(),
                                   bpy.context)
    check(f"#{cycle} preferences offer Check for Updates, Copy Details, Documentation and the licence",
          drawn == ["mfb.check_updates", "mfb.copy_about", "mfb.open_doc", "wm.url_open"], drawn)
    check(f"#{cycle} the daily update check is on by default",
          menu.MFB_AddonPreferences.bl_rna.properties["check_daily"].default is True)
    check(f"#{cycle} preferences show the version, then the four checks",
          labels[:1] == [f"MetaHuman for Blender {menu.addon_version()}"] and labels[1::2] == ROWS, labels)
    mfb.unregister()
    ops = set(dir(bpy.ops.mfb))
    check(f"#{cycle} unregister leaves no panel, operator or top-bar entry",
          not any(hasattr(bpy.types, p) for p in PANELS) and not MENU_OPS & ops and not hasattr(bpy.types, "MFB_MT_main")
          and not topbar_callbacks() and not hasattr(bpy.types.Scene, "mfb_assembler")
          and not hasattr(bpy.types.Scene, "mfb_body") and not hasattr(bpy.types.WindowManager, "mfb_dna_cleanup"))

manifest = (ROOT / "addon" / "mfb" / "blender_manifest.toml").read_text(encoding="utf-8")
permissions = manifest.split("[permissions]", 1)[1] if "[permissions]" in manifest else ""
lines = [l for l in permissions.strip().splitlines() if "=" in l]
values = {l.split("=", 1)[0].strip(): l.split("=", 1)[1].strip().strip('"') for l in lines}
check("the manifest asks for network access (Check for Updates) and files, each reason in Blender's 64 characters",
      set(values) == {"files", "network"} and all(0 < len(v) <= 64 for v in values.values()), values)

print(f"\n{sum(results)}/{len(results)} checks passed")
sys.exit(0 if all(results) else 1)
