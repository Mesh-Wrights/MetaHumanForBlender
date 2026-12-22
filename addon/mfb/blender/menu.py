"""Top-bar "MetaHuman" menu, About, licence, environment checks, preferences (Check for Updates: updates.py)."""
from __future__ import annotations

import sys
from pathlib import Path

import bpy
from bpy.props import BoolProperty, PointerProperty, StringProperty

from . import updates
from .batch_export import MFB_PG_batch, MFB_PG_batch_file

ADDON_DIR = Path(__file__).resolve().parents[1]
PACKAGE = __package__.rsplit(".", 1)[0]          # "mfb" or "bl_ext.<repo>.mfb"
LICENSE_URL = "https://www.gnu.org/licenses/gpl-3.0.html"
MIN_BLENDER = (4, 2, 0)

TOOLS = (("MFB_PT_assembler", "Character Assembler", "ARMATURE_DATA"),
         ("MFB_PT_expression", "Expression Editor", "SHAPEKEY_DATA"),
         ("MFB_PT_body", "Body Shape", "OUTLINER_OB_ARMATURE"),
         ("MFB_PT_retarget", "Retarget", "ACTION_TWEAK"),
         ("MFB_PT_hand_pose", "Hand Poses", "HAND"),
         ("MFB_PT_body_controls", "Body Animation Controls", "CON_KINEMATIC"),
         ("MFB_PT_pose", "Pose Editor", "POSE_HLT"),
         ("MFB_PT_history", "DNA History", "RECOVER_LAST"),
         ("MFB_PT_photo_match", "Photo Match", "IMAGE_REFERENCE"),
         ("MFB_PT_groom", "Groom Exporter", "CURVES_DATA"),
         ("MFB_PT_hair_cards", "Hair Cards", "OUTLINER_OB_CURVES"),
         ("MFB_PT_dna_cleanup", "Clean Up DNA Copies", "TRASH"))


def addon_version() -> str:
    manifest = ADDON_DIR / "blender_manifest.toml"
    for line in manifest.read_text(encoding="utf-8").splitlines() if manifest.exists() else []:
        if line.startswith("version"):
            return line.split("=", 1)[1].strip().strip('"')
    return "0.0.0"


def environment_report() -> list[tuple[str, bool, str]]:
    """(check, ok, detail) rows: Blender version, numpy, bundled data, platform."""
    rows = []
    rows.append(("Blender version", bpy.app.version >= MIN_BLENDER,
                 f"{bpy.app.version_string} (needs {'.'.join(map(str, MIN_BLENDER))} or later)"))
    try:
        import numpy
        rows.append(("numpy", True, numpy.__version__))
    except ImportError:
        rows.append(("numpy", False, "not found; Blender normally bundles it"))
    data = ADDON_DIR / "data" / "wrinkle_masks.json"
    rows.append(("Add-on data files", data.exists(), data.name))
    rows.append(("Platform", True, f"{sys.platform}, Python {sys.version.split()[0]} (pure Python, no binaries)"))
    return rows


def about_lines() -> list[str]:
    """What Copy Details puts on the clipboard: the version, then one line per environment check."""
    return [f"MetaHuman for Blender {addon_version()}"] + [
        f"{name}: {'ok' if ok else 'PROBLEM'} - {detail}" for name, ok, detail in environment_report()]


def _prefs():
    addon = bpy.context.preferences.addons.get(PACKAGE)
    return addon.preferences if addon else None


class MFB_AddonPreferences(bpy.types.AddonPreferences):
    bl_idname = PACKAGE

    library: StringProperty(
        name="MetaHumans Directory", subtype="DIR_PATH",
        description="Folder with your exported MetaHumans (one sub-folder per character); "
                    "the Character Assembler remembers it between sessions")
    styles_dir: StringProperty(
        name="Hairstyles Directory", subtype="DIR_PATH",
        description="Folder where the Hairstyle Library saves and finds styles. Empty: the add-on's own user folder")
    check_daily: BoolProperty(
        name="Check for Updates Daily", default=True,
        description="Once a day, when Blender's Allow Online Access is on, look for a newer version on GitHub "
                    "and offer to install it")
    allow_unreal_sync: BoolProperty(
        name="Allow Send to Unreal", default=False,
        description="Let Send to Unreal (Export to Unreal panel) export the character and have the Unreal Editor "
                    "open on this computer import it, through Unreal's Python Remote Execution. Off: the add-on "
                    "never talks to Unreal")
    batch: PointerProperty(type=MFB_PG_batch)     # Batch Export's list and settings, kept between sessions

    def draw(self, context):
        layout = self.layout
        layout.prop(self, "library")
        layout.prop(self, "styles_dir")
        row = layout.row()
        row.prop(self, "check_daily")
        row.operator("mfb.check_updates", icon="FILE_REFRESH")
        layout.prop(self, "allow_unreal_sync")
        box = layout.box()
        box.label(text=f"MetaHuman for Blender {addon_version()}", icon="INFO")
        for name, ok, detail in environment_report():
            row = box.row()
            row.label(text=name, icon="CHECKMARK" if ok else "ERROR")
            row.label(text=detail)
        box.operator("mfb.copy_about", icon="COPYDOWN")
        row = layout.row()
        row.operator("mfb.open_doc", text="Documentation", icon="HELP").doc = "docs/GUIDE.md"
        row.operator("wm.url_open", text="Licence (GPL-3.0, gnu.org)", icon="URL").url = LICENSE_URL


class MFB_OT_open_tool(bpy.types.Operator):
    """Open a MetaHuman for Blender tool as a floating panel"""
    bl_idname = "mfb.open_tool"
    bl_label = "Open Tool"

    panel: StringProperty()

    def execute(self, context):
        if not hasattr(bpy.types, self.panel):
            self.report({"ERROR"}, f"{self.panel} is not available")
            return {"CANCELLED"}
        bpy.ops.wm.call_panel("INVOKE_DEFAULT", name=self.panel, keep_open=True)
        return {"FINISHED"}


class MFB_OT_about(bpy.types.Operator):
    """Version, environment checks and where to find help"""
    bl_idname = "mfb.about"
    bl_label = "About MetaHuman for Blender"

    def invoke(self, context, event):
        return context.window_manager.invoke_popup(self, width=520)

    def draw(self, context):
        layout = self.layout
        layout.label(text=f"MetaHuman for Blender {addon_version()}", icon="INFO")
        layout.label(text="Assemble, rig, edit and export DNA-based digital humans in Blender.")
        col = layout.column(align=True)
        for name, ok, detail in environment_report():
            row = col.row()
            row.label(text=name, icon="CHECKMARK" if ok else "ERROR")
            row.label(text=detail)
        layout.separator()
        layout.operator("mfb.copy_about", icon="COPYDOWN")

    def execute(self, context):
        return {"FINISHED"}


class MFB_OT_copy_about(bpy.types.Operator):
    """Copy version and environment details to the clipboard, for support requests"""
    bl_idname = "mfb.copy_about"
    bl_label = "Copy Details"

    def execute(self, context):
        context.window_manager.clipboard = "\n".join(about_lines())
        self.report({"INFO"}, "Details copied")
        return {"FINISHED"}


class MFB_OT_open_doc(bpy.types.Operator):
    """Open a document that ships with the add-on"""
    bl_idname = "mfb.open_doc"
    bl_label = "Open Document"

    doc: StringProperty()

    def execute(self, context):
        path = ADDON_DIR / self.doc
        if not path.exists():
            self.report({"ERROR"}, f"{self.doc} is missing from the add-on")
            return {"CANCELLED"}
        bpy.ops.wm.path_open(filepath=str(path))
        return {"FINISHED"}


class MFB_MT_main(bpy.types.Menu):
    bl_idname = "MFB_MT_main"
    bl_label = "MetaHuman"

    def draw(self, context):
        layout = self.layout
        updates.draw_menu_notice(layout)
        for panel, label, icon in TOOLS:
            op = layout.operator("mfb.open_tool", text=label, icon=icon)
            op.panel = panel
        layout.separator()
        layout.operator("mfb.open_doc", text="Documentation", icon="HELP").doc = "docs/GUIDE.md"
        layout.operator("wm.url_open", text="View Licence (GPL-3.0)", icon="TEXT").url = LICENSE_URL
        layout.operator("mfb.check_updates", icon="FILE_REFRESH")
        layout.separator()
        layout.operator("mfb.about", icon="INFO")
        layout.label(text=f"Version {addon_version()}")


def _draw_topbar(self, context):
    self.layout.menu("MFB_MT_main")


# Batch Export's property groups first: the preferences hold them
CLASSES = (MFB_PG_batch_file, MFB_PG_batch, MFB_AddonPreferences, MFB_OT_open_tool, MFB_OT_about, MFB_OT_copy_about,
           MFB_OT_open_doc, MFB_MT_main)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.TOPBAR_MT_editor_menus.append(_draw_topbar)
    rows = environment_report()
    if not all(ok for _, ok, _ in rows):
        print("[mfb] environment check:", "; ".join(f"{n}: {'ok' if ok else 'PROBLEM'} - {d}" for n, ok, d in rows))


def unregister():
    bpy.types.TOPBAR_MT_editor_menus.remove(_draw_topbar)
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
