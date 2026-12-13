"""MetaHuman for Blender.

Brings the MetaHuman workflow to Blender: Character Assembler, Expression
Editor, Pose Editor and Groom Exporter, on our own DNA reader/writer and RigLogic.
"""

from . import groom
from .blender import (bake, bind, export_ue, expression_ui, fit_report, menu, penetration, pose_ui, rig,
                      texture_transfer, ui, updates, wrap)

_MODULES = (menu, updates, ui, bind, penetration, rig, bake, pose_ui, expression_ui, fit_report, wrap,
            texture_transfer, export_ue, groom)


def register():
    for mod in _MODULES:
        mod.register()


def unregister():
    for mod in reversed(_MODULES):
        mod.unregister()
