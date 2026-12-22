"""MetaHuman for Blender.

Brings the MetaHuman workflow to Blender: Character Assembler, Expression
Editor, Pose Editor and Groom Exporter, on our own DNA reader/writer and RigLogic.
"""

from . import groom
from .blender import (bake, batch_export, bind, body_ui, export_ue, expression_ui, fit_report, garment, hidden_skin,
                      menu, penetration, pose_ui, pushout, refit, rig, texture_transfer, ui, unreal_check, updates,
                      wrap)

_MODULES = (menu, updates, ui, bind, garment, refit, penetration, pushout, hidden_skin, rig, bake, pose_ui,
            expression_ui, body_ui, fit_report, wrap, texture_transfer, unreal_check, export_ue, batch_export, groom)


def register():
    for mod in _MODULES:
        mod.register()


# Hand Corrective Poses (#170): a panel inside the Pose Editor, so registered after pose_ui
from .blender import hand_correctives_ui  # noqa: E402
_MODULES += (hand_correctives_ui,)


def unregister():
    for mod in reversed(_MODULES):
        mod.unregister()
