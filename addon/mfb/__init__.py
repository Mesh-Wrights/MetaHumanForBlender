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

# The Eyes and Mouth Fit Check is a sub-panel of the Expression Editor, so it registers after it. It stays apart from
# the lists above, which other features change at the same time
from .blender import eye_mouth_fit  # noqa: E402
_MODULES += (eye_mouth_fit,)


def register():
    for mod in _MODULES:
        mod.register()


def unregister():
    for mod in reversed(_MODULES):
        mod.unregister()
