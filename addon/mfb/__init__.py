"""MetaHuman for Blender.

Brings the MetaHuman workflow to Blender: Character Assembler, Expression
Editor, Pose Editor, Groom Exporter and Hair Cards, on our own DNA reader/writer and RigLogic.
"""
from .blender import nail_maker

from .blender import fingers
from . import groom
from .blender import (anim_round_trip, arkit, bake, batch_export, bind, body_controls, body_lod_ui, body_ui,
                      clothing_correctives, contact_sheet, dna_cleanup, dna_history, edit_layers, export_ue,
                      expression_transfer, expression_ui, extra_bones, eye_life, fit_report, garment, garment_atlas,
                      garment_lod, groom_refit, hair_cards, hand_pose_ui, hidden_skin, lipsync, livelink, look, menu,
                      nails, neck_match, penetration, photo_match, pose_ui, pushout, refit, retarget, rig, stress_test,
                      texture_transfer, ui, unreal_check, unreal_sync, updates, wrap, wrinkle_baker)
from .blender import hand_contact

_MODULES = (menu, updates, ui, look, bind, extra_bones, garment, garment_atlas, garment_lod, refit, penetration,
            pushout, hidden_skin, rig, bake, lipsync, eye_life, livelink, clothing_correctives, pose_ui, expression_ui,
            contact_sheet, expression_transfer, edit_layers, body_ui, body_lod_ui, retarget, body_controls,
            hand_pose_ui, dna_history, fit_report, stress_test, wrap, texture_transfer, neck_match, nails, photo_match,
            wrinkle_baker, unreal_check, export_ue, unreal_sync, anim_round_trip, batch_export, arkit, groom_refit,
            groom, hair_cards, dna_cleanup)
_MODULES += (hand_contact,)                     # its panel is under Bind to Body's

_MODULES += (fingers,)          # Finger Controls: its panel sits under Body Shape (body_ui), registered first

from .blender import layers  # noqa: E402  (Layer Check and Push In: buttons in Bind to Body)
_MODULES += (layers,)

# The Eyes and Mouth Fit Check is a sub-panel of the Expression Editor, so it registers after it. It stays apart from
# the lists above, which other features change at the same time
from .blender import eye_mouth_fit  # noqa: E402
_MODULES += (eye_mouth_fit,)

from .blender import rings  # noqa: E402  (Ring Fit, under the Character Assembler)
_MODULES += (rings,)

from .blender import hand_detail  # noqa: E402  (Hand Detail, under Body Shape)
_MODULES += (hand_detail,)

from .blender import hand_shape_ui  # noqa: E402  (Hand Shape, under Body Shape)
_MODULES += (hand_shape_ui,)

from .blender import blend  # noqa: E402  (Character Blend, under the Expression Editor)
_MODULES += (blend,)

from .blender import keep_edits_ui  # noqa: E402  (Keep My Edits)
_MODULES += (keep_edits_ui,)


def register():
    for mod in _MODULES:
        mod.register()


# Hand Corrective Poses (#170): a panel inside the Pose Editor, so registered after pose_ui
from .blender import hand_correctives_ui  # noqa: E402
_MODULES += (hand_correctives_ui,)

# Hand Range of Motion: a sub-panel of Body Shape, so it registers after body_ui
from .blender import hand_rom  # noqa: E402
_MODULES += (hand_rom,)


def unregister():
    for mod in reversed(_MODULES):
        mod.unregister()


_MODULES += (nail_maker,)       # Nail Maker: after ui, whose Character Assembler panel holds its own

# Grip a Prop: its panel sits under Body Shape (body_ui), so it registers after it
from .blender import grip  # noqa: E402
_MODULES += (grip,)
