"""Whether keys put on a character's joints would play: what the tools that key an animation (Motion Retarget, Import
Animation, Import Live Link Face, Hand Range of Motion) check before they change anything."""
from __future__ import annotations

from . import rig

PROP_ROM = "mfb_hand_rom"       # hand_rom.PROP: the hand range of motion's record, on the armature


def controls_problem(arm, joints=None) -> str:
    """Why keys on `joints` (all, by default) wouldn't show: they follow the Body Animation Controls, which play over
    their own keys, and Bake and Remove Controls would key over them; or ""."""
    names = None if joints is None else set(joints)
    held = [pb.name for pb in arm.pose.bones if (names is None or pb.name in names) and rig.controlled(pb)]
    if not held:
        return ""
    return (f"{', '.join(held[:3])}{' ...' if len(held) > 3 else ''} of {arm.name} follow its Body Animation "
            f"Controls, which play over keys on the joints: Bake and Remove Controls first")


def action_problem(arm) -> str:
    """Why keys on the armature's action would be lost: it plays the hand range of motion, whose Remove deletes the
    action; or ""."""
    record, ad = arm.get(PROP_ROM), arm.animation_data
    if record and ad is not None and ad.action is not None and record.get("action") == ad.action:
        return (f"{arm.name} plays its Hand Range of Motion, and keys added to that action go when you remove it: "
                f"click Remove in Hand Range of Motion first")
    return ""


def problem(arm, joints=None) -> str:
    return controls_problem(arm, joints) or action_problem(arm)
