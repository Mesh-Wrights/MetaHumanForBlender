"""Whether keys put on a character now would play and stay: what every tool that keys one checks before it changes
anything (Motion Retarget, Import Animation, Import Live Link Face, Lip Sync, Key Face, Hand Poses, Grip a Prop, Hand
Range of Motion, and the bakes of the Body Animation Controls and the Finger Controls)."""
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
    follow = "follows" if len(held) == 1 else "follow"
    return (f"{', '.join(held[:3])}{' ...' if len(held) > 3 else ''} of {arm.name} {follow} its Body Animation "
            f"Controls, which play over keys on the joints: Bake and Remove Controls first")


def action_problem(obj, strips: bool = True) -> str:
    """Why the action of `obj` (a character's armature, its face board, a prop) can't take keys: it is the hand range
    of motion, whose Remove deletes it, it comes from another file, or something else plays it too; or "". `strips`:
    an NLA strip of `obj` that plays it counts. A tool that keys only the current frame leaves it off: in tweak mode
    that strip is what the user is keying."""
    if obj.library is not None:
        return f"{obj.name} comes from a linked file: keys can't go on it here"
    ad = obj.animation_data
    action = ad.action if ad is not None else None
    if action is None:
        return ""
    record = obj.get(PROP_ROM)
    if record and record.get("action") == action:
        return (f"{obj.name} plays its Hand Range of Motion, and keys added to that action go when you remove it: "
                f"click Remove in Hand Range of Motion first")
    if action.library is not None:
        return f"{obj.name} plays an action from a linked file ({action.name}): give it an action of its own"
    if rig._plays_elsewhere(obj, action, getattr(ad, "action_slot", None), strips):
        return (f"{obj.name}'s action {action.name} also plays elsewhere (another object, or an NLA strip): give "
                f"{obj.name} an action of its own first")
    return ""


def problem(arm, joints=None, strips: bool = True) -> str:
    return controls_problem(arm, joints) or action_problem(arm, strips)
