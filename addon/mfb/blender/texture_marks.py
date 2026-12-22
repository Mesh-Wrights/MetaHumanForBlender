"""What the texture tools leave on the character's materials, for each to see the others' work: Neck Seam Match, Hand
Detail and Bake Wrinkles change the image an image node shows and mark the node, Nails and Palms adds nodes over the
base colour. Undone out of order, one would leave the other's result showing, or wipe it: the tools ask for the last
one first."""
from __future__ import annotations

from . import look
from . import texture_transfer as TT

NECK_FROM = "mfb_neck_match_from"   # on an image node Neck Seam Match changed: the name of the image it showed before
NECK_TO = "mfb_neck_match_to"       # and of the matched image it put there
HANDS = "mfb_hands_original"        # on an image node Hand Detail baked into: the image from before the first bake
WRINKLES = "mfb_wrinkle_original"   # the same, of Bake Wrinkles
NAILS = "mfb_nails"                 # on the body material: what Nails and Palms made
BAKES = {HANDS: "Hand Detail", WRINKLES: "Wrinkle Maps"}


def _shows_match(node) -> bool:
    return node.get(NECK_TO) is not None and node.image is not None and node.image.name == node[NECK_TO]


def baked_over_match(node) -> str:
    """The property of the bake done over the matched image of a node, or ""."""
    to = node.get(NECK_TO)
    if to is None or node.image is None or node.image.name == to:
        return ""
    return next((prop for prop in BAKES if node.get(prop) == to), "")


def under_nails(mat, node) -> bool:
    """Whether Nails and Palms paints over what this node shows: it is the base colour under the painted one."""
    return mat.get(NAILS) is not None and TT._state(mat) == "valid" and TT._parts(mat)["base"] == node


def match_over_bake(node, prop: str) -> bool:
    """Whether a node a bake changed (`prop`) shows Neck Seam Match's image, made from that bake's."""
    return _shows_match(node) and node.get(prop) is not None and node[prop] != node[NECK_TO]


def done_over(node) -> str:
    """The tool that changed what an image node shows, when its result shows now, or ""."""
    if _shows_match(node):
        return "Neck Seam Match"
    return next((label for prop, label in BAKES.items() if node.get(prop) is not None), "")


def fold(node) -> None:
    """A new match is made from what the node shows, a bake over an older match included: the bake's Restore gives
    back the image from before that older match then."""
    prop = baked_over_match(node)
    if prop and node.get(NECK_FROM):
        node[prop] = node[NECK_FROM]


def preview_problem(mat) -> str:
    """Why a texture tool can't work on the material an object shows: it is Unreal Look's, gone when the look goes
    off; or ""."""
    if mat is None or not mat.get(look.PROP_KIND):
        return ""
    return f"{mat.name} is Unreal Look's preview material, and goes when you turn it off: turn Unreal Look off first"
