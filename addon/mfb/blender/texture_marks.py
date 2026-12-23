"""What the texture tools leave on the character's materials, for each to see the others' work: Neck Seam Match, Hand
Detail and Bake Wrinkles change the image an image node shows and mark the node; Nails and Palms adds nodes over the
base colour, whose own node the other tools go on changing, and the nails are painted again over the result.

An image node two tools changed always has the match at the bottom and the bakes over it: `mfb_neck_match_from` the
texture's own image, `mfb_neck_match_to` the matched one, and a bake's mark the image it was made over, which is the
matched one then. A new match, or none, puts another image under the bakes (over_new_base): each baked image is made
again over it (core.texture.rebase), not baked again, so the tools can run and be undone in any order. The sculpts
record the images of their bakes too, and follow. A file saved by an older version can have the match over the bakes:
settle() puts it right."""
from __future__ import annotations

import re
from pathlib import Path

import bpy
import numpy as np

from ..core import texture as T
from . import look
from . import materials as M
from . import texture_transfer as TT

NECK_FROM = "mfb_neck_match_from"   # on an image node Neck Seam Match changed: the name of the image it showed before,
NECK_TO = "mfb_neck_match_to"       # of the matched image it put there,
NECK_PATH = "mfb_neck_match_path"   # and the file of the one before
HANDS = "mfb_hands_original"        # on an image node Hand Detail baked into: the image from before the first bake
WRINKLES = "mfb_wrinkle_original"   # the same, of Bake Wrinkles
NAILS = "mfb_nails"                 # on the body material: what Nails and Palms made
BAKES = {HANDS: "Hand Detail", WRINKLES: "Wrinkle Maps"}
RECORDS = {HANDS: "mfb_hands_baked", WRINKLES: "mfb_wrinkle_baked"}     # on the sculpts: {texture: [over, made]}
BAKED_NAMES = ("_hands", "_wrinkles")       # in the name of every baked image
KEPT = "mfb_kept_for_restore"       # on an image: its fake user is ours
MADE_FROM = "mfb_rebased_from"      # on an image over_new_base made: [the first base, the first baked image]


# --------------------------------------------------------------------------- what a node shows


def is_matched(node) -> bool:
    """Whether a node shows Neck Seam Match's work: its image, or what was baked over it."""
    prop = bake_mark(node)
    return _shows_match(node) or bool(prop and node[prop] == node.get(NECK_TO))


def _shows_match(node) -> bool:
    return node.get(NECK_TO) is not None and node.image is not None and node.image.name == node[NECK_TO]


def _sculpt_records():
    """(object, property, {texture: [the image baked over, the image made]}) of each sculpt that was baked."""
    for obj in bpy.data.objects:
        for prop in RECORDS.values():
            if prop in obj:
                yield obj, prop, {k: list(v) for k, v in obj[prop].items()}


def bake_mark(node) -> str:
    """The mark of the bakes a node shows (under a match an older version made over them, too), or "": also when the
    user has put another image there since."""
    prop = next((p for p in BAKES if node.get(p) is not None), "")
    if not prop or node.image is None:
        return ""
    name = node[NECK_FROM] if _shows_match(node) else node.image.name
    made = any(name == pair[1] for _, _, record in _sculpt_records() for pair in record.values())
    return prop if made or any(n in name for n in BAKED_NAMES) else ""


def under_nails(mat, node) -> bool:
    """Whether Nails and Palms paints over what this node shows: it is the base colour under the painted one."""
    return mat.get(NAILS) is not None and TT._state(mat) == "valid" and TT._parts(mat)["base"] == node


def done_over_nails(node) -> str:
    """The tool of an older version that changed the painted nails' own image, when its result shows, or ""."""
    if _shows_match(node):
        return "Neck Seam Match"
    return next((label for prop, label in BAKES.items() if node.get(prop) is not None), "")


def preview_problem(mat) -> str:
    """Why a texture tool can't work on the material an object shows: it is Unreal Look's, gone when the look goes
    off; or ""."""
    if mat is None or not mat.get(look.PROP_KIND):
        return ""
    return (f"{mat.name} is Unreal Look's preview material, and goes when you turn it off: turn Unreal Look off first "
            f"(click Simple)")


# --------------------------------------------------------------------------- the images to go back to


def keep(img) -> None:
    """Keep an image no node may show now in the file, for a Restore."""
    if not img.use_fake_user:
        img.use_fake_user = True
        img[KEPT] = True


def release(img) -> None:
    """An image is shown again: give back the fake user keep() gave it, unless something still goes back to it."""
    if not img.get(KEPT):
        return
    for mat in bpy.data.materials:
        for node in mat.node_tree.nodes if mat.node_tree is not None else ():
            if any(node.get(p) == img.name for p in (NECK_FROM, *BAKES)):
                return
    if any(img.name in pair for _, _, record in _sculpt_records() for pair in record.values()) \
            or any(img.name in i.get(MADE_FROM, ()) for i in bpy.data.images):
        return
    img.use_fake_user = False
    del img[KEPT]


def before_match(mat, node):
    """The image a node showed before Neck Seam Match. One that isn't in the file any more is loaded again: from its
    recorded file or, in a file an older version saved, from a file of its name in the material's texture folders.
    None when it can't be found."""
    name = node.get(NECK_FROM)
    if not isinstance(name, str) or not name:
        return None
    if name in bpy.data.images:
        return bpy.data.images[name]
    recorded = bpy.path.abspath(str(node.get(NECK_PATH, "")))
    path = Path(recorded) if recorded and Path(recorded).is_file() else _find_file(mat, name)
    if path is None:
        return None
    img = bpy.data.images.load(str(path), check_existing=True)
    if not img.is_float and node.image is not None and not node.image.is_float \
            and img.colorspace_settings.name != node.image.colorspace_settings.name:
        img.colorspace_settings.name = node.image.colorspace_settings.name
    return img


def _find_file(mat, image: str) -> Path | None:
    """A file with an image's name, where the material's other images are or in its character's textures folder."""
    wanted = {re.sub(r"\.\d{3,}$", "", image).lower(), image.lower()}
    folders = [Path(bpy.path.abspath(n.image.filepath)).parent for n in mat.node_tree.nodes
               if n.type == "TEX_IMAGE" and n.image is not None and n.image.filepath]
    folders += [Path(bpy.path.abspath(root[look.PROP_TEXTURES])) for root in bpy.data.collections
                if root.get(look.PROP_TEXTURES) and any(look.own_material(o) == mat for o in root.all_objects)]
    for folder in dict.fromkeys(folders):
        for p in sorted(folder.rglob("*")) if folder.is_dir() else ():
            if p.name.lower() in wanted or (p.stem.lower() in wanted and p.suffix.lower() in M.IMAGE_EXTS):
                return p
    return None


# --------------------------------------------------------------------------- another image under the bakes


def _linear(img) -> np.ndarray:
    """(h, w, 4) an image's pixels, the colours linear."""
    w, h = img.size
    if not w or not h:
        raise TT.Refused(f"{img.name} has no pixels (its file is missing?)")
    px = np.empty(w * h * img.channels, np.float32)
    img.pixels.foreach_get(px)
    px = px.reshape(h, w, img.channels)
    out = np.ones((h, w, 4), np.float32)
    out[..., :3] = px[..., :3] if img.channels >= 3 else px[..., :1]
    if img.channels in (2, 4):
        out[..., 3] = px[..., -1]
    if not img.is_float and img.colorspace_settings.name == "sRGB":
        out[..., :3] = T.srgb_to_linear(out[..., :3])
    return out


def _rebased(img, old, new, name: str, made: list):
    """`img`, a colour image made over the image `old`, as it would be over `new`: a new image, added to `made`; or
    the first one again when `new` is what that was made over."""
    first = [bpy.data.images.get(n) for n in img.get(MADE_FROM, ())]
    if len(first) == 2 and all(first):          # always from the first: going back and forth loses nothing
        old, img = first
    if new == old:
        return img
    px = _linear(img)
    h, w = px.shape[:2]
    px[..., :3] = T.rebase(px[..., :3], *(T.resample(_linear(i)[..., :3], h, w) for i in (old, new)))
    space = img.colorspace_settings.name
    if img.is_float or space == "sRGB":
        px[..., :3], space = T.linear_to_srgb(px[..., :3]), "sRGB"
    try:
        out, _ = TT.new_texture(name, px, space, img.is_float)
    except (OSError, RuntimeError) as exc:
        raise TT.Refused(f"Couldn't save {name}: {exc}") from exc
    made.append(out)
    out[MADE_FROM] = [old.name, img.name]
    keep(old)
    keep(img)
    return out


def over_new_base(node, prop: str, new, made: list, known: dict | None = None) -> dict:
    """{image name: image} that puts the image `new` under the bakes (their mark: `prop`) a node shows, for
    put_over(): the baked image it shows, those before it a sculpt could be baked over again, and what they were made
    over. New images are added to `made`; `known` ones aren't made again. Changes nothing; raises Refused when it
    can't."""
    old = bpy.data.images.get(node[prop])
    if old is None:
        raise TT.Refused(f"{node.name}: the image it showed before {BAKES[prop]} ({node[prop]}) is gone")
    if old == new:
        return {}
    names, pairs = [node.image.name], [p for _, _, record in _sculpt_records() for p in record.values()]
    for name in names:
        names += [over for over, baked in pairs if baked == name and over not in names and over != old.name
                  and over in bpy.data.images]
    images = {old.name: new, **(known or {})}
    return {**images, **{n: _rebased(bpy.data.images[n], old, new, re.sub(r"\.\d{3,}$", "", n), made)
                         for n in names if n not in images}}


def put_over(node, prop: str, images: dict) -> None:
    """Show what over_new_base() made."""
    if not images:
        return
    keep(images[node[prop]])                    # under the bakes: no node shows it
    node.image, node[prop] = images[node.image.name], images[node[prop]].name
    for obj, record_prop, record in _sculpt_records():
        moved = {k: [images[over].name if over in images else over, images[baked].name]
                 for k, (over, baked) in record.items() if baked in images}
        if moved:
            obj[record_prop] = {**record, **moved}


def match_on_top(node) -> bool:
    """Whether a node shows a match an older version made over its bakes."""
    prop = bake_mark(node)
    return bool(prop) and _shows_match(node) and node[prop] != node[NECK_TO]


def settle(node) -> None:
    """Take a match an older version made over the bakes of a node under them. The node shows the same image."""
    if not match_on_top(node):
        return
    prop = bake_mark(node)
    own, baked = bpy.data.images.get(node[prop]), bpy.data.images.get(node[NECK_FROM])
    if own is None or baked is None:
        raise TT.Refused(f"{node.name}: the image it showed before {BAKES[prop] if own is None else 'Neck Seam Match'} "
                         f"({node[prop] if own is None else node[NECK_FROM]}) is gone")
    made: list = []
    matched = _rebased(node.image, baked, own, f"{Path(own.name).stem}_neck_matched", made)
    for img in made:                            # made of a match, not of a bake: nothing goes back to these
        del img[MADE_FROM]
    shown = node.image
    keep(own)
    node.image = baked
    put_over(node, prop, over_new_base(node, prop, matched, made, {baked.name: shown}))
    node[NECK_FROM], node[NECK_TO], node[NECK_PATH] = own.name, matched.name, own.filepath
