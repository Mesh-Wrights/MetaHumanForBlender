"""Ready for Unreal Check: the rules and the messages, in plain Python (numpy only, no bpy).

blender/unreal_check.py finds what each check looks at in the scene; the functions here turn that into one Line per
check: an error, a warning, or fine, with what Select selects and the Fix, if there is a safe one.

Which problems are errors (docs/export-to-unreal.md says the same):
- ERROR: Unreal gets a character that can't work as written, or the export leaves out a part it would write: a DNA
  file that is missing or that RigLogic can't run, a mesh whose vertices no longer match its DNA, separate
  skeletons (no head DNA, no face curves, or no body), and an animation the export refuses (a baked character, a
  head pose still being edited, controls that move the joints over their keys, an End frame before the Start frame).
- WARNING: the export writes it, but part of it may not be what you meant: another character than you think,
  clothes that won't follow the body, a DNA that differs from the one the character was assembled from, a head and a
  body DNA that don't put the joints they share at the same place, face keys outside the frame range, shapes you
  changed that the game's LOD doesn't show.
The check never stops an export: Export to Unreal stops only where it always did.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

# how far apart a head and a body may put a joint they share, in centimetres. Those MetaHuman Creator exports together
# agree within 0.001; Unreal's archetype is 0.24 to 3.5 off on 17 of the 27 joints (UE 5.7 to 5.9)
APART_CM = 0.1

ERROR, WARNING, OK = "ERROR", "WARNING", "OK"
_RANK = {OK: 0, WARNING: 1, ERROR: 2}

# (id, title) of each check, in the order the panel lists them
CHECKS = (("CHARACTERS", "Characters"), ("SKELETONS", "Skeletons"), ("CLOTHES", "Clothes"), ("MESHES", "Meshes"),
          ("DNA", "DNA"), ("ANIMATION", "Animation"), ("LOD", "Level of detail"))
TITLES = dict(CHECKS)

# what a Fix does: PICK the character named in fix_arg; COMBINE: turn on Combine Skeletons in the Character
# Assembler; RANGE: set the scene's frame range to fix_arg ("start,end")
FIXES = ("PICK", "COMBINE", "RANGE")


@dataclass
class Line:
    check: str                                              # an id of CHECKS
    level: str                                              # ERROR, WARNING or OK
    text: str
    objects: list[str] = field(default_factory=list)        # what Select selects, by name
    vertices: bool = False                                  # Select shows the vertices of those meshes that are wrong
    fix: str = ""                                           # one of FIXES, or ""
    fix_arg: str = ""

    @property
    def title(self) -> str:
        return TITLES[self.check]


def worst(levels) -> str:
    return max(levels, key=_RANK.__getitem__, default=OK)


def names(items, limit: int = 3) -> str:
    """'a, b and c', or 'a, b, c and 4 more' past `limit`."""
    items = list(items)
    if len(items) > limit:
        return f"{', '.join(items[:limit])} and {len(items) - limit} more"
    return ", ".join(items[:-1]) + (" and " if len(items) > 1 else "") + (items[-1] if items else "")


def not_checked(check: str, why: str) -> Line:
    """A check that couldn't run (a file it reads is malformed, say): a warning, so the other lines still show."""
    return Line(check, WARNING, f"Not checked: {why}")


def summary(lines: list[Line]) -> str:
    """'1 error and 2 warnings (Skeletons, Clothes, Animation)', or '' when every line is fine."""
    errors = sum(ln.level == ERROR for ln in lines)
    warnings = sum(ln.level == WARNING for ln in lines)
    if not errors and not warnings:
        return ""
    counts = [f"{n} {word}{'s' if n > 1 else ''}" for n, word in ((errors, "error"), (warnings, "warning")) if n]
    return f"{' and '.join(counts)} ({', '.join(ln.title for ln in lines if ln.level != OK)})"


# --------------------------------------------------------------------------- the checks


def no_character() -> Line:
    return Line("CHARACTERS", ERROR, "No assembled character found: assemble one with the Character Assembler")


def characters(count: int, rig: str, chosen: bool, pick: str = "") -> Line:
    """count: the characters in the scene (a head and a body skeleton of one character count once). chosen: the rig
    was picked (Character, a script's armature, or the selection with Selected Meshes Only), not taken as the first
    by name. pick: the character of the active object, which the Fix picks."""
    if count <= 1:
        return Line("CHARACTERS", OK, f"One character: {rig}", [rig])
    if chosen:
        return Line("CHARACTERS", OK, f"{count} characters in this scene; this export is {rig}'s", [rig])
    return Line("CHARACTERS", WARNING, f"{count} characters in this scene: the export takes {rig}, the first by name. "
                f"Pick one in Character" + (f", or click Fix to pick {pick}, the active object's" if pick else ""),
                [rig], fix="PICK" if pick else "", fix_arg=pick)


def skeletons(rig: str, role: str, partner: str) -> Line:
    """role: the rig's mfb_role ("combined", "head", "body"). partner: the other skeleton of the same character,
    assembled with Combine Skeletons off, or ""."""
    if partner and role == "body":
        return Line("SKELETONS", ERROR, f"{rig} is the body's skeleton only (Combine Skeletons was off): no head DNA "
                    f"and no face animation are written. Assemble again with Combine Skeletons on",
                    [rig, partner], fix="COMBINE")
    if partner:
        return Line("SKELETONS", ERROR, f"{rig} is the head's skeleton only (Combine Skeletons was off): the body and "
                    f"its DNA are left out. Assemble again with Combine Skeletons on", [rig, partner], fix="COMBINE")
    alone = {"head": "a head only", "body": "a body only"}.get(role)
    return Line("SKELETONS", OK, f"{rig} has {alone}" if alone else "Head and body share one skeleton")


def clothes(rig: str, unskinned: list[str], weightless: dict[str, int], left_out: list[str],
            written: bool = True, omitted: list[str] = (), body: bool = False) -> Line:
    """unskinned: meshes the FBX writes without skinning. weightless: {mesh: vertices with no weight on the bones
    the FBX keeps} of the skinned ones. left_out: meshes bound with Bind to Body or Bind to Garment that no
    character's rig deforms now, so no export writes them. written: the export writes the character FBX. omitted:
    selected meshes the rig doesn't deform, which Selected Meshes Only leaves out. body: the Body Only skeleton, so
    the weights that count are those on the body's joints."""
    if not written:
        return Line("CLOTHES", OK, "No character FBX written")
    parts = []
    if unskinned:
        parts.append(f"not skinned to {rig}, so they won't move with it: {names(unskinned)}")
    if weightless:
        parts.append(f"vertices without weights{' on the body skeleton' if body else ''}, which stay behind in "
                     "Unreal: " + names(f"{n} ({c})" for n, c in weightless.items()))
    if omitted:
        parts.append(f"selected, but {rig} doesn't deform them, so this export leaves them out: {names(omitted)}")
    if left_out:
        parts.append(f"bound once, but no rig deforms them now, so they are left out: {names(left_out)}")
    if not parts:
        return Line("CLOTHES", OK, "Every mesh is skinned, every vertex weighted"
                    + (" on the body skeleton" if body else ""))
    text = ". ".join(p[0].upper() + p[1:] for p in parts)
    return Line("CLOTHES", WARNING, text, [*unskinned, *weightless, *omitted, *left_out],
                vertices=bool(unskinned or weightless))


def meshes(changed: dict[str, tuple[int, int]], unmatched: list[str], written: bool = True) -> Line:
    """changed: {mesh: (vertices in Blender, vertices in its DNA)}. unmatched: meshes whose DNA has no mesh of
    their number."""
    if not written:
        return Line("MESHES", OK, "No character FBX written")
    parts = [f"{n} has {have} vertices, its DNA {want}" for n, (have, want) in changed.items()]
    parts += [f"{n} has no mesh in its DNA" for n in unmatched]
    if not parts:
        return Line("MESHES", OK, "Every mesh matches its DNA")
    return Line("MESHES", ERROR, f"Vertices were added or removed, so the DNA no longer fits: {names(parts)}. Undo "
                "that, or assemble the character again", [*changed, *unmatched])


def joints_apart(head: dict, body: dict) -> str:
    """What is wrong with where the head and the body DNA put the joints they share, "" when they agree. head, body:
    {joint name: its place at rest}, in centimetres and in the same axes."""
    shared = [n for n in head if n in body]
    apart = {n: float(np.linalg.norm(np.subtract(head[n], body[n]))) for n in shared}
    off = [n for n in shared if apart[n] > APART_CM]
    if not off:
        return ""
    far = max(off, key=apart.__getitem__)
    return (f"The head and body DNA put {len(off)} of the {len(shared)} joints they share at different places, up to "
            f"{apart[far]:.1f} cm ({far}): imported together into MetaHuman Creator, they can leave gaps between the "
            f"head and the body")


def dna(missing: list[str], unreadable: list[str], riglogic: list[tuple[str, str]], reference: list[str],
        objects=(), uncompared: list[str] = (), needed: bool = True, apart: str = "") -> Line:
    """missing, unreadable: what each file is for ("the head DNA", ...), with its path. riglogic: (level, text) of
    Validate's RigLogic checks of the DNA the export writes. reference: the errors of Validate's MetaHuman Creator
    checks against the DNA the character was assembled from (its joints, hierarchy, meshes and LODs).
    objects: the meshes whose DNA is missing or can't be read. uncompared: the originals recorded that are missing
    or can't be read, so that comparison wasn't made. needed: the export reads a DNA file at all. apart:
    joints_apart() of the head and body DNA the export writes."""
    if not needed:
        return Line("DNA", OK, "This export reads no DNA file")
    parts, levels = [], []
    for what, items in (("Missing", missing), ("Can't read", unreadable)):
        if items:
            parts.append(f"{what}: {names(items, 2)}")
            levels.append(ERROR)
    for level, text in riglogic:
        parts.append(text)
        levels.append(level)
    if reference:
        parts.append(f"Differs from the original DNA: {names(reference, 2)}")
        levels.append(WARNING)
    if uncompared:
        parts.append(f"Not compared with the original DNA: {names(uncompared, 2)}")
        levels.append(WARNING)
    text = names(parts, 4)
    if apart:                               # a sentence of its own: never among the "more" the list leaves out
        text = f"{text}. {apart}" if text else apart
        levels.append(WARNING)
    if not levels:
        return Line("DNA", OK, "Every DNA file is there and valid, with the original's joints and meshes")
    return Line("DNA", worst(levels), text, list(objects))


def body_animation(line: Line, why: str, asked: bool | None) -> Line:
    """The Animation line with why Body Animation would be refused ("" when it wouldn't). asked: the export writes it
    (an error: it stops), doesn't (nothing to say), or None before an export, which may (a warning)."""
    if not why or asked is False:
        return line
    text = f"{why}, or turn Body Animation off: the export stops" if asked else \
        f"{why}, for an export with Body Animation on"
    return replace(line, level=worst((line.level, ERROR if asked else WARNING)),
                   text=text if line.level == OK else f"{line.text}. {text}")


def animation(curves: str, frame_start: int, frame_end: int, keyed: tuple[int, int] | None, baked: str = "",
              scene_range: bool = True) -> Line:
    """curves: why no face curves are written, or "" when they are. keyed: the first and last frame of the face's
    keys, None without any. baked: why the face can't be read frame by frame (the rig is baked, or its head pose is
    being edited), "" when it can. scene_range: the frames are the scene's (the Fix sets those)."""
    if curves:
        return Line("ANIMATION", OK, f"No face curves written: {curves}")
    if frame_end < frame_start:
        return Line("ANIMATION", ERROR, f"End frame {frame_end} is before Start frame {frame_start}: the export stops")
    if baked:
        return Line("ANIMATION", ERROR, f"{baked}, or turn Face Animation Curves off: the export stops")
    if keyed is None:      # on purpose: a character exported for its look, unanimated, is ready as it is
        return Line("ANIMATION", OK, "No face keys: the face curves hold the face as it is")
    first, last = keyed
    if first == last and (last < frame_start or first > frame_end):    # a held pose: constant on every frame
        return Line("ANIMATION", OK, f"One face key, at frame {first}: the face curves hold that pose in frames "
                    f"{frame_start}-{frame_end}")
    if first < last and (last < frame_start or first > frame_end):
        fix = "RANGE" if scene_range else ""
        return Line("ANIMATION", WARNING, f"No face keys in frames {frame_start}-{frame_end}: they are at "
                    f"{first}-{last}, so the face curves hold a still face. Set the frame range"
                    + (", or click Fix" if fix else ""), fix=fix, fix_arg=f"{first},{last}" if fix else "")
    return Line("ANIMATION", OK, f"Face keys in frames {frame_start}-{frame_end}")


def level_of_detail(lod: int | None, changed: int, hidden: list[str], unknown: str = "",
                    written: bool = True) -> Line:
    """lod: the game LOD (Expression Editor), None without a head. changed: how many shapes were changed in Blender
    (that show at LOD 0). hidden: the channel names of those the game LOD doesn't show. unknown: why the shapes
    couldn't be compared, or "". written: the export writes the head (its mesh or its DNA)."""
    if lod is None:
        return Line("LOD", OK, "No head")
    if not written:
        return Line("LOD", OK, "No head written in this export")
    if lod == 0:
        return Line("LOD", OK, "Game LOD 0: every shape shows. Set Game LOD in the Expression Editor to the level "
                    "your game shows the face at")
    if unknown:
        return Line("LOD", OK, f"Game LOD {lod}: not checked, {unknown}")
    if not changed:
        return Line("LOD", OK, f"Game LOD {lod}: no shape was changed in Blender")
    if hidden:
        return Line("LOD", WARNING, f"Game LOD {lod} doesn't show {len(hidden)} of the {changed} shapes you changed: "
                    f"{names(hidden)}. They show only closer up")
    return Line("LOD", OK, f"Game LOD {lod} shows every shape you changed")


# --------------------------------------------------------------------------- shapes changed


def _dense(target, size: int) -> np.ndarray:
    out = np.zeros((size, 3), np.float64)
    if target is not None and len(target.vertex_indices):
        out[np.asarray(target.vertex_indices, np.int64)] = target.deltas
    return out


def edited_channels(dna, original, mesh_ids, tolerance: float = 1e-4) -> set[int]:
    """The blend shape channels whose targets on these meshes differ between `dna` and `original` by more than
    `tolerance` (DNA units: 1e-4 cm is a micrometre), a target added or removed included. Meshes not read, or read
    without their blend shapes, in either DNA are left out."""
    out: set[int] = set()
    for mi in (int(m) for m in mesh_ids):
        a = dna.meshes[mi] if mi < len(dna.meshes) else None
        b = original.meshes[mi] if mi < len(original.meshes) else None
        if a is None or b is None or not a.complete or not b.complete:
            continue
        ta, tb = {t.channel: t for t in a.blend_shapes}, {t.channel: t for t in b.blend_shapes}
        for ch in ta.keys() | tb.keys():
            x, y = ta.get(ch), tb.get(ch)
            size = 1 + max([int(np.max(t.vertex_indices)) for t in (x, y) if t is not None and len(t.vertex_indices)],
                           default=0)
            if np.abs(_dense(x, size) - _dense(y, size)).max(initial=0.0) > tolerance:
                out.add(int(ch))
    return out
