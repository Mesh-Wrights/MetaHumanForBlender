"""Groom Check: the measurements and the messages, in plain Python (numpy only, no bpy).

groom/check.py reads the ticked hair of the Groom Exporter and measures it against the skin; the functions here
turn that into one Line per check: an error, a warning, or fine, with the strands Select selects.

Which limits are Unreal's and which are our advice (docs/groom-exporter.md says the same):
- Unreal's rules. Guides need hair in their group: "It is not possible to import a guides-only Groom Asset" (Epic's
  "Using Groom Caches with Hair" page), so a group of guides only is an ERROR and Export Groom refuses it. The point
  and strand limits come from Unreal 5.7's engine code (Shaders/Shared/HairStrandsDefinitions.h), not from Epic's
  docs, which give none: a strand keeps at most 255 points (GroomBuilder.cpp cuts the rest, with a log warning), a
  group at most 16,777,215 points and 4,194,303 strands. The 4 mm root distance is the one Epic's MetaHuman groom
  verification uses (MetaHumanSDK VerifyMetaHumanGroom.cpp: "strand roots that do not lie on the surface of the
  source mesh"). Unreal's binding itself has no distance: it binds each root to the nearest triangle it finds.
- Our advice: how deep a strand may dip under the skin, the tighter limits for short hair (peach fuzz, stubble),
  group names, strand IDs, strands with one point or no length, hair with no width, root UVs, and the size.
Every limit can be changed in the panel. The check never stops an export: Export Groom stops only where it always
did (a group of guides only).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .unreal_check import ERROR, OK, WARNING, names, worst

# (id, title) of each check, in the order the panel lists them
CHECKS = (("GROUPS", "Groups"), ("COUNTS", "Strands and points"), ("SHAPE", "Strand shape"),
          ("ROOTS", "Roots on the skin"), ("UNDER", "Under the skin"), ("WIDTH", "Width"), ("ROOT_UV", "Root UVs"),
          ("SIZE", "Size"))
TITLES = dict(CHECKS)

# Unreal 5.7's limits (Shaders/Shared/HairStrandsDefinitions.h)
UE_POINTS_PER_STRAND = (1 << 8) - 1          # HAIR_MAX_NUM_POINT_PER_CURVE: points past it are cut off
UE_POINTS_PER_GROUP = (1 << 24) - 1          # HAIR_MAX_NUM_POINT_PER_GROUP
UE_STRANDS_PER_GROUP = (1 << 22) - 1         # HAIR_MAX_NUM_CURVE_PER_GROUP
EPIC_ROOT_MM = 4.0                           # Epic's MetaHuman groom verification: roots within 4 mm of the mesh

ZERO_MM = 1e-4                               # a strand or a segment shorter than this has no length
SIZE_FACTOR = 10.0                           # a file this many times bigger or smaller than the hair is off


@dataclass
class Limits:
    """The thresholds, in mm unless said. The defaults: Unreal's and Epic's where there is one, else our advice."""
    root_mm: float = EPIC_ROOT_MM            # roots farther from the skin than this
    short_root_mm: float = 1.0               # ... for short hair
    under_mm: float = 0.5                    # points deeper under the skin than this
    short_under_mm: float = 0.2              # ... for short hair
    short_mm: float = 5.0                    # hair whose strands are mostly shorter than this is short hair
    max_points: int = UE_POINTS_PER_STRAND   # points per strand
    max_group_points: int = UE_POINTS_PER_GROUP
    max_group_strands: int = UE_STRANDS_PER_GROUP
    min_size_mm: float = 1.0                 # a groom smaller than this (its bounding box's diagonal)...
    max_size_mm: float = 5000.0              # ... or bigger than this looks off by a scale

    def root(self, short: bool) -> float:
        return self.short_root_mm if short else self.root_mm

    def under(self, short: bool) -> float:
        return self.short_under_mm if short else self.under_mm


@dataclass
class Line:
    check: str                                                   # an id of CHECKS
    level: str                                                   # ERROR, WARNING or OK
    text: str
    objects: list[str] = field(default_factory=list)             # what Select selects, by name
    strands: dict[str, np.ndarray] = field(default_factory=dict)  # {object: strand indices} Select selects

    @property
    def title(self) -> str:
        return TITLES[self.check]


def not_checked(check: str, why: str) -> Line:
    return Line(check, WARNING, f"Not checked: {why}")


def _n(count: int, word: str, plural: str = "") -> str:
    return f"{count:,} {word if count == 1 else (plural or word + 's')}"


def _mm(v: float) -> str:
    return f"{v:.2f} mm" if v < 10 else f"{v:.1f} mm" if v < 1000 else f"{v / 1000:.2f} m"


def _line(check: str, parts: list[tuple[str, str]], ok_text: str, objects=(), strands=None) -> Line:
    """One line from (level, text) parts; fine with ok_text when there are none."""
    if not parts:
        return Line(check, OK, ok_text)
    text = ". ".join(t for _, t in parts)
    return Line(check, worst(level for level, _ in parts), text, list(dict.fromkeys(objects)), dict(strands or {}))


# --------------------------------------------------------------------------- strands


def starts(sizes) -> np.ndarray:
    """(C,) the index of each strand's first point (its root)."""
    sizes = np.asarray(sizes, np.int64)
    return np.concatenate(([0], np.cumsum(sizes)[:-1])).astype(np.int64) if len(sizes) else np.zeros(0, np.int64)


def strand_of_point(sizes) -> np.ndarray:
    """(P,) the strand each point belongs to."""
    sizes = np.asarray(sizes, np.int64)
    return np.repeat(np.arange(len(sizes)), sizes)


def segments(sizes, positions) -> tuple[np.ndarray, np.ndarray]:
    """(lengths (S,), strand (S,)): each segment's length and its strand. A strand of n points has n - 1 segments."""
    p = np.asarray(positions, np.float64).reshape(-1, 3)
    owner = strand_of_point(sizes)
    if len(p) < 2:
        return np.zeros(0), np.zeros(0, np.int64)
    same = owner[1:] == owner[:-1]
    lengths = np.linalg.norm(p[1:] - p[:-1], axis=1)
    return lengths[same], owner[1:][same]


def lengths(sizes, positions) -> np.ndarray:
    """(C,) each strand's length, along its points (in the positions' units)."""
    seg, owner = segments(sizes, positions)
    out = np.zeros(len(np.asarray(sizes)))
    np.add.at(out, owner, seg)
    return out


def is_short(strand_lengths_mm, short_mm: float) -> bool:
    """Short hair (peach fuzz, stubble): most of its strands are shorter than short_mm."""
    v = np.asarray(strand_lengths_mm, np.float64)
    v = v[np.isfinite(v)]
    return bool(len(v)) and float(np.median(v)) < short_mm


@dataclass
class Shape:
    """Strands that are not a line Unreal can draw, as (C,) masks."""
    one_point: np.ndarray        # one point (or none)
    no_length: np.ndarray        # two or more points, all at one place
    repeated: np.ndarray         # two points in a row at one place: a segment with no direction
    not_finite: np.ndarray       # a point at NaN or infinity


def shape(sizes, positions, mm_per_unit: float) -> Shape:
    sizes = np.asarray(sizes, np.int64)
    p = np.asarray(positions, np.float64).reshape(-1, 3)
    bad_point = ~np.isfinite(p).all(axis=1)
    not_finite = np.zeros(len(sizes), bool)
    np.logical_or.at(not_finite, strand_of_point(sizes), bad_point)
    seg, owner = segments(sizes, np.where(bad_point[:, None], 0.0, p))
    seg_mm = seg * mm_per_unit
    total = np.zeros(len(sizes))
    np.add.at(total, owner, seg_mm)
    zero_seg = np.zeros(len(sizes), bool)
    np.logical_or.at(zero_seg, owner, seg_mm < ZERO_MM)
    one = sizes < 2
    no_length = ~one & (total < ZERO_MM) & ~not_finite
    return Shape(one, no_length, zero_seg & ~no_length & ~not_finite, not_finite)


def under_strands(signed_mm, ambiguous, sizes, limit_mm: float) -> tuple[np.ndarray, np.ndarray]:
    """(mask (C,), depth (C,) in mm): the strands with a point other than the root deeper under the skin than
    limit_mm, and each strand's deepest point under it (0 where none is). signed_mm (P,) is each point's signed
    distance (negative under the skin, NaN where not measured); ambiguous points (an open edge of the skin) count
    neither way."""
    sizes = np.asarray(sizes, np.int64)
    s = np.asarray(signed_mm, np.float64)
    depth_pt = np.where(np.isfinite(s) & ~np.asarray(ambiguous, bool), -s, 0.0)
    depth_pt[starts(sizes)[sizes > 0]] = 0.0          # the root: Roots on the skin measures it
    depth = np.zeros(len(sizes))
    np.maximum.at(depth, strand_of_point(sizes), np.maximum(depth_pt, 0.0))
    return depth > limit_mm, depth


# --------------------------------------------------------------------------- the checks


@dataclass
class Hair:
    """What the checks need to know about one ticked hair object."""
    name: str
    group_id: int = 0
    group_name: str = ""
    guides: bool = False
    strands: int = 0
    points: int = 0
    max_points: int = 0
    over_points: np.ndarray | None = None    # strand indices with more points than the limit


def groups(hairs: list[Hair], strand_ids: bool = True) -> Line:
    """Guide-only groups (an Unreal rule), several names on one group ID, one name on several IDs, rows without a
    name, and no strand IDs."""
    parts, objects = [], []
    ids: dict[int, list[Hair]] = {}
    for h in hairs:
        ids.setdefault(h.group_id, []).append(h)
    lonely = sorted(g for g, hs in ids.items() if all(h.guides for h in hs))
    for g in lonely:
        who = [h.name for h in ids[g]]
        parts.append((ERROR, f"Group {g} holds guides only ({names(who)}): Unreal can't import guides on their own, "
                             "so Export Groom refuses it. Give the guides the group ID of the hair they guide"))
        objects += who
    for g, hs in sorted(ids.items()):
        labels = list(dict.fromkeys(h.group_name for h in hs if h.group_name))
        if len(labels) > 1:
            parts.append((WARNING, f"Group {g} has {len(labels)} names ({names(labels)}): Unreal names a group after "
                                   f"its first strand, so it shows as {labels[0]}"))
            objects += [h.name for h in hs]
    by_name: dict[str, set[int]] = {}
    for h in hairs:
        if h.group_name:
            by_name.setdefault(h.group_name, set()).add(h.group_id)
    for label, gs in sorted(by_name.items()):
        if len(gs) > 1:
            parts.append((WARNING, f"{label} names groups {names([str(g) for g in sorted(gs)])}: they look alike in "
                                   "Unreal"))
            objects += [h.name for h in hairs if h.group_name == label]
    unnamed = [h.name for h in hairs if not h.group_name]
    if unnamed:
        parts.append((WARNING, f"No group name: {names(unnamed)}. Unreal shows their group ID as the name"))
        objects += unnamed
    if not strand_ids:
        parts.append((WARNING, "Strand IDs is off, so no groom_id is written. Unreal needs it only for debugging "
                               "and for closest-guide data"))
    shown = "; ".join(f"{g} {next((h.group_name for h in hs if h.group_name), '(no name)')}"
                      f"{' (guides only)' if g in lonely else ''}" for g, hs in sorted(ids.items()))
    return _line("GROUPS", parts, f"{_n(len(ids), 'group')}: {shown}", objects)


def counts(hairs: list[Hair], limits: Limits) -> Line:
    """Strands and points per group, and what passes the limits."""
    parts, objects, strands = [], [], {}
    over = [h for h in hairs if h.over_points is not None and len(h.over_points)]
    if over:
        n = sum(len(h.over_points) for h in over)
        cut = ". Unreal keeps the first 255 points of a strand and cuts the rest" \
            if limits.max_points >= UE_POINTS_PER_STRAND else ""
        parts.append((WARNING, f"{_n(n, 'strand')} with more than {limits.max_points} points "
                               f"({names(f'{h.name}: up to {h.max_points}' for h in over)}){cut}"))
        objects += [h.name for h in over]
        strands.update({h.name: h.over_points for h in over})
    per_group: dict[int, list[Hair]] = {}
    for h in hairs:
        per_group.setdefault(h.group_id, []).append(h)
    shown = []
    for g, hs in sorted(per_group.items()):
        c, p = sum(h.strands for h in hs), sum(h.points for h in hs)
        top = max((h.max_points for h in hs), default=0)
        shown.append(f"Group {g}: {_n(c, 'strand')}, {_n(p, 'point')} (up to {top} a strand)")
        if c > limits.max_group_strands:
            parts.append((WARNING, f"Group {g} has {c:,} strands, more than {limits.max_group_strands:,}"))
            objects += [h.name for h in hs]
        if p > limits.max_group_points:
            parts.append((WARNING, f"Group {g} has {p:,} points, more than {limits.max_group_points:,}"))
            objects += [h.name for h in hs]
    if parts:
        parts.append((OK, "; ".join(shown)))
    return _line("COUNTS", parts, "; ".join(shown) if shown else "No strands", objects, strands)


def strand_shape(found: dict[str, Shape], empty: list[str] = ()) -> Line:
    """found: {object: its Shape}. empty: hair objects without a strand, which the export skips."""
    parts, objects, strands = [], [], {}
    for what, attr in (("with one point", "one_point"), ("with no length (every point at one place)", "no_length"),
                       ("with two points in a row at one place", "repeated"),
                       ("with a point at an impossible place (NaN or infinity)", "not_finite")):
        hit = {name: np.flatnonzero(getattr(s, attr)) for name, s in found.items() if getattr(s, attr).any()}
        if hit:
            n = sum(len(v) for v in hit.values())
            parts.append((WARNING, f"{_n(n, 'strand')} {what}: {names(f'{k} ({len(v):,})' for k, v in hit.items())}"))
            objects += list(hit)
            for k, v in hit.items():
                strands[k] = np.union1d(strands.get(k, np.zeros(0, np.int64)), v)
    if empty:
        parts.append((WARNING, f"No strands, so the export skips them: {names(empty)}"))
        objects += list(empty)
    return _line("SHAPE", parts, "Every strand has two or more points and a length", objects, strands)


@dataclass
class Measured:
    """One hair object measured against the skin. distance_mm: (C,) each root's distance to the skin; depth_mm: (C,)
    each strand's deepest point under it. None where it wasn't measured, with why."""
    name: str
    skin: str = ""                       # what the roots were measured against, for the message
    depth_skin: str = ""                 # ... and the depth
    short: bool = False
    distance_mm: np.ndarray | None = None
    depth_mm: np.ndarray | None = None
    under: np.ndarray | None = None      # (C,) bool: deeper than the limit
    why: str = ""


def roots(measured: list[Measured], limits: Limits) -> Line:
    parts, objects, strands, fine = [], [], {}, []
    skipped = [m for m in measured if m.distance_mm is None]
    for m in measured:
        if m.distance_mm is None or not len(m.distance_mm):
            continue
        limit = limits.root(m.short)
        d = np.nan_to_num(m.distance_mm, nan=np.inf)
        far = np.flatnonzero(d > limit)
        kind = "short hair, " if m.short else ""
        if len(far):
            top = float(np.max(np.where(np.isfinite(d), d, 0.0)))
            all_far = len(far) == len(d)
            parts.append((WARNING, f"{m.name}: {_n(len(far), 'root')} of {len(d):,} farther than {_mm(limit)} "
                                   f"({kind}the limit) from {m.skin}, up to {_mm(top)}"
                                   + (": the hair isn't on it at all (wrong place, size or Surface?)"
                                      if all_far and top > 10 * limit else "")))
            objects.append(m.name)
            strands[m.name] = far
        else:
            fine.append(f"{m.name} within {_mm(limit)}")
    for m in skipped:
        parts.append((WARNING, f"{m.name} not measured: {m.why}"))
    if parts and fine:
        parts.append((OK, f"On the skin: {names(fine, 4)}"))
    return _line("ROOTS", parts, f"Every root on the skin: {names(fine, 4)}" if fine else "No strands", objects,
                 strands)


def under_skin(measured: list[Measured], limits: Limits) -> Line:
    parts, objects, strands, fine = [], [], {}, []
    skipped = [m for m in measured if m.depth_mm is None]
    for m in measured:
        if m.depth_mm is None or not len(m.depth_mm):
            continue
        limit = limits.under(m.short)
        hit = np.flatnonzero(m.under if m.under is not None else m.depth_mm > limit)
        kind = "short hair, " if m.short else ""
        if len(hit):
            parts.append((WARNING, f"{m.name}: {_n(len(hit), 'strand')} {'goes' if len(hit) == 1 else 'go'} deeper than {_mm(limit)} ({kind}the "
                                   f"limit) under {m.depth_skin}, up to {_mm(float(np.max(m.depth_mm)))}"))
            objects.append(m.name)
            strands[m.name] = hit
        else:
            fine.append(m.name)
    for m in skipped:
        parts.append((WARNING, f"{m.name} not measured: {m.why}"))
    if parts and fine:
        parts.append((OK, f"Above the skin: {names(fine, 4)}"))
    return _line("UNDER", parts, f"Every strand above the skin: {names(fine, 4)}" if fine else "No strands", objects,
                 strands)


def width(no_radius: list[str], zero: dict[str, np.ndarray], default_mm: float) -> Line:
    """no_radius: hair without a radius attribute, written default_mm wide. zero: {object: strand indices with a
    point of no width}."""
    parts, objects = [], []
    if no_radius:
        parts.append((WARNING, f"No width of their own, so they are written {default_mm:.2f} mm wide (Default "
                               f"Width): {names(no_radius)}"))
        objects += no_radius
    zero = {k: v for k, v in zero.items() if len(v)}
    if zero:
        n = sum(len(v) for v in zero.values())
        parts.append((WARNING, f"{_n(n, 'strand')} with a point of no width, so they may not show "
                               f"there: {names(f'{k} ({len(v):,})' for k, v in zero.items())}"))
        objects += list(zero)
    return _line("WIDTH", parts, "Every strand has a width", objects, zero)


def root_uvs(sources: dict[str, str], exported: bool = True) -> Line:
    """sources: {object: "attribute" (Blender's surface UVs on the strands), "surface" (from its surface's UV map) or
    "" (none)}. exported: Root UVs is on."""
    if not exported:
        return Line("ROOT_UV", WARNING, "Root UVs is off: Unreal makes root UVs itself, by a spherical mapping, and "
                    "textures or a binding by UV won't match the skin's UVs")
    none = [k for k, v in sources.items() if not v]
    if none:
        return Line("ROOT_UV", WARNING, f"No surface with UVs, so their root UVs are written as 0, 0: {names(none)}. "
                    "Set the hair's Surface and UV Map", none)
    return Line("ROOT_UV", OK, "Every hair has a surface with UVs")


def size(extent_mm: dict[str, float], file_scale: float, real_scale: float, limits: Limits) -> Line:
    """extent_mm: {object: the diagonal of its bounding box, real size in mm}. file_scale: Blender units to the file
    (Scale). real_scale: Blender units to centimetres (the scene's unit scale x 100): what Scale should be."""
    parts, objects = [], []
    ratio = file_scale / real_scale if real_scale > 0 else 1.0
    if ratio >= SIZE_FACTOR or ratio <= 1.0 / SIZE_FACTOR:
        parts.append((WARNING, f"Scale {file_scale:g} writes the hair {ratio:g} times its real size: with this "
                               f"scene's units, Scale {real_scale:g} writes it in Unreal's centimetres"))
    big = [k for k, v in extent_mm.items() if v > limits.max_size_mm]
    small = [k for k, v in extent_mm.items() if 0 < v < limits.min_size_mm]
    if big:
        parts.append((WARNING, f"Bigger than {_mm(limits.max_size_mm)} across, which looks 100 times too big: "
                               f"{names(f'{k} ({_mm(extent_mm[k])})' for k in big)}"))
        objects += big
    if small:
        parts.append((WARNING, f"Smaller than {_mm(limits.min_size_mm)} across, which looks 100 times too small: "
                               f"{names(f'{k} ({_mm(extent_mm[k])})' for k in small)}"))
        objects += small
    shown = names([f"{k} {_mm(v)}" for k, v in extent_mm.items()], 3)
    return _line("SIZE", parts, f"Across: {shown}" if shown else "No hair", objects)
