"""Groom Check rules and measurements (core/groom_check.py), in plain Python: no Blender, no Epic data. Each check
fires on its problem, at its level, and is fine without it.

python tests/groom_check_core_test.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "addon"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _plainpath  # noqa: E402,F401  (mfb.core without Blender)
from mfb.core import groom_check as G  # noqa: E402
from mfb.core import unreal_check as U  # noqa: E402

results = []


def check(label, cond, detail=""):
    results.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{' - ' + str(detail) if detail != '' else ''}")


def show(line):
    return f"{line.level}: {line.text}"


L = G.Limits()

# --- the limits that are Unreal's
check("Unreal 5.7's limits: 255 points a strand, 2^24 - 1 points and 2^22 - 1 strands a group",
      (G.UE_POINTS_PER_STRAND, G.UE_POINTS_PER_GROUP, G.UE_STRANDS_PER_GROUP) == (255, 16777215, 4194303))
check("defaults: Epic's 4 mm roots, Unreal's 255 points, tighter limits for short hair",
      L.root_mm == 4.0 and L.max_points == 255 and L.short_root_mm < L.root_mm and L.short_under_mm < L.under_mm
      and L.root(True) == L.short_root_mm and L.under(False) == L.under_mm)
check("eight checks, in the panel's order", [c for c, _ in G.CHECKS] == [
    "GROUPS", "COUNTS", "SHAPE", "ROOTS", "UNDER", "WIDTH", "ROOT_UV", "SIZE"])

# --- strands: offsets, lengths
sizes = np.array([3, 1, 2, 4])
pts = np.array([[0, 0, 0], [0, 0, 1], [0, 0, 3],          # 3 long
                [5, 5, 5],                                 # one point
                [1, 1, 1], [1, 1, 1],                      # no length
                [0, 0, 0], [1, 0, 0], [1, 0, 0], [2, 0, 0]], float)   # a repeated point
check("starts: each strand's root", G.starts(sizes).tolist() == [0, 3, 4, 6])
check("strand_of_point", G.strand_of_point(sizes).tolist() == [0, 0, 0, 1, 2, 2, 3, 3, 3, 3])
check("lengths along the points", np.allclose(G.lengths(sizes, pts), [3, 0, 0, 2]))
check("short hair: most strands shorter than the limit",
      G.is_short([1, 2, 3, 40], 5.0) and not G.is_short([1, 20, 30, 40], 5.0) and not G.is_short([], 5.0))
sh = G.shape(sizes, pts, 1000.0)
check("shape: one point, no length, repeated point",
      sh.one_point.tolist() == [False, True, False, False] and sh.no_length.tolist() == [False, False, True, False]
      and sh.repeated.tolist() == [False, False, False, True] and not sh.not_finite.any())
bad = pts.copy()
bad[1, 2] = np.nan
check("shape: a NaN point is not finite, and nothing else", G.shape(sizes, bad, 1000.0).not_finite.tolist()
      == [True, False, False, False] and not G.shape(sizes, bad, 1000.0).repeated[0])
ln = G.strand_shape({"hair": sh}, ["empty_hair"])
check("Strand shape: a warning with each problem and Select's strands",
      ln.level == U.WARNING and "1 strand with one point" in ln.text and "no length" in ln.text
      and "empty_hair" in ln.text and ln.strands["hair"].tolist() == [1, 2, 3], show(ln))
check("Strand shape: fine when every strand is a line",
      G.strand_shape({"hair": G.shape([2, 2], [[0, 0, 0], [0, 0, 1], [1, 0, 0], [1, 0, 1]], 1000.0)}).level == U.OK)

# --- under the skin: the root doesn't count, ambiguous points count neither way
signed = np.array([0.0, -0.3, -2.0,   -5.0,   0.1, 0.2,   -9.0, 1.0, 1.0, np.nan])
amb = np.zeros(10, bool)
amb[2] = True                                              # strand 0's deep point is on an open edge
mask, depth = G.under_strands(signed, amb, sizes, 0.5)
check("under_strands: the root and ambiguous points left out, NaN not measured",
      mask.tolist() == [False, False, False, False] and np.allclose(depth, [0.3, 0, 0, 0]), (mask, depth))
mask, depth = G.under_strands(signed, amb, sizes, 0.2)
check("under_strands: deeper than the limit", mask.tolist() == [True, False, False, False])

# --- Groups
H = G.Hair
ln = G.groups([H("hair", 0, "hair"), H("guides", 3, "hair_guides", guides=True)])
check("Groups: a group of guides only is an error (Unreal's rule)",
      ln.level == U.ERROR and "Group 3 holds guides only" in ln.text and "guides" in ln.objects, show(ln))
ln = G.groups([H("hair", 0, "hair"), H("guides", 0, "hair", guides=True)])
check("Groups: guides with hair in their group are fine", ln.level == U.OK and "1 group: 0 hair" in ln.text,
      show(ln))
ln = G.groups([H("a", 0, "hair"), H("b", 0, "brows")])
check("Groups: two names on one ID: Unreal takes the first strand's",
      ln.level == U.WARNING and "Group 0 has 2 names" in ln.text and "shows as hair" in ln.text, show(ln))
ln = G.groups([H("a", 0, "hair"), H("b", 1, "hair")])
check("Groups: one name on two IDs", ln.level == U.WARNING and "hair names groups 0 and 1" in ln.text, show(ln))
ln = G.groups([H("a", 0, "")])
check("Groups: a row without a name", ln.level == U.WARNING and "No group name: a" in ln.text, show(ln))
ln = G.groups([H("a", 0, "hair")], strand_ids=False)
check("Groups: no strand IDs, a warning that says what it's for", ln.level == U.WARNING and "groom_id" in ln.text)

# --- Strands and points
ln = G.counts([H("a", 0, "hair", strands=10, points=100, max_points=10, over_points=np.zeros(0, int))], L)
check("Counts: fine, with the counts", ln.level == U.OK and ln.text == "Group 0: 10 strands, 100 points (up to 10 a "
      "strand)", show(ln))
ln = G.counts([H("a", 0, "hair", strands=10, points=3000, max_points=300, over_points=np.array([4, 7]))], L)
check("Counts: strands over 255 points: Unreal cuts the rest; Select's strands",
      ln.level == U.WARNING and "2 strands with more than 255 points" in ln.text and "cuts the rest" in ln.text
      and ln.strands["a"].tolist() == [4, 7], show(ln))
low = G.Limits(max_points=32, max_group_strands=5)
ln = G.counts([H("a", 0, "hair", strands=10, points=100, max_points=40, over_points=np.array([1]))], low)
check("Counts: the user's own limits, without Unreal's note",
      "more than 32 points" in ln.text and "cuts" not in ln.text and "10 strands, more than 5" in ln.text, show(ln))

# --- Roots and under the skin
M = G.Measured
ln = G.roots([M("hair", "scalp", distance_mm=np.array([0.1, 3.9]))], L)
check("Roots: within 4 mm is fine", ln.level == U.OK and "hair within 4.00 mm" in ln.text, show(ln))
ln = G.roots([M("hair", "scalp", distance_mm=np.array([0.1, 6.0, 12.0]))], L)
check("Roots: farther than the limit: how many, how far, Select's strands",
      ln.level == U.WARNING and "2 roots of 3 farther than 4.00 mm" in ln.text and "up to 12.0 mm" in ln.text
      and ln.strands["hair"].tolist() == [1, 2], show(ln))
ln = G.roots([M("fuzz", "head", short=True, distance_mm=np.array([0.5, 2.0]))], L)
check("Roots: short hair has its own limit", ln.level == U.WARNING and "short hair" in ln.text
      and "1.00 mm" in ln.text, show(ln))
ln = G.roots([M("hair", "head", distance_mm=np.array([500.0, 800.0]))], L)
check("Roots: every root far away: the hair isn't on the skin", "isn't on it at all" in ln.text, show(ln))
ln = G.roots([M("hair", why="it has no Surface and the scene has no character")], L)
check("Roots: not measured says why", ln.level == U.WARNING and "not measured: it has no Surface" in ln.text)
ln = G.under_skin([M("hair", depth_skin="head and body", depth_mm=np.array([0.0, 2.5, 0.1]),
                     under=np.array([False, True, False]))], L)
check("Under the skin: how many, how deep, Select's strands",
      ln.level == U.WARNING and "1 strand goes deeper than 0.50 mm" in ln.text and "under head and body" in ln.text
      and "2.50 mm" in ln.text and ln.strands["hair"].tolist() == [1], show(ln))
ln = G.under_skin([M("hair", depth_mm=np.zeros(3), under=np.zeros(3, bool))], L)
check("Under the skin: fine", ln.level == U.OK)

# --- Width, root UVs, size
ln = G.width(["a"], {"b": np.array([2])}, 0.1)
check("Width: no radius attribute and strands with no width", ln.level == U.WARNING and "0.10 mm" in ln.text
      and "1 strand with a point of no width" in ln.text and ln.strands["b"].tolist() == [2], show(ln))
check("Width: fine", G.width([], {"a": np.zeros(0, int)}, 0.1).level == U.OK)
check("Root UVs: from a surface or Blender's attribute is fine",
      G.root_uvs({"a": "surface", "b": "attribute"}).level == U.OK)
ln = G.root_uvs({"a": "surface", "b": ""})
check("Root UVs: no surface with UVs: written as 0", ln.level == U.WARNING and ln.objects == ["b"], show(ln))
check("Root UVs: off: Unreal's spherical mapping", "spherical" in G.root_uvs({}, exported=False).text)
check("Size: a head of hair at Scale 100 in metres is fine", G.size({"a": 400.0}, 100.0, 100.0, L).level == U.OK)
ln = G.size({"a": 40000.0}, 100.0, 100.0, L)
check("Size: 40 m of hair looks 100 times too big", ln.level == U.WARNING and "too big" in ln.text, show(ln))
ln = G.size({"a": 0.4}, 100.0, 100.0, L)
check("Size: 0.4 mm of hair looks 100 times too small", "too small" in ln.text, show(ln))
ln = G.size({"a": 400.0}, 100.0, 1.0, L)
check("Size: Scale 100 in a centimetre scene writes it 100 times its size",
      ln.level == U.WARNING and "100 times its real size" in ln.text and "Scale 1 " in ln.text, show(ln))

# --- the summary the export reports (Ready for Unreal Check's)
lines = [G.groups([H("g", 3, "x", guides=True)]), G.width(["a"], {}, 0.1), G.root_uvs({"a": "surface"})]
check("summary: counts and titles", U.summary(lines) == "1 error and 1 warning (Groups, Width)", U.summary(lines))
check("not_checked: a warning that says why", G.not_checked("ROOTS", "boom").text == "Not checked: boom")

print(f"\n{sum(results)}/{len(results)} checks passed")
sys.exit(0 if all(results) else 1)
