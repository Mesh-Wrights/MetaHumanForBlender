"""Unreal Look maths and settings (core/look.py), in plain Python: no Blender, no Epic data.

python tests/look_core_test.py
"""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "addon"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _plainpath  # noqa: E402,F401  (mfb.core without Blender)
from mfb.core import look as L  # noqa: E402

results = []


def check(label, cond, detail=""):
    results.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{' - ' + str(detail) if detail != '' else ''}")


def close(a, b, tol=1e-6):
    return all(abs(x - y) <= tol for x, y in zip(a, b)) if isinstance(a, (tuple, list)) else abs(a - b) <= tol


# --- parts
check("each MetaHuman part has a kind", all(L.kind_of(f"{p}_lod0_mesh") for p in L.PARTS))
check("the parts: skin, eyes, lashes, teeth, wet and hidden",
      [L.kind_of(n) for n in ("head_lod0_mesh", "body_lod1_mesh", "combined_lod0_mesh", "eyeLeft_lod0_mesh",
                              "eyeRight_lod3_mesh", "eyelashes_lod0_mesh", "teeth_lod0_mesh", "saliva_lod0_mesh",
                              "eyeshell_lod0_mesh", "eyeEdge_lod0_mesh", "cartilage_lod0_mesh")]
      == ["skin", "skin", "skin", "eye", "eye", "lashes", "teeth", "wet", "hidden", "hidden", "hidden"])
check("a mesh that isn't a MetaHuman part keeps its own material", L.kind_of("Shirt") is None
      and L.kind_of("jacket_lod0_mesh") is None)
check("part_of: the name before _lod", L.part_of("eyeLeft_lod2_mesh") == "eyeLeft" and L.part_of("head") == "head")

# --- skin scattering at the size of skin, in the scene's units
r, s = L.subsurface(1.0)
r_cm, s_cm = L.subsurface(100.0)
check("scatter radius: red reaches furthest, then green, then blue", r[0] == 1.0 and r[0] > r[1] > r[2] > 0, r)
check("scatter scale: 3.67 mm, in metres and in centimetres", close(s, 0.00367) and close(s_cm, 0.367), (s, s_cm))
check("the radius doesn't depend on the units", r == r_cm)
check("skin settings stay in Blender's ranges", all(0 <= v <= 1 for k, v in L.SKIN.items() if k != "ior")
      and 1.3 < L.SKIN["ior"] < 1.6)

# --- the iris
check("iris mask: 1 at the pupil, 0 on the sclera and at the UV corner",
      close(L.iris_mask(0.5, 0.5), 1) and close(L.iris_mask(0.5 + 0.3, 0.5), 0) and close(L.iris_mask(0, 0), 0))
check("iris mask: half way at the limbus, the same all round",
      close(L.iris_mask(0.5 + L.EYE["iris_radius"], 0.5), 0.5)
      and close(L.iris_mask(0.5, 0.5 - L.EYE["iris_radius"]), 0.5))
vals = [L.iris_mask(0.5 + d / 100, 0.5) for d in range(0, 40)]
check("iris mask falls from the middle outward", all(a >= b for a, b in zip(vals, vals[1:])))
check("iris depth: deepest at the pupil, none on the sclera",
      close(L.iris_height(0.5, 0.5), -L.EYE["iris_depth_mm"]) and L.iris_height(0.9, 0.5) == 0
      and -L.EYE["iris_depth_mm"] < L.iris_height(0.6, 0.5) < 0)
check("smoothstep: 0, 1 and the middle", L.smoothstep(0, 1, -1) == 0 and L.smoothstep(0, 1, 2) == 1
      and close(L.smoothstep(0, 1, 0.5), 0.5))

# --- hair colour
check("no melanin, no absorption: white hair", close(L.melanin_absorption(0.0, 0.5), (0, 0, 0)))
dark, light = L.hair_colour(0.9, 0.2, 0.3), L.hair_colour(0.3, 0.2, 0.3)
check("more melanin, darker hair", all(d < li for d, li in zip(dark, light)), (dark, light))
red, brown = L.hair_colour(0.5, 1.0, 0.3), L.hair_colour(0.5, 0.0, 0.3)
check("redness: red over blue grows", red[0] / red[2] > brown[0] / brown[2], (red, brown))
check("hair colours are in 0..1, red channel brightest for melanin",
      all(0 <= c <= 1 for c in dark + light + red) and dark[0] >= dark[1] >= dark[2])
for rgb in ((0.2, 0.1, 0.05), (0.8, 0.6, 0.3), (0.02, 0.02, 0.02)):
    back = L.absorption_colour(L.colour_absorption(rgb, 0.3), 0.3)
    check(f"colour -> absorption -> colour gives {rgb} back", close(back, rgb, 1e-6), back)
check("melanin absorption, as Blender's: eumelanin at redness 0",
      close(L.melanin_absorption(0.5, 0.0), tuple(math.log(2) * e for e in L.EUMELANIN)))

# --- colours: the view transform
check("ACES first, as Unreal's tonemapper matches ACES",
      L.pick_view_transform(["Standard", "AgX", "ACES 2.0", "ACES 1.3", "Filmic"]) == "ACES 1.3")
check("then ACES 2.0, AgX, Filmic", L.pick_view_transform(["Standard", "AgX", "ACES 2.0"]) == "ACES 2.0"
      and L.pick_view_transform(["Standard", "AgX", "Filmic"]) == "AgX"
      and L.pick_view_transform(["Standard", "Filmic"]) == "Filmic")
check("none of them: None", L.pick_view_transform(["Standard", "Raw"]) is None)

# --- light setups
target = (0.1, -0.05, 1.6)
for preset in L.PRESETS:
    spec = L.LIGHTS[preset]
    placed = L.light_placements(preset, target, 1.0)
    placed_cm = L.light_placements(preset, tuple(t * 100 for t in target), 100.0)
    aims = all(close(p["aim"], tuple((t - c) / math.dist(target, p["location"])
                                     for t, c in zip(target, p["location"]))) for p in placed)
    dist = all(close(math.dist(target, p["location"]), spec["lights"][i][4]) for i, p in enumerate(placed))
    check(f"{preset}: each light {'' if dist else 'NOT '}at its distance, aimed at the head", aims and dist)
    scaled = all(close(c["energy"], p["energy"] * (1e4 if p["kind"] == "AREA" else 1), 1e-6 * c["energy"])
                 and close(c["size"], p["size"] * (100 if p["kind"] == "AREA" else 1))
                 and close(c["location"], tuple(x * 100 for x in p["location"]), 1e-6)
                 for p, c in zip(placed, placed_cm))
    check(f"{preset}: in centimetres the same light (area power x 100^2, sizes and places x 100)", scaled)
    check(f"{preset}: a label, a description, a sky", spec["label"] and spec["description"]
          and len(spec["world"]) == 4 and all(len(c) == 3 for c in spec["world"][:3]))
key = L.light_placements("STUDIO", (0, 0, 0))[0]
check("Studio: the key is in front of the face (-Y), above and to its left (+X)",
      key["location"][1] < 0 and key["location"][2] > 0 and key["location"][0] > 0, key["location"])
sun = L.light_placements("OUTDOOR", (0, 0, 0))
check("Outdoor: a sun shining down, the size of the real sun's disc",
      [p["kind"] for p in sun] == ["SUN"] and sun[0]["aim"][2] < 0 and close(math.degrees(sun[0]["size"]), 0.53))

# --- giving the materials back
A, B, LOOK, USER = "A", "B", "LOOK", "USER"
check("every slot that still shows the preview gets its own material back",
      L.restore_plan([LOOK, LOOK], {0: LOOK, 1: LOOK}, {0: A, 1: B}) == ({0: A, 1: B}, 0, []))
check("an empty slot gets empty again", L.restore_plan([LOOK, LOOK], {0: LOOK, 1: LOOK}, {1: B})
      == ({0: None, 1: B}, 0, []))
check("a slot changed since keeps the new material, and is named",
      L.restore_plan([USER, LOOK], {0: LOOK, 1: LOOK}, {0: A, 1: B}) == ({1: B}, 0, [0]))
check("a slot removed since is left alone", L.restore_plan([LOOK], {0: LOOK, 1: LOOK}, {0: A, 1: B})
      == ({0: A}, 0, []))
check("the slot the preview added to an object with none is removed",
      L.restore_plan([LOOK], {0: LOOK}, {}, added=1) == ({}, 1, []))
check("...but not when slots were added beside it since",
      L.restore_plan([LOOK, USER], {0: LOOK}, {}, added=1) == ({0: None}, 0, []))
check("...nor when it was changed since", L.restore_plan([USER], {0: LOOK}, {}, added=1) == ({}, 0, [0]))
check("slots added since are left alone", L.restore_plan([LOOK, USER], {0: LOOK}, {0: A}) == ({0: A}, 0, []))

failed = results.count(False)
print(f"\n{len(results) - failed} passed, {failed} failed")
sys.exit(1 if failed else 0)
