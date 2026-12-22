"""Unreal Look: the settings and maths behind the preview materials and light setups. No bpy: the materials and
lights are built in blender/look.py.

What is known about Unreal's MetaHuman materials, from Epic's documentation:
- MetaHuman "Materials and textures": the face and body skin use a base colour, a normal map, a specular /
  roughness / metallic / fuzz map ("SRMF"), a scatter map (the subsurface scattering amount) and the animated
  (wrinkle) maps; subsurface scattering is on at the Epic and High material qualities. The eye materials expose the
  sclera, cornea, iris and pupil, with a base colour and a normal map for the sclera and the iris. The teeth use the
  skin's set with a specular / roughness / metallic map.
- Unreal's "Shading models": skin can use the Subsurface Profile model, eyes the Eye model (a shader tied to the
  eye's geometry and UV layout), hair the Hair model, which gives two highlights, one in the light's colour and one
  that blends the hair colour with it. "Subsurface Profile shading model": the default profile is close to light
  skin, and it has a dual specular lobe (a softer and a tighter roughness, mixed).
- "Color grading and the filmic tonemapper": Unreal's default tonemapper, Filmic, matches ACES.

What a MetaHuman Creator "Export to DCC" folder holds (its Maps folder, as UE 5.7 writes it): Head, Body and Chest
base colour and normal maps, cavity maps for the body and chest (no head cavity), the head's animated base colour
and normal maps, Eyes_Color and Eyes_Normal, Eyelashes_Color (a strand mask: the same values in every channel) and
the teeth's colour and normal maps. No SRMF, scatter, roughness or AO map.

So every number below is an approximation, chosen by eye in Blender to come near the look, not a value read from
Unreal: Epic's shaders are not used or copied. Where a value comes from elsewhere, its comment says where.
"""

from __future__ import annotations

import math

# --------------------------------------------------------------------------- parts

PARTS = ("head", "body", "combined", "teeth", "saliva", "eyeLeft", "eyeRight", "eyeshell", "eyelashes", "eyeEdge",
         "cartilage")
KIND = {"head": "skin", "body": "skin", "combined": "skin", "teeth": "teeth", "saliva": "wet",
        "eyeLeft": "eye", "eyeRight": "eye", "eyelashes": "lashes",
        "eyeshell": "hidden", "eyeEdge": "hidden", "cartilage": "hidden"}


def part_of(mesh_name: str) -> str:
    """The MetaHuman part a DNA mesh name is of: head_lod0_mesh -> head, eyeLeft_lod1_mesh -> eyeLeft."""
    return mesh_name.split("_lod")[0]


def kind_of(mesh_name: str) -> str | None:
    """Which preview material a mesh gets: skin, teeth, wet, eye, lashes or hidden; None for a mesh that isn't a
    MetaHuman part (it keeps its own material)."""
    return KIND.get(part_of(mesh_name))


# --------------------------------------------------------------------------- skin

# Mean free path of light in skin, in mm (red, green, blue): "skin1" in Jensen, Marschner, Levoy and Hanrahan, "A
# Practical Model for Subsurface Light Transport" (SIGGRAPH 2001), table 2. Unreal's default profile is "close to"
# light skin too.
SKIN_MFP_MM = (3.67, 1.37, 0.68)

SKIN = {
    "roughness": 0.5,           # the softer of the two specular lobes
    "coat_weight": 0.25,        # the tighter lobe, as a thin coat
    "coat_roughness": 0.25,
    "ior": 1.4,                 # a usual value for skin
    "subsurface_weight": 1.0,
    "sheen_weight": 0.1,        # Unreal's SRMF map has a fuzz channel; the export doesn't: a light sheen in its place
    "sheen_roughness": 0.4,
    "cavity_colour": 0.25,      # how much the cavity map darkens the colour
    "cavity_specular": 0.75,    # how much it takes away the specular in pores and creases
    "cavity_roughness": 0.15,   # how much rougher it makes them
    "specular": 0.5,            # Blender's Specular IOR Level: 0.5 = the IOR as it is
}

TEETH = {"roughness": 0.3, "subsurface_weight": 0.2, "coat_weight": 0.5, "coat_roughness": 0.08, "ior": 1.5}
WET = {"roughness": 0.03, "alpha": 0.12, "ior": 1.333}              # saliva: a water film (water's IOR)


def subsurface(units_per_metre: float) -> tuple[tuple[float, float, float], float]:
    """(Subsurface Radius, Subsurface Scale) for Blender's Principled BSDF: the radius as fractions of the largest
    mean free path, the scale that path in scene units (metres: 0.00367, centimetres: 0.367)."""
    top = max(SKIN_MFP_MM)
    return tuple(r / top for r in SKIN_MFP_MM), top / 1000.0 * units_per_metre


# --------------------------------------------------------------------------- eyes

# In Eyes_Color the iris is a disc at the middle of the UV square; its edge (the limbus) is at 0.16 of the square's
# side from the middle, measured on a MetaHuman Creator (UE 5.7) export. Every MetaHuman's eye shares the archetype's
# UVs.
EYE = {
    "iris_radius": 0.16,
    "limbus_width": 0.015,      # how soft the iris's edge is, in UV
    "iris_depth_mm": 0.5,       # the iris sits under the cornea: a concave bump this deep at its middle
    "sclera_roughness": 0.25,
    "iris_roughness": 0.45,
    "cornea_ior": 1.376,        # the human cornea's refractive index
    "cornea_roughness": 0.02,   # the wet surface, as a coat over the whole eye
}


def smoothstep(e0: float, e1: float, x: float) -> float:
    t = min(max((x - e0) / (e1 - e0), 0.0), 1.0)
    return t * t * (3.0 - 2.0 * t)


def iris_mask(u: float, v: float) -> float:
    """1 inside the iris, 0 on the sclera, a smooth step across the limbus. The eye material builds the same with
    nodes: 1 - smoothstep(r - w/2, r + w/2, distance from (0.5, 0.5))."""
    r, w = EYE["iris_radius"], EYE["limbus_width"]
    return 1.0 - smoothstep(r - w / 2, r + w / 2, math.hypot(u - 0.5, v - 0.5))


def iris_height(u: float, v: float) -> float:
    """The bump's height under the cornea, in mm: 0 on the sclera, -iris_depth_mm at the pupil, a bowl in between
    (1 - d^2 / r^2 of the distance d from the middle)."""
    r = EYE["iris_radius"]
    d = math.hypot(u - 0.5, v - 0.5)
    return -EYE["iris_depth_mm"] * iris_mask(u, v) * max(0.0, 1.0 - (d / r) ** 2)


# --------------------------------------------------------------------------- lashes and hair

LASHES = {"color": (0.012, 0.009, 0.007), "roughness": 0.35, "sheen_weight": 0.3}

HAIR = {
    "melanin": 0.8,             # brown-black, when the hair's own material doesn't tell its colour
    "redness": 0.25,
    "roughness": 0.3,
    "radial_roughness": 0.3,
    "coat": 0.0,
    "ior": 1.55,                # keratin
    "random_color": 0.1,
    "random_roughness": 0.1,
}

# Absorption of eumelanin and pheomelanin per unit concentration (d'Eon, Francois, Hill, Letteri and Aubry, "An
# Energy-Conserving Hair Reflectance Model", 2011), as Blender's Principled Hair BSDF uses them.
EUMELANIN = (0.506, 0.841, 1.653)
PHEOMELANIN = (0.343, 0.733, 1.924)


def melanin_absorption(melanin: float, redness: float) -> tuple[float, float, float]:
    """The hair's absorption coefficient for a melanin amount (0..1) and redness (0..1), as Blender maps them."""
    q = -math.log(max(1.0 - min(max(melanin, 0.0), 1.0), 1e-4))
    eu, pheo = q * (1.0 - redness), q * redness
    return tuple(eu * e + pheo * p for e, p in zip(EUMELANIN, PHEOMELANIN))


def _chiang(radial_roughness: float) -> float:
    b = radial_roughness
    return 5.969 - 0.215 * b + 2.532 * b ** 2 - 10.73 * b ** 3 + 5.574 * b ** 4 + 0.245 * b ** 5


def colour_absorption(rgb, radial_roughness: float) -> tuple[float, float, float]:
    """The absorption coefficient that gives a hair colour (linear RGB) at a radial roughness (Chiang, Bitterli,
    Tappan and Burley, "A Practical and Controllable Hair and Fur Model for Production Path Tracing", 2016): what
    Blender's Direct Coloring does."""
    f = _chiang(radial_roughness)
    return tuple((math.log(min(max(c, 1e-4), 1.0)) / f) ** 2 for c in rgb)


def absorption_colour(sigma, radial_roughness: float) -> tuple[float, float, float]:
    """The hair colour an absorption coefficient gives: the inverse of colour_absorption."""
    f = _chiang(radial_roughness)
    return tuple(math.exp(-math.sqrt(max(s, 0.0)) * f) for s in sigma)


def hair_colour(melanin: float, redness: float, radial_roughness: float) -> tuple[float, float, float]:
    """About the colour a melanin setting shows: the base colour EEVEE's stand-in for the hair shader gets."""
    return absorption_colour(melanin_absorption(melanin, redness), radial_roughness)


# --------------------------------------------------------------------------- light setups

# Each light: kind, name, azimuth (degrees around the head; 0 = in front of the face, which looks down -Y; positive
# toward the character's left, +X), elevation (degrees), distance (m), power (W for an area light, W/m2 for a sun),
# size (m for an area light, degrees for a sun's angle), colour.
# World: zenith, horizon and ground colours of the sky, and its strength.
LIGHTS = {
    "STUDIO": {
        "label": "Studio",
        "description": "A soft key, fill and rim, like a photo studio, on a dark grey background",
        "lights": (("AREA", "Key", 40.0, 25.0, 1.5, 110.0, 1.0, (1.0, 0.96, 0.9)),
                   ("AREA", "Fill", -50.0, 5.0, 1.5, 35.0, 1.4, (0.9, 0.95, 1.0)),
                   ("AREA", "Rim", 160.0, 30.0, 1.3, 120.0, 0.6, (1.0, 1.0, 1.0))),
        "world": ((0.05, 0.05, 0.055), (0.05, 0.05, 0.055), (0.03, 0.03, 0.03), 1.0),
    },
    "OUTDOOR": {
        "label": "Outdoor",
        "description": "A sun and a blue sky, like a Basic level in Unreal (without its atmosphere and fog)",
        "lights": (("SUN", "Sun", 35.0, 40.0, 3.0, 4.0, 0.53, (1.0, 0.95, 0.88)),),
        "world": ((0.12, 0.22, 0.45), (0.45, 0.55, 0.65), (0.12, 0.11, 0.1), 1.0),
    },
    "DARK": {
        "label": "Dark",
        "description": "One low warm light from the side and a cool rim, on black",
        "lights": (("AREA", "Key", 75.0, 10.0, 1.2, 60.0, 0.5, (1.0, 0.85, 0.7)),
                   ("AREA", "Rim", -150.0, 25.0, 1.3, 80.0, 0.4, (0.7, 0.8, 1.0))),
        "world": ((0.002, 0.002, 0.003), (0.002, 0.002, 0.003), (0.0, 0.0, 0.0), 1.0),
    },
}
PRESETS = tuple(LIGHTS)

# Unreal's Filmic tonemapper matches ACES: Blender's ACES view first, then the closest it may have.
VIEW_TRANSFORMS = ("ACES 1.3", "ACES 2.0", "AgX", "Filmic")


def pick_view_transform(available) -> str | None:
    """The view transform to show the look with, of those this Blender has; None when it has none of them."""
    names = set(available)
    return next((v for v in VIEW_TRANSFORMS if v in names), None)


def _direction(azimuth: float, elevation: float) -> tuple[float, float, float]:
    """Unit vector from the head toward a light at this azimuth and elevation (degrees)."""
    a, e = math.radians(azimuth), math.radians(elevation)
    return (math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e))


def light_placements(preset: str, target, units_per_metre: float = 1.0) -> list[dict]:
    """Where each light of a setup goes, aimed at `target` (the head, in scene units): its name, kind, location,
    `aim` (unit vector the light shines along), energy, size and colour. Distances and area sizes are in scene units;
    an area light's power grows with the square of the units per metre, so a character in centimetres is lit as
    brightly as one in metres. A sun's strength and angle don't depend on the units."""
    spec = LIGHTS[preset]
    out = []
    for kind, name, az, el, dist, power, size, colour in spec["lights"]:
        d = _direction(az, el)
        loc = tuple(t + c * dist * units_per_metre for t, c in zip(target, d))
        out.append({"kind": kind, "name": name, "location": loc, "aim": tuple(-c for c in d),
                    "energy": power * (units_per_metre ** 2 if kind == "AREA" else 1.0),
                    "size": size * units_per_metre if kind == "AREA" else math.radians(size),
                    "colour": colour})
    return out


# --------------------------------------------------------------------------- swapping materials in and out


def restore_plan(current: list, put: dict, saved: dict, added: int = 0) -> tuple[dict, int, list]:
    """How to give an object its own materials back.

    current: the material each slot shows now (None for an empty slot). put: {slot index: the preview material put
    there}. saved: {slot index: the material it had before} (no entry: it was empty). added: how many slots the
    preview added to an object that had none.
    Returns (assign, remove, kept): {slot: material or None} to set, how many slots to remove from the end, and the
    slots whose material was changed since (they keep the new one). A slot removed since is left alone. The slots
    the preview added are removed only when the object still has just those, each still showing the preview."""
    assign, kept = {}, []
    for i, mat in put.items():
        if i >= len(current):
            continue
        if current[i] == mat:
            assign[i] = saved.get(i)
        else:
            kept.append(i)
    remove = 0
    if added and len(current) == added and not kept and len(assign) == added:
        remove, assign = added, {}
    return assign, remove, sorted(kept)
