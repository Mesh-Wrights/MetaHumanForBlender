"""Groom Binding Kit: the files Unreal's Groom Binding needs, written next to an exported groom. No Blender here.

In Unreal a groom follows a face or a body through a Groom Binding asset (UGroomBindingAsset). It names the groom,
the target skeletal mesh and, when the groom was made on another mesh than the target, a source skeletal mesh:
Unreal then moves the target's vertices to the source's shape, matching them through their UVs (UV channel 0, the
first material section), before it ties each strand root to the nearest triangle. Without a source, the roots tie
to the target as it is. A source therefore only helps when the groom was made on another head (or body).

Export Groom, with Binding on, writes next to `<name>.abc`:
  - `<name>_binding.json`: the kit (FORMAT, VERSION): which groom, Face or Body, the source FBX if any, and the
    optional target binding attribute;
  - `<name>_binding_source.fbx`, only for a groom made on another mesh: that mesh at its current shape, in
    centimetres, skinned to a one-bone skeleton so Unreal imports it as a skeletal mesh;
  - `mfb_make_groom_binding.py` (addon/mfb/ue/), the Unreal Editor script that reads the kit and makes the binding.
"""
from __future__ import annotations

import math

FORMAT = "mfb_groom_binding"        # ue/mfb_make_groom_binding.py FORMAT
VERSION = 1                         # ue/mfb_make_groom_binding.py VERSION
SCRIPT = "mfb_make_groom_binding.py"
TARGETS = ("face", "body")
MAX_NAME = 1023                     # UTF-16 units in an FName (NAME_SIZE 1024, with the terminator)
FAR_ROOT_M = 0.005                  # a strand root this far from the mesh it was made on (5 mm) is reported


def kit_names(stem: str, transfer: bool) -> dict:
    """The files of the kit for the groom `<stem>.abc`: {"kit": ..., "source": ... or None, "script": ...}."""
    return {"kit": f"{stem}_binding.json", "source": f"{stem}_binding_source.fbx" if transfer else None,
            "script": SCRIPT}


def attribute_problem(name: str) -> str:
    """Why `name` can't be a binding's Target Binding Attribute (an FName), or "". Empty means none."""
    if not name:
        return ""
    if name != name.strip():
        return f"the binding attribute {name!r} starts or ends with a space"
    if name.lower() == "none":
        return "the binding attribute can't be called None: leave it empty for no attribute"
    if any(ord(c) < 32 for c in name):
        return "the binding attribute's name holds a control character"
    if len(name.encode("utf-16-le")) // 2 > MAX_NAME:
        return "the binding attribute's name is longer than Unreal allows"
    return ""


def make_kit(stem: str, target: str, transfer: bool, attribute: str = "") -> dict:
    """The kit file's contents. ValueError for a target or attribute Unreal can't use."""
    if target not in TARGETS:
        raise ValueError(f"the binding target must be one of {', '.join(TARGETS)}, not {target!r}")
    why = attribute_problem(attribute)
    if why:
        raise ValueError(why)
    names = kit_names(stem, transfer)
    return {"format": FORMAT, "version": VERSION, "groom": f"{stem}.abc", "target": target,
            "source_fbx": names["source"], "attribute": attribute}


def binding_name(groom: str, mesh: str) -> str:
    """The binding asset's name, as Unreal's own Create Binding names one without a source: <groom>_<mesh>_Binding."""
    return f"{groom}_{mesh}_Binding"


def root_report(distances, threshold: float = FAR_ROOT_M) -> tuple[int, int, float]:
    """(roots farther than `threshold`, all roots, the farthest distance) for distances in metres. NaN or infinite
    distances (no mesh found) count as far."""
    far, worst, n = 0, 0.0, 0
    for d in distances:
        n += 1
        d = float(d)
        if not math.isfinite(d):
            far += 1
            worst = math.inf
            continue
        if d > threshold:
            far += 1
        worst = max(worst, d)
    return far, n, worst


def root_message(mesh: str, far: int, total: int, worst: float, threshold: float = FAR_ROOT_M) -> str:
    """The warning for strand roots away from the mesh the binding uses, or "" when none is."""
    if not far:
        return ""
    how = "no distance" if not math.isfinite(worst) else f"the farthest {worst * 1000:.1f} mm"
    return (f"{far} of {total} strand roots are more than {threshold * 1000:g} mm from {mesh} ({how}): Unreal ties "
            f"each root to the nearest triangle, so these may float or bind to the wrong place. Pick the mesh the "
            f"hair grows on in Made On")
