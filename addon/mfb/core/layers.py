"""Layer Check maths: where an inner garment pokes out through the garment over it. No bpy: the surface queries are
in blender/layers.py.

A vertex of the inner garment is measured against the outer garment's surface as the Penetration Report measures a
garment against the skin (core/penetration.Skin): its distance to the nearest point of that surface, and the side of
it, by the pseudo-normal there. The outer garment's faces face out (their winding, as Blender's Face Orientation
overlay shows it: blue outside). Here the distance is signed the other way round: positive under the outer garment,
where the inner one belongs, negative where it pokes out. So the Penetration Report's counts (`under`, `deepest`,
`Tally`) read "pokes out" for "under the skin", and Push Out's maths pushes such a vertex back in (blender/layers.py).

A garment is open (its hem, its cuffs, its neck, the front of a jacket), so many inner vertices lie past its edges,
where it doesn't cover them: a shirt below the hem of a jacket. Their nearest point is on an open edge or an open
corner of the outer garment. Such a vertex is uncovered, not checked (core/penetration's "ambiguous"), unless it lies
beside the outer garment there rather than past its edge: within RIM_DEG of the face's normal at that point (a collar
poking out just below the jacket's neckline). Then its side counts as anywhere else.

The two sides of a split seam (an imported garment whose vertices are split along its UV seams) are one: open-edge
vertices of the outer garment closer than WELD_MM are welded, so the seam doesn't count as an edge.

Push In's option to move the outer garment out instead measures the outer garment's vertices against the inner
garments' surface the usual way round (`Cover(under=False)`): an outer vertex under the inner garment is where the
outer one dips in. Push Out's maths then pushes it out.
"""
from __future__ import annotations

import numpy as np

from . import penetration as P

WELD_MM = 0.05            # open-edge vertices closer than this are one: the two sides of a split seam
RIM_DEG = 45.0            # a vertex nearest an open edge within this of the face's normal there lies beside it
RIM_COS = float(np.cos(np.radians(RIM_DEG)))
INSIDE_OUT = 0.5          # more than this share of the vertices an outer garment covers poking out: it is inside out
MIN_COVERED = 20          # ... once it covers at least this many

COLOUR_ATTR = "MFB Layer Check"
# On a mesh: the name of the colour layer Layer Check made there. Like the Penetration Report's, it is a diagnostic:
# the next check replaces it and Export to Unreal leaves it out.
PROP_COLOURS = "mfb_layer_colours"
PROP_RED = "mfb_layer_red_mm"              # next to it: the depth that layer shows in red
RED_MM = 5.0
PROP_REPORT = "mfb_layer_report"           # on the outer garment: the last report


class Cover(P.Skin):
    """A garment's surface to measure another against: points (V, 3) and triangles (T, 3) wound outward, in one
    space. Its open-edge vertices within `weld_tol` (in its units) are welded, whatever their mesh. `under`: the
    distance is signed positive under this surface (Layer Check, the inner garment against the outer one), else
    positive over it (the outer garment against the inner ones)."""

    def __init__(self, points, tris, weld_tol: float, under: bool = True):
        pts = np.asarray(points, np.float64).reshape(-1, 3)
        super().__init__(pts, tris, np.arange(len(pts)), weld_tol)
        self.sign = -1.0 if under else 1.0

    def classify(self, points, nearest, tri_index, mm_per_unit: float, normals: bool = False):
        """(signed_mm, uncovered) for points whose nearest points of this surface are `nearest`, on triangles
        `tri_index`; with `normals`, also the unit pseudo-normal at each nearest point, toward the positive side.
        Uncovered: nearest an open edge or corner, and further than RIM_DEG from its normal (past the edge)."""
        signed, rim, normal = super().classify(points, nearest, tri_index, mm_per_unit, normals=True)
        d = np.asarray(points, np.float64).reshape(-1, 3) - np.asarray(nearest, np.float64).reshape(-1, 3)
        dist = np.linalg.norm(d, axis=1)
        cos = np.abs((d * normal).sum(1)) / np.where(dist > 0.0, dist, 1.0)
        beside = (cos >= RIM_COS) | (dist * mm_per_unit <= P.UNDER_MM)
        uncovered = rim & ~beside
        signed = signed * self.sign
        if normals:
            return signed, uncovered, normal * self.sign
        return signed, uncovered


def poking(signed_mm, uncovered) -> np.ndarray:
    """The vertices poking out: further out than UNDER_MM (float noise on a garment lying in the other isn't),
    covered."""
    return P.under(signed_mm, uncovered)


def inside_out(signed_mm, uncovered) -> tuple[bool, int, int]:
    """(whether a garment's measurement says the outer garment is inside out, or that it is the inner one: more than
    INSIDE_OUT of the vertices it covers poke out, of at least MIN_COVERED; how many poke out; how many it covers)."""
    covered = ~np.asarray(uncovered, bool)
    n, out = int(covered.sum()), int(poking(signed_mm, uncovered).sum())
    return n >= MIN_COVERED and out > INSIDE_OUT * n, out, n


def summary(outer: str, inners, frames: str, tally: P.Tally, crossing: bool, now: float) -> dict:
    """The report stored on the outer garment (PROP_REPORT), from a measurement of the inner garments `inners`
    (names) against `outer` (a name) at `frames` ("12", "1-40"); `now`: the frame shown."""
    worst, totals = tally.worst, tally.totals()
    report = {"outer": outer, "inner": ", ".join(inners), "frames": frames, "vertices": totals["vertices"],
              "poking": totals["under"], "uncovered": totals["ambiguous"], "max_depth_mm": worst["depth"]}
    if worst["vertex"] >= 0:                    # the vertex poking out furthest; none if none pokes out
        report.update({"worst_mesh": worst["mesh"], "worst_vertex": worst["vertex"],
                       "worst_frame": worst["frame"] if worst["frame"] is not None else now,
                       "worst_location": worst["location"]})
    if crossing:
        report["crossing_faces"] = totals["crossing_faces"]
    return report


def ramp(signed_mm, uncovered, full_mm: float) -> np.ndarray:
    """RGBA colours (float, linear): grey-blue under the outer garment, yellow to red poking out of it (red at
    `full_mm` and beyond), light grey where it doesn't cover the vertex."""
    rgba = P.ramp(signed_mm, uncovered, full_mm)
    rgba[np.asarray(uncovered, bool), :3] = 0.75
    return rgba


def owned_colours(me):
    """The colour layer Layer Check made on a mesh (bpy Mesh, or anything shaped like one), or None: the point float
    colour layer its record names. A layer of that name and another kind is someone else's."""
    name = me.get(PROP_COLOURS)
    attr = me.color_attributes.get(name) if name else None
    if attr is None or attr.domain != "POINT" or attr.data_type != "FLOAT_COLOR":
        return None
    return attr
