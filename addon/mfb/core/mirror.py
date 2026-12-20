"""Mirror Expression maths (numpy only, no bpy): copy a sculpt to the other side of the face.

- Partners by name: mouthCornerPullL <-> mouthCornerPullR, jawLeft <-> jawRight, and a corrective's partner is the
  corrective whose inputs are its inputs' partners. An expression that is its own partner (jawOpen) is in the middle.
- The left/right vertex table comes from the mesh's faces, not from where its vertices are: no face is perfectly
  symmetrical, so the nearest vertex across the middle is often the wrong one. A mirror maps the faces on one side of
  an edge in the middle onto those on the other side, each face with its corners in the opposite turn. Starting from
  one such edge, the walk takes every face across each edge of a matched face to the face across the matched edge,
  until every face is matched (topology_mirror). The positions only pick the edges in the middle to start from (the
  ones nearest the middle plane); each start is kept only if the walk gives a whole, consistent table.
- What is mirrored is a movement: how far each vertex moves from the neutral in an expression, reflected across the
  plane normal to the side axis (the axis the table's pairs lie apart on) and given to its partner vertex. The left
  side is the side the left joints (FACIAL_L_..., ..._l) are on.
"""
from __future__ import annotations

import re

import numpy as np


# --------------------------------------------------------------------------- names

_SIDE_END = re.compile(r"(?<=[A-Za-z])([LR])((?:Ph\d+)?)$")    # mouthCornerPullL, mouthPressUL, mouthLipsStickyLPh1
_SIDE_WORD = re.compile(r"(Left|Right)")


def side_of(name: str) -> str:
    """'L', 'R' or '' (the middle) for an expression name: a side letter at its end (browDownL), else a Left or Right
    in it (jawLeft). A corrective (inputs joined with '+') takes the side its inputs with a side letter agree on
    (jawLeft+mouthLipsTogetherUR is on the right), else the one its inputs with Left or Right agree on."""
    if "+" in name:
        inputs = name.split("+")
        for kind in (_letter_side, _word_side):
            sides = {kind(n) for n in inputs} - {""}
            if sides:
                return sides.pop() if len(sides) == 1 else ""
        return ""
    return _letter_side(name) or _word_side(name)


def _letter_side(name: str) -> str:
    m = _SIDE_END.search(name)
    return m.group(1) if m else ""


def _word_side(name: str) -> str:
    w = set(_SIDE_WORD.findall(name))
    return w.pop()[0] if len(w) == 1 else ""


def mirror_expression_name(name: str) -> str:
    """The partner's name: a side letter at the end swapped, Left and Right swapped (eyeLookLeftL -> eyeLookRightR),
    each input of a corrective in turn; the name itself for one in the middle."""
    if "+" in name:
        return "+".join(mirror_expression_name(n) for n in name.split("+"))
    swap = {"Left": "Right", "Right": "Left", "L": "R", "R": "L"}
    out = _SIDE_WORD.sub(lambda m: swap[m.group(1)], name)
    return _SIDE_END.sub(lambda m: swap[m.group(1)] + m.group(2), out)


def in_middle(name: str) -> bool:
    """Whether an expression is in the middle by its name alone (jawOpen, mouthCornerPullL+mouthCornerPullR): its
    partner, if it has one, is itself. What the panel goes by before the DNA is read."""
    return set(mirror_expression_name(name).split("+")) == set(name.split("+"))


def partner(graph, control: int) -> int | None:
    """The control of the expression on the other side (`graph`: core.expression.expression_graph); `control` itself
    for one in the middle; None when the other side has no such expression. A corrective is matched by its inputs, which
    must be expressions: one that reads another corrective has none."""
    e = graph[control]
    if not e.is_psd:
        want = mirror_expression_name(e.name)
        return next((c for c, x in graph.items() if not x.is_psd and x.name == want), None)
    ins = []
    for c in e.inputs:          # a corrective that reads another (which never fires, see expression.raw_inputs): none
        p = partner(graph, c) if c in graph and not graph[c].is_psd else None
        if p is None:
            return None
        ins.append(p)
    want = frozenset(ins)
    return next((c for c, x in graph.items() if x.is_psd and frozenset(x.inputs) == want), None)


# --------------------------------------------------------------------------- vertex table


def _faces_as_positions(faces, layout_positions) -> list[np.ndarray]:
    lp = np.asarray(layout_positions, np.int64)
    return [lp[np.asarray(f, np.int64)] for f in faces]


def _walk(faces: list[np.ndarray], edge_faces: dict, start_face: int, start_other: int, a: int,
          count: int) -> np.ndarray | None:
    """The vertex table a walk gives that maps start_face onto start_other, the two faces on an edge in the middle,
    with that edge's end `a` in place; None when the faces don't match up."""
    vmap = np.full(count, -1, np.int64)
    fmap = np.full(len(faces), -1, np.int64)

    def put(v, w) -> bool:
        if vmap[v] == -1 and (vmap[w] == -1 or vmap[w] == v):
            vmap[v], vmap[w] = w, v
            return True
        return vmap[v] == w

    todo = [(start_face, start_other, a, a)]
    while todo:
        f, g, v, w = todo.pop()
        if fmap[f] != -1 or fmap[g] != -1:
            if fmap[f] != g:
                return None
            continue
        F, G = faces[f], faces[g]
        if len(F) != len(G):
            return None
        i = int(np.flatnonzero(F == v)[0]); j = int(np.flatnonzero(G == w)[0])
        n = len(F)
        for k in range(n):                       # the mirror turns the corners the other way
            if not put(int(F[(i + k) % n]), int(G[(j - k) % n])):
                return None
        fmap[f], fmap[g] = g, f
        for k in range(n):
            p, q = int(F[k]), int(F[(k + 1) % n])
            mp, mq = int(vmap[p]), int(vmap[q])
            across = [x for x in edge_faces.get((min(p, q), max(p, q)), ()) if x != f]
            other = [x for x in edge_faces.get((min(mp, mq), max(mp, mq)), ()) if x != g]
            if len(across) != len(other):
                return None
            if across:
                todo.append((across[0], other[0], p, mp))
    if (vmap == -1).any() or (fmap == -1).any():
        return None
    return vmap


def topology_mirror(faces, layout_positions, positions: np.ndarray, axis: int | None = None,
                    tries: int = 400) -> np.ndarray:
    """(P,) the vertex across the middle of each vertex (itself in the middle), from the mesh's faces (layout indexes
    per face, as a DNA mesh stores them). `positions` only pick the edges to start from: those whose two ends are
    nearest the middle plane on `axis`, up to `tries` of them (a wrong start fails within a few faces). Without an
    axis, each is tried, the one the points spread most evenly about first. Raises ValueError when no start gives a
    whole table: a mesh whose two halves aren't built alike, or one in several pieces."""
    pts = np.asarray(positions, np.float64)
    count = len(pts)
    faces = _faces_as_positions(faces, layout_positions)
    edge_faces: dict[tuple[int, int], list[int]] = {}
    for fi, f in enumerate(faces):
        for k in range(len(f)):
            p, q = int(f[k]), int(f[(k + 1) % len(f)])
            edge_faces.setdefault((min(p, q), max(p, q)), []).append(fi)
    lo, hi = pts.min(0), pts.max(0)
    mids = 0.5 * (lo + hi)
    if axis is None:
        lean = np.abs(pts.mean(0) - mids) / np.maximum(hi - lo, 1e-12)
        axes = [int(k) for k in np.argsort(lean)]
    else:
        axes = [axis]
    for ax in axes:
        off = np.abs(pts[:, ax] - mids[ax])
        inner = sorted((off[p] + off[q], p, q) for (p, q), fs in edge_faces.items() if len(fs) == 2)
        for _, p, q in inner[:tries]:
            f, g = edge_faces[(p, q)]
            table = _walk(faces, edge_faces, f, g, p, count)
            if table is not None and table[p] == p and table[q] == q:      # the middle stays in place
                return table
    raise ValueError("the mesh's two halves aren't built alike: no left/right vertex table follows its faces")


def side_axis(positions: np.ndarray, table: np.ndarray) -> int:
    """The axis the table's pairs lie apart on (the DNA's left-right axis)."""
    pts = np.asarray(positions, np.float64)
    return int(np.argmax(np.abs(pts - pts[table]).mean(0)))


def left_sign(joint_names, joint_positions: np.ndarray, axis: int) -> float:
    """+1 when the DNA's left joints (FACIAL_L_..., ..._l) are on the positive side of `axis`, else -1."""
    at = np.asarray(joint_positions, np.float64)[:, axis]
    left = [i for i, n in enumerate(joint_names) if re.search(r"(^|_)L_|_l$", n)]
    right = [i for i, n in enumerate(joint_names) if re.search(r"(^|_)R_|_r$", n)]
    if not left or not right:
        return 1.0
    return 1.0 if at[left].mean() > at[right].mean() else -1.0


# --------------------------------------------------------------------------- shapes


def reflect(delta: np.ndarray, axis: int) -> np.ndarray:
    """Displacements reflected across the plane normal to `axis`."""
    out = np.array(delta, np.float64)
    out[..., axis] = -out[..., axis]
    return out


def mirrored_shape(delta: np.ndarray, table: np.ndarray, axis: int) -> np.ndarray:
    """(P, 3) the shape on the other side: each vertex takes its partner's displacement, reflected."""
    return reflect(np.asarray(delta, np.float64)[table], axis)


def symmetrical_shape(delta: np.ndarray, table: np.ndarray, axis: int, keep: np.ndarray) -> np.ndarray:
    """(P, 3) a shape with the half `keep` (P bools: the vertices on the side copied from) copied whole onto the other
    half; the middle vertices (their own partner) lose their sideways part. The kept half doesn't change, and the
    result is its own mirror."""
    delta = np.asarray(delta, np.float64)
    out = delta.copy()
    table = np.asarray(table, np.int64)
    middle = table == np.arange(len(table))
    other = ~keep & ~middle
    out[other] = mirrored_shape(delta, table, axis)[other]
    out[middle, axis] = 0.0
    return out


def side_mask(positions: np.ndarray, table: np.ndarray, axis: int, sign: float) -> np.ndarray:
    """(P bools) the vertices on the side whose `axis` coordinate has `sign`, against their partner (so a face
    that leans to one side still splits on its topology). Exactly one of each pair outside the middle: of a pair
    level on `axis`, the lower-numbered vertex."""
    pts = np.asarray(positions, np.float64)[:, axis]
    table = np.asarray(table, np.int64)
    gap = (pts - pts[table]) * sign
    own = np.arange(len(table))
    return (gap > 0) | ((gap == 0) & (own < table))
