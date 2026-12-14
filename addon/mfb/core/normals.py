"""Normals of DNA meshes (no bpy): which stored normals the live head keeps, and how stored normals follow an edit.

Blender keeps a custom normal as an offset from the normal it computes itself, in a frame made from the surface
around the corner. The offset rides along when shape keys and joints move that surface. A DNA normal close to the
surface stays close to it; one tilted far from it (a MetaHuman head has some, inside the eyelid fold and the corners
of the mouth) keeps its tilt while the fold opens or closes, and ends up pointing into the skin: dark marks along the
eyelid crease when the eye closes (#34). So the head's skin (HEAD_SKIN) keeps its DNA normals where they are within
KEEP_DEGREES of Blender's own, on the open edges of the mesh (the neck, where the body's normals must match) and
where the DNA gives one vertex several directions (a hard edge it means to keep), and takes Blender's elsewhere. The
DNA itself keeps those normals while nobody edits there: a DNA written back unedited is unchanged.

When an edit moves a mesh's vertices (Apply Neutral, Update Lower LODs, Export DNA with geometry), its stored normals
follow. Each turns with a frame made from the faces that use it at its vertex (their normal and an edge, as
Blender's custom normals do), so it keeps its offset from the surface. A normal whose faces didn't change stays
exactly as it was. On the head's skin, a normal on the open edge whose vertex didn't move stays too (the neck still
matches the body), and one the head doesn't show (over KEEP_DEGREES from the surface) becomes the new surface's
normal where the edit reshapes it: the DNA then holds what Blender shows there.

Two meshes that meet (the head and the body at the neck) each see half of the surface there, so their normals turn
apart. join() gives them one normal again, where the files they come from gave them one (agree).
"""
from __future__ import annotations

import numpy as np

HEAD_SKIN = "head_lod"       # the head's skin meshes, one per LOD: "head_lod0_mesh"...
KEEP_DEGREES = 10.0          # a DNA normal further than this from the surface doesn't follow the face's shapes
SPLIT_DEGREES = 1.0          # one vertex's normals further apart than this are a hard edge the DNA means


def head_skin(mesh_name: str) -> bool:
    """Whether a DNA mesh (by its name in the DNA) is the head's skin, which gets the rules above."""
    return mesh_name.startswith(HEAD_SKIN)


def _polygons(faces) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(the faces' layout indices end to end, each face's size, each face's start)."""
    sizes = np.fromiter((len(f) for f in faces), dtype=np.int64, count=len(faces))
    flat = np.concatenate(faces).astype(np.int64) if len(faces) else np.zeros(0, np.int64)
    starts = np.zeros(len(sizes), np.int64)
    if len(sizes):
        starts[1:] = np.cumsum(sizes)[:-1]
    return flat, sizes, starts


def _next_corner(sizes, starts) -> np.ndarray:
    """For each corner, the index (in the flat list) of the next corner around its face."""
    face = np.repeat(np.arange(len(sizes)), sizes)
    k = np.arange(int(sizes.sum())) - starts[face]
    return starts[face] + (k + 1) % sizes[face]


def _unit(v) -> np.ndarray:
    v = np.asarray(v, np.float64)
    length = np.linalg.norm(v, axis=1, keepdims=True)
    return np.divide(v, length, out=np.zeros_like(v), where=length > 0)


def _corner_weighted(p, verts, sizes, starts) -> np.ndarray:
    """Per corner: its face's unit normal (Newell's method) times the corner's angle, as Blender weights a vertex's
    normal. (Weighting by area instead, an inner vertex's normal wouldn't depend on where that vertex is.)"""
    nxt = _next_corner(sizes, starts)
    cross = np.cross(p[verts], p[verts[nxt]])
    face_n = np.zeros((len(sizes), 3))
    nonempty = sizes > 0
    face_n[nonempty] = np.add.reduceat(cross, starts[nonempty], axis=0)
    face_n = _unit(face_n)
    prev = np.empty_like(nxt)
    prev[nxt] = np.arange(len(nxt))
    a = _unit(p[verts[nxt]] - p[verts])
    b = _unit(p[verts[prev]] - p[verts])
    angle = np.arccos(np.clip((a * b).sum(1), -1.0, 1.0))
    return np.repeat(face_n, sizes, axis=0) * angle[:, None]


def vertex_normals(positions, layout_positions, faces) -> np.ndarray:
    """Angle-weighted normal of each vertex, as Blender computes it, unit length; zero for a vertex in no face."""
    p = np.asarray(positions, np.float64)
    out = np.zeros((len(p), 3))
    flat, sizes, starts = _polygons(faces)
    if not len(flat):
        return out
    verts = np.asarray(layout_positions, np.int64)[flat]
    np.add.at(out, verts, _corner_weighted(p, verts, sizes, starts))
    return _unit(out)


def open_vertices(n_positions: int, layout_positions, faces) -> np.ndarray:
    """Whether each vertex is on an edge only one face uses (an open edge of the mesh)."""
    flat, sizes, starts = _polygons(faces)
    out = np.zeros(n_positions, bool)
    if not len(flat):
        return out
    verts = np.asarray(layout_positions, np.int64)[flat]
    a, b = verts, verts[_next_corner(sizes, starts)]
    edges = np.sort(np.stack([a, b], axis=1), axis=1)
    uniq, count = np.unique(edges, axis=0, return_counts=True)
    out[uniq[count == 1].ravel()] = True
    return out


def split_vertices(n_positions: int, layout_positions, layout_normals, faces, normals) -> np.ndarray:
    """Whether the DNA gives each vertex normals in different directions (any two more than SPLIT_DEGREES apart): a
    hard edge. A MetaHuman's meshes have none (one normal per vertex); other DNAs may."""
    flat, _, _ = _polygons(faces)
    out = np.zeros(n_positions, bool)
    if not len(flat):
        return out
    pairs = np.unique(np.stack([np.asarray(layout_positions, np.int64)[flat],
                                np.asarray(layout_normals, np.int64)[flat]], axis=1), axis=0)
    several = np.flatnonzero(np.bincount(pairs[:, 0], minlength=n_positions) > 1)
    cos_limit = np.cos(np.radians(SPLIT_DEGREES))
    n = _unit(np.asarray(normals))
    for v in several:                                    # rare: none in a MetaHuman
        d = n[pairs[pairs[:, 0] == v, 1]]
        out[v] = (d @ d.T).min() < cos_limit
    return out


def angles(a, b) -> np.ndarray:
    """Degrees between directions, row by row (90 where either is zero). A DNA's normals are only nearly unit
    length, and arccos would read that as an angle."""
    return np.degrees(np.arccos(np.clip((_unit(a) * _unit(b)).sum(1), -1.0, 1.0)))


def keep_stored(stored, computed, kept_anyway, max_degrees: float = KEEP_DEGREES) -> np.ndarray:
    """Per corner: keep the stored normal (within max_degrees of the computed one, or kept anyway: on an open edge
    or a hard edge)."""
    return (angles(stored, computed) <= max_degrees) | np.asarray(kept_anyway, bool)


def rotate_between(a, b, v) -> np.ndarray:
    """Turn each v by the smallest rotation taking unit vector a to unit vector b (row by row). Where a and b are
    opposite (no single smallest rotation) or either is zero, v is left as it is."""
    a, b, v = (np.asarray(x, np.float64) for x in (a, b, v))
    axis = np.cross(a, b)
    s = np.linalg.norm(axis, axis=1)
    c = (a * b).sum(1)
    ok = (s > 1e-12) & (np.linalg.norm(a, axis=1) > 0) & (np.linalg.norm(b, axis=1) > 0)
    k = np.zeros_like(axis)
    k[ok] = axis[ok] / s[ok, None]
    # Rodrigues: v cos t + (k x v) sin t + k (k . v)(1 - cos t)
    out = v * c[:, None] + np.cross(k, v) * s[:, None] + k * (k * v).sum(1)[:, None] * (1.0 - c)[:, None]
    return np.where(ok[:, None], out, v)


def _fan_frames(p, verts, sizes, starts, fan, fans):
    """Per fan (the corners of one vertex that one smooth surface shares, fans[:, 0] the vertex): (normal, tangent,
    bitangent, usable). The normal is the angle-weighted sum of the fan's faces; the tangent, the edge to the fan's
    lowest-numbered neighbour (whatever the faces' order), made perpendicular to it."""
    n = np.zeros((len(fans), 3))
    np.add.at(n, fan, _corner_weighted(p, verts, sizes, starts))
    n = _unit(n)
    neighbour = np.full(len(fans), np.iinfo(np.int64).max)
    np.minimum.at(neighbour, fan, verts[_next_corner(sizes, starts)])
    edge = p[neighbour] - p[fans[:, 0]]
    t = edge - n * (edge * n).sum(1)[:, None]
    length = np.linalg.norm(t, axis=1)
    usable = (length > 1e-12) & (np.linalg.norm(n, axis=1) > 0)
    t = np.divide(t, length[:, None], out=np.zeros_like(t), where=usable[:, None])
    return n, t, np.cross(n, t), usable


def _corner_sides(verts, nidx, sizes, starts, hard, normals) -> np.ndarray:
    """Per corner, which smooth side of its vertex it is on: -1 at a vertex without a hard edge (one side). At a hard
    edge, the corners whose faces are joined, through edges at that vertex, by corners pointing the same way (within
    SPLIT_DEGREES) make one side, whatever normal indices they use; faces that only meet at the vertex don't. A side
    is labelled by the lowest pair of neighbours (previous, next vertex) among its corners, whatever the faces'
    order."""
    side = np.full(len(verts), -1, np.int64)
    hard_corners = np.flatnonzero(hard[verts])
    if not len(hard_corners):                             # none in a MetaHuman
        return side
    nxt = _next_corner(sizes, starts)
    prev = np.empty_like(nxt)
    prev[nxt] = np.arange(len(nxt))
    n = _unit(np.asarray(normals))
    cos_limit = np.cos(np.radians(SPLIT_DEGREES))
    big = int(verts.max()) + 1
    order = hard_corners[np.argsort(verts[hard_corners], kind="stable")]
    cuts = np.flatnonzero(np.diff(verts[order])) + 1
    for group in np.split(order, cuts):
        k = len(group)
        around = [{int(verts[prev[c]]), int(verts[nxt[c]])} for c in group]
        d = n[nidx[group]]
        agree = (d @ d.T) >= cos_limit
        label = np.arange(k)
        for i in range(k):
            for j in range(i + 1, k):
                if agree[i, j] and around[i] & around[j]:     # joined across an edge, pointing the same way
                    a, b = label[i], label[j]
                    label[label == max(a, b)] = min(a, b)
        names = np.array([int(verts[prev[c]]) * big + int(verts[nxt[c]]) for c in group], np.int64)
        for comp in np.unique(label):
            side[group[label == comp]] = names[label == comp].min()
    return side


def follow(normals, layout_positions, layout_normals, faces, old_positions, new_positions, *,
           skin: bool = False, still=None) -> tuple[np.ndarray, np.ndarray]:
    """(normals, layout_normals) of the mesh after its vertices moved from old_positions to new_positions (see the
    module). `skin`: the head's skin, with its open-edge and dropped-normal rules. `still`: the indexes of vertices
    whose normals stay as they are when the vertex itself didn't move, whatever its neighbours did (the edge of the
    body's neck, which meets the head).

    A vertex's corners form one fan, the smooth surface around it, as Blender (and assembly) sees it, whatever normal
    indices they use; at a hard edge (split_vertices), the corners of each side form their own (_corner_sides). Each
    normal turns with its fan's frame; without a usable frame (degenerate faces), by the smallest rotation between its
    normals, or not at all. A normal whose fan's frame didn't change stays as it is, bit for bit. On the skin, a
    normal the head doesn't show (over KEEP_DEGREES from its fan's surface) becomes the new surface's normal when any
    face of the fan moved, if that surface has one. A normal several vertices or sides share (in some DNAs) stays
    shared while they agree. Where they don't, each layout entry gets the direction its corners ask for: the normal
    keeps its value if some entry still gets it, else takes the first such use's (lowest vertex, then side), and each
    other direction gets a new normal, appended, that layout_normals points those entries to. A layout entry whose
    own corners ask for different directions gets its first use's."""
    normals = np.asarray(normals)
    layout_normals = np.asarray(layout_normals)
    out, out_layout = normals.copy(), layout_normals.copy()
    flat, sizes, starts = _polygons(faces)
    if not len(flat) or not len(normals):
        return out, out_layout
    old_p, new_p = np.asarray(old_positions, np.float64), np.asarray(new_positions, np.float64)
    n_pos = len(old_p)
    verts = np.asarray(layout_positions, np.int64)[flat]
    nidx = layout_normals.astype(np.int64)[flat]
    hard = split_vertices(n_pos, layout_positions, layout_normals, faces, normals)
    # uses: (vertex, normal, side) triples; fans: (vertex, side), the smooth sides of each vertex (_corner_sides)
    sides = _corner_sides(verts, nidx, sizes, starts, hard, normals)
    uses, use = np.unique(np.stack([verts, nidx, sides], axis=1), axis=0, return_inverse=True)
    use = use.ravel()
    fans, use_fan = np.unique(uses[:, [0, 2]], axis=0, return_inverse=True)
    use_fan = use_fan.ravel()
    fan = use_fan[use]
    f0 = _fan_frames(old_p, verts, sizes, starts, fan, fans)
    f1 = _fan_frames(new_p, verts, sizes, starts, fan, fans)
    n0, t0, b0, ok0 = (x[use_fan] for x in f0)
    n1, t1, b1, ok1 = (x[use_fan] for x in f1)
    v = uses[:, 0]
    moves = np.any(n0 != n1, axis=1) | np.any(t0 != t1, axis=1)
    stored = normals[uses[:, 1]].astype(np.float64)
    reset = np.zeros(len(uses), bool)
    if still is not None and len(still):
        moves &= ~(np.isin(np.arange(n_pos), still) & np.all(old_p == new_p, axis=1))[v]
    if skin:
        edge = open_vertices(n_pos, layout_positions, faces)
        moves &= ~(edge & np.all(old_p == new_p, axis=1))[v]                  # the neck seam stays
        face_moved = np.zeros(len(sizes), bool)
        np.logical_or.at(face_moved, np.repeat(np.arange(len(sizes)), sizes), np.any(old_p[verts] != new_p[verts], 1))
        fan_moved = np.zeros(len(fans), bool)
        np.logical_or.at(fan_moved, fan, face_moved[np.repeat(np.arange(len(sizes)), sizes)])
        reset = (fan_moved[use_fan] & ~(edge | hard)[v] & (np.linalg.norm(n1, axis=1) > 0)
                 & (angles(stored, n0) > KEEP_DEGREES))
    m = moves | reset
    if not m.any():
        return out, out_layout
    turned = stored.copy()
    turned[m] = rotate_between(n0[m], n1[m], stored[m])
    framed = m & ok0 & ok1
    local = np.stack([(stored * t0).sum(1), (stored * b0).sum(1), (stored * n0).sum(1)], axis=1)
    in_frame = local[:, :1] * t1 + local[:, 1:2] * b1 + local[:, 2:] * n1
    turned[framed] = in_frame[framed]
    turned[reset] = n1[reset]
    length = np.linalg.norm(turned, axis=1)
    m &= length > 1e-12                                   # nothing to point along: left as it is
    result = normals[uses[:, 1]].copy()                   # uses that don't change: the stored normal, bit for bit
    result[m] = (turned[m] / length[m, None]).astype(normals.dtype)

    shared = np.bincount(uses[:, 1], minlength=len(normals)) > 1
    alone = ~shared[uses[:, 1]] & m
    out[uses[alone, 1]] = result[alone]
    todo = np.flatnonzero(shared & np.isin(np.arange(len(normals)), uses[m, 1]))      # rare: none in a MetaHuman
    extra = []
    if len(todo):
        by_normal = np.argsort(nidx, kind="stable")
        lows = np.searchsorted(nidx[by_normal], todo)
        highs = np.searchsorted(nidx[by_normal], todo, side="right")
        for k, lo, hi in zip(todo, lows, highs):
            corners = by_normal[lo:hi]
            entries, owner = flat[corners], use[corners]
            order = np.lexsort((owner, entries))          # per layout entry, its lowest use first
            entries, owner = entries[order], owner[order]
            first = np.r_[True, entries[1:] != entries[:-1]]
            winners = owner[first]                        # the use each entry takes its direction from
            still = np.all(result[winners] == normals[k], axis=1)
            keeper = normals[k] if still.any() else result[winners.min()]  # k stays as it was if an entry wants it
            out[k] = keeper
            new_index = {}
            for e, u in zip(entries[first], owner[first]):
                want = result[u]                          # an entry whose corners disagree: its lowest use's
                if np.array_equal(want, keeper):
                    continue
                key = want.tobytes()
                if key not in new_index:
                    extra.append(want)
                    new_index[key] = len(normals) + len(extra) - 1
                out_layout[e] = new_index[key]
    if extra:
        out = np.concatenate([out, np.asarray(extra, normals.dtype)])
    return out, out_layout


def one_normal(mesh, verts) -> np.ndarray:
    """The index of the normal of each vertex of `verts` in a DNA mesh, or -1 for a vertex that has several, or that
    shares its own with another vertex (neither happens in a MetaHuman)."""
    out = np.full(len(mesh.positions), -1, np.int64)
    if len(mesh.normals) and len(mesh.layout_normals) == len(mesh.layout_positions):
        pairs = np.unique(np.stack([np.asarray(mesh.layout_positions, np.int64),
                                    np.asarray(mesh.layout_normals, np.int64)], axis=1), axis=0)
        alone = ((np.bincount(pairs[:, 0], minlength=len(out))[pairs[:, 0]] == 1)
                 & (np.bincount(pairs[:, 1], minlength=len(mesh.normals))[pairs[:, 1]] == 1))
        out[pairs[alone, 0]] = pairs[alone, 1]
    return out[verts]


def agree(mesh_a, verts_a, axes_a, mesh_b, verts_b, axes_b) -> np.ndarray:
    """Whether two meshes that meet, vertex on vertex, have the same normal there (within SPLIT_DEGREES), row by row.
    `axes`: each DNA's axes (core.space.Space.C). False where a vertex has no normal of its own (one_normal)."""
    i, j = one_normal(mesh_a, verts_a), one_normal(mesh_b, verts_b)
    out = (i >= 0) & (j >= 0)
    out[out] = angles(mesh_a.normals[i[out]] @ axes_a.T, mesh_b.normals[j[out]] @ axes_b.T) <= SPLIT_DEGREES
    return out


def join(old, mesh, axes, others) -> None:
    """Give meshes that meet one normal at each vertex they share, after an edit their own normals followed
    (follow_mesh). `mesh` is the one the others meet (the body; `old`: it before the edit, the same object when the
    edit left it alone, and it is not written then), `axes` its DNA's axes; `others` (the head's LODs, the most
    detailed first) are (mesh, its vertices, the vertices of `mesh` they meet, its DNA's axes, which rows to join:
    see agree). Where the vertex of `mesh` didn't move, its normal stays and the others take it; where it moved, it
    gets the mean of its normal and the first other's, and they all take that."""
    for n, (other, verts, partners, other_axes, rows) in enumerate(others):
        i, j, was = one_normal(other, verts), one_normal(mesh, partners), one_normal(old, partners)
        rows = np.asarray(rows, bool) & (i >= 0) & (j >= 0) & (was >= 0)
        i, j, was, partners = i[rows], j[rows], was[rows], np.asarray(partners)[rows]
        if n == 0 and mesh is not old:
            still = np.all(old.positions[partners] == mesh.positions[partners], axis=1)
            mean = _unit(_unit(mesh.normals[j] @ axes.T) + _unit(other.normals[i] @ other_axes.T)) @ axes
            mesh.normals[j] = np.where(still[:, None], old.normals[was],
                                       np.where(mean.any(axis=1)[:, None], mean, mesh.normals[j]))
        other.normals[i] = mesh.normals[j] @ axes.T @ other_axes


def follow_mesh(mesh, new_positions, *, skin: bool = False, still=None) -> None:
    """Move a DNA mesh (dna.reader.Mesh) to new_positions, its stored normals following (see follow). The positions
    are rounded to how the DNA stores them (float32) first, so the normals follow what is stored: a vertex that
    rounds back to its stored position hasn't moved. Callers keep the stored position where only a conversion's
    rounding changed it (pose_ui.dna_positions)."""
    new = np.asarray(new_positions, np.float64).astype(np.float32)
    mesh.normals, mesh.layout_normals = follow(mesh.normals, mesh.layout_positions, mesh.layout_normals, mesh.faces,
                                               np.asarray(mesh.positions, np.float64), new.astype(np.float64),
                                               skin=skin, still=still)
    mesh.positions = new
