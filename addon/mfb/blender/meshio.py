"""Blender data as numpy arrays and back: the add-on's one adapter between bpy collections and the plain-Python core.

Operators read what they need from Blender here, hand numpy arrays to mfb.core, and write the results back here.
Every bulk read or write of a mesh (positions, normals, edges, triangles), a shape key (its points, the keys' values)
or a colour attribute goes through these functions, so the buffer size, shape and number type are decided once.

Number types: Blender stores these floats as 32-bit and indices as 32-bit ints. A read returns float32 unless asked
for another `dtype` (float64 for maths that should not round at every step: the values are the same, only wider).
A digest or a saved copy must keep the type it was made with. A write converts to what Blender stores.
"""
from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------- any collection

def read(seq, attr: str, width: int = 1, dtype=np.float32) -> np.ndarray:
    """`attr` of every item of a bpy collection (foreach_get): (N,), or (N, width) for a vector property."""
    out = np.empty(len(seq) * width, dtype)
    seq.foreach_get(attr, out)
    return out if width == 1 else out.reshape(-1, width)


def write(seq, attr: str, values, dtype=np.float32) -> None:
    """Set `attr` of every item of a bpy collection (foreach_set) from (N,) or (N, width) values."""
    seq.foreach_set(attr, np.ascontiguousarray(values, dtype).ravel())


# ---------------------------------------------------------------- meshes

def positions(me, dtype=np.float32) -> np.ndarray:
    """(V, 3) the mesh's vertex positions, in its local space (without shape keys or modifiers)."""
    return read(me.vertices, "co", 3, dtype)


def set_positions(me, co) -> None:
    """Move the mesh's vertices to (V, 3) `co`. Call me.update() after, as for any edit."""
    write(me.vertices, "co", co)


def vertex_normals(me, dtype=np.float32) -> np.ndarray:
    """(V, 3) the mesh's vertex normals."""
    return read(me.vertices, "normal", 3, dtype)


def edges(me, dtype=np.int64) -> np.ndarray:
    """(E, 2) the vertex numbers of the mesh's edges."""
    return read(me.edges, "vertices", 2, dtype)


def triangles(me, dtype=np.int64) -> np.ndarray:
    """(T, 3) the vertex numbers of the mesh's loop triangles. Call me.calc_loop_triangles() first."""
    return read(me.loop_triangles, "vertices", 3, dtype)


def basis_positions(me, dtype=np.float32) -> np.ndarray:
    """(V, 3) the points of the mesh's Basis shape key, or its vertex positions when it has no shape keys."""
    return key_positions(me.shape_keys.key_blocks[0], dtype) if me.shape_keys else positions(me, dtype)


# ---------------------------------------------------------------- shape keys

def key_positions(kb, dtype=np.float32) -> np.ndarray:
    """(V, 3) the points of one shape key (a KeyBlock), in the mesh's local space."""
    return read(kb.data, "co", 3, dtype)


def set_key_positions(kb, co) -> None:
    """Put the points of one shape key (a KeyBlock) at (V, 3) `co`."""
    write(kb.data, "co", co)


def key_values(key) -> np.ndarray:
    """(K,) the value of each of a Key's blocks, the Basis included."""
    return read(key.key_blocks, "value")


def set_key_values(key, values) -> None:
    """Set the value of each of a Key's blocks, the Basis included."""
    write(key.key_blocks, "value", values)


# ---------------------------------------------------------------- colour attributes

def colours(attr) -> np.ndarray:
    """(N, 4) the RGBA values of a float or byte colour attribute, as floats."""
    return read(attr.data, "color", 4)


def set_colours(attr, rgba) -> None:
    """Set a colour attribute's values from (N, 4) RGBA floats."""
    write(attr.data, "color", rgba)
