"""Draw Grow Hair's ready-made regions over a MetaHuman head's UV layout, to check or redraw them.

    python tests/hair_regions_preview.py <head .dna> <out.png> [<region> ...] [--size 1024]

The picture is the head's skin laid out in UV space (u right, v up), shaded by its 3D normals, with a grid every 0.05.
Each region's weight tints the skin, its outlines are drawn on both halves, and short strokes show the comb (which
way the hair grows). It also prints, per region, how many vertices it weights and its area in cm².

This is how the outlines in addon/mfb/data/hair_regions.json were drawn: by hand, measuring the archetype head's
landmarks (where the eyes, lip corners, ears and chin lie in UV space) and checking the result in this picture. The
head DNA is read from your disk; nothing of it is written except the picture.
"""
import struct
import sys
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "addon"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _plainpath  # noqa: E402,F401
from mfb.core import hair_regions as H  # noqa: E402
from mfb.dna.reader import read_dna  # noqa: E402

COLOURS = {"scalp": (0.95, 0.75, 0.2), "hairline": (1.0, 0.45, 0.1), "sideburns": (0.6, 0.35, 0.1),
           "brows": (0.2, 0.9, 0.3), "beard": (0.2, 0.5, 1.0), "moustache": (0.6, 0.3, 1.0),
           "peach_fuzz": (1.0, 0.4, 0.7)}


def write_png(path, rgb) -> None:
    h, w, _ = rgb.shape
    raw = b"".join(b"\0" + rgb[y].astype(np.uint8).tobytes() for y in range(h))

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b"")
    Path(path).write_bytes(png)


def triangulate(mesh):
    tris = []
    for f in mesh.faces:
        for k in range(1, len(f) - 1):
            tris.append((f[0], f[k], f[k + 1]))
    return np.asarray(tris, np.int64)          # layout indices


def raster(size, tri_uv, values):
    """Per pixel: values (T, 3, C) interpolated over each UV triangle; NaN off the layout."""
    img = np.full((size, size, values.shape[2]), np.nan)
    for t in range(len(tri_uv)):
        a = tri_uv[t] * size
        x0, y0 = np.floor(a.min(0)).astype(int)
        x1, y1 = np.ceil(a.max(0)).astype(int)
        xs, ys = np.meshgrid(np.arange(max(x0, 0), min(x1 + 1, size)), np.arange(max(y0, 0), min(y1 + 1, size)))
        px = np.stack([xs.ravel() + 0.5, ys.ravel() + 0.5], 1)
        v0, v1, v2 = a[1] - a[0], a[2] - a[0], px - a[0]
        den = v0[0] * v1[1] - v1[0] * v0[1]
        if abs(den) < 1e-12:
            continue
        b1 = (v2[:, 0] * v1[1] - v1[0] * v2[:, 1]) / den
        b2 = (v0[0] * v2[:, 1] - v2[:, 0] * v0[1]) / den
        m = (b1 >= -1e-6) & (b2 >= -1e-6) & (1 - b1 - b2 >= -1e-6)
        if m.any():
            w = np.stack([1 - b1[m] - b2[m], b1[m], b2[m]], 1)
            img[ys.ravel()[m], xs.ravel()[m]] = w @ values[t]
    return img


def line(img, p0, p1, colour) -> None:
    size = img.shape[0]
    n = int(max(abs(p1[0] - p0[0]), abs(p1[1] - p0[1])) * size) + 2
    for s in np.linspace(0, 1, n):
        x = int((p0[0] + (p1[0] - p0[0]) * s) * size)
        y = int((p0[1] + (p1[1] - p0[1]) * s) * size)
        if 0 <= x < size and 0 <= y < size:
            img[y, x] = colour


def main(argv) -> int:
    size = 1024
    if "--size" in argv:
        i = argv.index("--size")
        size = int(argv[i + 1])
        argv = argv[:i] + argv[i + 2:]
    dna_path, out, *names = argv
    data = H.load()
    names = names or list(data.regions)
    mesh = read_dna(dna_path, blend_shapes=False, meshes={0}).meshes[0]
    tri = triangulate(mesh)
    tri_uv = mesh.uvs[mesh.layout_uvs[tri]]
    pos = mesh.positions[mesh.layout_positions[tri]]
    sizes = np.array([len(f) for f in mesh.faces])
    corners = np.concatenate(mesh.faces)
    cv, cuv = mesh.layout_positions[corners], mesh.uvs[mesh.layout_uvs[corners]]
    skin = H.skin_faces(sizes, cv, cuv)
    corner_ok = np.repeat(skin, sizes)
    tri_ok = np.repeat(skin, sizes - 2)
    normals = H.vertex_normals(mesh.positions, mesh.layout_positions[tri])
    light = np.array([0.3, 0.5, 0.8]) / np.linalg.norm([0.3, 0.5, 0.8])
    shade = np.clip(normals @ light, 0, 1) * 0.6 + 0.3
    vals = [shade[mesh.layout_positions[tri]][..., None]]
    unit_mm = 0.1                                # DNA geometry is in cm: 0.1 units per mm
    for name in names:
        reg = data.regions[name]
        w = H.vertex_weights(reg, len(mesh.positions), cv, cuv, corner_ok)
        tw = w[mesh.layout_positions[tri]]
        area = H.weighted_area(pos[tri_ok], tw[tri_ok]) / (unit_mm * 10) ** 2
        print(f"{name:12s} {int((w > 0.5).sum()):6d} vertices over 0.5, {area:7.1f} cm²")
        vals.append(tw[..., None])
    img = raster(size, tri_uv, np.concatenate(vals, axis=2))
    off = np.isnan(img[..., 0])
    rgb = np.repeat(np.nan_to_num(img[..., :1], nan=0.1), 3, axis=2)
    for k, name in enumerate(names):
        c = np.array(COLOURS.get(name, (1, 0, 0)))
        a = np.nan_to_num(img[..., 1 + k], nan=0.0)[..., None] * 0.55
        rgb = rgb * (1 - a) + c * a * rgb.max(axis=2, keepdims=True).clip(0.5, 1)
    rgb[off] = 0.08
    for g in np.arange(0, 1.0001, 0.05):
        line(rgb, (g, 0), (g, 1), (0.25, 0.25, 0.6))
        line(rgb, (0, g), (1, g), (0.25, 0.25, 0.6))
    for name in names:
        reg = data.regions[name]
        c = np.array(COLOURS.get(name, (1, 0, 0)))
        for poly in reg.include + reg.exclude:
            for side in ([1, -1] if reg.mirror else [1]):
                edges = zip(poly.tolist(), poly.tolist()[1:] + poly.tolist()[:1])
                for (u0, v0), (u1, v1) in edges:
                    if reg.mirror and u0 < 0.5 and u1 < 0.5:
                        continue                  # drawn past the middle only so that the halves join
                    if side < 0:
                        u0, u1 = 1 - u0, 1 - u1
                    line(rgb, (u0, v0), (u1, v1), c)
        # comb strokes on a grid of points inside the region
        g = np.stack(np.meshgrid(np.arange(0.0125, 1, 0.025), np.arange(0.0125, 1, 0.025)), -1).reshape(-1, 2)
        g = g[H.uv_weights(reg, g) > 0.5]
        for p, d in zip(g, H.comb(reg, g)):
            line(rgb, p, p + d * 0.012, (1, 1, 1))
            line(rgb, p, p + d * 0.003, (0, 0, 0))
    write_png(out, (np.clip(rgb, 0, 1)[::-1] * 255))
    print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
