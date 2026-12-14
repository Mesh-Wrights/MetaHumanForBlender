"""Hidden Skin maths (core/hidden_skin.py), in plain Python: no Blender, no Epic data.

python tests/hidden_skin_core_test.py
"""
import struct
import sys
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "addon"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _plainpath  # noqa: E402,F401  (mfb.core without Blender)
from mfb.core import hidden_skin as H  # noqa: E402


def check(label, cond, detail=""):
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{' - ' + detail if detail else ''}")


# cone: the normal, then rings at 60 and 30 degrees, evenly spread
normals = np.array([[0.0, 0, 1], [1, 0, 0], [0.6, -0.8, 0], [1, 1, 1]])
normals = normals / np.linalg.norm(normals, axis=1, keepdims=True)
dirs, cosines = H.cone(normals)
check("cone: 17 unit directions, the normal first", dirs.shape == (17, 4, 3) and np.allclose(dirs[0], normals)
      and np.allclose(np.linalg.norm(dirs, axis=2), 1.0))
angles = np.degrees(np.arccos(np.clip((dirs * normals).sum(axis=2), -1, 1)))
check("cone: 8 at 60 degrees, then 8 at 30", np.allclose(angles[1:9], 60) and np.allclose(angles[9:], 30)
      and np.allclose(cosines, np.cos(np.radians([0] + [60] * 8 + [30] * 8))))
check("cone: each ring is even, its mean lies along the normal", np.allclose(dirs[1:9].mean(axis=0), normals * 0.5)
      and np.allclose(dirs[9:].mean(axis=0), normals * np.cos(np.radians(30))))

# pose: linear skinning, weights scaled to sum to 1
turn = np.eye(4)
turn[:3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]           # a quarter turn around Z
shift = np.eye(4)
shift[:3, 3] = (0, 0, 2)
got = H.pose([[1, 0, 0]] * 4, [[0, 1]] * 4, [[1, 0], [0.5, 0.5], [0.2, 0.2], [0, 0]], [turn, shift])
check("pose: one joint, two, weights that don't add up, none", np.allclose(
    got, [[0, 1, 0], [0.5, 0.5, 1], [0.5, 0.5, 1], [1, 0, 0]]), str(got.tolist()))

# fade: a chain of points 1 apart, 3 to 7 covered
line = np.c_[np.arange(10.0), np.zeros((10, 2))]
edges = np.c_[np.arange(9), np.arange(1, 10)]
inside = np.zeros(10, bool)
inside[3:8] = True
none = np.zeros(10, bool)
check("fade: the distance to the edge over the margin", np.allclose(H.fade(line, edges, inside, none, 4.0),
                                                                   [0, 0, 0, .25, .5, .75, .5, .25, 0, 0]))
check("fade: whole further in than the margin", np.allclose(H.fade(line, edges, inside, none, 2.0),
                                                           [0, 0, 0, .5, 1, 1, 1, .5, 0, 0]))
check("fade: no margin, no fade", np.allclose(H.fade(line, edges, inside, none, 0.0), inside))
check("fade: skin to keep counts as an edge", np.allclose(
    H.fade(line, edges, np.ones(10, bool), np.arange(10) == 9, 2.0), [1] * 8 + [.5, 0]))
check("fade: everything covered stays whole", np.allclose(H.fade(line, edges, np.ones(10, bool), none, 2.0), 1.0))
long = line * [2.0, 1, 1]
check("fade: lengths, not counts of edges", np.allclose(H.fade(long, edges, inside, none, 4.0),
                                                       [0, 0, 0, .5, 1, 1, 1, .5, 0, 0]))

# rasterize: a texel is drawn when its centre lies in the triangle
tri = np.array([[[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]])
image, drawn = H.rasterize(tri, [[0.0, 1.0, 0.0]], 8)
c = (np.arange(8) + 0.5) / 8
u, v = np.meshgrid(c, c)
check("rasterize: the texels whose centre is inside", np.array_equal(drawn, u + v <= 1 + 1e-9))
check("rasterize: rows go up with v, values blend (here: u)", np.allclose(image[drawn], u[drawn]))
rng = np.random.default_rng(0)
many = rng.random((4000, 1, 2)) * 0.9 + rng.random((4000, 3, 2)) * 0.1
whole, held = H.rasterize(many, np.ones((4000, 3)), 64)
one = np.zeros((64, 64), bool)
for t in many:
    one |= H.rasterize(t[None], np.ones((1, 3)), 64)[1]
check("rasterize: many triangles at once, as one by one", np.array_equal(held, one) and np.allclose(whole[held], 1.0))
flat = H.rasterize([[[0.1, 0.1], [0.5, 0.5], [0.9, 0.9]]], [[1, 1, 1]], 8)[1]
check("rasterize: a triangle without area draws nothing", not flat.any())
big = H.rasterize([[[-2.0, -2], [4, -2], [-2, 4]]], [[1, 1, 1]], 3000)[1]
check("rasterize: one triangle of more texels than a batch, cut at the image's edge", big.all())

# mask: the second tile, black where marked, top row first, and beyond the islands
square = np.array([[[1.25, 0.5], [1.5, 0.5], [1.5, 1.0]], [[1.25, 0.5], [1.5, 1.0], [1.25, 1.0]],      # marked
                   [[1.75, 0.0], [2.0, 0.0], [2.0, 0.25]], [[1.75, 0.0], [2.0, 0.25], [1.75, 0.25]]])   # not
grey = H.mask(square, [[1, 1, 1]] * 2 + [[0, 0, 0]] * 2, 128)
check("mask: bytes, black where marked, in the top half for v over 0.5", grey.dtype == np.uint8
      and grey.shape == (128, 128) and (grey[:64, 32:64] == 0).all())
check("mask: white on skin that isn't marked and away from the islands", (grey[96:, 96:] == 255).all()
      and (grey[80:, :64] == 255).all())
check("mask: goes on 8 texels past an island", (grey[30, 24:32] == 0).all() and grey[30, 23] == 255)
half = H.mask(square[:2], [[0, 0, 1], [0, 1, 1]], 128)
ramp = 255 * (1 - (np.arange(64) + 0.5) / 64)
check("mask: fades with the mark", np.abs(half[63::-1, 40] - ramp).max() <= 1)

# png: read back by hand
data = H.png(grey)
at, chunks = 8, {}
while at < len(data):
    size, kind = struct.unpack(">I4s", data[at:at + 8])
    body = data[at + 8:at + 8 + size]
    assert struct.unpack(">I", data[at + 8 + size:at + 12 + size])[0] == zlib.crc32(kind + body), kind
    chunks[kind] = body
    at += 12 + size
rows = np.frombuffer(zlib.decompress(chunks[b"IDAT"]), np.uint8).reshape(128, 129)
check("png: 8-bit greyscale, the same bytes", data[:8] == b"\x89PNG\r\n\x1a\n"
      and list(chunks) == [b"IHDR", b"IDAT", b"IEND"]
      and struct.unpack(">IIBBBBB", chunks[b"IHDR"]) == (128, 128, 8, 0, 0, 0, 0) and (rows[:, 0] == 0).all()
      and np.array_equal(rows[:, 1:], grey))
