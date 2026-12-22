"""Expression Contact Sheet layout and PNG writing (core/contact_sheet.py), in plain Python: no Blender, no Epic data.

python tests/contact_sheet_core_test.py
"""
import struct
import sys
import tempfile
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "addon"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _plainpath  # noqa: E402,F401  (mfb.core without Blender)
from mfb.core import contact_sheet as CS  # noqa: E402

results = []


def check(label, cond, detail=""):
    results.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{' - ' + detail if detail else ''}")


def read_png(data: bytes) -> np.ndarray:
    """An 8-bit RGB PNG without interlacing, every row filter 0 (what png_bytes writes): (H, W, 3) uint8."""
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    pos, idat, ihdr = 8, b"", None
    while pos < len(data):
        n = struct.unpack(">I", data[pos:pos + 4])[0]
        kind, body = data[pos + 4:pos + 8], data[pos + 8:pos + 8 + n]
        crc = struct.unpack(">I", data[pos + 8 + n:pos + 12 + n])[0]
        assert crc == zlib.crc32(kind + body) & 0xFFFFFFFF, f"bad CRC in {kind}"
        if kind == b"IHDR":
            ihdr = struct.unpack(">IIBBBBB", body)
        elif kind == b"IDAT":
            idat += body
        pos += 12 + n
    w, h, depth, colour = ihdr[:4]
    assert (depth, colour) == (8, 2)
    raw = np.frombuffer(zlib.decompress(idat), np.uint8).reshape(h, 1 + w * 3)
    assert not raw[:, 0].any()
    return raw[:, 1:].reshape(h, w, 3)


def tile(value, h=8, w=8):
    t = np.zeros((h, w, 3), np.uint8)
    t[:] = value
    return t


# --- grid: about square, a pair counts as two tiles wide; Columns wins, within the count
check("one cell: 1 x 1", CS.grid(1) == (1, 1))
check("9 single tiles: 3 x 3", CS.grid(9) == (3, 3))
check("10 single tiles: 4 columns, 3 rows", CS.grid(10) == (4, 3))
check("8 pairs: 2 columns of pairs (4 tiles wide), 4 rows", CS.grid(8, pair=True) == (2, 4))
check("18 pairs: 3 columns, 6 rows (6 tiles wide, 6 high)", CS.grid(18, pair=True) == (3, 6))
check("Columns given: used", CS.grid(10, columns=5) == (5, 2))
check("Columns over the count: as many as there are cells", CS.grid(3, columns=8) == (3, 1))
check("no cells: an empty grid", CS.grid(0) == (0, 0))
check("gaps: at least 4 px between cells and 2 inside a pair, wider for big tiles",
      CS.gaps(64) == (4, 2) and CS.gaps(960) == (20, 6))

# --- compose: every tile where the grid puts it, the background between them
cells = [[tile(10 * (i + 1))] for i in range(5)]
sheet = CS.compose(cells)                   # 3 columns, 2 rows of 8 px tiles, 4 px gaps
outer, inner = CS.gaps(8)
check("single tiles: the sheet's size is the tiles plus the gaps",
      sheet.shape == (2 * 8 + 3 * outer, 3 * 8 + 4 * outer, 3), str(sheet.shape))
at = [int(sheet[outer + r * (8 + outer) + 3, outer + k * (8 + outer) + 3, 0]) for r in range(2) for k in range(3)]
check("tiles in reading order: left to right, then the next row; the last cell's place is background",
      at == [10, 20, 30, 40, 50, CS.BACKGROUND[0]], str(at))
check("the background fills the gaps", tuple(sheet[0, 0]) == CS.BACKGROUND and tuple(sheet[-1, -1]) == CS.BACKGROUND)

pairs = [[tile(100), tile(200)], [tile(110), tile(210)], [tile(120), tile(220)]]
sheet = CS.compose(pairs, columns=2)
cell_w = 2 * 8 + inner
check("pairs: two tiles and the gap inside each cell",
      sheet.shape == (2 * 8 + 3 * outer, 2 * cell_w + 3 * outer, 3), str(sheet.shape))
y = outer + 2
left, right = int(sheet[y, outer + 2, 0]), int(sheet[y, outer + 8 + inner + 2, 0])
gap = int(sheet[y, outer + 8, 0])
check("a pair: the original on the left, the edited on the right, the background between them",
      (left, right, gap) == (100, 200, CS.BACKGROUND[0]), f"{left}, {right}, {gap}")
check("the second row's first cell is the third pair", int(sheet[outer + 8 + outer + 2, outer + 2, 0]) == 120)

try:
    CS.compose([[tile(1)], [tile(2, h=9)]])
    check("tiles of another size are refused", False)
except ValueError as exc:
    check("tiles of another size are refused, saying so", "one size" in str(exc), str(exc))
try:
    CS.compose([])
    check("nothing to lay out is refused", False)
except ValueError:
    check("nothing to lay out is refused", True)

# --- sheets: at most CELLS_PER_SHEET a sheet, none left out, none twice
parts = CS.sheets(150)
check("150 cells: three sheets of 64, 64 and 22, in order",
      [len(p) for p in parts] == [64, 64, 22] and [i for p in parts for i in p] == list(range(150)))
check("one sheet when they fit", CS.sheets(5) == [range(0, 5)])

# --- file names: next to the .blend file, never over an earlier sheet
taken = set()
first = CS.sheet_paths("/proj", "ada", 1, lambda p: p in taken)
check("the first sheet: <blend>_contact_sheet.png", first == [Path("/proj/ada_contact_sheet.png")], str(first))
taken.add(first[0])
second = CS.sheet_paths("/proj", "ada", 1, lambda p: p in taken)
check("a sheet already there: the next number, not overwritten",
      second == [Path("/proj/ada_contact_sheet_2.png")], str(second))
three = CS.sheet_paths("/proj", "ada", 3, lambda p: p in taken)
check("several sheets: numbered, all free",
      [p.name for p in three] == ["ada_contact_sheet_1.png", "ada_contact_sheet_2.png", "ada_contact_sheet_3.png"]
      and not any(p in taken for p in three), str([p.name for p in three]))
taken.add(Path("/proj/ada_contact_sheet_2.png"))
again = CS.sheet_paths("/proj", "ada", 3, lambda p: p in taken)
check("several sheets, one name taken: the whole run takes the next number",
      [p.name for p in again] == ["ada_contact_sheet_2_1.png", "ada_contact_sheet_2_2.png",
                                  "ada_contact_sheet_2_3.png"], str([p.name for p in again]))

# --- labels
check("labels: the name, with the side of a pair",
      CS.label("jawOpen") == "jawOpen" and CS.label("jawOpen", "original") == "jawOpen (original)")

# --- to_tile: Blender's pixels (bottom row first, floats, RGBA) to a tile (top row first, uint8, RGB)
px = np.zeros((2, 3, 4), np.float32)
px[0, :, 0] = 1.0                           # the bottom row red
px[1, :, 2] = 0.5                           # the top row half blue
px[..., 3] = 0.25
t = CS.to_tile(px.ravel(), 3, 2)
check("to_tile: flipped to top row first, alpha dropped, rounded to bytes",
      t.shape == (2, 3, 3) and t.dtype == np.uint8 and tuple(t[0, 0]) == (0, 0, 128) and tuple(t[1, 0]) == (255, 0, 0),
      f"{t[0, 0]}, {t[1, 0]}")
check("to_tile: values outside 0-1 are clipped",
      tuple(CS.to_tile(np.array([2.0, -1.0, 0.5, 1.0]), 1, 1)[0, 0]) == (255, 0, 128))

# --- PNG: what is written reads back the same
rng = np.random.default_rng(1)
img = rng.integers(0, 256, (37, 53, 3), dtype=np.uint8)
data = CS.png_bytes(img)
check("png_bytes: a valid PNG that reads back pixel for pixel", np.array_equal(read_png(data), img))
with tempfile.TemporaryDirectory() as d:
    path = Path(d) / "sheet.png"
    CS.write_png(path, img)
    check("write_png: the file, and no part file left",
          path.is_file() and np.array_equal(read_png(path.read_bytes()), img) and not list(Path(d).glob("*.part")))
    try:
        CS.write_png(Path(d) / "grey.png", np.zeros((4, 4), np.uint8))
        check("write_png refuses an image that isn't RGB", False)
    except ValueError:
        check("write_png refuses an image that isn't RGB, and writes nothing",
              not (Path(d) / "grey.png").exists() and not list(Path(d).glob("*.part")))

print(f"\n{sum(results)}/{len(results)} passed")
sys.exit(0 if all(results) else 1)
