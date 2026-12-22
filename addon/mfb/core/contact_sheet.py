"""Expression Contact Sheet: lay rendered tiles out in a grid and write it as a PNG.

Pure Python and numpy. A tile is a (height, width, 3) uint8 image, its top row first. A cell is one expression: its
edited tile alone, or its original and edited tiles side by side.
"""
from __future__ import annotations

import math
import struct
import zlib
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

CELLS_PER_SHEET = 64                    # more expressions go on further sheets: one image stays a size viewers open
BACKGROUND = (38, 38, 38)               # between the tiles
SUFFIX = "_contact_sheet"


def grid(cells: int, columns: int = 0, pair: bool = False) -> tuple[int, int]:
    """(columns, rows) of a sheet of `cells` cells. `columns` 0 picks them so the sheet is about as wide as it is
    high, for square tiles: a cell of a pair is two tiles wide."""
    if cells <= 0:
        return 0, 0
    if columns <= 0:
        columns = math.ceil(math.sqrt(cells / 2.0)) if pair else math.ceil(math.sqrt(cells))
    columns = max(1, min(columns, cells))
    return columns, math.ceil(cells / columns)


def gaps(tile: int) -> tuple[int, int]:
    """(between cells, between a cell's two tiles), in pixels, for tiles `tile` pixels wide."""
    outer = max(4, tile // 48)
    return outer, max(2, outer // 3)


def compose(cells: Sequence[Sequence[np.ndarray]], columns: int = 0,
            background: tuple[int, int, int] = BACKGROUND) -> np.ndarray:
    """One sheet of `cells`, each a sequence of one or two tiles (original, edited), every tile the size of the first:
    (H, W, 3) uint8, its top row first, row by row from the top left. A cell with fewer tiles than the others leaves
    the rest of its place empty."""
    if not cells or not cells[0]:
        raise ValueError("no tiles to lay out")
    first = np.asarray(cells[0][0])
    h, w = first.shape[:2]
    per = max(len(c) for c in cells)
    for c in cells:
        for t in c:
            if np.shape(t) != (h, w, 3):
                raise ValueError(f"a tile is {np.shape(t)}, the first {(h, w, 3)}: render every tile at one size")
    cols, rows = grid(len(cells), columns, per == 2)
    outer, inner = gaps(w)
    cell_w = per * w + (per - 1) * inner
    out = np.empty((rows * h + (rows + 1) * outer, cols * cell_w + (cols + 1) * outer, 3), np.uint8)
    out[:] = np.asarray(background, np.uint8)
    for i, c in enumerate(cells):
        r, k = divmod(i, cols)
        y = outer + r * (h + outer)
        x = outer + k * (cell_w + outer)
        for j, t in enumerate(c):
            out[y:y + h, x + j * (w + inner):x + j * (w + inner) + w] = t
    return out


def sheets(count: int, per_sheet: int = CELLS_PER_SHEET) -> list[range]:
    """The cells of each sheet: `count` cells, at most `per_sheet` on one."""
    per_sheet = max(1, per_sheet)
    return [range(a, min(a + per_sheet, count)) for a in range(0, count, per_sheet)]


def sheet_paths(folder: str | Path, stem: str, count: int, exists: Callable[[Path], bool]) -> list[Path]:
    """Where `count` sheets go, next to a .blend file named `stem`: <stem>_contact_sheet.png, or for several sheets
    <stem>_contact_sheet_1.png, _2... A sheet made before is never overwritten: a run whose names any file already
    has takes the next free number, <stem>_contact_sheet_2.png (several: _2_1.png, _2_2.png...)."""
    folder, n = Path(folder), 1
    while True:
        base = f"{stem}{SUFFIX}" + (f"_{n}" if n > 1 else "")
        paths = [folder / f"{base}.png"] if count == 1 else [folder / f"{base}_{k + 1}.png" for k in range(count)]
        if not any(exists(p) for p in paths):
            return paths
        n += 1


def label(name: str, which: str = "") -> str:
    """A tile's caption: the expression's name, with which side of a pair it is ("original", "edited")."""
    return f"{name} ({which})" if which else name


def png_bytes(image: np.ndarray) -> bytes:
    """A PNG file of an (H, W, 3) uint8 image, its top row first."""
    image = np.ascontiguousarray(image, np.uint8)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"expected an (H, W, 3) image, got {image.shape}")
    h, w = image.shape[:2]
    rows = np.concatenate([np.zeros((h, 1), np.uint8), image.reshape(h, w * 3)], axis=1)   # filter 0 on every row

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(rows.tobytes(), 6)) + chunk(b"IEND", b""))


def write_png(path: str | Path, image: np.ndarray) -> None:
    """Write an (H, W, 3) uint8 image as a PNG file: whole, or not at all (a file half written is removed)."""
    path = Path(path)
    data = png_bytes(image)
    part = path.with_name(path.name + ".part")
    try:
        part.write_bytes(data)
        part.replace(path)
    except BaseException:
        part.unlink(missing_ok=True)
        raise


def to_tile(pixels: np.ndarray, width: int, height: int, channels: int = 4) -> np.ndarray:
    """An image's pixels as Blender gives them (floats 0-1, its bottom row first, `channels` per pixel) as a tile:
    (height, width, 3) uint8, its top row first."""
    px = np.asarray(pixels, np.float32).reshape(height, width, channels)[::-1, :, :3]
    return np.clip(np.rint(px * 255.0), 0, 255).astype(np.uint8)
