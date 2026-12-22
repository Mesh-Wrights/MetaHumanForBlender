"""A small read-only Alembic (Ogawa) reader for the groom tests: objects, property headers (name, POD type, extent,
geometry scope) and the first sample's values. Layout per the open Alembic/Ogawa format. The same reader as in
blender_groom_test.py, shared here for tests that need it.
"""
import struct
from pathlib import Path

import numpy as np

POD = {0: "bool", 1: "uint8", 2: "int8", 3: "uint16", 4: "int16", 5: "uint32", 6: "int32", 7: "uint64",
       8: "int64", 9: "float16", 10: "float32", 11: "float64", 12: "string", 13: "wstring"}
NP = {"bool": "<u1", "uint8": "<u1", "int8": "<i1", "uint16": "<u2", "int16": "<i2", "uint32": "<u4",
      "int32": "<i4", "uint64": "<u8", "int64": "<i8", "float32": "<f4", "float64": "<f8"}
DATA_BIT = 0x8000000000000000


class Ogawa:
    def __init__(self, path):
        self.b = Path(path).read_bytes()
        assert self.b[:5] == b"Ogawa", "not an Ogawa file"
        self.root = struct.unpack_from("<Q", self.b, 8)[0]

    def group(self, pos):
        if pos == 0:
            return []
        n = struct.unpack_from("<Q", self.b, pos)[0]
        return list(struct.unpack_from(f"<{n}Q", self.b, pos + 8))

    def data(self, ref):
        pos = ref & ~DATA_BIT
        if pos == 0:
            return b""
        size = struct.unpack_from("<Q", self.b, pos)[0]
        return self.b[pos + 8:pos + 8 + size]


def _read_sized(buf, off, hint):
    fmt = {0: "<B", 1: "<H", 2: "<I"}[hint]
    return struct.unpack_from(fmt, buf, off)[0], off + struct.calcsize(fmt)


class Alembic:
    def __init__(self, path):
        self.o = Ogawa(path)
        top = self.o.group(self.o.root)
        self.indexed_md = [""]
        md = self.o.data(top[5]) if len(top) > 5 else b""
        off = 0
        while off < len(md):
            n = md[off]; off += 1
            self.indexed_md.append(md[off:off + n].decode()); off += n
        self.top_object = top[2]

    def _md(self, idx, buf, off, hint):
        if idx == 0xFF:
            n, off = _read_sized(buf, off, hint)
            return buf[off:off + n].decode(), off + n
        return (self.indexed_md[idx] if idx < len(self.indexed_md) else ""), off

    def property_headers(self, compound_ref):
        kids = self.o.group(compound_ref)
        if not kids:
            return []
        buf = self.o.data(kids[-1])
        off, out, i = 0, [], 0
        while off < len(buf):
            info = struct.unpack_from("<I", buf, off)[0]; off += 4
            ptype = info & 0x3
            hint = (info & 0xC) >> 2
            p = {"type": ("compound", "scalar", "array", "array")[ptype], "ref": kids[i]}
            if ptype:
                p["pod"] = POD.get((info & 0xF0) >> 4, "?")
                p["extent"] = (info & 0xFF000) >> 12
                p["samples"], off = _read_sized(buf, off, hint)
                if info & 0x200:
                    _, off = _read_sized(buf, off, hint)
                    _, off = _read_sized(buf, off, hint)
                if info & 0x100:
                    _, off = _read_sized(buf, off, hint)
            n, off = _read_sized(buf, off, hint)
            p["name"] = buf[off:off + n].decode(); off += n
            p["meta"], off = self._md((info & 0xFF00000) >> 20, buf, off, hint)
            out.append(p)
            i += 1
        return out

    def values(self, prop):
        kids = self.o.group(prop["ref"])
        raw = self.o.data(kids[0])[16:]          # skip the 16-byte sample key
        if prop["pod"] == "string":
            return [s.decode() for s in raw.split(b"\0") if s]
        arr = np.frombuffer(raw, dtype=NP[prop["pod"]])
        return arr.reshape(-1, prop["extent"]) if prop["extent"] > 1 else arr

    def objects(self, obj_ref=None, path=""):
        """Yield (path, object group ref) for every object."""
        obj_ref = self.top_object if obj_ref is None else obj_ref
        kids = self.o.group(obj_ref)
        if len(kids) < 2:
            return
        hdr = self.o.data(kids[-1])
        off, names = 0, []
        while off + 4 <= len(hdr) - 32:
            n = struct.unpack_from("<I", hdr, off)[0]; off += 4
            names.append(hdr[off:off + n].decode()); off += n
            mdi = hdr[off]; off += 1
            if mdi == 0xFF:
                m = struct.unpack_from("<I", hdr, off)[0]; off += 4 + m
        for name, child in zip(names, kids[1:-1]):
            yield f"{path}/{name}", child
            yield from self.objects(child, f"{path}/{name}")

    def find(self, compound_ref, *names):
        props = self.property_headers(compound_ref)
        for nm in names:
            hit = next((p for p in props if p["name"] == nm), None)
            if hit is None:
                return None
            props = self.property_headers(hit["ref"]) if hit["type"] == "compound" else None
            last = hit
        return last

    def top_props(self, obj_ref):
        return self.o.group(obj_ref)[0]
