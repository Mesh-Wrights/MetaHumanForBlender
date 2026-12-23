"""Test of the DNA History folder (core/history.py), no Blender and no DNA file needed.

python tests/history_core_test.py

A version is a read-only byte copy of each DNA file with its note; versions are listed newest first, also after one
was damaged (with the reason); a save that fails leaves nothing; a delete removes the version and its files.
"""
import os
import stat
import sys
import tempfile
import traceback
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _plainpath  # noqa: E402,F401  (mfb.core without Blender)
from mfb.core import history as H  # noqa: E402

results = []


def check(label, cond, detail=""):
    results.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{' - ' + str(detail) if detail != '' else ''}")


try:
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        head, body = tmp / "head_edit_3.dna", tmp / "body.dna"
        head.write_bytes(os.urandom(70_000))
        body.write_bytes(os.urandom(5_000))
        cid = H.new_id()
        check("character ids differ", cid != H.new_id() and len(cid) == 16, cid)

        v1 = H.save(tmp, cid, "Ada", "before the jaw changes", {"head": head, "body": body}, now=1_700_000_000)
        copied = (v1.file("head").read_bytes() == head.read_bytes() and v1.file("body").read_bytes() == body.read_bytes())
        check("Save Version: a byte copy of every DNA file, with the note", copied and v1.note == "before the jaw changes"
              and v1.files == {"head": "head.dna", "body": "body.dna"} and not v1.problem, v1)
        check("the version is kept next to the .blend file, under the character's id",
              v1.path.parent == tmp / "DNA History" / cid and (v1.path.parent / H.CHARACTER).is_file(), v1.path)
        readonly = all(not os.access(f, os.W_OK) for f in v1.path.iterdir())
        check("its files are read-only: never written again", readonly)
        check("its size on disk counts every file", v1.size == sum(f.stat().st_size for f in v1.path.iterdir())
              and v1.size > 75_000, H.size_text(v1.size))

        v2 = H.save(tmp, cid, "Ada", "", {"head": head, "body": body}, now=1_700_000_000)    # the same second
        v3 = H.save(tmp, cid, "Ada", "later", {"head": head, "body": body}, now=1_700_000_100)
        listed = H.versions(tmp, cid)
        check("two saves in the same second each get a folder", v2.path != v1.path and v2.path.exists(), v2.id)
        check("the list: newest first", [v.id for v in listed][0] == v3.id and len(listed) == 3,
              [v.id for v in listed])
        check("another character sees none of them", H.versions(tmp, H.new_id()) == [])

        before = sorted(p.name for p in (tmp / "DNA History" / cid).iterdir())
        with mock.patch.object(H.shutil, "copyfile", side_effect=[None, OSError("disk full")]):
            try:
                H.save(tmp, cid, "Ada", "fails", {"head": head, "body": body})
                failed = False
            except OSError:
                failed = True
        after = sorted(p.name for p in (tmp / "DNA History" / cid).iterdir())
        check("a save that fails leaves nothing behind, not even a hidden folder", failed and before == after, after)

        try:
            H.save(tmp, cid, "Ada", "", {"head": tmp / "gone.dna"})
            refused = False
        except FileNotFoundError:
            refused = True
        check("a missing DNA file is refused", refused)

        os.chmod(v2.file("body"), stat.S_IWRITE)
        v2.file("body").unlink()
        broken = next(v for v in H.versions(tmp, cid) if v.id == v2.id)
        check("a version that lost a file is listed, with the reason", "body DNA" in broken.problem, broken.problem)
        os.chmod(v3.path / H.MANIFEST, stat.S_IWRITE)
        (v3.path / H.MANIFEST).write_text("{not json", encoding="utf-8")
        damaged = next(v for v in H.versions(tmp, cid) if v.id == v3.id)
        check("one whose version.json is damaged too", "can't be read" in damaged.problem, damaged.problem)

        moves = np.arange(6, dtype=np.float32).reshape(2, 3)
        layers = [{"uid": "a1", "use": True, "strength": 0.5, "entries": [
                      {"mesh": "m", "channel": "jawOpen", "i": np.array([3, 7]), "d": moves},
                      {"mesh": "n", "channel": "jawOpen", "i": np.array([1]), "d": moves[:1]}]},
                  {"uid": "b2", "use": False, "strength": 1.0, "entries": None}]
        kept = H.save(tmp, cid, "Ada", "with layers", {"head": head}, now=1_700_000_500, layers=layers)
        read = next(v for v in H.versions(tmp, cid) if v.id == kept.id)
        got = read.read_layers()
        check("a version keeps the edit layers of its head, with what each adds", [
            {k: x for k, x in la.items() if k != "entries"} for la in got] == [
            {k: x for k, x in la.items() if k != "entries"} for la in layers] and got[1]["entries"] is None
            and [(e["mesh"], e["channel"], e["i"].tolist(), e["d"].tolist()) for e in got[0]["entries"]] == [
                (e["mesh"], e["channel"], e["i"].tolist(), e["d"].tolist()) for e in layers[0]["entries"]], got)
        os.chmod(kept.path / H.LAYERS, stat.S_IWRITE)
        (kept.path / H.LAYERS).write_bytes(b"damaged")
        check("layers that can't be read are not known; the DNA can still be restored", read.read_layers() is None
              and not next(v for v in H.versions(tmp, cid) if v.id == kept.id).problem)
        check("one saved without them says it doesn't know", next(
            v for v in H.versions(tmp, cid) if v.id == v1.id).read_layers() is None)

        H.delete(v1)
        check("Delete removes the version and its read-only files", not v1.path.exists()
              and v1.id not in [v.id for v in H.versions(tmp, cid)])

        same = tmp / "same.dna"
        same.write_bytes(head.read_bytes())
        check("same_bytes", H.same_bytes(head, same) and not H.same_bytes(head, body))
        check("sizes read as people do", H.size_text(512) == "512 B" and H.size_text(52_428_800) == "50.0 MB",
              H.size_text(52_428_800))
        for v in H.versions(tmp, cid):               # the temporary folder can go
            H.delete(v)
except Exception:
    traceback.print_exc()
    results.append(False)
print(f"RESULT {sum(results)}/{len(results)} passed")
sys.exit(0 if results and all(results) else 1)
