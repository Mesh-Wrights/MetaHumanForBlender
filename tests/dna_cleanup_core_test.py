"""Clean Up DNA Copies (core/dna_cleanup.py), in plain Python: no Blender, no Epic data.

python tests/dna_cleanup_core_test.py

Builds a folder of fake DNA files and hand-made .blend files (the header, then strings as Blender writes them: after
a NUL, ending in a NUL), plain, gzip-compressed and, when this Python can read zstd, zstd-compressed, and checks which
files count as used, by whom, and what Move Unused moves.
"""
import gzip
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "addon"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _plainpath  # noqa: E402,F401  (mfb.core without Blender)
from mfb.core import dna_cleanup as D  # noqa: E402

results = []


def check(label, cond, detail=""):
    results.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{' - ' + str(detail) if detail != '' else ''}")


def zstd_compress(data):
    try:
        from compression import zstd
        return zstd.compress(data)
    except ImportError:
        pass
    try:
        import zstandard
    except ImportError:
        return None
    return zstandard.ZstdCompressor().compress(data)


def blend_bytes(*strings, filler=200):
    """A fake .blend file: the header, then each string after a NUL and some bytes, as an ID property's data."""
    out = bytearray(b"BLENDER-v405REND\x00\x00\x00\x00")
    for s in strings:
        out += os.urandom(filler).replace(b"\x00", b"\x01").replace(b"/", b"\x01").replace(b"\\", b"\x01")
        out += b"DATA\x10\x00\x00\x00\x00\x00\x00\x00" + s.encode("utf-8") + b"\x00"
    return bytes(out)


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def status(result, name):
    f = next((f for f in result.files if f.name == name), None)
    return f.status if f else None


def by_name(result, name):
    return next(f for f in result.files if f.name == name)


# --- names
check("working copies: _edit and _edit_<n>, any case", all(D.is_working_copy(n) for n in (
    "head_edit.dna", "head_edit_2.dna", "SKM_Face_edit_12.DNA", "head_edit_edit_3.dna")))
check("not working copies: the original, a part file, another suffix", not any(D.is_working_copy(n) for n in (
    "head.dna", "head_edit.dna.part", "head_edited.dna", "head_kept.dna", "head_edit_x.dna", "_edit.dna")))
check(".blend files and backups", D.is_blend("A.blend") and D.is_blend("A.BLEND12") and not D.is_blend("A.blend@")
      and not D.is_blend("A.blender") and D.is_backup("A.blend1") and not D.is_backup("A.blend"))
check("sizes in words", D.size_text(512) == "512 bytes" and D.size_text(2048) == "2 KB"
      and D.size_text(65 * 1024 * 1024) == "65.0 MB" and D.size_text(3 * 1024 ** 3) == "3.0 GB")

root = Path(tempfile.mkdtemp(prefix="mfb_dna_cleanup_"))
try:
    folder = root / "project"
    sizes = {}
    for i, name in enumerate(["head.dna", "head_edit.dna", "head_edit_2.dna", "head_edit_3.dna", "head_edit_4.dna",
                              "head_edit_5.dna", "head_edit_6.dna", "body_edit.dna", "Face_edit_7.dna"]):
        sizes[name] = write(folder / name, os.urandom(1000 + 100 * i)).stat().st_size
    abs_ = str(folder).replace("/", "\\")
    # Hero.blend: an absolute Windows path, a relative path and a mfb_wrap_from-like name, and near misses for _5
    write(folder / "Hero.blend", blend_bytes(abs_ + "\\head_edit.dna", "//body_edit.dna", "xhead_edit_5.dna",
                                             "C:/x/head_edit_5.dna1", "C:/x/head_edit_5.dna.part",
                                             "C:/x/head_edit_5.dnax"))
    write(folder / "Hero.blend1", blend_bytes("C:/elsewhere/head_edit_2.dna"))
    write(folder / "Old.blend", gzip.compress(blend_bytes("D:\\Moved\\HEAD_EDIT_3.DNA")))
    zst = zstd_compress(blend_bytes("'C:/p/head_edit_4.dna'"))
    if zst is not None:
        write(folder / "New.blend", zst)
    write(folder / "versions" / "Hero_v2.blend", blend_bytes("//../face_edit_7.dna"))
    write(folder / "notes.txt", b"head_edit_6.dna")

    result = D.scan(folder)
    check("every DNA file of the folder is listed, not a .txt", sorted(f.name for f in result.files) == sorted(sizes))
    check("each with its size", all(f.size == sizes[f.name] for f in result.files))
    check("the original is not a working copy, and is left alone", status(result, "head.dna") == D.NOT_COPY
          and "not a working copy" in by_name(result, "head.dna").detail())
    check("an absolute Windows path: in use, by which file", status(result, "head_edit.dna") == D.IN_USE
          and by_name(result, "head_edit.dna").users == ["Hero.blend"], by_name(result, "head_edit.dna").detail())
    check("a relative path (//) counts", status(result, "body_edit.dna") == D.IN_USE)
    check("only a backup names it: kept, and said so", status(result, "head_edit_2.dna") == D.BACKUPS
          and by_name(result, "head_edit_2.dna").backups == ["Hero.blend1"]
          and by_name(result, "head_edit_2.dna").detail() == "only by the backup Hero.blend1",
          by_name(result, "head_edit_2.dna").detail())
    check("gzip .blend, another folder, another case: in use (the safe way round)",
          status(result, "head_edit_3.dna") == D.IN_USE and by_name(result, "head_edit_3.dna").users == ["Old.blend"])
    if zst is not None:
        check("zstd .blend (Blender 3.0+ Compress), a quoted name: in use",
              status(result, "head_edit_4.dna") == D.IN_USE
              and by_name(result, "head_edit_4.dna").users == ["New.blend"])
    else:
        print("[SKIP] zstd .blend: neither compression.zstd nor zstandard in this Python")
        check("without zstd: head_edit_4 not used", status(result, "head_edit_4.dna") == D.UNUSED_STATUS)
    check("a longer name, or one without a separator before it, doesn't count",
          status(result, "head_edit_5.dna") == D.UNUSED_STATUS, by_name(result, "head_edit_5.dna").detail())
    check("not used: said as not used by the files scanned",
          by_name(result, "head_edit_5.dna").detail() == "not used by the files scanned")
    check("a file that isn't a .blend file doesn't count", status(result, "head_edit_6.dna") == D.UNUSED_STATUS)
    check("a .blend file in a sub-folder counts, by its path", status(result, "Face_edit_7.dna") == D.IN_USE
          and by_name(result, "Face_edit_7.dna").users == ["versions/Hero_v2.blend"])
    no_sub = D.scan(folder, subfolders=False)
    check("without sub-folders, it doesn't", status(no_sub, "Face_edit_7.dna") == D.UNUSED_STATUS
          and "versions/Hero_v2.blend" not in no_sub.blends)
    check("every .blend file read is listed", sorted(result.blends) == sorted(
        ["Hero.blend", "Hero.blend1", "Old.blend", "versions/Hero_v2.blend"] + (["New.blend"] if zst else [])))
    check("nothing unreadable, nothing refused", not result.unreadable and result.refusal() == "", result.refusal())
    check("summary: counts and the size not used", result.summary().startswith(
        f"9 DNA files, ") and "1 only by backups" in result.summary() and "1 is not a working copy" in result.summary(),
        result.summary())

    # --- what this Blender session holds (the blender layer fills it)
    D.hold(result, {D.key(folder / "head_edit_6.dna"): "the open file"})
    check("held by the open file: in use", status(result, "head_edit_6.dna") == D.IN_USE
          and by_name(result, "head_edit_6.dna").detail() == "in use by the open file")
    D.hold(result, {D.key(folder / "head_edit.dna"): "undo steps of this session"})
    check("held and used by a file: both said", by_name(result, "head_edit.dna").detail()
          == "in use by undo steps of this session; also by Hero.blend")
    check("hold again replaces what was held", status(result, "head_edit_6.dna") == D.UNUSED_STATUS)

    # --- a name across a chunk boundary, at every offset
    names = [b"head_edit_5.dna"]
    found_all = True
    for pad in range(0, 40):
        p = write(root / "chunks.blend", b"BLENDER-v405" + b"\x01" * pad + b"\x00/head_edit_5.dna\x00" + b"\x01" * 50)
        found_all &= D.names_in(p, names, chunk=16) == {b"head_edit_5.dna"}
        p = write(root / "chunks.blend", b"BLENDER-v405" + b"\x01" * pad + b"\x00/head_edit_5.dnaX" + b"\x01" * 50)
        found_all &= D.names_in(p, names, chunk=16) == set()
    check("a name split across chunks is found; a longer one split there is not", found_all)
    big = write(root / "big.blend", gzip.compress(
        b"BLENDER-v405" + b"\x01" * (9 << 20) + b"\x00C:/a/head_edit_5.dna\x00", compresslevel=1))
    reads = []
    check("found after 9 MB of a compressed file, read a chunk at a time",
          D.names_in(big, names, on_read=reads.append) == {b"head_edit_5.dna"} and len(reads) >= 3
          and reads == sorted(reads), len(reads))

    # --- letters beyond ASCII: Windows takes É and é for one file name, so a .blend with either uses it
    other = root / "other_letters"
    for name in ("\u00c9mile_edit.dna", "\u0410\u043d\u043d\u0430_edit.dna", "\u0130pek_edit.dna", "Zo\u00eb_edit.dna"):
        write(other / name, b"DNA" + name.encode("utf-8"))
    write(other / "Scene.blend", blend_bytes("C:/p/\u00e9mile_edit.dna", "//\u0430\u041d\u041d\u0410_EDIT.dna",
                                             "D:/x/\u0130pek_edit.dna"))
    res = D.scan(other)
    check("names with letters beyond ASCII, in another case or the same, are in use", all(
        status(res, n) == D.IN_USE for n in ("\u00c9mile_edit.dna", "\u0410\u043d\u043d\u0430_edit.dna",
                                             "\u0130pek_edit.dna")), ascii({f.name: f.status for f in res.files}))
    check("one no .blend file names is still unused", status(res, "Zo\u00eb_edit.dna") == D.UNUSED_STATUS)

    capitals = ("head_edit.dna", "Zo\u00e9_edit.dna", "\u00c9lo\u00efse_edit.dna", "\u00c7A_edit_2.dna", "\u00dcmit_edit.dna",
                "\u041c\u0410\u0428\u0410_edit.dna")
    for used in (True, False):
        there = root / f"capitals_{used}"
        for name in capitals:
            write(there / name, b"DNA" + name.encode("utf-8"))
        write(there / "Scene.blend", blend_bytes(*(f"C:/p/{n}" for n in capitals) if used else ("nothing",)))
        res = D.scan(there)
        moved = {m[0] for m in D.move_unused(res).moved}
        check(f"capitals beyond A-Z, {'in a .blend: in use, not moved' if used else 'in no .blend: not used, moved'}",
              all(status(res, n) == (D.IN_USE if used else D.UNUSED_STATUS) and (there / n).exists() == used
                  for n in capitals) and moved == (set() if used else set(capitals)), ascii(moved))

    # --- the scan a step at a time
    sc = D.Scanner(folder)
    steps, fractions = 0, []
    while not sc.step(budget=0.0):
        steps += 1
        fractions.append(sc.progress()[0])
    check("step by step: it gives back control, and the progress only grows, to the end",
          steps >= 3 and fractions == sorted(fractions) and sc.progress()[0] == 1.0, f"{steps} steps")
    check("step by step gives the same scan", {f.name: f.status for f in sc.result.files}
          == {f.name: f.status for f in D.scan(folder).files})
    sc = D.Scanner(folder)
    sc.step(budget=0.0)
    sc.cancel()
    sc.step()
    check("cancelled: nothing moves", sc.result.cancelled and "cancelled" in sc.result.refusal())
    try:
        D.move_unused(sc.result)
        check("cancelled scan: move refused", False)
    except ValueError as exc:
        check("cancelled scan: move refused", "Scan again" in str(exc), exc)

    # --- a .blend file that can't be read: nothing counts as unused
    for label, data in (("not a .blend file", b"hello world, not a blend"),
                        ("a damaged gzip file", b"\x1f\x8b\x08\x00" + b"\x13" * 100),
                        ("a damaged zstd file", D.ZSTD_MAGIC + b"\x13" * 100)):
        write(folder / "Broken.blend", data)
        broken = D.scan(folder)
        why = dict(broken.unreadable).get("Broken.blend", "")
        check(f"{label}: named as unreadable, with why", bool(why) and "Broken.blend" in broken.refusal()
              and "Broken.blend couldn't be read" in broken.summary(), why)
        try:
            D.move_unused(broken)
            check(f"{label}: Move Unused refused", False)
        except ValueError as exc:
            check(f"{label}: Move Unused refused, nothing moved", "nothing is moved" in str(exc)
                  and not (folder / D.UNUSED).exists(), exc)
    (folder / "Broken.blend").unlink()

    # --- no .blend file at all
    lonely = root / "lonely"
    write(lonely / "x_edit.dna", b"1234")
    alone = D.scan(lonely)
    check("no .blend file: the copy is unused, but Move Unused is refused", status(alone, "x_edit.dna")
          == D.UNUSED_STATUS and "No .blend file" in alone.refusal(), alone.refusal())

    # --- moving
    result = D.scan(folder)
    unused = sorted(f.name for f in result.unused())
    expected = ["head_edit_5.dna", "head_edit_6.dna"] + ([] if zst else ["head_edit_4.dna"])
    check("unused: the working copies no file names", unused == sorted(expected), unused)
    time.sleep(0.05)
    (folder / "Hero.blend").write_bytes((folder / "Hero.blend").read_bytes())       # saved again since the scan
    os.utime(folder / "Hero.blend", ns=(time.time_ns(), time.time_ns() + 10 ** 9))
    try:
        D.move_unused(result)
        check("a .blend file saved since the scan: refused", False)
    except ValueError as exc:
        check("a .blend file saved since the scan: refused, nothing moved", "Hero.blend has been saved" in str(exc)
              and not (folder / D.UNUSED).exists(), exc)
    write(folder / "Third.blend", blend_bytes("nothing"))
    result = D.scan(folder)
    (folder / "Third.blend").unlink()
    try:
        D.move_unused(result)
        check("a .blend file gone since the scan: refused", False)
    except ValueError as exc:
        check("a .blend file gone since the scan: refused", "Third.blend has been moved or deleted" in str(exc), exc)
    result = D.scan(folder)
    write(folder / "Fourth.blend", blend_bytes("C:/x/head_edit_5.dna"))
    try:
        D.move_unused(result)
        check("a .blend file new since the scan: refused", False)
    except ValueError as exc:
        check("a .blend file new since the scan: refused", "Fourth.blend has been added" in str(exc), exc)
    (folder / "Fourth.blend").unlink()

    result = D.scan(folder)
    write(folder / D.UNUSED / "head_edit_5.dna", b"an earlier one")             # moved there before
    (folder / "head_edit_6.dna").write_bytes(b"changed since the scan")
    before = {p.name: p.read_bytes() for p in folder.glob("*.dna")}
    done = D.move_unused(result, held={})
    target = folder / D.UNUSED
    check("an unused copy is moved; one of that name already there isn't written over",
          ("head_edit_5.dna", "head_edit_5 (2).dna", sizes["head_edit_5.dna"]) in done.moved
          and (target / "head_edit_5.dna").read_bytes() == b"an earlier one"
          and (target / "head_edit_5 (2).dna").read_bytes() == before["head_edit_5.dna"]
          and not (folder / "head_edit_5.dna").exists(), done.moved)
    check("a copy changed since the scan is left, with why", ("head_edit_6.dna", "it has changed since the scan")
          in done.left and (folder / "head_edit_6.dna").exists(), done.left)
    check("the space freed is the size of what moved", done.freed == sum(s for _, _, s in done.moved)
          and done.freed >= sizes["head_edit_5.dna"])
    check("nothing in use, only by backups or not a copy moves", all((folder / n).exists() for n in (
        "head.dna", "head_edit.dna", "head_edit_2.dna", "head_edit_3.dna", "body_edit.dna", "Face_edit_7.dna")))
    check("the .blend files are untouched", all((folder / n).exists() for n in ("Hero.blend", "Hero.blend1")))
    result = D.scan(folder)
    check("Unused DNA isn't scanned again, nor are its files listed", "head_edit_5.dna" not in
          [f.name for f in result.files] and not any(r.startswith(D.UNUSED) for r in result.blends))
    held = {D.key(folder / "head_edit_6.dna"): "the open file"}
    done = D.move_unused(result, held=held)
    check("one the open file names by the time of the move is left, with why",
          done.left == [("head_edit_6.dna", "in use by the open file")] and (folder / "head_edit_6.dna").exists(),
          done.left)
    done = D.move_unused(D.scan(folder))
    check("then moved once nothing holds it", [m[0] for m in done.moved] == ["head_edit_6.dna"]
          and (target / "head_edit_6.dna").exists())
    check("nothing left to move: nothing moved", D.move_unused(D.scan(folder)).moved == [])
finally:
    shutil.rmtree(root, ignore_errors=True)

print(f"{sum(results)} passed, {len(results) - sum(results)} failed")
sys.exit(0 if all(results) else 1)
