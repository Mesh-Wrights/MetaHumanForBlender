"""Static checks run by the Checks workflow (.github/workflows/checks.yml) on every pull request.

    python tests/ci_static_checks.py [<repository root>]

1. dna/ and core/ import no bpy: no `import bpy` or `from bpy ...` statement (bpy or a submodule), no import of
   Blender's other built-in modules (bmesh, mathutils, bpy_extras, gpu, ...: see BLENDER), and no import
   of the add-on's Blender layer (`mfb.blender`, `mfb.groom`), which imports bpy in turn. The check reads the import
   statements (AST), so a docstring or a comment that mentions bpy is fine. Every statement counts, wherever it is:
   in a function, a `try`, or under any `if`.
2. No tracked file is an Epic file that must never be committed: .dna, .uasset, .ma or .mb (any case).
3. No page (README.md, docs/, the add-on's guide) and no text in the add-on's code says that body animation doesn't
   go to Unreal: Export to Unreal's Body Animation sends it. Line breaks, bold and links don't hide the words.

Prints a [PASS] or [FAIL] line per check and exits 1 if any fails. Needs git for check 2.
"""

import ast
import re
import subprocess
import sys
from pathlib import Path

PURE = ("addon/mfb/core", "addon/mfb/dna")      # must run in plain Python (CLAUDE.md)
ADDON = "addon"                                  # mfb's parent: module names are its paths below here
# Modules that exist only inside Blender. mathutils is also on PyPI, but inside the add-on it means Blender's.
BLENDER = ("bpy", "bpy_extras", "bpy_types", "_bpy", "bmesh", "mathutils", "gpu", "gpu_extras", "bl_math", "blf",
           "bgl", "aud", "idprop", "imbuf", "freestyle", "addon_utils", "bl_ui", "bl_operators", "bl_keymap_utils")
BLENDER_LAYER = ("mfb.blender", "mfb.groom")
EPIC = (".dna", ".uasset", ".ma", ".mb")
PAGES = ("README.md", "docs/*.md", "addon/mfb/docs/*.md", "addon/mfb/**/*.py")
_NOT = r"(?:doesn't|does not|isn't|is not|don't|do not|can't|cannot|won't|never)"
NO_BODY_ANIMATION = re.compile(
    rf"body(?:'s)? animations?\b[^.:;,]{{0,40}}?\b{_NOT} (?:go|reach|get|be sent|sent|exported)\b[^.:;]{{0,40}}\bunreal"
    rf"|\b{_NOT} (?:send|write|export) (?:the |any )?body(?:'s)? animation"
    r"|\b(?:sends|writes|exports) no body animation|\bwithout (?:the )?body(?:'s)? animation"
    r"|\bnot exported to unreal yet", re.IGNORECASE)


def _within(name: str, prefixes) -> bool:
    return any(name == p or name.startswith(p + ".") for p in prefixes)


def _module(path: Path, root: Path) -> list[str]:
    """The dotted package a file sits in: addon/mfb/core/x.py -> ["mfb", "core"]."""
    return list(path.relative_to(root / ADDON).parent.parts)


def blender_imports(path: Path, root: Path) -> list[str]:
    """`file:line: statement` for each import of a Blender module or of the add-on's Blender layer."""
    tree = ast.parse(path.read_bytes(), filename=str(path))     # bytes: Python reads a BOM or coding line itself
    package = _module(path, root)
    found = []
    for node in ast.walk(tree):
        names = []
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            if node.level:                       # relative: from ..blender import rig, from .. import blender
                base = package[:len(package) - node.level + 1] if node.level <= len(package) else []
                mod = ".".join(base + ([node.module] if node.module else []))
            else:
                mod = node.module or ""
            names = [mod] + [f"{mod}.{a.name}" for a in node.names if a.name != "*"]
        bad = [n for n in names if _within(n, BLENDER) or _within(n, BLENDER_LAYER)]
        if bad:
            found.append(f"{path.relative_to(root).as_posix()}:{node.lineno}: {ast.unparse(node)}")
    return found


def pure_violations(root: Path) -> list[str]:
    out = []
    for folder in PURE:
        for path in sorted((root / folder).rglob("*.py")):
            out += blender_imports(path, root)
    return out


def epic_files(root: Path) -> list[str]:
    listed = subprocess.run(["git", "-C", str(root), "ls-files", "-z"], capture_output=True, check=True).stdout
    return [p for p in listed.decode("utf-8", "replace").split("\0") if p and p.lower().endswith(EPIC)]


def stale_claims(root: Path) -> list[str]:
    """`file:line: words` for each text that says body animation doesn't go to Unreal."""
    found = []
    for path in sorted({p for pattern in PAGES for p in root.glob(pattern)}):
        text = path.read_text(encoding="utf-8-sig").replace("\u2019", "'")

        def blank(m):
            """The same line breaks, so a match still tells its line."""
            return " " + "\n" * m.group().count("\n")
        if path.suffix == ".py":                       # a string continued on the next line
            text = re.sub(r"""(["'])[ \t]*\r?\n\s*[rf]*\1""", lambda m: "\n", text)
        else:
            text = re.sub(r"\]\([^)]*\)|[\[*]", lambda m: "\n" * m.group().count("\n"), text)
        text = re.sub(r"[ \t]*\n[ \t#>]*", blank, text)
        flat = re.sub(r"\s", " ", text)
        # squeeze runs of blanks, keeping where each character came from
        kept = [i for i, c in enumerate(flat) if c != " " or not i or flat[i - 1] != " "]
        for m in NO_BODY_ANIMATION.finditer("".join(flat[i] for i in kept)):
            line = text.count("\n", 0, kept[m.start()]) + 1
            found.append(f"{path.relative_to(root).as_posix()}:{line}: {m.group()}")
    return found


def main() -> int:
    root = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent).resolve()
    failed = 0
    for label, found in (("dna/ and core/ import nothing from Blender", pure_violations(root)),
                         ("no Epic file (.dna, .uasset, .ma, .mb) is tracked", epic_files(root)),
                         ("no page or text says body animation doesn't go to Unreal", stale_claims(root))):
        if found:
            failed += 1
            print(f"[FAIL] {label}:")
            for line in found:
                print(f"    {line}")
        else:
            print(f"[PASS] {label}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
