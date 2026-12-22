"""Tests of the Checks workflow's own scripts: tests/ci_static_checks.py and tests/ci_run_suite.py.

    python tests/ci_checks_test.py

Needs git and no Epic data. Builds small repositories in a temporary folder and checks that:
- an import of bpy, of Blender's other modules (bmesh, mathutils, ...) or of the add-on's Blender layer in
  core/ or dna/ fails the static check, wherever the
  statement is, and a docstring or comment that mentions bpy doesn't;
- a tracked .dna / .uasset / .ma / .mb file, in any case, fails it;
- a page or an add-on text that says body animation doesn't go to Unreal fails it, also over two lines;
- a suite that exits 0 after a failed check, exits non-zero after a pass, prints no pass at all, or prints a
  traceback fails the suite runner, and a clean run passes.
"""

import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ci_run_suite  # noqa: E402
import ci_static_checks  # noqa: E402

FAILS = 0
F = "[" + "FAIL]"           # spelled out so this file's own output never contains the marker it tests for


def check(label, cond, detail=""):
    global FAILS
    print(f"[PASS] {label}" if cond else f"{F} {label} - {detail}")
    FAILS += 0 if cond else 1


TMP = tempfile.TemporaryDirectory(prefix="mfb_ci_")     # every fixture repository, removed at exit


def repo(files: dict) -> Path:
    root = Path(tempfile.mkdtemp(dir=TMP.name))
    for rel, text in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(text, bytes):
            p.write_bytes(text)
        else:
            p.write_text(text, encoding="utf-8")
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    subprocess.run(["git", "-C", str(root), "-c", "core.autocrlf=false", "add", "-A"], check=True)
    return root


CLEAN = {
    "addon/mfb/__init__.py": "import bpy\n",
    "addon/mfb/blender/rig.py": "import bpy\n",
    "addon/mfb/core/maths.py": '"""Runs without bpy: never `import bpy` here."""\n# from bpy import types\n'
                               "import numpy as np\nfrom . import space\nfrom ..dna import reader\n",
    "addon/mfb/core/space.py": "X = 1\n",
    "addon/mfb/dna/reader.py": "import struct\n",
}

# --- the import check
root = repo(CLEAN)
check("a docstring and a comment that mention bpy pass", ci_static_checks.pure_violations(root) == [],
      ci_static_checks.pure_violations(root))
for label, line in (("import bpy", "import bpy\n"),
                    ("from bpy import ...", "from bpy import types\n"),
                    ("import bpy.utils", "import bpy.utils\n"),
                    ("an import inside a function", "def f():\n    import bpy\n"),
                    ("an import in a try", "try:\n    import bpy\nexcept ImportError:\n    bpy = None\n"),
                    ("an import under if TYPE_CHECKING",
                     "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    from bpy import types\n"),
                    ("an import under a renamed guard", "TC = True\nif TC:\n    import bpy\n"),
                    ("from ..blender import rig", "from ..blender import rig\n"),
                    ("from .. import blender", "from .. import blender\n"),
                    ("from mfb.groom import export", "from mfb.groom import export\n"),
                    ("import bmesh", "import bmesh\n"),
                    ("from mathutils import Vector", "from mathutils import Vector\n"),
                    ("from mathutils.kdtree import KDTree", "from mathutils.kdtree import KDTree\n"),
                    ("from bpy_extras import io_utils", "from bpy_extras import io_utils\n"),
                    ("import gpu", "import gpu\n")):
    for where in ("addon/mfb/core/maths.py", "addon/mfb/dna/reader.py"):
        root = repo({**CLEAN, where: CLEAN[where] + line})
        found = ci_static_checks.pure_violations(root)
        check(f"{label} in {where.split('/')[2]}/ fails the check", len(found) == 1 and where in found[0], found)
root = repo({**CLEAN, "addon/mfb/core/sub/deep.py": "from ...blender import rig\n"})
found = ci_static_checks.pure_violations(root)
check("from ...blender in a sub-package fails the check", len(found) == 1, found)
root = repo({**CLEAN, "addon/mfb/core/bom.py": b"\xef\xbb\xbf" + b'"""Mentions bpy only."""\nX = 1\n'})
check("a file saved with a byte-order mark is read", ci_static_checks.pure_violations(root) == [],
      ci_static_checks.pure_violations(root))
root = repo({**CLEAN, "addon/mfb/core/other.py": "import bpy_extras_not\nimport bpyx\nimport bmeshtools\nimport gpustat\nfrom mfb.blenderish import x\n"})
check("a module whose name only starts like a Blender module or mfb.blender passes", ci_static_checks.pure_violations(root) == [],
      ci_static_checks.pure_violations(root))
root = repo({**CLEAN, "addon/mfb/core/other.py": "from .. import dna\nfrom ..dna import writer\n"})
check("an import of mfb.dna from core passes", ci_static_checks.pure_violations(root) == [],
      ci_static_checks.pure_violations(root))

# --- body animation goes to Unreal: nothing may say it doesn't
for name, text, line in (("docs/a.md", "# A\n\n- **Body animation doesn't\n  reach Unreal yet.** More.\n", 3),
                         ("README.md", "[Export](docs/a.md) goes without the body's animation.\n", 1),
                         ("addon/mfb/blender/panel.py",
                          'A = 1\nB = ("Body animation isn\'t "\n     "sent to Unreal yet")\n', 2)):
    found = ci_static_checks.stale_claims(repo({**CLEAN, name: text}))
    check(f"{name} saying body animation doesn't go to Unreal fails the check", len(found) == 1
          and found[0].startswith(f"{name}:{line}:"), found)
found = ci_static_checks.stale_claims(repo({**CLEAN, "docs/a.md": "Export writes body animation to Unreal. The export "
                                            "refuses Body Animation while the controls are on, and the board's knobs "
                                            "don't go to Unreal.\n"}))
check("a page that says it does, and when it is refused, passes", found == [], found)

# --- the Epic file check
root = repo(CLEAN)
check("no Epic file passes", ci_static_checks.epic_files(root) == [], ci_static_checks.epic_files(root))
for name in ("head.dna", "SKM_Face.DNA", "Content/Thing.uasset", "head_gui.ma", "rig.MB"):
    root = repo({**CLEAN, name: "x"})
    check(f"a tracked {name} fails the check", ci_static_checks.epic_files(root) == [name],
          ci_static_checks.epic_files(root))
root = repo({**CLEAN, "notes/dna.md": "x", "docs/manual.txt": "x"})
check("a name that only contains dna or ma passes", ci_static_checks.epic_files(root) == [],
      ci_static_checks.epic_files(root))

# the script itself: exit 1 and a failure line on a bad tree, exit 0 on a good one
bad = repo({**CLEAN, "addon/mfb/core/space.py": "import bpy\n", "x.dna": "x"})
r = subprocess.run([sys.executable, str(HERE / "ci_static_checks.py"), str(bad)], capture_output=True, text=True)
check("ci_static_checks.py exits 1 on a bad tree and names both problems",
      r.returncode == 1 and r.stdout.count(F) == 2 and "space.py:1: import bpy" in r.stdout and "x.dna" in r.stdout,
      r.stdout)
r = subprocess.run([sys.executable, str(HERE / "ci_static_checks.py"), str(repo(CLEAN))], capture_output=True,
                   text=True)
check("ci_static_checks.py exits 0 on a good tree", r.returncode == 0 and F not in r.stdout, r.stdout)

# --- the pass rule
P = b"[PASS] a\n"
for label, code, out, ok in (("exit 0 with passes only", 0, P + P, True),
                             ("exit 0 after a failed check (bind_core_test, blender_groom_test)", 0,
                              P + F.encode() + b" b\n", False),
                             ("a pass, then a non-zero exit", 0 + 1, P, False),
                             ("exit 0 and no pass at all", 0, b"nothing\n", False),
                             ("a traceback on stderr", 0, P + b"Traceback (most recent call last):\n", False)):
    why = ci_run_suite.verdict(code, out)
    check(f"{label}: {'passes' if ok else 'fails'}", (why == "") == ok, why)

# the runner end to end: stdout and stderr both read, exit code passed on as pass/fail
def run(code: str):
    return subprocess.run([sys.executable, str(HERE / "ci_run_suite.py"), "--", sys.executable, "-c", code],
                          capture_output=True, text=True)


r = run(f"print('[PASS] a'); print('{F} b')")
check("ci_run_suite.py fails a suite that exits 0 after a failed check", r.returncode == 1, r.stdout[-200:])
r = run("import sys; print('[PASS] a'); sys.exit(3)")
check("ci_run_suite.py fails a suite that passes, then exits 3", r.returncode == 1 and "exit code 3" in r.stdout,
      r.stdout[-200:])
r = run(f"import sys; print('[PASS] a'); print('{F} b', file=sys.stderr)")
check("ci_run_suite.py reads stderr too", r.returncode == 1, r.stdout[-200:])
r = run("print('[PASS] a'); print('[PASS] b')")
check("ci_run_suite.py passes a clean suite", r.returncode == 0 and "(2 passed)" in r.stdout, r.stdout[-200:])

print(f"\n{'ALL PASS' if not FAILS else f'{FAILS} FAILED'}")
TMP.cleanup()
sys.exit(1 if FAILS else 0)
