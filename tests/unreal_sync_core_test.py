"""Plain Python test of Send to Unreal's two halves (#94), with a stand-in for Unreal (tests/fake_unreal.py):

    python tests/unreal_sync_core_test.py

- addon/mfb/core/unreal_link.py: messages, the folder and name rules, choosing the editor, the command it sends,
  and (where the system delivers multicast on 127.0.0.1) finding an editor and running commands on it;
- addon/mfb/ue/mfb_unreal_sync.py, the script the editor runs: a first send makes the skeletal mesh, its DNA
  and the face animation; a second updates the same assets; and every refusal changes nothing.
"""
import importlib.util
import json
import random
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "addon" / "mfb" / "core"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import fake_unreal as F  # noqa: E402
import unreal_link as L  # noqa: E402

SYNC = ROOT / "addon" / "mfb" / "ue" / "mfb_unreal_sync.py"
FACE = ROOT / "addon" / "mfb" / "ue" / "mfb_import_face_curves.py"
results = []
sys.stdout.reconfigure(errors="backslashreplace")


def check(label, cond, detail=""):
    results.append(bool(cond)); print(f"[{'PASS' if cond else 'FAIL'}] {label}{' - ' + str(detail) if detail else ''}")


tmp = Path(tempfile.mkdtemp(prefix="mfb_unreal_sync_"))

# ------------------------------------------------------------------ unreal_link: the pure parts
m = L.parse(L.message("pong", "a", "b", {"project_name": "P"}))
check("a message reads back", m and m["type"] == "pong" and m["dest"] == "b" and m["data"]["project_name"] == "P")
check("other packets and other protocol versions are ignored",
      L.parse(b"\xff\xfe") is None and L.parse(b"[1]") is None and L.parse(b'{"version": 2, "magic": "ue_py", '
                                                                            b'"type": "pong", "source": "a"}') is None)
check("a message is for a node when sent to it or to everyone, and not by it",
      L.for_me({"source": "x", "dest": "me"}, "me") and L.for_me({"source": "x"}, "me")
      and not L.for_me({"source": "me"}, "me") and not L.for_me({"source": "x", "dest": "y"}, "me"))
good = ["/Game/MetaHumanForBlender/Ada", "/Game/Chars/Ada_2"]
bad = ["", "/Game", "/Game/", "Game/Ada", "/Engine/Ada", "/Game//Ada", "/Game/My Chars/Ada", "/Game/a.b/Ada",
       "/Game/Ada\n", "/Game/" + "a" * 200]
check("content folders under /Game/ pass", all(L.folder_problem(f) == "" for f in good),
      [L.folder_problem(f) for f in good if L.folder_problem(f)])
check("folders Unreal can't use are refused, each with a reason", all(L.folder_problem(f) for f in bad),
      [f for f in bad if not L.folder_problem(f)])
check("asset names: letters, digits and _ pass; spaces, dots and / don't",
      L.asset_name_problem("Ada_2") == "" and all(L.asset_name_problem(n) for n in ("", "A da", "A.b", "A/b")))
check("the characters refused are named, a space as 'space'", L.folder_problem("/Game/A b.c").endswith(": space ."),
      L.folder_problem("/Game/A b.c"))

E = L.Editor
eds = [E("1", project_name="MetaHumans", engine_version="5.7.1-123+++UE5"), E("2", project_name="Game"),
       E("3", project_name="")]
check("the editor with the project named is chosen, case ignored", L.choose(eds, "metahumans").node_id == "1")
check("an editor's label names its project and Unreal version", eds[0].label() == "MetaHumans (Unreal 5.7.1)",
      eds[0].label())
for label, args, words in (
        ("no editor: says how to turn Remote Execution on", ([], ""), "Enable Remote Execution"),
        ("an editor with no project doesn't count", ([E("3")], ""), "No Unreal Editor answered"),
        ("the project isn't open: names those that are", (eds, "Other"), "open: Game, MetaHumans"),
        ("several open and none named: asks for the project", (eds, ""), "Unreal Project"),
        ("two editors with the same project: refused", ([E("1", project_name="A"), E("2", project_name="a")], "A"),
         "close all but one")):
    try:
        L.choose(*args)
        check(label, False, "no error")
    except L.LinkError as exc:
        check(label, words in str(exc), str(exc))
check("the only editor with a project is chosen when none is named", L.choose(eds[1:], "").node_id == "2")

# the command runs a script's function with the arguments as they were (quotes, backslashes, characters
# outside the BMP)
probe = tmp / "it's odd ünï 😀" / "probe.py"     # a quote, letters outside ASCII, an emoji
probe.parent.mkdir(parents=True)
probe.write_text("GOT = []\ndef sync(*a):\n    GOT.append(a)\n", encoding="utf-8")
arg = str(tmp / 'a\\b "c" \'d\' 😀\n.json')
cmd = L.run_script_command(str(probe), "sync", arg, 3, {"k": ["v"]})
ns = {}
exec(compile(cmd, "<cmd>", "exec"), ns)
check("the command calls the function with the same values", sys.modules["mfb_unreal_sync"].GOT == [(arg, 3, {"k": ["v"]})],
      sys.modules["mfb_unreal_sync"].GOT)
del sys.modules["mfb_unreal_sync"]
check("the command is plain ASCII", cmd.isascii())
check("Unreal's own defaults: this computer only", L.BIND == "127.0.0.1" and L.TTL == 0
      and L.GROUP == ("239.0.0.1", 6766))

# ------------------------------------------------------------------ the script Unreal runs
project = F.Project("FakeProject", str(tmp / "proj"))
unreal = F.install(project)
spec = importlib.util.spec_from_file_location("mfb_unreal_sync", SYNC)
S = importlib.util.module_from_spec(spec); spec.loader.exec_module(S)

src = tmp / "send"
src.mkdir()
(src / "Ada.fbx").write_bytes(b"fbx")
(src / "Ada_head.dna").write_bytes(b"dna")
(src / "Ada_body.dna").write_bytes(b"dna")
(src / FACE.name).write_bytes(FACE.read_bytes())


def curves_file(n_frames, names=("CTRL_expressions_jawOpen", "CTRL_expressions_browRaiseInL"), fps=24.0):
    times = [i / fps for i in range(n_frames)]
    data = {"format": "mfb_face_curves", "version": 1, "fps": fps, "times": times,
            "curves": {n: [i / max(n_frames - 1, 1) for i in range(n_frames)] for n in names}}
    p = src / f"Ada_face_curves_{n_frames}_{len(names)}.json"     # one file per content
    p.write_text(json.dumps(data), encoding="utf-8")
    return str(p)


def manifest(**over):
    data = {"format": S.FORMAT, "version": 1, "name": "Ada", "folder": "/Game/MfB/Ada", "fbx": str(src / "Ada.fbx"),
            "head_dna": str(src / "Ada_head.dna"), "body_dna": str(src / "Ada_body.dna"),
            "face_curves": curves_file(48), "face_script": str(src / FACE.name), "result": str(src / "result.json")}
    data.update(over)
    p = src / "send.json"
    p.write_text(json.dumps(data), encoding="utf-8")
    return str(p)


def snapshot():
    """What the project holds, to compare before and after a refused send."""
    out = {}
    for path, a in project.assets.items():
        state = [type(a).__name__]
        if isinstance(a, F.SkeletalMesh):
            state += [a.imports, a.dna is not None]
        if isinstance(a, F.AnimSequence):
            state += [sorted(a.curves), a.frames, a.saves]
        out[path] = state
    return out, sorted(project.dirty), len(project.fbx_imports), len(project.saved_dirs)


r = S.sync(manifest())
mesh, anim = project.asset("/Game/MfB/Ada/Ada"), project.asset("/Game/MfB/Ada/Ada_FaceAnim")
check("a first send succeeds and writes its result file", r["ok"] and json.loads((src / "result.json").read_text())
      == r, r.get("error") or r.get("traceback"))
check("the FBX is imported as the skeletal mesh <folder>/<name>, replacing", project.fbx_imports ==
      [(str(src / "Ada.fbx"), "/Game/MfB/Ada", "Ada")] and isinstance(mesh, F.SkeletalMesh), project.fbx_imports)
check("the head DNA goes on the mesh, not the body DNA, and that is no warning",
      project.dna == [("Ada_head.dna", "/Game/MfB/Ada/Ada")] and r["warnings"] == [], r["warnings"])
check("the face animation is made on the mesh's skeleton, with the curves, 2 s long at 30 fps",
      isinstance(anim, F.AnimSequence) and anim.skeleton is mesh.skeleton and sorted(anim.curves) ==
      ["CTRL_expressions_browRaiseInL", "CTRL_expressions_jawOpen"] and anim.frames == 59 and anim.saves == 1,
      f"{anim and anim.frames} frames")
check("the folder is saved, so nothing is left unsaved", project.saved_dirs == ["/Game/MfB/Ada"]
      and not project.dirty, sorted(project.dirty))
check("the result lists what was sent: the mesh as new, the DNA and the animation",
      len(r["sent"]) == 3 and "new" in r["sent"][0] and "Ada_head.dna" in r["sent"][1] and "2 face curves" in r["sent"][2],
      r["sent"])
check("what happened is in Unreal's Output Log", any(t == "Info" and "Send to Unreal" in m for t, m in project.log))

# --- sending again updates the same assets
project.edited = {"/Game/MfB/Ada/Ada", "/Game/Other/Thing"}
assets_before = set(project.assets)
r = S.sync(manifest(face_curves=curves_file(12, names=("CTRL_expressions_jawOpen",)), body_dna=None))
check("a second send succeeds", r["ok"], r.get("error"))
check("... updates the same assets: no new ones", set(project.assets) == assets_before
      and project.asset("/Game/MfB/Ada/Ada") is mesh and mesh.imports == 2 and project.asset(
          "/Game/MfB/Ada/Ada_FaceAnim") is anim, sorted(set(project.assets) - assets_before))
check("... the DNA is put back on the reimported mesh", mesh.dna is not None and len(project.dna) == 2)
check("... the animation now fits the new curves (0.5 s), and the face curves it no longer has are gone",
      sorted(anim.curves) == ["CTRL_expressions_jawOpen"] and anim.frames == 14 and anim.saves == 2,
      f"{sorted(anim.curves)}, {anim.frames} frames")
check("... the mesh open in an editor is closed first, and others are left open",
      project.closed == ["/Game/MfB/Ada/Ada"] and "/Game/Other/Thing" in project.edited
      and any("Closed Ada" in w for w in r["warnings"]), r["warnings"])
check("... the result says the mesh was updated", "updated" in r["sent"][0], r["sent"])
anim.curves["MyOwnCurve"] = [(0.0, 1.0)]
r = S.sync(manifest(fbx=None, head_dna=None, body_dna=None))
check("only face animation: the mesh isn't touched, and curves that aren't face curves are kept",
      r["ok"] and mesh.imports == 2 and "MyOwnCurve" in anim.curves and len(project.fbx_imports) == 2,
      r.get("error"))

r = S.sync(manifest(name="Body", folder="/Game/MfB/Body", head_dna=None, face_curves=None))
check("a character without a head gets the body DNA", r["ok"] and project.dna[-1] == ("Ada_body.dna",
      "/Game/MfB/Body/Body"), project.dna[-1:])

# --- a newer Unreal holds the DNA in another class; one without RigLogic doesn't hold it
for newer in (False, True):
    project.dna_class = F.DNAAssetUserData if newer else F.DNAAsset
    if newer:
        unreal.DNAAssetUserData = F.DNAAssetUserData
    r = S.sync(manifest(face_curves=None))
    check(f"the DNA is found on the mesh as Unreal {'5.9' if newer else '5.7'} holds it: sent, no warning",
          r["ok"] and not r["warnings"] and any("Ada_head.dna on Ada" in s for s in r["sent"]), r["warnings"])
    project.keep_dna = False
    r = S.sync(manifest(face_curves=None))
    check("... and when Unreal didn't keep it, that is a warning", r["ok"] and any(
        "didn't keep Ada_head.dna" in w for w in r["warnings"]) and not any(".dna" in s for s in r["sent"]), r)
    project.keep_dna = True
project.dna_class = F.DNAAsset
del unreal.DNAAssetUserData

# --- refusals change nothing
before = snapshot()
project.dirty = {"/Game/MfB/Ada/Ada_FaceAnim"}
before = snapshot()
r = S.sync(manifest())
check("an asset with unsaved changes in the folder: refused, nothing changed", not r["ok"]
      and "Ada_FaceAnim" in r["error"] and "unsaved" in r["error"] and "Nothing was changed" in r["error"]
      and snapshot() == before, r["error"])
project.dirty = {"/Game/MfB/Ada2/X", "/Game/Other/Y"}
r = S.sync(manifest())
check("unsaved assets elsewhere (even a folder that starts the same) don't stop it", r["ok"], r.get("error"))
project.dirty = set()
for label, over, words in (
        ("a missing file", {"fbx": str(src / "gone.fbx")}, "missing"),
        ("a folder outside /Game/", {"folder": "/Engine/Ada"}, "/Game/"),
        ("a name Unreal can't use", {"name": "A da"}, "can't name"),
        ("a newer manifest", {"version": 2}, "newer"),
        ("face curves it can't use", {"face_curves": str(src / "Ada.fbx")}, "face curves can't be used"),
        ("face curves without the face script", {"face_script": None}, "mfb_import_face_curves.py")):
    before = snapshot()
    r = S.sync(manifest(**over))
    check(f"refused, nothing changed: {label}", not r["ok"] and words in r["error"] and snapshot() == before,
          r["error"])
project.assets["/Game/MfB/Bo/Bo"] = F.Other(project, "/Game/MfB/Bo/Bo")
before = snapshot()
r = S.sync(manifest(name="Bo", folder="/Game/MfB/Bo"))
check("refused, nothing changed: the mesh's path holds another kind of asset", not r["ok"]
      and "not a skeletal mesh" in r["error"] and snapshot() == before, r["error"])
before = snapshot()
r = S.sync(manifest(name="Cy", folder="/Game/MfB/Cy", fbx=None))
check("refused, nothing changed: DNA and curves with no mesh yet", not r["ok"] and "send the Character FBX too"
      in r["error"] and snapshot() == before, r["error"])
project.make_mesh = False
r = S.sync(manifest(name="Dee", folder="/Game/MfB/Dee"))
check("an import that makes no skeletal mesh: an error that says so", not r["ok"] and "without making a skeletal "
      "mesh" in r["error"], r["error"])
project.make_mesh = True
(src / "send.json").write_text("{", encoding="utf-8")
r = S.sync(str(src / "send.json"))
check("a manifest that isn't JSON: refused", not r["ok"] and "Can't read" in r["error"], r["error"])
check("its FORMAT and VERSION are what Blender writes",
      S.FORMAT == "mfb_unreal_sync" and S.VERSION == 1 and 'MANIFEST_FORMAT = "mfb_unreal_sync"' in
      (ROOT / "addon/mfb/blender/unreal_sync.py").read_text(encoding="utf-8"))

# ------------------------------------------------------------------ the connection, with a stand-in editor
group = ("239.0.0.1", random.randint(20000, 40000))       # not Unreal's port: an open Unreal isn't disturbed
if not F.multicast_works(group):
    print("[SKIP] this system doesn't deliver multicast on 127.0.0.1: the connection tests didn't run")
else:
    link = {"group": group}
    check("with no editor open, none is found", L.discover(0.5, **link) == [])
    proj = F.Project("Proj Ü", str(tmp / "proj"))
    with F.FakeEditor(proj, group, unreal_module=F.make_module(proj)) as ed, \
            F.FakeEditor(F.Project("Other"), group, answer_pings=False):
        found = L.discover(0.6, **link)
        check("the editor that answers is found, with its project and root", len(found) == 1
              and found[0].node_id == ed.node_id and found[0].project_name == "Proj Ü"
              and found[0].project_root == proj.root, found)
        with L.Connection(found[0], **link) as c:
            r1 = c.run("print('hello')\nimport unreal\nunreal.log_warning('careful')")
            r2 = c.run("1 + 2", exec_mode=L.EVAL_STATEMENT)
            r3 = c.run("raise ValueError('no')")
            big = "x" * 300000
            r4 = c.run(f"print({big!r})")
        check("a command runs and its output comes back", r1["success"] and [o["output"] for o in r1["output"]]
              == ["hello", "careful"], r1)
        check("several commands on one connection", r2["result"] == "3" and ed.connections == 1, r2)
        check("a command that raises comes back as failed, its error in the output",
              not r3["success"] and L.errors(r3) and "ValueError" in L.errors(r3)[0])
        check("a large answer (300 kB) arrives whole", r4["output"][0]["output"] == big)
        script = tmp / "mfb_unreal_sync.py"
        script.write_bytes(SYNC.read_bytes())
        proj_mod = ed.unreal_module
        man = manifest(folder="/Game/Remote/Ada", result=str(src / "remote_result.json"))
        with L.Connection(found[0], **link) as c:
            res = c.run(L.run_script_command(str(script), "sync", man))
        got = json.loads((src / "remote_result.json").read_text(encoding="utf-8"))
        check("the sync script runs in the editor through the connection", res["success"] and got["ok"]
              and "/Game/Remote/Ada/Ada" in proj.assets, got.get("error") or res)
        stopped = []
        c = L.Connection(found[0], cancelled=lambda: True, **link)
        try:
            c.open()
        except L.LinkError as exc:
            stopped.append(str(exc))
        finally:
            c.close()
        check("cancelling stops the wait", stopped == ["Stopped"], stopped)
    with F.FakeEditor(F.Project("Mute"), group, connect_back=False):
        e = L.discover(0.6, **link)
        t0 = time.monotonic()
        try:
            with L.Connection(e[0], accept_timeout=1.0, **link):
                pass
            msg = ""
        except L.LinkError as exc:
            msg = str(exc)
        check("an editor that never connects back: an error after the time-out, not a hang",
              "didn't connect back" in msg and time.monotonic() - t0 < 5, msg)

print(f"\n{sum(results)}/{len(results)} passed")
sys.exit(0 if all(results) else 1)
