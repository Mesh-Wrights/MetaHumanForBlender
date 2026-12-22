"""Send to Unreal (#94) against a real Unreal Editor. Plain Python, run outside Unreal:

    python tests/ue_sync_live_test.py <project name> <folder with <name>.fbx, <name>_head.dna, <name>_face_curves.json>

Needs an Unreal Editor with the project open, the RigLogic plugin on, and Enable Remote Execution on (Project
Settings > Plugins > Python). Sends the files as Send to Unreal does (into <project>/Saved/MetaHumanForBlender/<name>/,
with a manifest, running addon/mfb/ue/mfb_unreal_sync.py in the editor) to /Game/MfBSyncTest/<name>, and checks in
the editor: the skeletal mesh with the DNA on it, the face animation and its curves; that sending again updates the
same assets; and that an asset with unsaved changes stops a send with nothing changed. Deletes /Game/MfBSyncTest after.
"""
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "addon" / "mfb" / "core"))
import unreal_link as L  # noqa: E402

UE = ROOT / "addon" / "mfb" / "ue"
results = []


def check(label, cond, detail=""):
    results.append(bool(cond)); print(f"[{'PASS' if cond else 'FAIL'}] {label}{' - ' + str(detail) if detail else ''}")


project, src = sys.argv[1], Path(sys.argv[2])
name = next(p.stem for p in src.glob("*.fbx"))
editor = L.choose(L.discover(2.0), project)
print(f"editor: {editor}")
staging = Path(editor.project_root).joinpath("Saved", "MetaHumanForBlender", name)
staging.mkdir(parents=True, exist_ok=True)
for f in src.iterdir():
    if f.is_file():
        shutil.copy(f, staging / f.name)
shutil.copy(UE / "mfb_unreal_sync.py", staging)
shutil.copy(UE / "mfb_import_face_curves.py", staging)
top = "/Game/MfBSyncTest"
folder = f"{top}/{name}"


def send(**over):
    files = {p.name for p in staging.iterdir()}
    man = {"format": "mfb_unreal_sync", "version": 1, "name": name, "folder": folder,
           "fbx": str(staging / f"{name}.fbx"),
           "head_dna": str(staging / f"{name}_head.dna") if f"{name}_head.dna" in files else None,
           "body_dna": None,
           "face_curves": str(staging / f"{name}_face_curves.json") if f"{name}_face_curves.json" in files else None,
           "face_script": str(staging / "mfb_import_face_curves.py"), "result": str(staging / "send_result.json")}
    man.update(over)
    (staging / "send.json").write_text(json.dumps(man), encoding="utf-8")
    (staging / "send_result.json").unlink(missing_ok=True)
    with L.Connection(editor) as c:
        answer = c.run(L.run_script_command(str(staging / "mfb_unreal_sync.py"), "sync", str(staging / "send.json")))
    if not (staging / "send_result.json").exists():
        return {"ok": False, "error": f"no result: {L.errors(answer) or answer}"}
    return json.loads((staging / "send_result.json").read_text(encoding="utf-8"))


def ask(expr):
    with L.Connection(editor) as c:
        r = c.run(expr, exec_mode=L.EVAL_STATEMENT)
    if not r["success"]:
        raise RuntimeError(f"{expr}: {r['result']}")
    return r["result"]


def state():
    """The assets in the folder, the mesh's DNA, and the animation's face curves."""
    return json.loads(ask(
        "__import__('json').dumps({'assets': sorted(str(p).split('.')[0] for p in "
        f"__import__('unreal').EditorAssetLibrary.list_assets('{folder}', True, False)), "
        "'dna': any(__import__('unreal').EditorAssetLibrary.load_asset("
        f"'{folder}/{name}').get_asset_user_data_of_class(getattr(__import__('unreal'), c)) is not None "
        "for c in ('DNAAsset', 'DNAAssetUserData') if hasattr(__import__('unreal'), c)), "
        "'curves': sorted(str(n) for n in __import__('unreal').AnimationLibrary.get_animation_curve_names("
        f"__import__('unreal').EditorAssetLibrary.load_asset('{folder}/{name}_FaceAnim'), "
        "__import__('unreal').RawCurveTrackTypes.RCT_FLOAT)), "
        "'frames': __import__('unreal').AnimationLibrary.get_num_frames("
        f"__import__('unreal').EditorAssetLibrary.load_asset('{folder}/{name}_FaceAnim'))}})"))


try:
    ask(f"__import__('unreal').EditorAssetLibrary.delete_directory('{top}')")
    r = send()
    check("a first send succeeds", r.get("ok"), r.get("error") or r)
    print("sent:", r.get("sent"), "warnings:", r.get("warnings"))
    s1 = state()
    curves = json.loads((staging / f"{name}_face_curves.json").read_text(encoding="utf-8"))["curves"]
    check("the skeletal mesh is <folder>/<name>, with the DNA on it", f"{folder}/{name}" in s1["assets"] and s1["dna"],
          s1["assets"])
    check("the face animation has every curve", len([c for c in s1["curves"] if c.startswith("CTRL_expressions_")])
          == len(curves), f"{len(s1['curves'])} of {len(curves)}, {s1['frames']} frames")
    r = send()
    s2 = state()
    check("a second send succeeds and updates the same assets", r.get("ok") and s2["assets"] == s1["assets"]
          and s2["dna"] and s2["curves"] == s1["curves"], r.get("error") or sorted(set(s2["assets"]) ^ set(s1["assets"])))
    print("sent:", r.get("sent"), "warnings:", r.get("warnings"))
    ask(f"__import__('unreal').EditorAssetLibrary.load_asset('{folder}/{name}_FaceAnim').modify()")
    r = send()
    s3 = state()
    check("an asset with unsaved changes: refused, nothing changed", not r.get("ok") and "unsaved" in r.get("error", "")
          and s3 == s2, r.get("error"))
finally:
    try:
        ask(f"__import__('unreal').EditorAssetLibrary.delete_directory('{top}')")
    except Exception as exc:
        print(f"cleanup: {exc}")

print(f"\n{sum(results)}/{len(results)} passed")
sys.exit(0 if results and all(results) else 1)
