"""Plain Python test of the Groom Binding Kit: addon/mfb/core/groom_binding.py, and the Unreal script
addon/mfb/ue/mfb_make_groom_binding.py with a stand-in for Unreal's `unreal` module that records what the script
does (assets made, imported and saved, binding properties, builds).

python tests/groom_binding_core_test.py

Checks the kit the add-on writes and that the script reads it; that a kit or a selection the script can't use
changes nothing; that a groom made on another mesh imports that mesh and sets it as the source; that a second run
updates the same binding; that a build is reported, and saved only when it succeeds; and that run without an
argument the script logs its usage.
"""
import importlib.util
import json
import math
import runpy
import shutil
import sys
import tempfile
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "addon"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _plainpath  # noqa: E402,F401  (mfb.core without Blender)
SCRIPT = ROOT / "addon" / "mfb" / "ue" / "mfb_make_groom_binding.py"
from mfb.core import groom_binding as core  # noqa: E402

results = []
sys.stdout.reconfigure(errors="backslashreplace")


def check(label, cond, detail=""):
    results.append(bool(cond)); print(f"[{'PASS' if cond else 'FAIL'}] {label}{' - ' + str(detail) if detail else ''}")


# --- a stand-in for the parts of Unreal's Python API the script uses ---
LOG = []            # ("error" | "warning" | "info", message)
SELECTED = []
ASSETS = {}         # "/Game/Folder/Name" -> asset
SAVED = []          # names of saved assets
IMPORTS = []        # (filename, destination, options)
BUILDS = []         # (binding, delegate)
NOTIFY = []         # notify modes passed to set_editor_property


class Asset:
    def __init__(self, path):
        self.path = path

    def get_name(self):
        return self.path.rsplit("/", 1)[1]

    def get_path_name(self):
        return f"{self.path}.{self.get_name()}"


class GroomAsset(Asset):
    pass


class SkeletalMesh(Asset):
    pass


class GroomBindingAsset(Asset):
    def __init__(self, path):
        super().__init__(path)
        self.props = {}

    def set_editor_property(self, name, value, notify_mode=None):
        assert name in ("groom", "target_skeletal_mesh", "source_skeletal_mesh", "target_binding_attribute"), name
        NOTIFY.append(notify_mode)
        self.props[name] = value

    def build(self, delegate):
        BUILDS.append((self, delegate))


class Props:
    def __init__(self):
        self.props = {}

    def set_editor_property(self, name, value):
        self.props[name] = value

    def get_editor_property(self, name):
        return self.props.get(name)


class AssetImportTask(Props):
    pass


class FbxImportUI(Props):
    pass


class Delegate:
    def bind_callable(self, fn):
        self.fn = fn

    def execute(self, *args):
        return self.fn(*args)


IMPORT_RESULT = {"cls": SkeletalMesh}


class Tools:
    def create_asset(self, name, folder, cls, factory):
        assert cls is GroomBindingAsset and isinstance(factory, GroomBindingFactory)
        a = GroomBindingAsset(f"{folder}/{name}")
        ASSETS[a.path] = a
        return a

    def import_asset_tasks(self, tasks):
        for t in tasks:
            IMPORTS.append((t.props["filename"], t.props["destination_path"], t.props.get("options")))
            name = Path(t.props["filename"]).stem
            a = IMPORT_RESULT["cls"](f"{t.props['destination_path']}/{name}")
            ASSETS[a.path] = a
            t.props["imported_object_paths"] = [a.get_path_name()]


class GroomBindingFactory:
    pass


def _load(path):
    return ASSETS.get(path.split(".")[0])


unreal = types.ModuleType("unreal")
unreal.GroomAsset, unreal.SkeletalMesh, unreal.GroomBindingAsset = GroomAsset, SkeletalMesh, GroomBindingAsset
unreal.GroomBindingFactory = GroomBindingFactory
unreal.AssetImportTask, unreal.FbxImportUI = AssetImportTask, FbxImportUI
unreal.FBXImportType = types.SimpleNamespace(FBXIT_SKELETAL_MESH="skeletal")
unreal.AssetToolsHelpers = types.SimpleNamespace(get_asset_tools=lambda: Tools())
unreal.EditorAssetLibrary = types.SimpleNamespace(does_asset_exist=lambda p: p in ASSETS, load_asset=_load,
                                                  save_loaded_asset=lambda a: SAVED.append(a.get_name()))
unreal.EditorUtilityLibrary = types.SimpleNamespace(get_selected_assets=lambda: list(SELECTED))
unreal.PropertyAccessChangeNotifyMode = types.SimpleNamespace(NEVER="never", DEFAULT="default")
unreal.OnGroomBindingAssetBuildComplete = Delegate
unreal.GroomBindingAssetBuildResult = types.SimpleNamespace(SUCCEEDED="ok", FAILED="failed")
unreal.log = lambda m: LOG.append(("info", m))
unreal.log_warning = lambda m: LOG.append(("warning", m))
unreal.log_error = lambda m: LOG.append(("error", m))
sys.modules["unreal"] = unreal

spec = importlib.util.spec_from_file_location("mfb_make_groom_binding", SCRIPT)
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
tmp = Path(tempfile.mkdtemp(prefix="mfb_groom_binding_"))


def write(name, data) -> str:
    p = tmp / name
    p.write_text(data if isinstance(data, str) else json.dumps(data), encoding="utf-8")
    return str(p)


def reset():
    for x in (LOG, SELECTED, SAVED, IMPORTS, BUILDS, NOTIFY):
        x.clear()
    ASSETS.clear()
    IMPORT_RESULT["cls"] = SkeletalMesh


def changes():
    return (sorted(ASSETS), list(SAVED), list(IMPORTS), list(BUILDS))


try:
    # --- core ---
    kit = core.make_kit("Hair", "face", False)
    check("kit without a source", kit == {"format": core.FORMAT, "version": core.VERSION, "groom": "Hair.abc",
                                          "target": "face", "source_fbx": None, "attribute": ""}, kit)
    kit = core.make_kit("Hair", "body", True, "scalp")
    check("kit with a source names <name>_binding_source.fbx",
          kit["source_fbx"] == "Hair_binding_source.fbx" and kit["attribute"] == "scalp" and kit["target"] == "body")
    check("kit names", core.kit_names("Hair", False) == {"kit": "Hair_binding.json", "source": None,
                                                          "script": "mfb_make_groom_binding.py"})
    for bad, what in (("None", "None"), (" scalp", "space"), ("a\tb", "control"), ("x" * 1024, "longer")):
        check(f"attribute refused: {what}", what in core.attribute_problem(bad), core.attribute_problem(bad))
    check("attribute: empty and ordinary names are fine",
          core.attribute_problem("") == "" and core.attribute_problem("Scalp Mask") == "")
    for args in (("Hair", "head", False), ("Hair", "face", False, "None")):
        try:
            core.make_kit(*args)
            refused = False
        except ValueError:
            refused = True
        check(f"make_kit refuses {args[1:]}", refused)
    check("binding name as Unreal's Create Binding names one", core.binding_name("G", "M") == "G_M_Binding")
    far, total, worst = core.root_report([0.0, 0.001, 0.006, 0.02])
    check("root report: counts roots beyond 5 mm", (far, total) == (2, 4) and abs(worst - 0.02) < 1e-12)
    far, total, worst = core.root_report([0.0, math.inf])
    check("root report: a root with no mesh found counts as far", far == 1 and worst == math.inf)
    check("root message: none when every root is close", core.root_message("Head", 0, 10, 0.001) == "")
    msg = core.root_message("Head", 2, 10, 0.02)
    check("root message names the mesh, the count and the farthest", "2 of 10" in msg and "Head" in msg
          and "20.0 mm" in msg and "Made On" in msg, msg)
    check("script and core agree on format, version and file name",
          (mod.FORMAT, mod.VERSION, mod.TARGETS, SCRIPT.name, mod.binding_name("G", "M"))
          == (core.FORMAT, core.VERSION, core.TARGETS, core.SCRIPT, core.binding_name("G", "M")))

    # --- the script reads what the add-on writes ---
    plain = write("Hair_binding.json", core.make_kit("Hair", "face", False))
    got = mod.load_kit(plain)
    check("script reads a kit without a source", got == {"groom": "Hair.abc", "target": "face", "source": None,
                                                          "attribute": ""}, got)
    src_kit = write("Src_binding.json", core.make_kit("Src", "face", True, "scalp"))
    try:
        mod.load_kit(src_kit)
        missing = ""
    except ValueError as exc:
        missing = str(exc)
    check("a kit whose source FBX isn't next to it is refused", "not next to the kit" in missing, missing)
    (tmp / "Src_binding_source.fbx").write_bytes(b"fbx")
    got = mod.load_kit(src_kit)
    check("a kit with its source next to it: the full path", got["source"] == str(tmp / "Src_binding_source.fbx")
          and got["attribute"] == "scalp", got)
    good = core.make_kit("Hair", "face", False)
    for label, data in (("not JSON", "{"), ("another format", dict(good, format="mfb_face_curves")),
                        ("a newer version", dict(good, version=2)), ("version true", dict(good, version=True)),
                        ("target head", dict(good, target="head")), ("no groom", dict(good, groom="")),
                        ("attribute None", dict(good, attribute="None")),
                        ("source in another folder", dict(good, source_fbx="../x.fbx"))):
        try:
            mod.load_kit(write("bad.json", data))
            why = ""
        except ValueError as exc:
            why = str(exc)
        check(f"refused: {label}", why != "", why)

    # --- main: a kit or a selection it can't use changes nothing ---
    groom, face, body = GroomAsset("/Game/Hair/Hair"), SkeletalMesh("/Game/MH/Face"), SkeletalMesh("/Game/MH/Body")
    reset(); SELECTED[:] = [groom, face]
    mod.main(write("bad.json", dict(good, version=9)))
    check("main: a kit it can't use changes nothing", changes() == ([], [], [], []) and LOG[-1][0] == "error"
          and "Nothing was changed" in LOG[-1][1], LOG[-1][1])
    for label, sel in (("no groom", [face]), ("no mesh", [groom]), ("two meshes", [groom, face, body])):
        reset(); SELECTED[:] = sel
        mod.main(plain)
        check(f"main: {label} selected changes nothing", changes() == ([], [], [], []) and LOG[-1][0] == "error"
              and "Select one groom" in LOG[-1][1], LOG[-1][1])

    # --- main: a groom made on this head ---
    reset(); SELECTED[:] = [groom, face]
    mod.main(plain)
    b = ASSETS.get("/Game/Hair/Hair_Face_Binding")
    check("makes <groom>_<mesh>_Binding in the groom's folder", isinstance(b, GroomBindingAsset), sorted(ASSETS))
    check("binding names the groom and the target, no source, no attribute",
          b is not None and b.props == {"groom": groom, "target_skeletal_mesh": face, "source_skeletal_mesh": None,
                                        "target_binding_attribute": ""}, b.props if b else "")
    check("properties set without a build each, then one build", NOTIFY and set(NOTIFY) == {"never"}
          and len(BUILDS) == 1 and not IMPORTS, f"{len(BUILDS)} builds, notify {set(NOTIFY)}")
    check("not saved before it is built", "Hair_Face_Binding" not in SAVED)
    BUILDS[0][1].execute(b, unreal.GroomBindingAssetBuildResult.SUCCEEDED)
    check("built: saved and reported", SAVED == ["Hair_Face_Binding"] and LOG[-1][0] == "info"
          and "Built and saved" in LOG[-1][1], LOG[-1])
    first = b
    LOG.clear(); BUILDS.clear(); SAVED.clear()
    mod.main(plain)
    check("a second run updates and rebuilds the same binding", ASSETS["/Game/Hair/Hair_Face_Binding"] is first
          and len(BUILDS) == 1 and BUILDS[0][0] is first)
    BUILDS[0][1].execute(first, unreal.GroomBindingAssetBuildResult.FAILED)
    check("a failed build: an error that says where to look, nothing saved", not SAVED and LOG[-1][0] == "error"
          and "[Groom]" in LOG[-1][1], LOG[-1])

    # --- main: a groom made on another head ---
    reset(); SELECTED[:] = [GroomAsset("/Game/Hair/Src"), face]
    mod.main(src_kit)
    b = ASSETS.get("/Game/Hair/Src_Face_Binding")
    src = ASSETS.get("/Game/Hair/Src_binding_source")
    check("imports the source FBX next to the groom", len(IMPORTS) == 1 and IMPORTS[0][:2]
          == (str(tmp / "Src_binding_source.fbx"), "/Game/Hair") and isinstance(src, SkeletalMesh), IMPORTS)
    opts = IMPORTS[0][2].props if IMPORTS and IMPORTS[0][2] else {}
    check("imports only the mesh, as a skeletal mesh", opts.get("import_as_skeletal") is True
          and opts.get("import_materials") is False and opts.get("import_animations") is False
          and opts.get("create_physics_asset") is False, opts)
    check("the imported mesh is the binding's source, with the attribute",
          b is not None and b.props["source_skeletal_mesh"] is src and b.props["target_binding_attribute"] == "scalp")
    check("the source mesh is saved", "Src_binding_source" in SAVED, SAVED)

    reset(); IMPORT_RESULT["cls"] = Asset; SELECTED[:] = [GroomAsset("/Game/Hair/Src"), face]
    mod.main(src_kit)
    check("a source that doesn't come in as a skeletal mesh: an error, no binding",
          "/Game/Hair/Src_Face_Binding" not in ASSETS and not BUILDS and LOG[-1][0] == "error"
          and "skeletal mesh" in LOG[-1][1], LOG[-1])

    reset(); ASSETS["/Game/Hair/Src_Face_Binding"] = Asset("/Game/Hair/Src_Face_Binding")
    SELECTED[:] = [GroomAsset("/Game/Hair/Src"), face]
    mod.main(src_kit)
    check("the binding's name taken by another asset: nothing imported or built", not IMPORTS and not BUILDS
          and LOG[-1][0] == "error" and "rename it" in LOG[-1][1], LOG[-1])

    # --- notes on a selection that may not be the kit's ---
    reset(); SELECTED[:] = [GroomAsset("/Game/Hair/Other"), body]
    mod.main(plain)
    warns = [m for k, m in LOG if k == "warning"]
    check("warns about another groom and a body for a face kit, and still makes the binding",
          len(warns) == 2 and "Other" in warns[0] and "Body" in warns[1] and len(BUILDS) == 1, warns)

    # --- run as the Output Log runs it, without the JSON path ---
    reset(); argv = sys.argv
    try:
        sys.argv = [str(SCRIPT)]
        runpy.run_path(str(SCRIPT), run_name="__main__")
        no_arg = None
    except Exception as exc:
        no_arg = exc
    finally:
        sys.argv = argv
    check("run without the JSON path: logs its usage", no_arg is None and LOG == [("error", mod.USAGE)],
          repr(no_arg) if no_arg else LOG)
except Exception:
    import traceback
    traceback.print_exc()
    results.append(False)
finally:
    shutil.rmtree(tmp, ignore_errors=True)

print(f"\n{sum(results)}/{len(results)} passed")
sys.exit(0 if results and all(results) else 1)
