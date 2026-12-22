"""Unreal Editor script: make the Groom Binding that attaches a groom exported from Blender to a face or a body.

MetaHuman for Blender's Groom Exporter, with Binding on, writes <name>_binding.json next to the groom and copies
this script there. In Unreal, import the groom, then select it and the character's face (or body) Skeletal Mesh in
the Content Browser, and in the Output Log, with the command box set to Cmd, run
    py "<path>/mfb_make_groom_binding.py" "<path>/<name>_binding.json"
or, with the box set to Python, the same line without "py". The script needs the JSON path as its argument, so
Tools > Execute Python Script, which passes none, can't run it.

The binding is <groom>_<mesh>_Binding, in the groom's folder; run again, it is updated and rebuilt. For a groom
made on another head (or body), the JSON names <name>_binding_source.fbx: the script imports it as a skeletal mesh
next to the groom and sets it as the binding's source mesh, so Unreal moves the hair from that shape to the
character's through their shared UVs. Everything is checked before the first asset is made: a kit the script can't
use, or a selection without one groom and one skeletal mesh, changes nothing. Unreal builds the binding in the
background; the script reports when it is built (and saves it) or why it failed.
From other scripts: import this file and call make_binding(json_path, groom, skeletal_mesh).
"""
import json
import os
import sys

import unreal

FORMAT = "mfb_groom_binding"   # the kit's "format", as core/groom_binding.FORMAT writes it
VERSION = 1                    # the newest "version" this script reads (core/groom_binding.VERSION)
TARGETS = ("face", "body")
USAGE = 'Usage: py "<path>/mfb_make_groom_binding.py" "<path>/<name>_binding.json"'
MAX_NAME = 1023                # UTF-16 units in an FName (NAME_SIZE 1024, with the terminator)
_PENDING = []                  # the build callbacks, kept alive until Unreal calls them


def load_kit(json_path: str) -> dict:
    """Read and check a binding kit. Returns {"groom", "target", "source" (full path or None), "attribute"}.

    Raises ValueError, saying what is wrong, for a kit this script can't use (a source FBX that isn't next to it
    included), and OSError when the file can't be read.
    """
    with open(json_path, encoding="utf-8") as f:
        try:
            data = json.load(f)
        except ValueError as exc:
            raise ValueError(f"not a JSON file ({exc})") from None
    if not isinstance(data, dict) or data.get("format") != FORMAT:
        raise ValueError("not a groom binding kit (it should come from the Groom Exporter with Binding on)")
    version = data.get("version")
    if isinstance(version, bool) or not isinstance(version, int) or version < 1:
        raise ValueError(f"unknown groom binding kit version {version!r}")
    if version > VERSION:
        raise ValueError(f"groom binding kit version {version} comes from a newer MetaHuman for Blender, and this "
                         f"script reads up to version {VERSION}: use the mfb_make_groom_binding.py exported with it")
    target = data.get("target")
    if target not in TARGETS:
        raise ValueError(f'"target" must be "face" or "body", not {target!r}')
    groom = data.get("groom")
    if not isinstance(groom, str) or not groom:
        raise ValueError('"groom" is missing')
    attribute = data.get("attribute") or ""
    if not isinstance(attribute, str):
        raise ValueError('"attribute" must be a name')
    if attribute and (attribute != attribute.strip() or attribute.lower() == "none"
                      or any(ord(c) < 32 for c in attribute) or len(attribute.encode("utf-16-le")) // 2 > MAX_NAME):
        raise ValueError(f"Unreal can't use {attribute[:40]!r} as a binding attribute")
    source = data.get("source_fbx")
    if source is not None:
        if not isinstance(source, str) or not source or os.path.basename(source) != source:
            raise ValueError('"source_fbx" must be the name of a file next to the kit')
        source = os.path.join(os.path.dirname(os.path.abspath(json_path)), source)
        if not os.path.isfile(source):
            raise ValueError(f"{os.path.basename(source)}, the mesh the groom was made on, is not next to the kit")
    return {"groom": groom, "target": target, "source": source, "attribute": attribute}


def pick(assets) -> tuple:
    """The one groom and the one skeletal mesh among the selected assets. ValueError otherwise."""
    grooms = [a for a in assets if isinstance(a, unreal.GroomAsset)]
    meshes = [a for a in assets if isinstance(a, unreal.SkeletalMesh)]
    if len(grooms) != 1 or len(meshes) != 1:
        found = f"{len(grooms)} grooms and {len(meshes)} skeletal meshes are selected"
        raise ValueError(f"Select one groom and the character's face or body Skeletal Mesh in the Content Browser "
                         f"({found})")
    return grooms[0], meshes[0]


def _folder(asset) -> str:
    return asset.get_path_name().rsplit("/", 1)[0]


def binding_name(groom: str, mesh: str) -> str:
    return f"{groom}_{mesh}_Binding"


def notes(kit: dict, groom, mesh) -> list:
    """Warnings about a selection that may not be the one the kit was made for (the binding is still made)."""
    out = []
    stem = os.path.splitext(kit["groom"])[0]
    if groom.get_name() != stem:
        out.append(f"The kit is for the groom {stem}, and {groom.get_name()} is selected")
    name = mesh.get_name().lower()
    other = "body" if kit["target"] == "face" else "face"
    if other in name and kit["target"] not in name:
        out.append(f"The kit binds to the {kit['target']}, and {mesh.get_name()} looks like a {other}")
    return out


def import_source(fbx_path: str, folder: str):
    """Import the mesh the groom was made on as a skeletal mesh into `folder`. ValueError if none comes in."""
    task = unreal.AssetImportTask()
    task.set_editor_property("filename", fbx_path)
    task.set_editor_property("destination_path", folder)
    task.set_editor_property("automated", True)
    task.set_editor_property("replace_existing", True)
    task.set_editor_property("save", False)
    try:   # only the mesh: no materials, textures, animation or physics asset
        ui = unreal.FbxImportUI()
        ui.set_editor_property("import_mesh", True)
        ui.set_editor_property("import_as_skeletal", True)
        ui.set_editor_property("mesh_type_to_import", unreal.FBXImportType.FBXIT_SKELETAL_MESH)
        ui.set_editor_property("import_materials", False)
        ui.set_editor_property("import_textures", False)
        ui.set_editor_property("import_animations", False)
        ui.set_editor_property("create_physics_asset", False)
        task.set_editor_property("options", ui)
    except Exception:   # noqa: BLE001 - an engine without these options imports with its defaults
        pass
    unreal.AssetToolsHelpers.get_asset_tools().import_asset_tasks([task])
    for path in list(task.get_editor_property("imported_object_paths") or []):
        asset = unreal.EditorAssetLibrary.load_asset(path)
        if isinstance(asset, unreal.SkeletalMesh):
            unreal.EditorAssetLibrary.save_loaded_asset(asset)
            return asset
    raise ValueError(f"{os.path.basename(fbx_path)} didn't import as a skeletal mesh")


def _existing_binding(groom, mesh):
    """The binding an earlier run made, or None. ValueError if its name holds another kind of asset."""
    path = f"{_folder(groom)}/{binding_name(groom.get_name(), mesh.get_name())}"
    lib = unreal.EditorAssetLibrary
    if not lib.does_asset_exist(path):
        return None
    found = lib.load_asset(path)
    if not isinstance(found, unreal.GroomBindingAsset):
        raise ValueError(f"{path} already exists and is not a Groom Binding: rename it. Nothing was changed")
    return found


def _new_binding(groom, mesh):
    folder, name = _folder(groom), binding_name(groom.get_name(), mesh.get_name())
    made = unreal.AssetToolsHelpers.get_asset_tools().create_asset(name, folder, unreal.GroomBindingAsset,
                                                                   unreal.GroomBindingFactory())
    if made is None:
        raise ValueError(f"Unreal didn't make {folder}/{name}")
    return made


def _built(binding, result) -> None:
    ok = result == getattr(unreal.GroomBindingAssetBuildResult, "SUCCEEDED", object())
    if ok:
        unreal.EditorAssetLibrary.save_loaded_asset(binding)
        unreal.log(f"Built and saved {binding.get_name()}: set it as the Binding Asset of the groom component on "
                   f"the character")
    else:
        unreal.log_error(f"{binding.get_name()} could not be built: the [Groom] lines above in the Output Log say "
                         f"why. Strand roots away from the mesh, or a mesh without UVs, are the usual causes")


def make_binding(json_path: str, groom, mesh):
    """Make (or update) the binding of `groom` to the skeletal mesh `mesh` from the kit, and start building it.
    Returns the binding. The kit is checked before anything is made: one that can't be used raises ValueError."""
    kit = load_kit(json_path)
    for note in notes(kit, groom, mesh):
        unreal.log_warning(note)
    binding = _existing_binding(groom, mesh)
    source = import_source(kit["source"], _folder(groom)) if kit["source"] else None
    if binding is None:
        binding = _new_binding(groom, mesh)
    never = unreal.PropertyAccessChangeNotifyMode.NEVER      # one build, below, not one per property
    binding.set_editor_property("groom", groom, never)
    binding.set_editor_property("target_skeletal_mesh", mesh, never)
    binding.set_editor_property("source_skeletal_mesh", source, never)
    binding.set_editor_property("target_binding_attribute", kit["attribute"], never)    # "" is no attribute
    done = unreal.OnGroomBindingAssetBuildComplete()
    done.bind_callable(_built)
    _PENDING.append(done)
    binding.build(done)
    what = f"from {source.get_name()} " if source else ""
    unreal.log(f"Building {binding.get_name()}: {groom.get_name()} on {mesh.get_name()} {what}"
               f"({kit['target']})" + (f", bound only where {kit['attribute']} is above 0" if kit["attribute"] else ""))
    return binding


def main(json_path: str) -> None:
    try:
        load_kit(json_path)
    except (OSError, ValueError) as exc:
        unreal.log_error(f"{json_path}: {exc}. Nothing was changed")
        return
    try:
        groom, mesh = pick(unreal.EditorUtilityLibrary.get_selected_assets())
    except ValueError as exc:
        unreal.log_error(f"{exc}. Nothing was changed")
        return
    try:
        make_binding(json_path, groom, mesh)
    except (OSError, ValueError) as exc:
        unreal.log_error(str(exc))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        unreal.log_error(USAGE)
    else:
        main(sys.argv[1])
