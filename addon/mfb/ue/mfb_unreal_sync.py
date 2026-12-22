"""Unreal Editor script: bring in a character sent from Blender with Send to Unreal.

MetaHuman for Blender writes the files (Export to Unreal) to <project>/Saved/MetaHumanForBlender/<name>/, with a
manifest, and asks the open editor to run sync(manifest) through Unreal's Python remote execution. Into the
content folder the manifest names, this:

1. imports the character FBX as the skeletal mesh <name>, replacing the one an earlier send made;
   With meshes on extra bones (a tail, horns), imports their FBX as the skeletal mesh <name>_extra_part, on a
   skeleton of its own;
2. puts the head DNA on that skeletal mesh for RigLogic: a skeletal mesh holds one DNA, and the head's drives
   the face (the body DNA, for a character without a head);
3. adds the face curves to the Animation Sequence <name>_FaceAnim, made on the mesh's skeleton the first time;
4. saves what changed.

Before anything changes, it checks the manifest, the files, and that no asset in the folder has unsaved
changes: those would be lost or saved half-done, so the send is refused instead. What it did, its warnings
and any error go to the manifest's "result" file as JSON, which Blender reads.

It runs from the editor (remote execution, or the Output Log: py "<path>/mfb_unreal_sync.py" "<manifest>").
"""
import json
import math
import sys
import traceback
from pathlib import Path

import unreal

FORMAT = "mfb_unreal_sync"       # the manifest's "format", as unreal_sync.MANIFEST_FORMAT writes it
VERSION = 1                      # the newest manifest "version" this script reads
RESULT_FORMAT = "mfb_unreal_sync_result"
FACE_ANIM_SUFFIX = "_FaceAnim"
EXTRA_SUFFIX = "_extra_part"
CURVE_PREFIX = "CTRL_expressions_"
_BAD = set('\\:*?"<>|\' ,.&!~@#$%^()[]{}=+;`')


class Refused(Exception):
    """Why the send was refused before anything in the project changed."""


def load_manifest(path) -> dict:
    """Read and check a manifest. Refused, saying what is wrong."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise Refused(f"Can't read {path} ({exc})") from None
    if not isinstance(data, dict) or data.get("format") != FORMAT:
        raise Refused(f"{path} isn't a Send to Unreal manifest")
    version = data.get("version")
    if not isinstance(version, int) or isinstance(version, bool) or version < 1:
        raise Refused(f"unknown manifest version {version!r}")
    if version > VERSION:
        raise Refused(f"the manifest comes from a newer MetaHuman for Blender (version {version}); this script "
                      f"reads up to {VERSION}")
    name, folder = data.get("name"), data.get("folder")
    if not isinstance(name, str) or not name or any(c in _BAD or c == "/" or ord(c) < 32 for c in name):
        raise Refused(f"{name!r} can't name an Unreal asset")
    if not isinstance(folder, str) or not folder.startswith("/Game/") or any(
            not p or any(c in _BAD or ord(c) < 32 for c in p) for p in folder.rstrip("/").split("/")[2:]):
        raise Refused(f"{folder!r} isn't a folder under /Game/ Unreal can use")
    data["folder"] = folder.rstrip("/")
    for key in ("fbx", "extra_part", "head_dna", "body_dna", "face_curves", "face_script"):
        value = data.get(key)
        if value is not None and (not isinstance(value, str) or not Path(value).is_file()):
            raise Refused(f"the {key.replace('_', ' ')} file {value} is missing")
    if data.get("face_curves") and not data.get("face_script"):
        raise Refused("the face curves came without mfb_import_face_curves.py")
    return data


def _face_module(path):
    import importlib.util
    spec = importlib.util.spec_from_file_location("mfb_import_face_curves", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _dirty_in(folder: str) -> list:
    """The packages under `folder` with unsaved changes."""
    prefix = folder + "/"
    out = []
    for pkg in unreal.EditorLoadingAndSavingUtils.get_dirty_content_packages() or []:
        name = str(pkg.get_name())
        if name.startswith(prefix):
            out.append(name)
    return sorted(out)


def _asset(path: str):
    eal = unreal.EditorAssetLibrary
    return eal.load_asset(path) if eal.does_asset_exist(path) else None


def _close_editors(assets) -> list:
    """Close the asset editors open on `assets`, so they are updated as a whole. The names of those that were
    open, where the editor can tell."""
    sub = unreal.get_editor_subsystem(unreal.AssetEditorSubsystem)
    edited = None
    if hasattr(sub, "get_all_edited_assets"):
        try:
            edited = set(a.get_path_name() for a in sub.get_all_edited_assets())
        except Exception:
            edited = None
    closed = []
    for a in assets:
        if a is None:
            continue
        if edited is None or a.get_path_name() in edited:
            sub.close_all_editors_for_asset(a)
            if edited is not None:
                closed.append(a.get_name())
    return closed


def _import_fbx(fbx: str, folder: str, name: str) -> list:
    task = unreal.AssetImportTask()
    for key, value in (("filename", fbx), ("destination_path", folder), ("destination_name", name),
                       ("automated", True), ("save", False), ("replace_existing", True)):
        task.set_editor_property(key, value)
    unreal.AssetToolsHelpers.get_asset_tools().import_asset_tasks([task])
    return [str(p) for p in task.get_editor_property("imported_object_paths") or []]


def _skeletal_mesh(folder: str, name: str, imported: list):
    """The skeletal mesh an import made (the one named <name> first), else the one an earlier send made."""
    eal = unreal.EditorAssetLibrary
    meshes = [a for a in (eal.load_asset(p) for p in imported) if isinstance(a, unreal.SkeletalMesh)]
    named = [m for m in meshes if m.get_name() == name]
    if named or meshes:
        return (named or meshes)[0]
    found = _asset(f"{folder}/{name}")
    return found if isinstance(found, unreal.SkeletalMesh) else None


DNA_CLASSES = ("DNAAsset", "DNAAssetUserData")      # how a mesh holds its DNA: the second in newer versions of Unreal


def _has_dna(skm) -> bool:
    for name in DNA_CLASSES:
        try:
            if skm.get_asset_user_data_of_class(getattr(unreal, name)) is not None:
                return True
        except Exception:                               # this version of Unreal hasn't that class
            pass
    return False


def _frames_for(seq, seconds: float) -> int:
    """The frame count that makes `seq` `seconds` long at its own frame rate (30 for an empty sequence)."""
    lib = unreal.AnimationLibrary
    length = lib.get_sequence_length(seq)
    frames = lib.get_num_frames(seq)
    fps = frames / length if length > 0 and frames > 0 else 30.0
    return max(1, int(math.ceil(seconds * fps - 1e-6)))


def _face_curves(face, seq, times, curves) -> tuple:
    """Put the curves on `seq`: the length fits them, curves of the same name are replaced, and face curves an
    earlier send added that this one doesn't have are removed. Returns (curves added, curves removed)."""
    lib = unreal.AnimationLibrary
    float_type = unreal.RawCurveTrackTypes.RCT_FLOAT
    stale = [str(n) for n in lib.get_animation_curve_names(seq, float_type) or []
             if str(n).startswith(CURVE_PREFIX) and str(n) not in curves]
    for n in stale:
        lib.remove_curve(seq, n, False)
    frames = _frames_for(seq, times[-1])
    n = face._add_curves(seq, times, curves, frames if frames != lib.get_num_frames(seq) else 0)
    return n, len(stale)


def sync(manifest_path) -> dict:
    """Bring in what the manifest names (see the module's notes). Returns the result it writes."""
    result = {"format": RESULT_FORMAT, "version": 1, "ok": False, "sent": [], "warnings": [], "error": ""}
    out = None
    try:
        m = load_manifest(manifest_path)
        out = m.get("result")
        folder, name = m["folder"], m["name"]
        eal = unreal.EditorAssetLibrary
        mesh_path, anim_path = f"{folder}/{name}", f"{folder}/{name}{FACE_ANIM_SUFFIX}"
        # --- every check before the first change
        dirty = _dirty_in(folder)
        if dirty:
            raise Refused(f"{', '.join(p.rsplit('/', 1)[-1] for p in dirty)} in {folder} "
                          f"{'has' if len(dirty) == 1 else 'have'} unsaved changes in Unreal: save or revert "
                          f"{'it' if len(dirty) == 1 else 'them'}, then send again")
        existing = _asset(mesh_path)
        part = _asset(mesh_path + EXTRA_SUFFIX) if m.get("extra_part") else None
        for path, found in ((mesh_path, existing), (mesh_path + EXTRA_SUFFIX, part)):
            if found is not None and not isinstance(found, unreal.SkeletalMesh):
                raise Refused(f"{path} is a {type(found).__name__}, not a skeletal mesh: choose another "
                              f"folder, or rename it in Unreal")
        anim = _asset(anim_path)
        if anim is not None and not isinstance(anim, unreal.AnimSequence):
            raise Refused(f"{anim_path} is a {type(anim).__name__}, not an Animation Sequence: rename it in Unreal")
        face = times = curves = None
        if m.get("face_curves"):
            face = _face_module(m["face_script"])
            try:
                times, curves = face.load_face_curves(m["face_curves"])
            except (OSError, ValueError) as exc:
                raise Refused(f"the face curves can't be used ({exc})") from None
        if not m.get("fbx") and existing is None and (m.get("head_dna") or m.get("body_dna") or curves):
            raise Refused(f"There is no {mesh_path} yet to put the DNA and face curves on: send the Character "
                          f"FBX too")
        closed = _close_editors([existing, part, anim])
        if closed:
            result["warnings"].append(f"Closed {', '.join(closed)} in Unreal to update {'it' if len(closed) == 1 else 'them'}")
        # --- the changes
        skm = existing
        if m.get("fbx"):
            imported = _import_fbx(m["fbx"], folder, name)
            skm = _skeletal_mesh(folder, name, imported)
            if skm is None:
                raise RuntimeError(f"Unreal imported {Path(m['fbx']).name} without making a skeletal mesh "
                                   f"(see the Output Log)")
            result["sent"].append(f"{skm.get_path_name().split('.')[0]} (skeletal mesh, "
                                  f"{'updated' if existing is not None else 'new'})")
            if skm.get_path_name().split(".")[0] != mesh_path:
                result["warnings"].append(f"The skeletal mesh is {skm.get_path_name().split('.')[0]}, not "
                                          f"{mesh_path}: sending again may not update it")
        if m.get("extra_part"):
            made = _skeletal_mesh(folder, name + EXTRA_SUFFIX,
                                  _import_fbx(m["extra_part"], folder, name + EXTRA_SUFFIX))
            if made is None:
                raise RuntimeError(f"Unreal imported {Path(m['extra_part']).name} without making a skeletal mesh "
                                   f"(see the Output Log)")
            result["sent"].append(f"{made.get_path_name().split('.')[0]} (skeletal mesh of the extra bones, "
                                  f"{'updated' if part is not None else 'new'})")
        dna = m.get("head_dna") or m.get("body_dna")
        if dna:
            unreal.DNAImporterLibrary.import_skeletal_mesh_dna(dna, skm)
            if not _has_dna(skm):
                result["warnings"].append(f"Unreal didn't keep {Path(dna).name} on {skm.get_name()} (is the "
                                          f"RigLogic plugin on?)")
            else:
                result["sent"].append(f"{Path(dna).name} on {skm.get_name()}")
        if curves:
            if anim is None:
                factory = unreal.AnimSequenceFactory()
                factory.set_editor_property("target_skeleton", skm.get_editor_property("skeleton"))
                anim = unreal.AssetToolsHelpers.get_asset_tools().create_asset(
                    f"{name}{FACE_ANIM_SUFFIX}", folder, unreal.AnimSequence, factory)
                made = True
            else:
                made = False
                skel = skm.get_editor_property("skeleton")
                if anim.get_editor_property("skeleton") != skel:
                    result["warnings"].append(f"{anim.get_name()} is on another skeleton than {skm.get_name()}: "
                                              f"delete it in Unreal to have it made again on the new one")
            with unreal.ScopedEditorTransaction("Send to Unreal: face curves"):
                n, removed = _face_curves(face, anim, times, curves)
            result["sent"].append(f"{anim_path} ({n} face curves{', new' if made else ''}"
                                  f"{f', {removed} old ones removed' if removed else ''})")
        eal.save_directory(folder, only_if_is_dirty=True, recursive=True)
        result["ok"] = True
    except Refused as exc:
        result["error"] = f"{exc}. Nothing was changed"
    except Exception as exc:
        result["error"] = f"Unreal stopped: {type(exc).__name__}: {exc}"
        result["traceback"] = traceback.format_exc()
    if out:
        try:
            Path(out).write_text(json.dumps(result, indent=1), encoding="utf-8")
        except OSError as exc:
            unreal.log_error(f"Send to Unreal: can't write {out} ({exc})")
    for w in result["warnings"]:
        unreal.log_warning(f"Send to Unreal: {w}")
    if result["error"]:
        unreal.log_error(f"Send to Unreal: {result['error']}")
    else:
        unreal.log(f"Send to Unreal: {'; '.join(result['sent']) or 'nothing to send'}")
    return result


if __name__ == "__main__":
    if len(sys.argv) < 2:
        unreal.log_error('Usage: py "<path>/mfb_unreal_sync.py" "<path>/send.json"')
    else:
        sync(sys.argv[1])
