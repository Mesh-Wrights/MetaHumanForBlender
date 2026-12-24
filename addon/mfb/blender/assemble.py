"""Character Assembler: turn a head DNA and/or body DNA into a ready Blender character."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import bpy
import numpy as np

from ..core import dna_cleanup, history
from ..core.space import UNIT_TO_METRES, Space
from ..dna.handedness import FLIPPED_AXIS, quaternion_controls
from ..dna.reader import DIRECTIONS, DNA, read_dna
from . import materials, rig
from .build import (PROP_DNA_PATH, PROP_ROLE, BuildOptions, build_armature, build_combined_armature,
                    build_mesh, ensure_collection, follow_bones, joint_rest_matrices)

PROP_HEAD_DNA = "mfb_head_dna"
PROP_TEXTURES = "mfb_textures"
PROP_SKIN = "mfb_skin"            # on an armature: {role: its LOD 0 skin mesh object}, set at assembly
IMAGE_EXTS = {".png", ".tga", ".tif", ".tiff", ".exr", ".jpg", ".jpeg", ".dds"}


@dataclass
class AssembleOptions:
    head_dna: str = ""
    body_dna: str = ""
    textures: str = ""
    name: str = ""
    lods: set[int] = field(default_factory=lambda: {0})
    mesh_filter: set[str] | None = None          # mesh names; None = every mesh in the chosen LODs
    combine_skeletons: bool = True
    blend_shapes: bool = True
    face_board: bool = True
    new_scene: bool = False
    metres: bool = True
    materials: bool = True
    lights: bool = False
    body_rig: bool = True
    unreal_look: bool = False                   # with materials: show the Unreal Look (look.py) at once
    # {kind: (DNA file, its fingerprint)}: what each part started from, when its DNA holds edits already (Keep My
    # Edits' kept file): the rig records it as the editors do with the first edit (pose_ui.ORIGINAL_PROP), with the
    # fingerprint the file had when the kept file was made from it
    originals: dict[str, tuple[str, str]] = field(default_factory=dict)


@dataclass
class FolderScan:
    head: str = ""
    body: str = ""
    textures: str = ""
    found: list[str] = field(default_factory=list)


@dataclass
class LibraryEntry:
    name: str
    path: str
    thumbnail: str = ""


EXPORT_MANIFEST = "exportmanifest.json"
# Folders the add-on makes next to a .blend file, which can be saved in a character's folder: DNA History's versions
# and the working copies Clean Up DNA Copies moved away. Their DNA files are never a character's own.
OWN_FOLDERS = {history.FOLDER.lower(), dna_cleanup.UNUSED.lower()}


def _library_entry(folder: Path) -> LibraryEntry | None:
    """A character folder has DNA files or a MetaHuman Creator ExportManifest.json at its top level."""
    try:
        files = {f.name.lower(): f for f in folder.iterdir() if f.is_file()}
    except OSError:
        return None
    if EXPORT_MANIFEST not in files and not any(n.endswith(".dna") for n in files):
        return None
    name = folder.name
    if EXPORT_MANIFEST in files:
        try:
            name = json.loads(files[EXPORT_MANIFEST].read_text(encoding="utf-8")).get("metaHumanName") or name
        except (OSError, ValueError, AttributeError):
            pass
    thumb = next((files[c.lower()] for c in (f"{name}.png", f"{folder.name}.png", "thumbnail.png", "preview.png")
                  if c.lower() in files), None)
    return LibraryEntry(name, str(folder), str(thumb) if thumb else "")


def scan_library(directory: str | Path) -> list[LibraryEntry]:
    """The characters in a folder of exported MetaHumans (one sub-folder each), sorted by name.

    The picture is <name>.png next to the DNA files and the name comes
    from ExportManifest.json. The folder itself counts too, so a single character's folder also works.
    """
    root = Path(directory)
    try:
        subs = sorted(p for p in root.iterdir() if p.is_dir() and p.name.lower() not in OWN_FOLDERS)
    except OSError:
        return []
    entries = [e for e in (_library_entry(f) for f in [root, *subs]) if e]
    return sorted(entries, key=lambda e: e.name.lower())


def dna_role(dna: DNA) -> str:
    """'head' when the DNA has face controls, otherwise 'body'."""
    return "head" if dna.definition.gui_control_names else "body"


def scan_folder(folder: str | Path) -> FolderScan:
    """Find the head DNA, body DNA and textures folder in a MetaHuman export folder.

    Of several DNA files of a part, the one nearest the folder's top wins (then the first by name): the character's
    own head.dna, not a copy kept in a sub-folder. The add-on's own folders below it (OWN_FOLDERS) aren't read: with
    the .blend file saved in the character's folder, they hold earlier states of its DNA."""
    folder = Path(folder)
    scan = FolderScan()
    candidates: dict[str, list[tuple[int, int, str]]] = {"head": [], "body": []}
    for path in sorted(folder.rglob("*.dna")):
        below = path.relative_to(folder).parts[:-1]
        if any(part.lower() in OWN_FOLDERS for part in below):
            continue
        try:
            dna = read_dna(path, geometry=False)
        except Exception:
            continue
        scan.found.append(str(path))
        role = dna_role(dna)
        # A body DNA whose meshes already include the head ("combined") is a last resort.
        penalty = int(any("combined" in m.lower() for m in dna.definition.mesh_names))
        candidates[role].append((penalty, len(below), str(path)))
    if candidates["head"]:
        scan.head = min(candidates["head"])[2]
    if candidates["body"]:
        scan.body = min(candidates["body"])[2]
    maps = folder / "Maps"                       # MetaHuman Creator's Export to DCC puts textures here
    if maps.is_dir() and any(f.suffix.lower() in IMAGE_EXTS for f in maps.rglob("*")):
        scan.textures = str(maps)
        return scan
    best, best_count = "", 0
    for sub in [folder, *[p for p in folder.rglob("*") if p.is_dir()]]:
        count = sum(1 for f in sub.iterdir() if f.suffix.lower() in IMAGE_EXTS)
        if count > best_count:
            best, best_count = str(sub), count
    scan.textures = best
    return scan


def _lod_collection(root: bpy.types.Collection, lod: int) -> bpy.types.Collection:
    coll = ensure_collection(f"{root.name}_LOD{lod}", root)
    coll["mfb_lod"] = lod
    return coll


def file_axes(dna: DNA) -> str:
    """The axes a DNA file declares (a left-handed file is held mirrored, see dna/handedness.py)."""
    ids = list(dna.descriptor.axis_ids)
    if dna.mirrored:
        ids[FLIPPED_AXIS] ^= 1
    return ", ".join(DIRECTIONS[i] for i in ids)


def check_shared_frames(head: DNA, head_space: Space, body: DNA, body_space: Space) -> None:
    """Raise ValueError if a joint the head and the body share has other local axes in one than in the other, where
    that matters.

    The rigs read a shared joint's rotation (the head's neck correctives read neck_01, neck_02 and head) in its
    bone's axes, one set for both DNA files. A file's joint axes follow the axes it was exported in: a head exported
    with Unreal's Default axes (left, front, up) beside a MetaHuman body (left, up, front) has them permuted. A
    left-handed head in MetaHuman axes (left, down, front), or a head in any axes whose joints keep the body's, is
    fine. The joints the head reads must agree within 1 degree (0.0006 in Unreal 5.8's archetype); other shared
    joints only must not be permuted, as MetaHuman's own head and body give some slightly different rest rotations
    (spine_04_latissimus_r 19 degrees apart in that archetype)."""
    hn, bn = head.definition.joint_names, body.definition.joint_names
    shared = [(i, bn.index(n)) for i, n in enumerate(hn) if n in set(bn)]
    if not shared:
        return
    hm = joint_rest_matrices(head, head_space)[[i for i, _ in shared], :3, :3]
    bm = joint_rest_matrices(body, body_space)[[j for _, j in shared], :3, :3]
    hm = hm / np.linalg.norm(hm, axis=1, keepdims=True)
    bm = bm / np.linalg.norm(bm, axis=1, keepdims=True)
    turn = np.einsum("nji,njk->nik", hm, bm)            # the body's axes of each joint, in the head's
    angle = np.degrees(np.arccos(np.clip((np.trace(turn, axis1=1, axis2=2) - 1) / 2, -1, 1)))
    names = head.definition.raw_control_names
    read = {names[i].rpartition(".")[0] for i in np.flatnonzero(quaternion_controls(head))}   # as RigLogic binds
    near = np.round(turn)
    permuted = ((np.abs(turn - near).max(axis=(1, 2)) < 2e-2) & (np.abs(near).sum(axis=1) == 1).all(axis=1)
                & ~(near == np.eye(3)).all(axis=(1, 2)))
    bad = permuted | (np.array([hn[i] in read for i, _ in shared]) & (angle > 1.0))
    if bad.any():
        k = int(np.flatnonzero(bad)[0])
        raise ValueError(f"{head.path.name} and {body.path.name} give the joints they share other axes "
                         f"({hn[shared[k][0]]}, {angle[k]:.0f} degrees apart; the files use {file_axes(head)} and "
                         f"{file_axes(body)}): export both with the same axes")


def _read(path: str, blend_shapes: bool) -> tuple[DNA, str]:
    """(a DNA file, its fingerprint as it was read). Raises ValueError when it was written over meanwhile."""
    from .pose_ui import fingerprint
    before = fingerprint(path)
    dna = read_dna(path, blend_shapes=blend_shapes)
    if fingerprint(path) != before:
        raise ValueError(f"{dna.path.name} changed while it was read: wait until the export is done, then try again")
    return dna, before


def assemble(opts: AssembleOptions) -> dict:
    """Build the character. Returns the created objects by role."""
    from .pose_ui import record_assembled, record_original
    if not opts.head_dna and not opts.body_dna:
        raise ValueError("Choose a head DNA, a body DNA, or both")
    head, head_print = _read(opts.head_dna, opts.blend_shapes) if opts.head_dna else (None, "")
    body, body_print = _read(opts.body_dna, opts.blend_shapes) if opts.body_dna else (None, "")
    for dna, want in ((head, "head"), (body, "body")):
        if dna is not None and dna_role(dna) != want:
            raise ValueError(f"{dna.path.name} looks like a {dna_role(dna)} DNA, not a {want} DNA")

    spaces = {k: Space.for_dna(d, opts.metres) for k, d in (("head", head), ("body", body)) if d}
    if head and body:
        check_shared_frames(head, spaces["head"], body, spaces["body"])   # before anything changes in Blender

    name = opts.name or (Path(opts.head_dna or opts.body_dna).parent.name or "MetaHuman")
    if opts.new_scene:
        scene = bpy.data.scenes.new(name)
        bpy.context.window.scene = scene
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 1.0 if opts.metres else 0.01
    scene.unit_settings.length_unit = "METERS" if opts.metres else "CENTIMETERS"

    root = bpy.data.collections.new(name)
    scene.collection.children.link(root)
    root[PROP_TEXTURES] = opts.textures
    rig_coll = ensure_collection(f"{name}_Rig", root)

    result: dict = {"collection": root, "meshes": []}

    # skeletons
    if head and body and opts.combine_skeletons:
        arm = build_combined_armature([(body, spaces["body"]), (head, spaces["head"])], f"{name}_rig", rig_coll)
        arm[PROP_DNA_PATH] = str(body.path)
        arm[PROP_HEAD_DNA] = str(head.path)
        arm[PROP_ROLE] = "combined"
        armatures = {"head": arm, "body": arm}
    else:
        armatures = {}
        for role, dna in (("body", body), ("head", head)):
            if dna:
                a = build_armature(dna, spaces[role], f"{name}_{role}_rig", rig_coll)
                a[PROP_ROLE] = role
                if role == "head":
                    a[PROP_HEAD_DNA] = str(dna.path)
                armatures[role] = a
        if "head" in armatures and "body" in armatures:
            follow_bones(armatures["head"], armatures["body"])
    for a in armatures.values():
        a[rig.PROP_METRES] = opts.metres            # the live rig and the editors convert in these units
        a[rig.PROP_UNITS] = rig.UNITS_VERSION       # at the scale Space gives them today
    for kind, dna, stamp in (("head", head, head_print), ("body", body, body_print)):
        if dna is not None:
            record_assembled(armatures[kind], kind, dna.path, stamp)
    for kind, (path, stamp) in opts.originals.items():
        if kind in armatures and path:
            record_original(armatures[kind], kind, path, stamp)
    result["armatures"] = armatures

    # meshes, one collection per LOD
    build_opts = BuildOptions(lods=opts.lods, mesh_filter=opts.mesh_filter,
                              blend_shapes=opts.blend_shapes, metres=opts.metres)
    skins = {"body": [], "head": []}
    for role, dna in (("body", body), ("head", head)):
        if dna is None:
            continue
        d = dna.definition
        for lod in sorted(opts.lods):
            if lod >= dna.descriptor.lod_count:
                continue
            coll = _lod_collection(root, lod)
            for mi in d.lod_meshes.for_lod(lod):
                mname = d.mesh_names[int(mi)]
                if opts.mesh_filter is not None and mname not in opts.mesh_filter:
                    continue
                obj = build_mesh(dna, spaces[role], int(mi), coll, armatures[role], build_opts)
                obj[PROP_ROLE] = role
                result["meshes"].append(obj)
                if lod == 0:
                    skins[role].append((mname == f"{role}_lod0_mesh", len(obj.data.vertices), obj))
        if skins[role]:                 # the LOD 0 skin: <role>_lod0_mesh, else (a body DNA) its largest mesh
            best = max(skins[role], key=lambda s: s[:2])
            if best[0] or role == "body":
                record = armatures[role].get(PROP_SKIN)
                if record is None:
                    armatures[role][PROP_SKIN] = {}
                    record = armatures[role][PROP_SKIN]
                record[role] = best[2]
    # show only the lowest LOD chosen
    lowest = min(opts.lods)
    for child in root.children:
        if "mfb_lod" in child:
            layer = bpy.context.view_layer.layer_collection.children[root.name].children[child.name]
            layer.hide_viewport = child["mfb_lod"] != lowest

    # materials (textures found by name in the textures folder) and wrinkle maps
    if opts.materials:
        head_maps = head.definition.animated_map_names if head else []
        result["materials"] = materials.apply_materials(result["meshes"], opts.textures, name, head_maps,
                                                        units=1.0 if opts.metres else 100.0)
        if opts.unreal_look:
            from . import look                      # it reads the character this builds
            look.turn_on(root, scene)
    if opts.lights:
        units = 1.0 if opts.metres else 100.0       # scene units per metre: the rig is laid out in metres
        target = armatures["head"].matrix_world @ armatures["head"].data.bones[0].head_local             if head else (0.0, 0.0, 1.5 * units)
        face_root = armatures.get("head") and armatures["head"].data.bones.get(rig.FACE_ROOT)
        if face_root:
            target = armatures["head"].matrix_world @ face_root.head_local
        result["lights"] = materials.build_light_rig(ensure_collection(f"{name}_Lights", root), tuple(target),
                                                     units=units)

    # body RigLogic: RBF correctives and twist/swing joints follow the body pose
    if body and opts.body_rig:
        rig.setup_body_rig(armatures["body"], str(body.path), lod=lowest)

    # face board + live RigLogic
    if head and opts.face_board:
        # the board at the size the head was built at: scene units per metre of the head's DNA
        size = spaces["head"].s / UNIT_TO_METRES.get(head.descriptor.translation_unit, 0.01)
        result["face_board"] = rig.setup_rig(armatures["head"], rig_coll, lod=lowest, size=size)
    return result
