"""Headless test: DNA History, Save Version and Restore (#80).

blender -b --factory-startup --python tests/blender_history_test.py -- <head_with_blendshapes.dna> <archetype_dir> <out_dir>

<archetype_dir> holds SKM_Body.dna. One .blend file, four characters:
  M  head and body on one skeleton, LOD 0 and 1, with the user's own shape key, vertex group, animation and clothes.
     Save Version, then an expression, an edit that adds a shape key, the neutral, the joints, the skin weights and
     a body pose change; Restore. The DNA files are byte copies of the version; the meshes, shape keys, weights and
     bones match a character assembled from the version's files; the user's own things are unchanged; the state
     before was saved as a version. Then undo, redo, save and reopen; an edit after the restore leaves the version
     alone; a failure while writing the files, and one while changing the scene, change nothing.
  S  head and body on two skeletons, H  a head with only LOD 1, B  a body alone: the scene and the DNA changed by
     hand, then Restore gives what assembling the version gives, and changes no other character.
     B's own DNA file deleted: Restore puts the version's back, and says the state before it wasn't saved.
  Refused, with nothing changed: an unsaved .blend, mesh data shared with another object, a changed topology, a
  version that lost a file.
Undo would stop a test runner in a window, so this test runs in the background only.
"""
import hashlib
import sys
import tempfile
import traceback
from pathlib import Path
from unittest import mock

import bmesh
import bpy
import numpy as np
from mathutils import Vector

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "addon"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _testutil import reset_scene  # noqa: E402
import mfb  # noqa: E402
from mfb.blender import dna_history as DH, expression_ui as XU, game_lod, menu, pose_ui, rig  # noqa: E402
from mfb.blender import meshio as MIO  # noqa: E402
from mfb.blender.assemble import AssembleOptions, assemble  # noqa: E402
from mfb.core import expression as X  # noqa: E402
from mfb.dna.reader import read_dna  # noqa: E402

head_path, arch, out = sys.argv[sys.argv.index("--") + 1:][:3]
body_path = str(Path(arch) / "SKM_Body.dna")
Path(out).mkdir(parents=True, exist_ok=True)
out = Path(tempfile.mkdtemp(dir=out, prefix="run_"))
BLEND = out / "history.blend"
ctx = bpy.context
results = []
CHANNELS = "mfb_shape_channels"


def check(label, cond, detail=""):
    results.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{' - ' + str(detail) if detail != '' else ''}")


# --------------------------------------------------------------------------- characters


OPTIONS = {
    "M": dict(head_dna=head_path, body_dna=body_path, lods={0, 1}, combine_skeletons=True),
    "S": dict(head_dna=head_path, body_dna=body_path, lods={0}, combine_skeletons=False),
    "H": dict(head_dna=head_path, lods={1}),
    "B": dict(body_dna=body_path, lods={0}),
}
ARMS: dict[str, list[str]] = {}


def make(name, **kw):
    made = assemble(AssembleOptions(name=name, materials=False, **{**OPTIONS[name], **kw}))
    ARMS[name] = sorted({a.name for a in made["armatures"].values()})
    return made


def arms(name):
    return [bpy.data.objects[n] for n in ARMS[name]]


def char(name):
    return DH.character(arms(name)[0])


def head_arm(name):
    return next(a for a in arms(name) if a.get("mfb_head_dna"))


def role_of(arm):
    return "combined" if arm.get("mfb_role") == "combined" else arm.get("mfb_role")


def meshes(arm_list):
    return {(o.get("mfb_role", "head"), int(o["mfb_mesh_index"])): o for o in bpy.data.objects
            if o.type == "MESH" and o.parent in arm_list and "mfb_mesh_index" in o and game_lod.PROP_BUILT not in o}


def snap(arm_list, own=()):
    """What a restore must give: each assembled mesh's Basis, the DNA's shape keys, the skin weights of the DNA's
    joints and the normals; each bone's rest frame. `own`: vertex groups of the user's, left out."""
    out_ = {"meshes": {}, "bones": {}}
    for key, o in meshes(arm_list).items():
        me = o.data
        channels = dict(o.get(CHANNELS, {}))
        keys = {kb.name: MIO.key_positions(kb) for kb in (me.shape_keys.key_blocks[1:] if me.shape_keys else [])
                if kb.name in channels}
        groups = {n: w for n, w in DH._weights(o).items() if n not in own}
        normals = MIO.read(me.corner_normals, "vector", 3) if me.has_custom_normals else None
        out_["meshes"][key] = dict(basis=MIO.basis_positions(me), keys=keys, channels=channels, groups=groups,
                                   normals=normals, name=o.name)
    for a in arm_list:
        for b in a.data.bones:
            out_["bones"][(role_of(a), b.name)] = (np.array(b.matrix_local), b.length)
    return out_


def differences(a, b, tol=1e-5) -> list[str]:
    """How snapshot `a` differs from `b`, in words; [] when they match within rounding."""
    found = []
    if set(a["meshes"]) != set(b["meshes"]):
        return [f"other meshes: {sorted(set(a['meshes']) ^ set(b['meshes']))}"]
    for k, ma in a["meshes"].items():
        mb = b["meshes"][k]
        d = float(np.abs(ma["basis"] - mb["basis"]).max(initial=0.0))
        if d > tol:
            found.append(f"{ma['name']}: Basis {d:.2e} apart")
        if set(ma["keys"]) != set(mb["keys"]):
            found.append(f"{ma['name']}: shape keys {sorted(set(ma['keys']) ^ set(mb['keys']))[:4]}")
        else:
            off = max((float(np.abs(ma["keys"][n] - mb["keys"][n]).max(initial=0.0)) for n in ma["keys"]), default=0.0)
            if off > tol:
                found.append(f"{ma['name']}: shape keys {off:.2e} apart")
        if sorted(ma["channels"].values()) != sorted(mb["channels"].values()):
            found.append(f"{ma['name']}: other channels")
        if set(ma["groups"]) != set(mb["groups"]):
            found.append(f"{ma['name']}: vertex groups {sorted(set(ma['groups']) ^ set(mb['groups']))[:4]}")
        else:
            bad = [n for n in ma["groups"] if not (np.array_equal(ma["groups"][n][0], mb["groups"][n][0])
                                                    and np.allclose(ma["groups"][n][1], mb["groups"][n][1], atol=1e-6))]
            if bad:
                found.append(f"{ma['name']}: weights of {bad[:4]}")
        if (ma["normals"] is None) != (mb["normals"] is None):
            found.append(f"{ma['name']}: custom normals on one only")
        elif ma["normals"] is not None:
            n = float(np.abs(ma["normals"] - mb["normals"]).max(initial=0.0))
            if n > 1e-3:
                found.append(f"{ma['name']}: normals {n:.2e} apart")
    if set(a["bones"]) != set(b["bones"]):
        found.append(f"bones {sorted(set(a['bones']) ^ set(b['bones']))[:4]}")
    else:
        off = max(float(np.abs(a["bones"][k][0][:3, 3] - b["bones"][k][0][:3, 3]).max()) for k in a["bones"])
        turn = max(float(np.abs(a["bones"][k][0][:3, :3] - b["bones"][k][0][:3, :3]).max()) for k in a["bones"])
        length = max(abs(a["bones"][k][1] - b["bones"][k][1]) for k in a["bones"])
        if off > tol or length > tol or turn > max(tol, DH.TURNED if tol else 0.0):
            found.append(f"bones {off:.2e} apart, axes {turn:.2e}, lengths {length:.2e}")
    return found


def reference(name, version):
    """A snapshot of the character assembled from the version's files with the same options."""
    opts = dict(OPTIONS[name])
    if "head" in version.files:
        opts["head_dna"] = str(version.file("head"))
    if "body" in version.files:
        opts["body_dna"] = str(version.file("body"))
    made = assemble(AssembleOptions(name=f"REF_{name}", materials=False, face_board=False, body_rig=False, **opts))
    ref_arms = list({a.name: a for a in made["armatures"].values()}.values())
    shot = snap(ref_arms)
    remove_collection(made["collection"])
    return shot


def remove_collection(coll):
    for c in list(coll.children_recursive) + [coll]:
        for o in list(c.objects):
            data = o.data
            bpy.data.objects.remove(o)
            if data is not None and data.users == 0:
                (bpy.data.meshes if isinstance(data, bpy.types.Mesh) else bpy.data.armatures).remove(data)
    for c in list(coll.children_recursive) + [coll]:
        bpy.data.collections.remove(c)


def keyframes(id_data) -> list:
    """Every animation key of an ID: (data path, index, (frame, value))."""
    ad = id_data.animation_data
    act = ad.action if ad else None
    if act is None:
        return []
    if hasattr(act, "layers") and hasattr(ad, "action_slot"):          # Blender 4.4 and later: layered actions
        from bpy_extras import anim_utils
        bag = anim_utils.action_get_channelbag_for_slot(act, ad.action_slot)
        curves = bag.fcurves if bag else []
    else:
        curves = act.fcurves
    return [(fc.data_path, fc.array_index, tuple(k.co)) for fc in curves for k in fc.keyframe_points]


def dna_files(name):
    return {role: Path(p.path) for role, p in char(name).parts.items()}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def working_copies():
    return sorted(p.name for p in out.glob("*.dna"))


# --------------------------------------------------------------------------- the panel's list


def pick(name, note=None):
    """Make `name` the History panel's character; with `note`, choose its newest version with that note."""
    st = ctx.scene.mfb_history
    st.armature = head_arm(name) if any(a.get("mfb_head_dna") for a in arms(name)) else arms(name)[0]
    DH.refresh(ctx)
    if note is not None:
        st.index = next(i for i, v in enumerate(st.versions) if v.note == note)
    return st


def version(name, note):
    return next(v for v in DH.versions(char(name)) if v.note == note)


def run(op, **kw):
    """An operator's result, or the text of the ERROR it reported (which raises in the background)."""
    try:
        return op(**kw), ""
    except RuntimeError as exc:
        return None, str(exc)


# --------------------------------------------------------------------------- edits, as the editors make them


def st():
    return ctx.scene.mfb_expr


def head():
    return XU._head_mesh(head_arm("M"))


def pick_expr(name):
    st().expr_index = [e.name for e in st().expressions].index(name)


def control(name):
    return next(e.control for e in st().expressions if e.name == name)


def sculpt_and_apply(name, move):
    pick_expr(name)
    st().mode = "EXPRESSION"
    if bpy.ops.mfb.expr_sculpt() != {"FINISHED"}:
        raise RuntimeError(f"Sculpt Expression refused {name}")
    obj = next(o for o in ctx.scene.objects if o.get("mfb_sculpt_for") == control(name))
    co = MIO.positions(obj.data)
    co[co[:, 2] < np.percentile(co[:, 2], 25), 1] -= move
    MIO.set_positions(obj.data, co)
    obj.data.update()
    name = obj.name
    bpy.ops.mfb.expr_apply_sculpt()
    if name in bpy.data.objects:
        bpy.data.objects.remove(bpy.data.objects[name])


def by_hand(name):
    """Change the character's DNA files and its scene by hand, as no editor would: every mesh, a shape key, a weight
    and a bone; one shape key deleted."""
    c = char(name)
    for role, part in c.parts.items():
        dna = pose_ui.working_dna(part.arm, part.kind)
        mi = next(i for i, m in enumerate(dna.meshes) if m is not None)
        dna.meshes[mi].positions = dna.meshes[mi].positions + np.float32([0.1, 0.0, 0.0])
        dna.definition.neutral_translations[1] = np.asarray(dna.definition.neutral_translations[1]) + 0.5
        pose_ui._write_working_copies([(part.arm, part.kind)])
    for o in meshes(c.armatures).values():
        me = o.data
        if me.shape_keys:
            keys = me.shape_keys.key_blocks
            MIO.set_key_positions(keys[0], MIO.key_positions(keys[0]) + np.float32([0, 0, 0.001]))
            if len(keys) > 2:
                MIO.set_key_positions(keys[1], MIO.key_positions(keys[1]) + np.float32([0.002, 0, 0]))
                o.shape_key_remove(keys[len(keys) - 1])
        MIO.set_positions(me, MIO.positions(me) + np.float32([0, 0, 0.001]))
        if o.vertex_groups:
            o.vertex_groups[0].add([0], 0.123, "REPLACE")
        me.update()
    a = c.armatures[0]
    ctx.view_layer.objects.active = a
    bpy.ops.object.mode_set(mode="EDIT")
    eb = a.data.edit_bones[len(a.data.edit_bones) // 2]
    eb.translate(Vector((0.0, 0.0, 0.01)))
    bpy.ops.object.mode_set(mode="OBJECT")


try:
    if not bpy.app.background:
        raise RuntimeError("run this test in the background (blender -b): undo stops a test runner in a window")
    reset_scene()
    mfb.register()
    check("DNA History is in the MetaHuman menu and the sidebar",
          ("MFB_PT_history", "DNA History", "RECOVER_LAST") in menu.TOOLS and hasattr(bpy.types, "MFB_PT_history"))

    # ------------------------------------------------------------------ M: save, edit everything, restore
    make("M")
    pick("M")
    done, why = run(bpy.ops.mfb.history_save, note="unsaved")
    check("Save Version refused while the .blend file isn't saved", done is None and "Save the .blend" in why, why)
    bpy.ops.wm.save_as_mainfile(filepath=str(BLEND))

    M = head_arm("M")
    lod0 = XU._head_mesh(M)
    mine = lod0.shape_key_add(name="Mine", from_mix=False)
    offset = np.zeros((len(lod0.data.vertices), 3), np.float32)
    offset[:200, 1] = 0.002
    MIO.set_key_positions(mine, MIO.key_positions(lod0.data.shape_keys.key_blocks[0]) + offset)
    group = lod0.vertex_groups.new(name="MyGroup")
    group.add(list(range(100)), 0.5, "REPLACE")
    mine.value = 0.0
    mine.keyframe_insert("value", frame=1)
    mine.value = 1.0
    mine.keyframe_insert("value", frame=10)
    M.pose.bones["head"].rotation_quaternion = (0.99, 0.1, 0.0, 0.0)
    M.pose.bones["head"].keyframe_insert("rotation_quaternion", frame=5)
    bpy.ops.mesh.primitive_cube_add(size=0.2)
    cloth = ctx.active_object
    cloth.name = "Cloth"
    cloth.parent = M
    cloth.modifiers.new("Armature", "ARMATURE").object = M
    cloth.vertex_groups.new(name="head").add(list(range(8)), 1.0, "REPLACE")
    cloth_before = MIO.positions(cloth.data)
    anim_before = keyframes(lod0.data.shape_keys) + keyframes(M)
    bpy.ops.wm.save_mainfile()

    pick("M")
    files0 = {r: digest(p) for r, p in dna_files("M").items()}
    done, _ = run(bpy.ops.mfb.history_save, note="start")
    start = version("M", "start")
    check("Save Version: a byte copy of the head and the body DNA, listed with its note",
          done == {"FINISHED"} and {r: digest(start.file(r)) for r in start.files} == files0
          and ctx.scene.mfb_history.versions[0].note == "start", start.path)
    check("the character carries the id that names the folder", all(a.get(DH.PROP_ID) for a in arms("M"))
          and start.path.parent.name == M[DH.PROP_ID])

    st().armature = M
    bpy.ops.mfb.expr_refresh()
    graph = XU._graph(M)
    names = {e.name: e for e in st().expressions}
    bare = next((e.name for e in sorted(st().expressions, key=lambda e: (e.name != "eyeLidPressL", e.is_psd))
                 if not X.channels_for(XU._dna(M), e.control) and XU._poseable(M, graph, e.control)), None)
    sculpt_and_apply("jawOpen", 0.003)                                          # an expression
    n_keys = len(head().data.shape_keys.key_blocks)
    if bare:
        sculpt_and_apply(bare, 0.003)                                           # one that adds a shape key
    added = bare and len(head().data.shape_keys.key_blocks) == n_keys + 1
    bpy.ops.mfb.expr_neutral()
    st().mode, st().match_joints = "NEUTRAL", False
    st().neck = "FREE"                  # this head's neck doesn't meet the archetype body's
    XU._set_basis(head(), XU._basis_coords(head()) + np.float32([0, 0, 0.001]))
    bpy.ops.mfb.expr_apply_neutral()                                            # the neutral, 1 mm up
    st().mode, st().match_joints = "JOINTS", True
    bpy.ops.mfb.expr_match_joints()                                             # the joints
    jaw = head().vertex_groups.get("FACIAL_C_Jaw") or next(g for g in head().vertex_groups if g.name != "MyGroup")
    jaw_verts = DH._weights(head())[jaw.name][0][:50].tolist()
    jaw.add(jaw_verts, 0.3, "REPLACE")
    bpy.ops.mfb.expr_apply_skin()                                               # the skin weights
    ps = ctx.scene.mfb_pose
    ps.armature, ps.kind = M, "body"
    pose_ui.refresh_lists(ctx)
    ps.solver_index, ps.pose_index = 0, 0
    bpy.ops.mfb.pose_scale(value=0.5)                                           # a body pose
    edited = {r: digest(p) for r, p in dna_files("M").items()}
    ref = reference("M", start)
    before_restore = snap(arms("M"), own={"MyGroup"})
    check("the edits changed both DNA files and the scene",
          all(edited[r] != files0[r] for r in files0) and differences(before_restore, ref) and (added or not bare),
          f"{len(differences(before_restore, ref))} differences; an added shape key: {bare}")

    bpy.ops.wm.save_mainfile()
    path_before = {r: p for r, p in dna_files("M").items()}
    pick("M", "start")
    bpy.ops.ed.undo_push(message="before Restore")
    done, why = run(bpy.ops.mfb.history_restore, save_first=True)
    files = dna_files("M")
    check("Restore: the DNA files are byte copies of the version, in new working copies",
          done == {"FINISHED"} and all(digest(files[r]) == digest(start.file(r)) for r in files)
          and all(files[r] != path_before[r] and files[r].parent == out for r in files), why or files)
    restored = snap(arms("M"), own={"MyGroup"})
    diff = differences(restored, ref)
    check("the meshes, shape keys, skin weights, normals and bones match a character assembled from the version",
          not diff, diff[:6])
    lod0 = XU._head_mesh(head_arm("M"))
    keys = lod0.data.shape_keys.key_blocks
    kept = np.abs(MIO.key_positions(keys["Mine"]) - MIO.key_positions(keys[0]) - offset).max()
    check("the edit that added a shape key is gone, with its channel", not bare or (
          all(kb.name != bare for kb in keys) and sorted(dict(lod0[CHANNELS]).values())
          == sorted(ref["meshes"][("head", int(lod0["mfb_mesh_index"]))]["channels"].values())), bare)
    anim_after = keyframes(lod0.data.shape_keys) + keyframes(head_arm("M"))
    cloth = bpy.data.objects["Cloth"]
    check("the user's own shape key keeps its offset, their vertex group, animation keys and clothes stay",
          kept < 1e-6 and DH._weights(lod0)["MyGroup"][0].tolist() == list(range(100))
          and anim_after == anim_before and np.array_equal(MIO.positions(cloth.data), cloth_before)
          and cloth.parent == head_arm("M"), f"Mine {kept:.1e} off its offset")
    listed = DH.versions(char("M"))
    before = next((v for v in listed if v.note.startswith("Before restoring")), None)
    check("the state before was saved as a version first",
          before is not None and all(digest(before.file(r)) == edited[r] for r in edited),
          [v.note for v in listed])

    # undo, redo, save and reopen
    restored_files = {r: p for r, p in dna_files("M").items()}
    bpy.ops.ed.undo_push(message="Restore")
    bpy.ops.ed.undo()
    back = snap(arms("M"), own={"MyGroup"})
    check("Ctrl+Z: the DNA files and the scene from before the restore",
          dna_files("M") == path_before and not differences(back, before_restore),
          differences(back, before_restore)[:4])
    bpy.ops.ed.redo()
    diff = differences(snap(arms("M"), own={"MyGroup"}), ref)
    check("redo: the restored files and scene again", dna_files("M") == restored_files and not diff,
          diff[:4] or dna_files("M"))
    bpy.ops.wm.save_mainfile()
    bpy.ops.wm.open_mainfile(filepath=str(BLEND))
    lod0 = XU._head_mesh(head_arm("M"))
    mi = int(lod0["mfb_mesh_index"])
    dna = read_dna(dna_files("M")["head"], meshes={mi})
    space = rig.character_space(head_arm("M"), dna)
    apart = float(np.abs(space.points(dna.meshes[mi].positions) - MIO.basis_positions(lod0.data)).max())
    check("saved and reopened: the DNA file and the scene still match, and the list is read again",
          dna_files("M") == restored_files and apart < 1e-6 and len(ctx.scene.mfb_history.versions) == 2,
          f"{apart:.1e}, {len(ctx.scene.mfb_history.versions)} versions")

    # an edit after the restore leaves the version alone
    start = version("M", "start")
    kept_files = {r: digest(start.file(r)) for r in start.files}
    st().armature = head_arm("M")
    bpy.ops.mfb.expr_refresh()
    sculpt_and_apply("jawOpen", 0.004)
    check("an edit after a restore changes its own working copy, not the version",
          {r: digest(start.file(r)) for r in start.files} == kept_files
          and digest(dna_files("M")["head"]) != kept_files["head"])

    # a failure while writing the files, and one while changing the scene
    for what, patch in (("writing the files", mock.patch.object(pose_ui.shutil, "copyfile",
                                                                side_effect=OSError("disk full"))),
                        ("changing the scene", mock.patch.object(
                            DH.build, "refresh_normals", side_effect=[True, True, RuntimeError("out of memory")]))):
        pick("M", "start")
        shot, paths, copies = snap(arms("M"), own={"MyGroup"}), dna_files("M"), working_copies()
        with patch:
            done, why = run(bpy.ops.mfb.history_restore, save_first=False)
        diff = differences(snap(arms("M"), own={"MyGroup"}), shot, tol=0.0)
        check(f"a failure while {what}: refused, nothing changed, no file left behind",
              done is None and not diff and dna_files("M") == paths and working_copies() == copies,
              why if diff == [] else diff[:4])

    # ------------------------------------------------------------------ S, H, B: by hand, then restore
    for name in ("S", "H", "B"):
        make(name)
        bpy.ops.wm.save_mainfile()
        pick(name)
        bpy.ops.mfb.history_save(note="first")
        first = version(name, "first")
        others = {n: snap(arms(n)) for n in ARMS if n != name}
        by_hand(name)
        pick(name, "first")
        done, why = run(bpy.ops.mfb.history_restore, save_first=False)
        files = dna_files(name)
        diff = differences(snap(arms(name)), reference(name, first))
        what = {"S": "two skeletons", "H": "a head with only LOD 1", "B": "a body alone"}[name]
        check(f"{what}: Restore gives what assembling the version gives, the files byte copies of it",
              done == {"FINISHED"} and not diff and all(digest(files[r]) == digest(first.file(r)) for r in files),
              why or diff[:6])
        moved = [n for n, shot in others.items() if differences(snap(arms(n)), shot, tol=0.0)]
        check(f"{what}: no other character changed", not moved, moved)

    # ------------------------------------------------------------------ the character's own DNA file is gone
    first = version("B", "first")
    for save_first in (True, False):
        dna_files("B")["body"].unlink()                 # deleted, or left behind when the project moved
        count = len(DH.versions(char("B")))
        pick("B", "first")
        done, why = run(bpy.ops.mfb.history_restore, save_first=save_first)
        file = dna_files("B")["body"]
        check(f"the character's DNA file is gone, Save the current state first {'on' if save_first else 'off'}: "
              f"Restore puts the version's back", done == {"FINISHED"} and file.is_file()
              and digest(file) == digest(first.file("body")), why.strip() or file)
        if save_first:
            status = ctx.scene.mfb_history.status
            check("and it says that the state before, which has no file to save, wasn't saved as a version",
                  "wasn't saved" in status and "missing" in status and len(DH.versions(char("B"))) == count, status)

    # ------------------------------------------------------------------ refused
    obj = next(iter(meshes(arms("H")).values()))
    twin = obj.copy()
    ctx.scene.collection.objects.link(twin)
    pick("H", "first")
    done, why = run(bpy.ops.mfb.history_restore, save_first=False)
    check("refused: mesh data shared with another object", done is None and "shares its mesh data" in why, why)
    bpy.data.objects.remove(twin)
    paths = dna_files("H")
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.verts.ensure_lookup_table()
    bm.verts.remove(bm.verts[0])
    bm.to_mesh(obj.data)
    bm.free()
    done, why = run(bpy.ops.mfb.history_restore, save_first=False)
    check("refused: a mesh whose topology changed, nothing changed", done is None and "topology" in why
          and dna_files("H") == paths, why)
    first = version("H", "first")
    first.file("head").chmod(0o666)
    first.file("head").unlink()
    pick("H", "first")
    done, why = run(bpy.ops.mfb.history_restore, save_first=False)
    item = ctx.scene.mfb_history.versions[ctx.scene.mfb_history.index]
    check("refused: a version that lost a file, listed with the reason", done is None and "missing" in why
          and "missing" in item.problem, why)
    done, _ = run(bpy.ops.mfb.history_delete)
    check("Delete removes it", done == {"FINISHED"} and not first.path.exists()
          and not any(v.note == "first" for v in DH.versions(char("H"))))
except Exception:
    traceback.print_exc()
    results.append(False)
print(f"RESULT {sum(results)}/{len(results)} passed")
sys.exit(0 if results and all(results) else 1)
