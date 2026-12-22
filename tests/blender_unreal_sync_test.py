"""Headless test of Send to Unreal (#94), with a stand-in Unreal Editor (tests/fake_unreal.py):
blender -b --factory-startup --python tests/blender_unreal_sync_test.py -- <folder with SKM_Face.dna, SKM_Body.dna> <out>

Assembles a character, then: Send to Unreal is off until it is allowed; with no editor open it says how to turn
Remote Execution on; Find Unreal picks the project; a send exports into the project's Saved folder and the editor
makes the skeletal mesh with its DNA and the face animation; a second send updates the same assets; and a project
that isn't open, a folder Unreal can't use, or unsaved assets in Unreal each stop it with the reason in the panel.
"""
import json
import random
import sys
import tempfile
import traceback
from pathlib import Path

import bpy

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "addon"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _testutil import reset_scene  # noqa: E402
import fake_unreal as F  # noqa: E402
import mfb  # noqa: E402
from mfb.blender import rig, unreal_sync  # noqa: E402
from mfb.blender.assemble import AssembleOptions, assemble, scan_folder  # noqa: E402

folder, out = sys.argv[sys.argv.index("--") + 1:][:2]
out = Path(out); out.mkdir(parents=True, exist_ok=True)
reset_scene()
mfb.register()
results = []


def check(label, cond, detail=""):
    results.append(bool(cond)); print(f"[{'PASS' if cond else 'FAIL'}] {label}{' - ' + str(detail) if detail else ''}")


def op(fn, **kw):
    """Run an operator: (result, the error it reported or "")."""
    try:
        return fn(**kw), ""
    except RuntimeError as exc:        # an operator that reports an error raises in background mode
        return {"CANCELLED"}, str(exc)


def lines(st):
    return [(ln.level, ln.text) for ln in st.lines]


try:
    work = Path(tempfile.mkdtemp(prefix="sync_", dir=out))
    scan = scan_folder(folder)
    res = assemble(AssembleOptions(head_dna=scan.head, body_dna=scan.body, name="Ada", materials=False))
    arm = res["armatures"]["head"]
    board = bpy.data.objects[arm[rig.PROP_BOARD_NAME]]
    sc = bpy.context.scene
    sc.frame_start, sc.frame_end = 1, 10
    jaw = board.pose.bones["CTRL_C_jaw"]
    sc.frame_set(1); jaw.location.y = 0; jaw.keyframe_insert("location", index=1, frame=1)
    sc.frame_set(10); jaw.location.y = board["mfb_board_unit"]; jaw.keyframe_insert("location", index=1, frame=10)
    st = sc.mfb_unreal_sync
    wm = bpy.context.window_manager

    check("the panel sits in Export to Unreal", getattr(bpy.types, "MFB_PT_send_to_unreal", None) is not None
          and bpy.types.MFB_PT_send_to_unreal.bl_parent_id == "MFB_PT_export")
    check("defaults: the folder under /Game/, everything sent, the project left to find",
          st.folder == "/Game/MetaHumanForBlender" and st.character and st.dna and st.animation and st.project == "")

    group = ("239.0.0.1", random.randint(20000, 40000))     # not Unreal's port: an open Unreal isn't disturbed
    unreal_sync.LINK["group"] = group
    root = work / "Proj"
    staging = root / "Saved" / "MetaHumanForBlender" / "Ada"

    # --- off until allowed
    r, msg = op(bpy.ops.mfb.send_to_unreal, armature=arm.name)
    check("off by default: refused, and nothing is written", r == {"CANCELLED"} and "Allow Send to Unreal" in msg
          and not root.exists() and not wm.mfb_allow_unreal_sync, msg.strip())
    r, msg = op(bpy.ops.mfb.find_unreal)
    check("Find Unreal is off too", r == {"CANCELLED"} and "Allow Send to Unreal" in msg, msg.strip())
    wm.mfb_allow_unreal_sync = True

    if not F.multicast_works(group):
        print("[SKIP] this system doesn't deliver multicast on 127.0.0.1: the sends didn't run")
    else:
        r, msg = op(bpy.ops.mfb.send_to_unreal, armature=arm.name)
        check("no editor open: says how to turn Remote Execution on, in the panel too", r == {"CANCELLED"}
              and "Enable Remote Execution" in msg and lines(st)[0][0] == "ERROR" and not root.exists(), msg.strip())
        project = F.Project("Proj", str(root))
        with F.FakeEditor(project, group, unreal_module=F.make_module(project)) as editor, \
                F.FakeEditor(F.Project("Other", str(work / "Other")), group, answer_pings=False):
            r, msg = op(bpy.ops.mfb.find_unreal)
            check("Find Unreal lists the editor and picks its project", r == {"FINISHED"} and st.project == "Proj"
                  and lines(st) == [("OK", "Open: Proj (Unreal 5.7.0)")], lines(st))

            # --- a first send
            r, msg = op(bpy.ops.mfb.send_to_unreal, armature=arm.name)
            files = sorted(p.name for p in staging.iterdir()) if staging.exists() else []
            check("a send finishes", r == {"FINISHED"}, msg.strip() or lines(st))
            check("it exports into the project's Saved folder, with the manifest and both Unreal scripts",
                  {"Ada.fbx", "Ada_head.dna", "Ada_body.dna", "Ada_face_curves.json", "mfb_import_face_curves.py",
                   "mfb_unreal_sync.py", "send.json", "send_result.json"} <= set(files), files)
            man = json.loads((staging / "send.json").read_text(encoding="utf-8"))
            check("the manifest names the folder <Folder>/<name> and every file",
                  man["folder"] == "/Game/MetaHumanForBlender/Ada" and man["name"] == "Ada"
                  and all(man[k] and Path(man[k]).is_file() for k in ("fbx", "head_dna", "body_dna", "face_curves",
                                                                       "face_script")), man)
            check("the scripts are the add-on's own", (staging / "mfb_unreal_sync.py").read_bytes() ==
                  (ROOT / "addon/mfb/ue/mfb_unreal_sync.py").read_bytes())
            mesh = project.asset("/Game/MetaHumanForBlender/Ada/Ada")
            anim = project.asset("/Game/MetaHumanForBlender/Ada/Ada_FaceAnim")
            curves = json.loads((staging / "Ada_face_curves.json").read_text(encoding="utf-8"))["curves"]
            check("Unreal made the skeletal mesh with the head DNA on it", isinstance(mesh, F.SkeletalMesh)
                  and mesh.dna is not None and project.dna[-1][0] == "Ada_head.dna", project.dna)
            jaw_keys = anim.curves.get("CTRL_expressions_jawOpen", []) if anim else []
            check("... and the face animation, with every curve, the jaw opening", isinstance(anim, F.AnimSequence)
                  and len(anim.curves) == len(curves) and len(jaw_keys) == 10 and abs(jaw_keys[-1][1] - 1) < 0.02,
                  f"{len(anim.curves) if anim else 0} of {len(curves)} curves")
            check("the editor ran one command, as a script", [m for m, _ in editor.commands] == ["ExecuteFile"])
            text = " / ".join(t for _, t in lines(st))
            check("the panel says what was sent", "skeletal mesh, new" in text and "Ada_head.dna on Ada" in text
                  and "Ada_FaceAnim" in text and "Done in" in text, text)

            # --- sending again updates
            assets = set(project.assets)
            st.animation = False
            st.project = "proj"
            r, msg = op(bpy.ops.mfb.send_to_unreal, armature=arm.name)
            check("a second send (project name in other case) finishes", r == {"FINISHED"}, msg.strip())
            check("... and updates the same assets, adding none", set(project.assets) == assets and
                  project.asset("/Game/MetaHumanForBlender/Ada/Ada") is mesh and mesh.imports == 2
                  and mesh.dna is not None, sorted(set(project.assets) - assets))
            check("... without Face Animation, the animation is left as it was", len(anim.curves) == len(curves)
                  and json.loads((staging / "send.json").read_text())["face_curves"] is None)
            st.animation = True

            # a send whose wait was dropped (another file opened while it ran) blocks only while it runs
            import types as _t
            stale = _t.SimpleNamespace(done=False, rig="Old")
            unreal_sync._RUNNING[:] = [stale]
            r, msg = op(bpy.ops.mfb.send_to_unreal, armature=arm.name)
            check("a send still running stops another", r == {"CANCELLED"} and "still running" in msg, msg.strip())
            stale.done = True
            r, msg = op(bpy.ops.mfb.send_to_unreal, armature=arm.name)
            check("... and once it is done, it doesn't", r == {"FINISHED"}, msg.strip())
            unreal_sync._RUNNING.clear()

            # --- what stops a send
            imports, commands = mesh.imports, len(editor.commands)
            st.project = "Nope"
            r, msg = op(bpy.ops.mfb.send_to_unreal, armature=arm.name)
            check("a project that isn't open: refused, naming the one that is", r == {"CANCELLED"}
                  and "open: Proj" in msg and mesh.imports == imports, msg.strip())
            st.project = "Proj"
            st.folder = "/Game/My Characters"
            stamp = (staging / "Ada.fbx").stat().st_mtime_ns
            r, msg = op(bpy.ops.mfb.send_to_unreal, armature=arm.name)
            check("a folder Unreal can't use: refused before anything is exported", r == {"CANCELLED"}
                  and "Folder" in msg and (staging / "Ada.fbx").stat().st_mtime_ns == stamp
                  and len(editor.commands) == commands, msg.strip())
            st.folder = "/Game/MetaHumanForBlender/"
            project.dirty.add("/Game/MetaHumanForBlender/Ada/Ada_FaceAnim")
            r, msg = op(bpy.ops.mfb.send_to_unreal, armature=arm.name)
            check("unsaved changes in Unreal: Unreal's reason, and the mesh isn't reimported", r == {"CANCELLED"}
                  and "unsaved changes" in msg and mesh.imports == imports and lines(st)[-1][0] == "ERROR",
                  msg.strip())
            project.dirty.clear()
            st.character = st.dna = st.animation = False
            r, msg = op(bpy.ops.mfb.send_to_unreal, armature=arm.name)
            check("nothing turned on: refused", r == {"CANCELLED"} and "nothing to send" in msg, msg.strip())
            st.character = st.dna = st.animation = True

            # --- meshes on extra bones go to Unreal as a skeletal mesh of their own
            r, msg = op(bpy.ops.mfb.add_extra_bones, armature=arm.name, preset="TAIL")
            bpy.ops.mesh.primitive_uv_sphere_add(
                radius=0.1, location=arm.matrix_world @ arm.data.bones["tail_03"].head_local)
            bpy.context.object.name = "TailMesh"
            r, msg = op(bpy.ops.mfb.bind_extra_bones, armature=arm.name, chain="tail")
            check("a tail is bound to extra bones", r == {"FINISHED"}, msg)
            r, msg = op(bpy.ops.mfb.send_to_unreal, armature=arm.name)
            man = json.loads((staging / "send.json").read_text(encoding="utf-8"))
            check("the manifest names the extra part's file", r == {"FINISHED"}
                  and man.get("extra_part") and Path(man["extra_part"]).name == "Ada_extra_part.fbx"
                  and Path(man["extra_part"]).is_file(), msg or man.get("extra_part"))
            part = project.asset("/Game/MetaHumanForBlender/Ada/Ada_extra_part")
            check("... and Unreal has a second skeletal mesh, said in the panel", isinstance(part, F.SkeletalMesh)
                  and part is not mesh and any("Ada_extra_part (skeletal mesh of the extra bones, new)" in t
                                               for _, t in lines(st)), lines(st))

        # --- an editor that holds the DNA as Unreal 5.9 does
        newer = F.Project("Proj", str(root), dna_class=F.DNAAssetUserData)
        with F.FakeEditor(newer, group, unreal_module=F.make_module(newer)):
            r, msg = op(bpy.ops.mfb.send_to_unreal, armature=arm.name)
            mesh = newer.asset("/Game/MetaHumanForBlender/Ada/Ada")
            check("Unreal 5.9's way to hold the DNA: listed as sent, with no warning", r == {"FINISHED"}
                  and isinstance(mesh.dna, F.DNAAssetUserData) and not any(lv == "WARNING" for lv, _ in lines(st))
                  and any("Ada_head.dna on Ada" in t for _, t in lines(st)), msg or lines(st))

    mfb.unregister()
    check("unregistering removes the settings and the panel", not hasattr(bpy.types.Scene, "mfb_unreal_sync")
          and not hasattr(bpy.types, "MFB_PT_send_to_unreal")
          and not hasattr(bpy.types.WindowManager, "mfb_allow_unreal_sync"))
except Exception:
    traceback.print_exc()
    results.append(False)

print(f"\n{sum(results)}/{len(results)} passed")
sys.exit(0 if results and all(results) else 1)
