"""Headless test of the Eyes and Mouth Fit Check and Fit Lids (Expression Editor, Neutral Pose tab).

blender -b --factory-startup --python tests/blender_eye_mouth_fit_test.py -- <head.dna with blend shapes> <out_dir>

On the head as assembled, nothing is found. A neutral edit that lifts the left upper lid 1 mm off the eyeball
(applied with Eyes and Teeth Follow off) shows a 1 mm gap at rest; clicking its line colours the head, blue on that
lid; a line of another pose shows that pose on the face. Fit Lids refuses while the Basis has an edit not applied,
changing nothing; then puts the lid back: the check finds nothing, the eyeballs and their joints didn't move, the
lower LODs followed. Undo takes Fit Lids back, the DNA too. A reference that can't be found is refused, the list as it
was. Clear takes the colours off, and Export to Unreal's copy leaves them out. After reopening the file, drawing the
panel reads no DNA file, and it draws with the file gone.
"""
import sys
import traceback
from pathlib import Path
from types import SimpleNamespace as NS
from unittest import mock

import bpy
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "addon"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _testutil import reset_scene  # noqa: E402
import mfb  # noqa: E402
from mfb.blender import eye_mouth_fit as EM, expression_ui as XU, pose_ui, rig  # noqa: E402
from mfb.blender.assemble import AssembleOptions, assemble  # noqa: E402
from mfb.core import eye_mouth_fit as F, wrap as W  # noqa: E402

head_path, out = sys.argv[sys.argv.index("--") + 1:][:2]
out = Path(out)
out.mkdir(parents=True, exist_ok=True)
results = []
ctx = bpy.context


def check(label, cond, detail=""):
    results.append(bool(cond))
    detail = str(detail)
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{' - ' + detail if detail else ''}")


def run(op, **kw):
    """The operator's error, or None."""
    try:
        return None if op(**kw) == {"FINISHED"} else "cancelled"
    except RuntimeError as exc:                     # an operator's ERROR report raises in background mode
        return str(exc)


ARM = None


def arm():
    return bpy.data.objects[ARM]


def em():
    return ctx.scene.mfb_eye_mouth


def found(part, kind):
    return next(i for i in em().results if i.part == part and i.kind == kind)


def dna_points(k):
    return np.asarray(XU._dna(arm()).meshes[k].positions, np.float64).copy()


try:
    if not bpy.app.background:
        raise RuntimeError("run this test in the background (blender -b): undo stops a test runner in a window")
    reset_scene()
    mfb.register()
    bpy.ops.wm.save_as_mainfile(filepath=str(out / "eye_mouth_fit.blend"))         # working copies go next to it
    a = assemble(AssembleOptions(head_dna=head_path, materials=False, name="EMF"))["armatures"]["head"]
    ARM = a.name
    st = ctx.scene.mfb_expr
    st.armature, st.mode = a, "NEUTRAL"
    bpy.ops.mfb.expr_refresh()
    head = XU._head_mesh(a)
    mi = int(head["mfb_mesh_index"])

    # ---------------------------------------------- the panel
    panel = bpy.types.Panel.bl_rna_get_subclass_py("MFB_PT_eye_mouth_fit")
    check("a sub-panel of the Expression Editor, in the Neutral Pose tab only", panel is not None
          and panel.bl_parent_id == "MFB_PT_expression" and panel.poll(ctx)
          and (setattr(st, "mode", "EXPRESSION") or not panel.poll(ctx)))
    st.mode = "NEUTRAL"

    # ---------------------------------------------- the head as assembled
    err = run(bpy.ops.mfb.eye_mouth_check)
    check("Check Eyes and Mouth runs on the head as assembled", err is None, err)
    check("a line per lid and lip, for gaps and overlaps", len(em().results) == 2 * len(F.PARTS)
          and {i.part for i in em().results} == set(F.PARTS), len(em().results))
    check("as assembled: nothing beyond the reference, the DNA it was assembled from", all(
        i.mm <= em().tolerance for i in em().results) and "sit as in" in em().status
        and Path(em().reference_used) == Path(head_path), em().status)

    # ---------------------------------------------- a neutral edit lifts the left upper lid
    dna = XU._dna(a)
    h = W.Head(dna.meshes[mi])
    rest = dna_points(mi)
    cols = F.columns(h, rest)[0]
    lid = cols.ids[cols.parts["left upper lid"][cols.column] & ~cols.parts["left lower lid"][cols.column]]
    eye_k = F.part_mesh(dna, mi, "eyeLeft")
    eye = dna_points(eye_k)
    out_dir = rest[lid] - (eye.min(0) + eye.max(0)) / 2
    lift = np.zeros_like(rest)
    lift[lid] = out_dir / np.linalg.norm(out_dir, axis=1, keepdims=True) * 1.0 / F.mm_per_unit(dna)
    space = XU._space(a, dna)
    XU._set_basis(head, XU._basis_coords(head) + XU._to_blender(space, lift))
    st.follow_eyes = False
    err = run(bpy.ops.mfb.expr_apply_neutral)
    check("the lifted lid applied as a neutral edit", err is None, err)
    eyes_before = {k: dna_points(F.part_mesh(XU._dna(a), mi, p)) for k, p in (("l", "eyeLeft"), ("r", "eyeRight"))}
    err = run(bpy.ops.mfb.eye_mouth_check)
    g = found("left upper lid", F.GAP)
    check("the check finds a gap of about 1 mm on the left upper lid at rest", err is None
          and 0.85 < g.mm < 1.15 and g.pose == "rest", f"{g.mm:.3f} in {g.pose} / {err}")
    check("... beyond the tolerance, told in the status line", "beyond" in em().status
          and "left upper lid gap" in em().status, em().status)
    check("... the other lids no more than the tolerance", all(
        i.mm <= em().tolerance for i in em().results if i.part in ("right upper lid", "right lower lid")))

    # click a line: its pose shown, the head coloured
    em().index = [i.part + i.kind for i in em().results].index("left upper lid" + F.GAP)
    head = XU._head_mesh(arm())
    attr = F.owned_colours(head.data)
    check("clicking the line colours the head (its own colour attribute)", attr is not None
          and attr.name == F.COLOUR_ATTR, em().status)
    rgba = np.zeros(len(head.data.vertices) * 4, np.float32)
    attr.data.foreach_get("color", rgba)
    rgba = rgba.reshape(-1, 4)
    # where the lid went into the eyeball by a few tenths of a mm, a lift of 1 mm leaves a gap of 0.6 to 0.8 mm
    check("... blue on the lid lifted, light grey off the lids and lips", rgba[lid, 2].mean() > 0.9
          and rgba[lid, 0].mean() < 0.4 and np.allclose(rgba[h.vertex["chin"], :3], 0.35), rgba[lid].mean(0))
    blink = NS(part="left upper lid", kind=F.GAP, mm=0.5, pose="blink")
    text = EM.show(ctx, blink)
    root = arm().pose.bones.get(rig.FACE_ROOT)
    check("a line of the blink pose shows the blink on the face", root is not None
          and float(root.get("eyeBlinkL", 0.0)) == 1.0 and float(root.get("jawOpen", 0.0)) == 0.0, text)

    # ---------------------------------------------- Fit Lids
    before = dna_points(mi)
    path_before = arm()["mfb_head_dna"]
    head = XU._head_mesh(arm())
    basis = XU._basis_coords(head).copy()
    nudged = basis.copy()
    nudged[0, 0] += 0.001
    XU._set_basis(head, nudged)
    err = run(bpy.ops.mfb.eye_mouth_fit_lids)
    check("Fit Lids refuses while the Basis has an edit not applied, nothing changed",
          err is not None and "Apply Neutral" in err and arm()["mfb_head_dna"] == path_before
          and np.array_equal(dna_points(mi), before) and np.allclose(XU._basis_coords(head), nudged), err)
    XU._set_basis(head, basis)
    bpy.ops.ed.undo_push(message="Before Fit Lids")
    low = XU._dna(arm()).definition.mesh_names.index("head_lod1_mesh")
    low_before = dna_points(low)
    names = XU._dna(arm()).definition.joint_names
    inside = {names[j] for parts, _, inner in W.rigid(XU._dna(arm()), mi) if parts[0].startswith("eye")
              for j in np.flatnonzero(inner)}
    bones_before = {b.name: b.head_local.copy() for b in arm().data.bones if b.name in inside
                    or b.name == "FACIAL_L_EyelidUpperA2"}
    err = run(bpy.ops.mfb.eye_mouth_fit_lids)
    check("Fit Lids runs", err is None and "Lids fitted" in em().status, err or em().status)
    after = dna_points(mi)
    check("... the lid moved back about 1 mm", 0.8 < np.linalg.norm(after - before, axis=1)[lid].max()
          * F.mm_per_unit(XU._dna(arm())) < 1.3)
    check("... and is checked again: no lid beyond the tolerance", all(
        i.mm <= em().tolerance for i in em().results if "lid" in i.part), em().status)
    check("... the eyeballs stayed where they were", all(np.allclose(
        dna_points(F.part_mesh(XU._dna(arm()), mi, p)), eyes_before[k]) for k, p in (("l", "eyeLeft"),
                                                                                      ("r", "eyeRight"))))
    moved = {n for n, v in bones_before.items() if (arm().data.bones[n].head_local - v).length > 1e-6}
    check("... and so did the joints inside them; the lid's joints followed the lid (Match Joints on)",
          inside and moved == {"FACIAL_L_EyelidUpperA2"}, f"{sorted(inside)} / {sorted(moved)}")
    check("... the lower LODs followed (Transfer to LODs on)", st.transfer_lods
          and np.abs(dna_points(low) - low_before).max() > 1e-3, float(np.abs(dna_points(low) - low_before).max()))
    head = XU._head_mesh(arm())
    check("... the head shows what the DNA has", np.allclose(XU._to_dna(XU._space(arm(), XU._dna(arm())),
                                                                       XU._basis_coords(head)), after, atol=1e-4))
    fitted_path = arm()["mfb_head_dna"]

    # ---------------------------------------------- undo
    bpy.ops.ed.undo_push(message="Fit Lids")
    bpy.ops.ed.undo()
    check("undo takes Fit Lids back, the DNA too", arm()["mfb_head_dna"] == path_before
          and np.allclose(dna_points(mi), before), f"{Path(arm()['mfb_head_dna']).name}")
    bpy.ops.ed.redo()
    check("redo puts it back", arm()["mfb_head_dna"] == fitted_path and np.allclose(dna_points(mi), after))

    # ---------------------------------------------- refused, the list as it was
    rows = [(i.part, i.kind, i.mm) for i in em().results]
    em().reference = str(out / "no such.dna")
    err = run(bpy.ops.mfb.eye_mouth_check)
    check("a reference that can't be found is refused, the list as it was", err is not None and "Can't find" in err
          and [(i.part, i.kind, i.mm) for i in em().results] == rows, err)
    em().reference = ""

    # ---------------------------------------------- colours: Clear, and Export to Unreal leaves them out
    err = run(bpy.ops.mfb.eye_mouth_check)
    em().index = 0
    head = XU._head_mesh(arm())
    check("a line clicked colours the head again", F.owned_colours(head.data) is not None, em().status)
    copy_ = head.data.copy()
    from mfb.blender import export_ue  # noqa: E402,F401  (its check is the one used on the copy it exports)
    shown = export_ue.eye_mouth_colours(copy_)
    if shown is not None:
        copy_.color_attributes.remove(shown)
    check("Export to Unreal's copy leaves the colours out", F.COLOUR_ATTR not in copy_.color_attributes)
    bpy.data.meshes.remove(copy_)
    err = run(bpy.ops.mfb.eye_mouth_clear)
    root = arm().pose.bones.get(rig.FACE_ROOT)
    check("Clear takes the colours off and puts the face back to neutral", err is None
          and F.owned_colours(XU._head_mesh(arm()).data) is None and F.COLOUR_ATTR not in
          XU._head_mesh(arm()).data.color_attributes and float(root.get("eyeBlinkL", 0.0)) == 0.0, err)

    # ---------------------------------------------- reopened: drawing the panel reads no file
    class Layout:
        def __init__(self, calls):
            self.calls = calls

        def label(self, text="", **kw):
            self.calls.append(text)

        def operator(self, idname, **kw):
            self.calls.append(idname)

        def prop(self, *args, **kw):
            pass

        template_list = prop
        row = lambda self, align=False: self

    def draw():
        calls = []
        panel.draw(NS(layout=Layout(calls)), ctx)
        return calls
    err = run(bpy.ops.mfb.eye_mouth_check)
    calls = draw()
    check("a fresh check isn't said to be old", err is None and not any("again" in c for c in calls), calls)
    pose_ui._write_working_copies([(arm(), "head")])
    calls = draw()
    check("after an edit it is", any("DNA changed since the check" in c for c in calls), calls)
    bpy.ops.wm.save_mainfile()
    file = Path(bpy.path.abspath(arm()["mfb_head_dna"]))
    for gone in (False, True):
        if gone:
            file.rename(file.with_suffix(".away"))
        bpy.ops.wm.open_mainfile(filepath=bpy.data.filepath)
        reads = []
        with mock.patch.object(pose_ui, "read_dna", side_effect=lambda *a, **k: reads.append(a) or 1 / 0):
            calls = draw()
        check(f"reopened{', the DNA file gone' if gone else ''}: the panel reads no file, says to check again, and has "
              f"Fit Lids and Clear", not reads and any("check again" in c for c in calls)
              and calls[-2:] == ["mfb.eye_mouth_fit_lids", "mfb.eye_mouth_clear"], calls)
    err = run(bpy.ops.mfb.eye_mouth_check)
    check("... Check says which file is gone", err is not None and file.name in err and "Traceback" not in err, err)
    em().index = 1
    check("... and so does a line clicked", file.name in em().status, em().status)
except Exception:
    traceback.print_exc()
    results.append(False)

print(f"{sum(results)} passed, {len(results) - sum(results)} failed")
sys.exit(0 if all(results) else 1)
