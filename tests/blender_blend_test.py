"""Headless test of Character Blend (Expression Editor).

blender -b --factory-startup --python tests/blender_blend_test.py --
    <base head.dna> <other head.dna> <out_dir> [<body.dna>]

The base is assembled in metres (with the body when one is given, LODs 0 and 1), the other character in
centimetres. The other's neutral is edited and applied first: the blend takes what its DNA has. Then: what is
refused, and changes nothing; Preview puts the blend on the base's Basis and not in its DNA; Back to Base puts it
back; an edit made after a Preview is kept from both; Apply stores the blend as the neutral, joints and LOD 1 following;
the regions go to vertex groups, and a painted region is used as painted; the panel draws.
"""
import re
import sys
import traceback
from pathlib import Path
from types import SimpleNamespace

import bpy
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "addon"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _testutil import reset_scene  # noqa: E402
import mfb  # noqa: E402
from mfb.blender import blend as BB, expression_ui as XU, pose_ui  # noqa: E402
from mfb.blender.assemble import AssembleOptions, assemble  # noqa: E402
from mfb.core import blend as B  # noqa: E402
from mfb.core import wrap as W  # noqa: E402

base_path, other_path, out, *rest = sys.argv[sys.argv.index("--") + 1:]
body_path = rest[0] if rest else ""
out = Path(out)
out.mkdir(parents=True, exist_ok=True)
results = []
ctx = bpy.context


def check(label, cond, detail=""):
    results.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{' - ' + str(detail) if detail != '' else ''}")


def run(op, **kw):
    """The operator's error, or None ("cancelled" when it cancelled without one)."""
    try:
        return None if op(**kw) == {"FINISHED"} else "cancelled"
    except RuntimeError as exc:                     # an operator's ERROR report raises in background mode
        return str(exc)


class Drawn:
    """Stands in for a panel layout: records the operators drawn."""

    def __init__(self, log):
        self.__dict__["log"] = log

    def __getattr__(self, name):
        def call(*args, **kw):
            if name == "operator":
                self.log.append(args[0])
            return Drawn(self.log)
        return call

    def __setattr__(self, name, value):
        self.__dict__[name] = value


def basis(head):
    return XU._basis_coords(head).astype(np.float64)


try:
    reset_scene()
    mfb.register()
    bpy.ops.wm.save_as_mainfile(filepath=str(out / "blend.blend"))
    st, bs = ctx.scene.mfb_expr, ctx.scene.mfb_blend
    other = assemble(AssembleOptions(name="Other", head_dna=other_path, materials=False, blend_shapes=False,
                                     face_board=False, metres=False))["armatures"]["head"]
    base = assemble(AssembleOptions(name="Base", head_dna=base_path, body_dna=body_path, materials=False,
                                    blend_shapes=False, lods={0, 1}))["armatures"]["head"]
    ohead, head = XU._head_mesh(other), XU._head_mesh(base)
    info = W.Head(XU._dna(base).meshes[int(head["mfb_mesh_index"])])
    v = info.vertex

    # --- the other's edit, applied: a nose 1 cm longer
    st.armature, st.mode = other, "NEUTRAL"
    bpy.ops.mfb.expr_refresh()
    p = basis(ohead)
    tip = p[v["nose_tip"]]
    s = 100.0                                       # Blender units per metre: Other is in centimetres
    near = np.exp(-(np.linalg.norm(p - tip, axis=1) / (1.5 * s / 100)) ** 2)
    XU._set_basis(ohead, p + near[:, None] * [0, -1.0 * s / 100, 0])
    err = run(bpy.ops.mfb.expr_apply_neutral)
    check("the other character's longer nose is applied to its DNA", err is None, err or st.status)
    odna = XU._dna(other)

    st.armature = base
    bpy.ops.mfb.expr_refresh()
    st.match_joints, st.transfer_lods, st.follow_eyes = True, True, True
    check("Character Blend's panel is under the Expression Editor, shown with a Head Rig",
          BB.MFB_PT_character_blend.bl_parent_id == "MFB_PT_expression" and BB.MFB_PT_character_blend.poll(ctx))
    log = []
    BB.MFB_PT_character_blend.draw(SimpleNamespace(layout=Drawn(log)), ctx)
    check("the panel draws Add, Preview, Back to Base, Apply and Regions to Vertex Groups",
          log == ["mfb.blend_add", "mfb.blend_preview", "mfb.blend_reset", "mfb.blend_apply", "mfb.blend_regions"],
          log)

    # --- refused, nothing changed
    rest0, path0 = basis(head), base["mfb_head_dna"]

    def untouched():
        return np.array_equal(basis(head), rest0) and base["mfb_head_dna"] == path0

    err = run(bpy.ops.mfb.blend_preview)
    check("no other character: refused, told why", err and "Add another character" in err and untouched(), err)
    bpy.ops.mfb.blend_add()
    item = bs.others[0]
    check("Add Character picks the other head rig in the scene", item.armature == other, item.armature)
    check("the base can't be picked in the list", not BB._other_poll(item, base) and BB._other_poll(item, other))
    for r in B.REGIONS:
        setattr(item, r, 0.0)
    err = run(bpy.ops.mfb.blend_apply)
    check("every mix at 0: refused", err and "Every mix is 0" in err and untouched(), err)
    item.armature = base
    item.nose = 1.0
    err = run(bpy.ops.mfb.blend_preview)
    check("the base in the list: refused", err and "is the base" in err and untouched(), err)
    item.armature = other
    held = other["mfb_head_dna"]
    other["mfb_head_dna"] = body_path or base_path
    pose_ui.forget_dna(other, "head")
    err = run(bpy.ops.mfb.blend_preview)
    ok = err and (("has no head_lod0_mesh" in err) if body_path else True) and untouched()
    other["mfb_head_dna"] = held
    pose_ui.forget_dna(other, "head")
    check("a character whose DNA has no such head: refused" if body_path else "(no body DNA: refusal skipped)",
          ok, err)

    # --- Preview: Nose at 1, nothing else
    mi, k = int(head["mfb_mesh_index"]), int(ohead["mfb_mesh_index"])
    dna = XU._dna(base)
    space = XU._space(base, dna)
    od = XU._dna(other).descriptor
    check("the two DNAs have the same axes and units (so the expected blend is plain arithmetic)",
          (od.coordinate_system, od.translation_unit) == (dna.descriptor.coordinate_system,
                                                          dna.descriptor.translation_unit))
    raw = XU._dna(other).meshes[k].positions.astype(np.float64)
    theirs = raw + (dna.meshes[mi].positions[info.seam].mean(0) - raw[info.seam].mean(0))
    want_tip = space.points(theirs[v["nose_tip"]][None])[0]
    err = run(bpy.ops.mfb.blend_preview)
    b = basis(head)
    ears = [v[n] for n in v if n.startswith("ear_")]
    check("Preview, Nose at 1: the nose tip takes the other's (its applied edit included), lined up at the neck",
          err is None and np.abs(b[v["nose_tip"]] - want_tip).max() < 1e-5, err or
          f"{np.abs(b[v['nose_tip']] - want_tip).max():.2e}")
    still = ears + [v["eye_in_l"], v["eye_out_r"], v["mouth_l"]]
    check("  the ears, the eyes, the mouth and the neck edge stay (under 0.1 mm)",
          np.abs(b[still] - rest0[still]).max() < 1e-4 and np.abs(b[info.seam] - rest0[info.seam]).max() < 1e-6,
          f"{np.abs(b[still] - rest0[still]).max():.1e} m")
    check("  the DNA doesn't change, the preview is marked", base["mfb_head_dna"] == path0
          and BB.basis_state(head, XU._dna(base).meshes[mi], space) == "PREVIEW", st.status)
    said = re.search(r"up to ([\d.]+) cm", st.status)
    tip_cm = np.linalg.norm(want_tip - rest0[v["nose_tip"]]) * 100
    check("  the status says how far it moved, in cm", said and abs(float(said[1]) - tip_cm) < 0.5 + tip_cm * 0.5,
          f"{st.status} (the tip moved {tip_cm:.2f} cm)")
    item.eyes = 1.0
    err = run(bpy.ops.mfb.blend_preview)
    check("Preview again: from the base's own neutral, the eyes too", err is None
          and np.abs(basis(head)[v["nose_tip"]] - want_tip).max() < 1e-5
          and np.abs(basis(head)[v["eye_in_l"]] - rest0[v["eye_in_l"]]).max() > 1e-4, err)

    # --- an edit after the preview is kept from Preview, Apply and Back to Base
    shown = basis(head)
    XU._set_basis(head, shown + [0, 0, 0.001])
    errs = [run(bpy.ops.mfb.blend_preview), run(bpy.ops.mfb.blend_apply), run(bpy.ops.mfb.blend_reset)]
    check("the head reshaped after the Preview: Preview, Apply and Back to Base refuse", all(
        e and ("isn't applied" in e or "changed after the Preview" in e) for e in errs)
        and base["mfb_head_dna"] == path0, errs)
    XU._set_basis(head, shown)
    err = run(bpy.ops.mfb.blend_reset)
    check("Back to Base: the base's own neutral again", err is None and np.abs(basis(head) - rest0).max() < 1e-6
          and BB.PROP_PREVIEW not in head, err)
    err = run(bpy.ops.mfb.blend_reset)
    check("Back to Base again: nothing to do", err == "cancelled", err)

    # --- Apply: every mix at 0.5
    for r in B.REGIONS:
        setattr(item, r, 0.5)
    joints0 = W.joints_at(XU._dna(base)).copy()
    lod1 = XU._head_mesh(base, 1)
    lod1_0 = basis(lod1)
    old = XU._dna(base).meshes[mi].positions.astype(np.float64)
    st.neck = "KEEP"
    err = run(bpy.ops.mfb.blend_apply)
    new = XU._dna(base).meshes[mi].positions.astype(np.float64)
    want = (old + theirs) / 2
    off = np.linalg.norm(new - want, axis=1)
    free = np.ones(len(new), bool)
    if body_path:                                   # the neck seam is kept: the edit fades in over it (_fade_cm)
        fade = XU._fade_cm(np.linalg.norm(want[info.seam] - old[info.seam], axis=1).max())
        far = np.min([np.linalg.norm(old - old[i], axis=1) for i in info.seam], axis=0)
        free = far > fade + 0.5
    check("Apply, every mix at 0.5: the DNA's neutral is half way to the other's", err is None
          and base["mfb_head_dna"] != path0 and off[free].max() < 1e-3, err or f"{off[free].max():.2e} cm")
    check("  the status is Apply Neutral's", st.status.startswith("Applied neutral"), st.status)
    check("  the head shows its DNA's neutral, no preview left", BB.PROP_PREVIEW not in head
          and BB.basis_state(head, XU._dna(base).meshes[mi], space) == "DNA")
    check("  the joints follow (Match Joints)", np.abs(W.joints_at(XU._dna(base)) - joints0).max() > 0.05,
          f"{np.abs(W.joints_at(XU._dna(base)) - joints0).max():.3f} cm")
    check("  LOD 1 follows (Update Lower LODs)", np.abs(basis(lod1) - lod1_0).max() > 1e-3)
    if body_path:
        d = XU._dna(base)
        lods = [mi, *XU._lod_meshes(base, d, mi)]
        seam, lost = XU._neck_seam(base, d, XU._space(base, d), lods)
        gap = XU._seam_gap(d, seam)
        check("  the neck seam stays on the body at every LOD (Keep Seam)", not lost and len(seam) == len(lods) > 1
              and gap < XU.SEAM_GAP_CM, f"{len(seam)} LODs, {gap:.1e} cm, {lost}")

    # --- regions to vertex groups, and a painted region
    err = run(bpy.ops.mfb.blend_regions)
    groups = [BB.group_name(r) for r in B.REGIONS[1:]]
    nose = head.vertex_groups.get(BB.group_name("nose"))
    tipw = next((g.weight for g in head.data.vertices[v["nose_tip"]].groups if g.group == nose.index), 0) if nose \
        else 0
    check("Regions to Vertex Groups: one group per region, the nose tip in the nose's", err is None
          and all(head.vertex_groups.get(g) for g in groups) and tipw > 0.99, err or tipw)
    nose.remove(list(range(len(head.data.vertices))))            # paint the nose out
    for r in B.REGIONS:
        setattr(item, r, 0.0)
    item.nose = 1.0
    rest1 = basis(head)
    err = run(bpy.ops.mfb.blend_preview)
    check("a painted region is used as painted: the nose painted out, Nose at 1 moves nothing",
          err is None and np.abs(basis(head) - rest1).max() < 1e-6, err)
    for g in groups:
        head.vertex_groups.remove(head.vertex_groups[g])
    err = run(bpy.ops.mfb.blend_preview)
    check("the groups deleted: the region as made again", err is None and np.abs(basis(head) - rest1).max() > 1e-4,
          err)
    run(bpy.ops.mfb.blend_reset)
    mfb.unregister()
    check("unregisters", not hasattr(bpy.types.Scene, "mfb_blend"))
    mfb.register()
except Exception as exc:
    traceback.print_exc()
    check("the suite ran to the end", False, f"{type(exc).__name__}: {exc}")

print(f"\n{sum(results)}/{len(results)} Character Blend checks passed")
sys.exit(0 if all(results) else 1)
