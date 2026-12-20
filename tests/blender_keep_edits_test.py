"""Headless test of Keep My Edits (blender/keep_edits_ui.py):
blender -b --factory-startup --python tests/blender_keep_edits_test.py -- <template head .dna> <out>

A character assembled from one export is edited (a neutral change and a sculpted shape, through the editors' working
copy); a newer export of it has a change of its own. Find Edits lists the edits, Reapply writes the new export with
the ticked ones and fills the Character Assembler, and the character assembled from it records the new export as
the DNA it started from, so the next Keep My Edits finds the carried edits again.
"""
import shutil
import sys
import traceback
from pathlib import Path
from types import SimpleNamespace as NS

import bpy
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "addon"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _testutil import reset_scene  # noqa: E402
import mfb  # noqa: E402
from mfb.blender import keep_edits_ui, pose_ui  # noqa: E402
from mfb.blender.assemble import AssembleOptions, assemble  # noqa: E402
from mfb.core import expression as X  # noqa: E402
from mfb.dna.reader import read_dna  # noqa: E402
from mfb.dna.writer import write_dna  # noqa: E402

template, out = sys.argv[sys.argv.index("--") + 1:][:2]
out = Path(out)
if out.exists():
    shutil.rmtree(out)
out.mkdir(parents=True)
reset_scene()
mfb.register()
results = []


def check(label, cond, detail=""):
    results.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{' - ' + detail if detail else ''}")


class Layout:
    """Records what a panel draws, in background mode."""

    def __init__(self, calls=None):
        self.calls = [] if calls is None else calls
        self.scale_y = 1.0

    def label(self, text="", icon="NONE"):
        self.calls.append(("label", text, icon))

    def prop(self, data, attr, text=None, **kw):
        self.calls.append(("prop", attr, text))

    def operator(self, idname, text="", icon="NONE", **kw):
        self.calls.append(("op", idname))
        return NS()

    def box(self):
        return Layout(self.calls)

    row = column = lambda self, align=False: Layout(self.calls)


def draw():
    rec = Layout()
    keep_edits_ui.MFB_PT_keep_edits.draw(NS(layout=rec), bpy.context)
    return rec.calls


try:
    sc = bpy.context.scene
    v1, v2 = out / "export_v1", out / "export_v2"
    v1.mkdir()
    v2.mkdir()
    shutil.copy(template, v1 / "head.dna")
    res = assemble(AssembleOptions(head_dna=str(v1 / "head.dna"), name="K", materials=False, lods={0}))
    arm = res["armatures"]["head"]
    st = sc.mfb_keep

    # the newer export: MetaHuman Creator changed vertices 30-79 of the head
    newer = read_dna(template)
    mi = newer.definition.mesh_names.index("head_lod0_mesh")
    newer.meshes[mi].positions = newer.meshes[mi].positions.copy()
    newer.meshes[mi].positions[30:80, 2] += 0.4
    write_dna(newer, v2 / "head.dna")

    st.armature, st.folder = arm, str(v2)
    calls = draw()
    check("the panel: Character, New Export, Find Edits; says there are no edits yet",
          [c[1] for c in calls if c[0] in ("prop", "op")] == ["armature", "folder", "mfb.keep_edits_find"]
          and any("No edits" in c[1] for c in calls if c[0] == "label"), str(calls))
    r = bpy.ops.mfb.keep_edits_find()
    check("a character with no edits: nothing to find", r == {"CANCELLED"} and not st.items)

    # edits, through the editors' working copy: a neutral change and a sculpted shape
    dna = pose_ui.working_dna(arm, "head")
    dna.meshes[mi].positions = dna.meshes[mi].positions.copy()
    dna.meshes[mi].positions[:50, 1] += 0.3
    t = dna.meshes[mi].blend_shapes[0]
    channel = int(t.channel)
    t.deltas = t.deltas + np.float32(0.5)
    pose_ui._write_working_copies([(arm, "head")])
    check("the edits are in a working copy, the DNA it started from recorded",
          set(keep_edits_ui.edited_kinds(arm)) == {"head"})

    r = bpy.ops.mfb.keep_edits_find()
    labels = [i.label for i in st.items]
    neutral = next((i for i in st.items if i.edit.startswith("NEUTRAL")), None)
    shape = next((i for i in st.items if i.edit.startswith("EXPRESSION")), None)
    check("Find Edits: the neutral and the sculpted expression, each ticked", r == {"FINISHED"}
          and neutral is not None and shape is not None and all(i.use for i in st.items), str(labels))
    check("... the neutral says where the new export moved the same vertices", neutral is not None
          and neutral.overlap == 20 and "50 vertices" in neutral.detail, f"{neutral.detail if neutral else ''}")
    calls = draw()
    check("the panel lists them with a tick each, the overlap, and Reapply",
          sum(c[0] == "prop" and c[1] == "use" for c in calls) == len(st.items)
          and any("changed 20 of these too" in c[1] for c in calls if c[0] == "label")
          and ("op", "mfb.keep_edits_reapply") in calls)

    neutral.use = False
    st.folder = str(v1)
    check("the folder changed since: Reapply waits for Find Edits again",
          not bpy.ops.mfb.keep_edits_reapply.poll() and any("find again" in c[1] for c in draw() if c[0] == "label"))
    st.folder = str(v2)
    s = sc.mfb_assembler
    s.use_body = True
    r = bpy.ops.mfb.keep_edits_reapply()
    kept_path = Path(bpy.path.abspath(s.head_dna))
    check("Reapply: the kept file is written apart from the export folder, and the assembler has it",
          r == {"FINISHED"} and kept_path.name == "head_kept.dna" and kept_path.is_file()
          and kept_path.parent != v2 and s.use_head and not s.use_body and not s.body_dna, str(kept_path))
    check("... the export folder is left as it was", sorted(p.name for p in v2.iterdir()) == ["head.dna"])
    kept = read_dna(kept_path)
    check("the kept file: the new export's change, not the neutral you unticked",
          np.abs(kept.meshes[mi].positions - newer.meshes[mi].positions).max() < 1e-5)
    idx = t.vertex_indices
    got = X.target_delta(kept, mi, channel)[idx]
    base = X.target_delta(newer, mi, channel)[idx]
    check("... and the sculpted shape on it, as a difference", np.abs(got - base - 0.5).max() < 1e-4,
          f"{np.abs(got - base - 0.5).max():.2e}")

    # assemble the new version: it records the new export as the DNA it started from
    s.materials = False
    s.name = "K2"
    r = bpy.ops.mfb.assemble()
    arm2 = next((o for o in bpy.data.objects if o.type == "ARMATURE" and o is not arm
                 and o.get("mfb_head_dna") and Path(o["mfb_head_dna"]) == kept_path), None)
    check("Assemble builds the new version from the kept file", r == {"FINISHED"} and arm2 is not None)
    check("... and records the new export as the DNA it started from", arm2 is not None
          and Path(arm2.get(pose_ui.ORIGINAL_PROP.format(kind="head"), "")) == v2 / "head.dna",
          str(arm2.get(pose_ui.ORIGINAL_PROP.format(kind="head")) if arm2 else ""))
    st.armature = arm2
    r = bpy.ops.mfb.keep_edits_find()
    check("the next Keep My Edits finds the carried edit again (not the unticked neutral)", r == {"FINISHED"}
          and any(i.edit.startswith("EXPRESSION") for i in st.items)
          and not any(i.edit.startswith("NEUTRAL") for i in st.items), str([i.label for i in st.items]))

    # a new export of another character: refused, saying why
    other = read_dna(template)
    other.definition.joint_names = list(other.definition.joint_names)
    other.definition.joint_names[3] = "not_a_joint"
    v3 = out / "export_other"
    v3.mkdir()
    write_dna(other, v3 / "head.dna")
    st.armature, st.folder = arm, str(v3)
    try:
        bpy.ops.mfb.keep_edits_find()
        why = ""
    except RuntimeError as exc:             # an operator's error report, in a script
        why = str(exc)
    check("another character's export: refused, saying why, nothing listed",
          "isn't the same character's" in why and "not_a_joint" in why and not st.items, why)
except Exception:
    traceback.print_exc()
    check("no exception", False)

print(f"{sum(results)} passed, {len(results) - sum(results)} failed")
