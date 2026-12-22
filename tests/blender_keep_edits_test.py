"""Headless test of Keep My Edits (blender/keep_edits_ui.py):
blender -b --factory-startup --python tests/blender_keep_edits_test.py -- <template head .dna> <out> [<archetype folder>]

The files are written to a new folder inside <out>; nothing else there is touched. With the archetype folder (the
one holding SKM_Face.dna and SKM_Body.dna), a character with head and body on skeletons of their own is tested too.

A character assembled from one export is edited (a neutral change and a sculpted shape, through the editors' working
copy); a newer export of it has a change of its own. Find Edits lists the edits, Reapply writes the new export with
the ticked ones and fills the Character Assembler, and the character assembled from it records the new export as
the DNA it started from, so the next Keep My Edits finds the carried edits again.
"""
import shutil
import sys
import tempfile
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
from mfb.core import keep_edits as K  # noqa: E402
from mfb.core import normals as Nrm  # noqa: E402
from mfb.core.space import Space  # noqa: E402
from mfb.dna.reader import read_dna  # noqa: E402
from mfb.dna.writer import write_dna  # noqa: E402

args = sys.argv[sys.argv.index("--") + 1:]
template, arch = args[0], (Path(args[2]) if len(args) > 2 else None)
Path(args[1]).mkdir(parents=True, exist_ok=True)
out = Path(tempfile.mkdtemp(prefix="keep_edits_", dir=args[1]))      # this run's own folder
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


def refused(op):
    """What an operator said when it was refused, "" when it ran."""
    try:
        op()
        return ""
    except RuntimeError as exc:
        return str(exc)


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

    # another edit since Find Edits: the list is stale
    dna = pose_ui.working_dna(arm, "head")
    t2 = dna.meshes[mi].blend_shapes[1]
    t2.deltas = t2.deltas + np.float32(0.25)
    pose_ui._write_working_copies([(arm, "head")])
    check("an edit since Find Edits: Reapply waits for Find Edits again",
          not bpy.ops.mfb.keep_edits_reapply.poll() and any("find again" in c[1] for c in draw() if c[0] == "label"))
    bpy.ops.mfb.keep_edits_find()
    neutral = next((i for i in st.items if i.edit.startswith("NEUTRAL")), None)
    check("... Find Edits again lists that one too", sum(i.edit.startswith("EXPRESSION") for i in st.items) == 2,
          str([i.label for i in st.items]))

    neutral.use = False
    st.folder = str(v1)
    check("the folder changed since: Reapply waits for Find Edits again",
          not bpy.ops.mfb.keep_edits_reapply.poll() and any("find again" in c[1] for c in draw() if c[0] == "label"))
    st.folder = str(v2)
    s = sc.mfb_assembler
    s.use_body = True
    s.textures = str(out)                   # another character's textures, from before
    why = refused(bpy.ops.mfb.keep_edits_reapply)
    check("the .blend file isn't saved: Reapply asks to save it first, and the panel says so",
          "Save the .blend file first" in why and not list(Path(bpy.app.tempdir).glob("*_kept*"))
          and any("Save the .blend file first" in c[1] for c in draw() if c[0] == "label"), why)
    (out / "work").mkdir()
    bpy.ops.wm.save_as_mainfile(filepath=str(out / "work" / "k.blend"))
    st, s = bpy.context.scene.mfb_keep, bpy.context.scene.mfb_assembler
    r = bpy.ops.mfb.keep_edits_reapply()
    kept_path = Path(bpy.path.abspath(s.head_dna))
    check("Reapply: the kept file is written apart from the export folder, and the assembler has it",
          r == {"FINISHED"} and kept_path.name == "head_kept.dna" and kept_path.is_file()
          and kept_path.parent == out / "work" and s.use_head and not s.use_body and not s.body_dna, str(kept_path))
    check("... the export folder is left as it was", sorted(p.name for p in v2.iterdir()) == ["head.dna"])
    check("... and the Character Assembler has no textures folder: the new export has none", s.textures == "",
          s.textures)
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
    v3b = out / "export_v3"                 # the next export from MetaHuman Creator
    v3b.mkdir()
    shutil.copy(v2 / "head.dna", v3b / "head.dna")
    st.armature, st.folder = arm2, str(v3b)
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
          "can't take the edits" in why and "not_a_joint" in why and not st.items, why)

    st.armature, st.folder = arm, str(v1)
    why = refused(bpy.ops.mfb.keep_edits_find)
    check("the folder it was assembled from, picked as the new export: refused, saying why",
          "is the head DNA" in why and "assembled from" in why, why)

    if arch is not None:
        # head and body on skeletons of their own, both edited: either armature stands for the character
        vs = out / "export_split"
        vs.mkdir()
        shutil.copy(arch / "SKM_Face.dna", vs / "head.dna")
        shutil.copy(arch / "SKM_Body.dna", vs / "body.dna")
        res = assemble(AssembleOptions(head_dna=str(arch / "SKM_Face.dna"), body_dna=str(arch / "SKM_Body.dna"),
                                       name="S", materials=False, lods={0}, combine_skeletons=False))
        ha, ba = res["armatures"]["head"], res["armatures"]["body"]
        for a, kind in ((ha, "head"), (ba, "body")):
            dna = pose_ui.working_dna(a, kind)
            k = next(i for i, n in enumerate(dna.definition.mesh_names) if "lod0" in n)
            dna.meshes[k].positions = dna.meshes[k].positions.copy()
            dna.meshes[k].positions[:20, 1] += 0.3
        pose_ui._write_working_copies([(ha, "head"), (ba, "body")])
        st.armature, st.folder = ba, str(vs)
        r = bpy.ops.mfb.keep_edits_find()
        check("split skeletons, the body armature picked: the head's and the body's edits both listed",
              r == {"FINISHED"} and {i.kind for i in st.items} == {"head", "body"}, str([i.label for i in st.items]))
        s.head_dna = s.body_dna = ""
        kept_before = dict(keep_edits_ui._kept(sc))
        folder = out / "work"
        before = set(folder.glob("*_kept*"))
        real, calls = keep_edits_ui.write_dna, []

        def failing(dna, path):
            calls.append(path)
            if len(calls) == 2:
                raise OSError(28, "No space left on device", str(path))
            return real(dna, path)

        keep_edits_ui.write_dna = failing
        try:
            why = refused(bpy.ops.mfb.keep_edits_reapply)
        finally:
            keep_edits_ui.write_dna = real
        check("the second kept file can't be written: nothing is left, nothing changed",
              "nothing was changed" in why and set(folder.glob("*_kept*")) == before
              and keep_edits_ui._kept(sc) == kept_before and not s.head_dna and not s.body_dna, why)
        r = bpy.ops.mfb.keep_edits_reapply()
        check("... and Reapply then fills both parts in the Character Assembler", r == {"FINISHED"}
              and s.use_head and s.use_body and "_kept" in s.head_dna and "_kept" in s.body_dna,
              f"{s.head_dna} | {s.body_dna}")

    # a .blend file saved inside the new export's folder: the kept file would land in the export
    st.armature, st.folder = arm, str(v2)
    bpy.ops.mfb.keep_edits_find()
    (v2 / "work").mkdir()
    bpy.ops.wm.save_as_mainfile(filepath=str(v2 / "work" / "k.blend"))
    why = refused(bpy.ops.mfb.keep_edits_reapply)
    check("a .blend saved in the new export's folder: Reapply refused, saying why", "saved in the new export's folder"
          in why and not any(v2.rglob("*_kept*")), why)

    # the DNA it was assembled from, written over by a newer export since: refused
    shutil.copy(v2 / "head.dna", v1 / "head.dna")
    v4 = out / "export_v4"
    v4.mkdir()
    shutil.copy(v2 / "head.dna", v4 / "head.dna")
    st.folder = str(v4)
    why = refused(bpy.ops.mfb.keep_edits_find)
    check("the DNA it was assembled from changed since: refused, saying why", "changed since" in why
          and not st.items, why)

    # a character edited before fingerprints were recorded: Find Edits asks you to vouch for the original
    print_key = pose_ui.ORIGINAL_PRINT_PROP.format(kind="head")
    stamp = arm[print_key]
    del arm[print_key]
    why = refused(bpy.ops.mfb.keep_edits_find)
    calls = draw()
    check("no fingerprint (edited before they were recorded): refused until you tick Original Unchanged",
          "before Keep My Edits recorded" in why and "Original Unchanged" in why and not st.items
          and ("prop", "trusted", None) in calls, why)
    st.trusted = True
    r = bpy.ops.mfb.keep_edits_find()
    check("... ticked: Find Edits goes ahead", r == {"FINISHED"} and len(st.items) > 0)
    st.armature = arm2
    check("... and another character picked unticks it", not st.trusted)
    arm[print_key] = ""
    st.armature = arm
    why = refused(bpy.ops.mfb.keep_edits_find)
    check("a fingerprint that couldn't be taken: asked for too, saying so", "couldn't read head.dna when" in why, why)
    arm[print_key] = stamp

    # the original moved or deleted: said so, not "changed since"
    v2_dna = v2 / "head.dna"
    hidden = out / "hidden.dna"
    st.armature, st.folder = arm2, str(v3b)
    v2_dna.rename(hidden)
    why = refused(bpy.ops.mfb.keep_edits_find)
    hidden.rename(v2_dna)
    check("the DNA it was assembled from moved or deleted: Can't find, put it back", "Can't find" in why
          and "put it back" in why, why)

    # the new export written over after Find Edits: Reapply asks for Find Edits again
    r = bpy.ops.mfb.keep_edits_find()
    skin = read_dna(v3b / "head.dna")                     # MetaHuman Creator reweighted a vertex, and moved some
    skin.meshes[mi].skin_joints[5] = np.array([0], np.uint16)
    skin.meshes[mi].skin_weights[5] = np.array([1.0], np.float32)
    skin.meshes[mi].positions = skin.meshes[mi].positions.copy()
    skin.meshes[mi].positions[200:210, 0] += 0.2
    write_dna(skin, v3b / "head.dna")
    why = refused(bpy.ops.mfb.keep_edits_reapply)
    check("the new export changed since Find Edits: Reapply refused, nothing written",
          r == {"FINISHED"} and "changed since Find Edits" in why and not st.found, why)

    # the new export written over between Reapply and Assemble: the character keeps the fingerprint Reapply read
    bpy.ops.mfb.keep_edits_find()
    r = bpy.ops.mfb.keep_edits_reapply()
    read_print = pose_ui.fingerprint(v3b / "head.dna")
    shutil.copy(v2_dna, v3b / "head.dna")                  # another export over it, before Assemble
    s.name = "K3"
    r2 = bpy.ops.mfb.assemble()
    arm3 = next((o for o in bpy.data.objects if o.type == "ARMATURE" and o not in (arm, arm2)
                 and o.get("mfb_head_dna") and "_kept" in Path(o["mfb_head_dna"]).name
                 and o.get(pose_ui.ORIGINAL_PROP.format(kind="head"))
                 and Path(o[pose_ui.ORIGINAL_PROP.format(kind="head")]) == v3b / "head.dna"), None)
    check("Assemble after the new export was written over: records what Reapply read, not what is there now",
          r == {"FINISHED"} and r2 == {"FINISHED"} and arm3 is not None and arm3.get(print_key) == read_print
          and read_print != pose_ui.fingerprint(v3b / "head.dna"), str(arm3.get(print_key) if arm3 else None))
    if arm3 is not None:
        dna = pose_ui.working_dna(arm3, "head")
        dna.meshes[mi].positions = dna.meshes[mi].positions.copy()
        dna.meshes[mi].positions[:5, 1] += 0.3
        pose_ui._write_working_copies([(arm3, "head")])
        st.armature, st.folder = arm3, str(v4)
        why = refused(bpy.ops.mfb.keep_edits_find)
        check("... so the next Keep My Edits refuses that export: changed since", "changed since" in why, why)
except Exception:
    traceback.print_exc()
    check("no exception", False)



# ---- cases of their own, each on a character just assembled


def assembled(name, body=False, head=None):
    """(an armature with a head, or a head and a body, its export's folder, a newer export of it)."""
    was, now = out / f"{name}_v1", out / f"{name}_v2"
    for folder in (was, now):
        folder.mkdir()
        for kind, src in (("head", head or arch / "SKM_Face.dna"), ("body", arch / "SKM_Body.dna")) if body \
                else (("head", template),):
            shutil.copy(src, folder / f"{kind}.dna")
    options = dict(body_dna=str(was / "body.dna")) if body else {}
    res = assemble(AssembleOptions(head_dna=str(was / "head.dna"), name=name, materials=False, blend_shapes=False,
                                   face_board=False, lods={0}, **options))
    keep = bpy.context.scene.mfb_keep
    keep.armature, keep.folder = res["armatures"]["head"], str(now)
    return res["armatures"]["head"], was, now


def move(dna, count=50):
    """A neutral edit."""
    k = dna.definition.mesh_names.index("head_lod0_mesh")
    dna.meshes[k].positions = dna.meshes[k].positions.copy()
    dna.meshes[k].positions[:count, 1] += 0.3
    return dna


def edit(arm):
    move(pose_ui.working_dna(arm, "head"))
    pose_ui._write_working_copies([(arm, "head")])


def export_over(path, src=None):
    """MetaHuman Creator exports a changed character to a file that is there."""
    dna = read_dna(src or path)
    k = max((i for i, m in enumerate(dna.meshes) if m is not None), key=lambda i: len(dna.meshes[i].positions))
    dna.meshes[k].positions = dna.meshes[k].positions.copy()
    dna.meshes[k].positions[100:150, 2] += 0.4
    write_dna(dna, path)


def original_replaced_before_the_first_edit():
    arm, was, _ = assembled("early")
    export_over(was / "head.dna")
    edit(arm)
    why = refused(bpy.ops.mfb.keep_edits_find)
    check("exported over the original before the first edit: Find Edits says it changed", "changed since" in why, why)


def restore_as_the_first_change():
    arm, was, now = assembled("restore")
    version = write_dna(move(read_dna(was / "head.dna")), out / "version.dna")
    items = [(arm, "head", version)]                        # as DNA History puts a version back
    stamp = pose_ui.fingerprint(was / "head.dna")
    pose_ui.use_working_copies(items, pose_ui.copy_working_copies(items))
    r = bpy.ops.mfb.keep_edits_find()
    check("a version restored as the first change: Find Edits needs no confirmation", r == {"FINISHED"}
          and not keep_edits_ui.unverified(arm) and len(bpy.context.scene.mfb_keep.items) == 1
          and arm[pose_ui.ORIGINAL_PRINT_PROP.format(kind="head")] == stamp)


def confirmed_original_replaced():
    arm, was, _ = assembled("vouched")
    del arm[pose_ui.ASSEMBLED_PROP.format(kind="head")]     # assembled and edited by an earlier version
    edit(arm)
    del arm[pose_ui.ORIGINAL_PRINT_PROP.format(kind="head")]
    keep = bpy.context.scene.mfb_keep
    keep.trusted = True
    r = bpy.ops.mfb.keep_edits_find()
    export_over(was / "head.dna")
    why = refused(bpy.ops.mfb.keep_edits_reapply)
    check("the original you vouched for replaced after Find Edits: Reapply refused, to vouch for again",
          r == {"FINISHED"} and "head.dna changed since Find Edits" in why and not keep.trusted and not keep.found, why)


def edit_layers():
    arm, *_ = assembled("layers")
    edit(arm)
    for name, on in (("Smile", True), ("Frown", False)):
        la = arm.mfb_layers.add()
        la.name, la.use, la.applied_use = name, on, on
    bpy.ops.mfb.keep_edits_find()
    notes = [n.text for n in bpy.context.scene.mfb_keep.notes]
    check("Edit Layers: the notes say the list isn't carried, and which layers are off",
          any("Edit Layers (2)" in n and "Frown" in n and "Smile" not in n for n in notes), str(notes))


def unedited_body():
    _, _, now = assembled("body", body=True)
    edit(bpy.context.scene.mfb_keep.armature)
    r = bpy.ops.mfb.keep_edits_find()
    export_over(now / "body.dna")
    why = refused(bpy.ops.mfb.keep_edits_reapply)
    check("head edits only, the new export's body replaced after Find Edits: Reapply refused",
          r == {"FINISHED"} and "changed since Find Edits" in why, why)
    bpy.ops.mfb.keep_edits_find()
    (now / "body.dna").unlink()
    why = refused(bpy.ops.mfb.keep_edits_reapply)
    check("... and removed: refused too", "changed since Find Edits" in why, why)
    bpy.ops.mfb.keep_edits_find()
    notes = [n.text for n in bpy.context.scene.mfb_keep.notes]
    check("a new export without a body: said in the notes", any("no body DNA" in n for n in notes), str(notes))


def neck_seam_normals():
    was = {k: read_dna(arch / f"SKM_{'Face' if k == 'head' else 'Body'}.dna", blend_shapes=False)
           for k in ("head", "body")}
    space = {k: Space.for_dna(d) for k, d in was.items()}
    mesh = {k: was[k].definition.mesh_names.index(f"{k}_lod0_mesh") for k in was}
    m = {k: was[k].meshes[mesh[k]] for k in was}
    at = {k: space[k].points(m[k].positions) for k in was}
    seam, _, partners = X.neck_seam(at["head"], X.boundary_loops(m["head"].faces, m["head"].layout_positions),
                                    [(at["body"], X.boundary_loops(m["body"].faces, m["body"].layout_positions))],
                                    K.SEAM_PAIR_M)
    # MetaHuman Creator's exports give both one normal along the seam, the archetype doesn't: 7 degrees apart
    m["head"].normals[Nrm.one_normal(m["head"], seam)] = \
        m["body"].normals[Nrm.one_normal(m["body"], partners)] @ space["body"].C.T @ space["head"].C
    write_dna(was["head"], out / "joined.dna")
    arm, *_ = assembled("neck", body=True, head=out / "joined.dna")
    centre = at["head"][seam[0]]
    way = centre - at["head"][seam].mean(axis=0)
    way /= np.linalg.norm(way)
    for k in m:                                     # a lump of 1 cm on the seam, on both sides of it
        dna = pose_ui.working_dna(arm, k)
        lift = 0.01 * np.exp(-((at[k] - centre) ** 2).sum(axis=1) / (2 * 0.012 ** 2))[:, None]
        Nrm.follow_mesh(dna.meshes[mesh[k]], m[k].positions + np.where(lift > 1e-6, lift * way / space[k].s
                                                                       @ space[k].C, 0.0), skin=k == "head")
    pose_ui._write_working_copies([(arm, "head"), (arm, "body")])
    sc.mfb_assembler.head_dna = sc.mfb_assembler.body_dna = ""
    r = bpy.ops.mfb.keep_edits_find(), bpy.ops.mfb.keep_edits_reapply()
    kept = {k: read_dna(getattr(sc.mfb_assembler, f"{k}_dna"), blend_shapes=False).meshes[mesh[k]] for k in m}
    normal = {k: kept[k].normals[Nrm.one_normal(kept[k], v)] @ space[k].C.T
              for k, v in (("head", seam), ("body", partners))}
    apart = float(Nrm.angles(normal["head"], normal["body"]).max())
    check("a neutral edit across the neck: the kept head and body have one normal along the seam",
          r == ({"FINISHED"}, {"FINISHED"}) and apart <= Nrm.SPLIT_DEGREES, f"{apart:.2f} degrees apart")


sc = bpy.context.scene
for case in (original_replaced_before_the_first_edit, restore_as_the_first_change, confirmed_original_replaced,
             edit_layers, *((unedited_body, neck_seam_normals) if arch is not None else ())):
    try:
        case()
    except Exception:
        traceback.print_exc()
        check(f"{case.__name__} runs", False)

print(f"{sum(results)} passed, {len(results) - sum(results)} failed")
sys.stdout.flush()
sys.exit(0 if all(results) else 1)
