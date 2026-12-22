"""Keep My Edits: put your Blender work back onto a newer export of the same character from MetaHuman Creator.

The panel, under the Character Assembler: pick the Character you edited and the folder of its New Export, click
Find Edits for the list of your edits (core/keep_edits.py: the neutral, each expression, the skin weights), untick
any you don't want, and click Reapply. That writes the new export with your edits added as differences, as a DNA
file of its own next to the .blend file (<name>_kept.dna; the export folder is left as it is), and fills the
Character Assembler with it, the new export's other DNA and its textures: click Assemble to build the new version.

The DNA you started from is the one the character was assembled from, which the editors record with the first edit
(pose_ui.ORIGINAL_PROP, with the fingerprint it had when it was assembled: a new export written over it is refused);
your edits are what its working copy changed. A character assembled and first edited before fingerprints were recorded
(or whose original couldn't be read then) has none: Find Edits asks you to tick Original Unchanged first, and Reapply
takes only the file you vouched for. With head and body on skeletons of their own, either armature stands for the
character. A character assembled from a kept file records the new export as the DNA it started from
(AssembleOptions.originals), with the fingerprint it had when Reapply read it, so the next Keep My Edits carries these
edits again, with any made since, and refuses that export if it was written over since.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import bpy
from bpy.props import BoolProperty, CollectionProperty, IntProperty, PointerProperty, StringProperty

from ..core import keep_edits as K
from ..dna.reader import read_dna
from ..dna.writer import write_dna
from . import assemble as asm
from . import export_ue, pose_ui

PROP_KEPT = "mfb_kept_from"           # scene: JSON {kept DNA file: [the new export it was made from, its print]}
PRINT_KEY = pose_ui.ORIGINAL_PRINT_PROP
KINDS = ("head", "body")


def _key(path) -> str:
    return os.path.normcase(os.path.abspath(bpy.path.abspath(str(path))))


def rigs(arm) -> dict[str, object]:
    """{kind: the armature holding that part of the character}: one for both with Combine Skeletons, else the head
    armature and the body armature its bones follow, whichever of the two `arm` is."""
    out = {}
    if arm is None:
        return out
    from .expression_ui import _body_owner
    head = arm if arm.get(pose_ui.KIND_PROP["head"]) else next(
        (o for o in bpy.data.objects if o.type == "ARMATURE" and o.get(pose_ui.KIND_PROP["head"])
         and _body_owner(o) is arm), None)
    body = _body_owner(head) if head is not None else None
    if body is None and export_ue.body_dna_path(arm):
        body = arm
    out.update({k: a for k, a in (("head", head), ("body", body)) if a is not None})
    return out


def edited_kinds(arm) -> dict[str, tuple[str, str]]:
    """{kind: (the DNA it started from, its working copy)} for the parts of a character that were edited."""
    out = {}
    for kind, a in rigs(arm).items():
        first, now = a.get(pose_ui.ORIGINAL_PROP.format(kind=kind)), a.get(pose_ui.KIND_PROP[kind])
        if first and now and _key(first) != _key(now):
            out[kind] = (bpy.path.abspath(str(first)), bpy.path.abspath(str(now)))
    return out


def _new_files(folder) -> dict[str, str]:
    """{kind: DNA file} in a MetaHuman Creator export folder."""
    scan = asm.scan_folder(bpy.path.abspath(folder))
    return {k: p for k, p in (("head", scan.head), ("body", scan.body)) if p}


def _inside(folder, export) -> bool:
    """Whether `folder` is the export folder or in it."""
    a, b = Path(_key(folder)), Path(_key(export))
    return a == b or b in a.parents


class _Read(Exception):
    """A DNA file Keep My Edits needs can't be read, or the new export isn't the same character."""


def _read(path, what: str):
    try:
        return read_dna(path)
    except Exception as exc:
        raise _Read(f"Can't read {what} {Path(str(path)).name} ({type(exc).__name__}: {exc})") from exc


def unverified(arm) -> list[str]:
    """The edited parts whose original has no fingerprint to check it against: edited before Keep My Edits recorded
    one, or it couldn't be read then."""
    owners = rigs(arm)
    return [k for k in edited_kinds(arm) if not owners[k].get(PRINT_KEY.format(kind=k))]


def _read_still(path, what: str):
    """(a DNA file, its fingerprint), refused when it is written over while it is read."""
    stamp = pose_ui.fingerprint(path)
    dna = _read(path, what)
    if pose_ui.fingerprint(path) != stamp:
        raise _Read(f"{Path(str(path)).name} changed while it was read: wait until the export is done, then try again")
    return dna, stamp


def _three(arm, folder, trusted: bool = False):
    """({kind: (original, edited, new, new path, new print)} for each edited part, read whole, the DNA files of the new
    export the character is assembled from {kind: path}, what each file read holds: {"original": {kind: print},
    "new": {kind: [path, print]}}). Raises _Read when a file can't be read or was written over, the new export lacks
    an edited part, or isn't the same character. `trusted`: you vouched for an original with no fingerprint."""
    owners = rigs(arm)
    files = {k: p for k, p in _new_files(folder).items() if k in owners}        # the parts the character has
    out, prints = {}, {"original": {}, "new": {}}
    for kind, (first, now) in edited_kinds(arm).items():
        if kind not in files:
            raise _Read(f"The new export has no {kind} DNA, and the {kind} was edited")
        if _key(first) == _key(files[kind]):
            raise _Read(f"{Path(files[kind]).name} in the new export is the {kind} DNA {owners[kind].name} was "
                        f"assembled from: pick the folder MetaHuman Creator exported the changed character to. If "
                        f"it was exported over the earlier one, put the earlier export back first")
        if not os.path.isfile(first):
            raise _Read(f"Can't find {first}, the {kind} DNA {owners[kind].name} was assembled from: put it back "
                        f"where it was")
        stamp = owners[kind].get(PRINT_KEY.format(kind=kind))
        if stamp and pose_ui.fingerprint(first) != stamp:
            raise _Read(f"{first} changed since {owners[kind].name} was assembled from it, so your edits can't be "
                        f"told apart from what changed: put the earlier export back there, and export the new one "
                        f"to another folder")
        if not stamp and not trusted:
            name = Path(first).name
            why = f"{owners[kind].name} was first edited before Keep My Edits recorded what {name} was" \
                if PRINT_KEY.format(kind=kind) not in owners[kind] else \
                f"Keep My Edits couldn't read {name} when {owners[kind].name} was first edited"
            raise _Read(f"{why}, so it can't tell whether it was written over since. If MetaHuman Creator exported "
                        f"over it, put the earlier export back; then tick Original Unchanged and click Find Edits "
                        f"again")
        o, prints["original"][kind] = _read_still(first, f"the {kind} DNA {owners[kind].name} was assembled from,")
        n, stamp_new = _read_still(files[kind], f"the new export's {kind} DNA")
        problems = K.problems(o, n)
        if problems:
            raise _Read(f"The new export's {kind} can't take the edits: {'; '.join(problems)}")
        out[kind] = (o, _read(now, f"the {kind}'s working copy"), n, files[kind], stamp_new)
        prints["new"][kind] = [_key(files[kind]), stamp_new]
    for kind in files.keys() - out.keys():          # not edited, but the new version is assembled from it too
        prints["new"][kind] = [_key(files[kind]), pose_ui.fingerprint(files[kind])]
    return out, files, prints


def _layers_note(arm) -> str:
    """What becomes of the character's Edit Layers, "" with none."""
    las = list(getattr(arm, "mfb_layers", ())) if arm is not None else []
    if not las:
        return ""
    off = [la.name for la in las if abs(la.applied) < 1e-9]
    return f"Not carried, the list of Edit Layers ({len(las)}): what they put on the face comes along with the edits" \
        + (f", but these are off, and what they hold doesn't: {', '.join(off)}" if off else "")


# --------------------------------------------------------------------------- state


def _rig_poll(self, obj) -> bool:
    return export_ue.is_character_rig(obj)


class MFB_KeepItem(bpy.types.PropertyGroup):
    kind: StringProperty()                  # head or body
    edit: StringProperty()                  # Edit.id
    label: StringProperty()
    detail: StringProperty()
    overlap: IntProperty()
    use: BoolProperty(name="Reapply", default=True, description="Put this edit on the new export")


class MFB_KeepNote(bpy.types.PropertyGroup):
    text: StringProperty()


def _untrust(self, context) -> None:
    self.trusted = False


class MFB_KeepEdits(bpy.types.PropertyGroup):
    armature: PointerProperty(type=bpy.types.Object, name="Character", poll=_rig_poll, update=_untrust,
                              description="The character you edited in Blender")
    trusted: BoolProperty(name="Original Unchanged", default=False,
                          description="The DNA this character was assembled from is still as it was: no export was "
                                      "written over it. Asked for a character edited before Keep My Edits recorded "
                                      "a fingerprint of it")
    folder: StringProperty(name="New Export", subtype="DIR_PATH",
                           description="The folder MetaHuman Creator exported the changed character to")
    items: CollectionProperty(type=MFB_KeepItem)
    notes: CollectionProperty(type=MFB_KeepNote)
    found: StringProperty()                 # the character and folder the list is for
    found_prints: StringProperty()          # JSON: what the files the list was made from held (_three)


def _state(context) -> MFB_KeepEdits:
    return context.scene.mfb_keep


def _signature(st) -> str:
    """What the list is for: the character, the folder, and the DNA files of each edited part (an edit or an undo
    changes the working copy's)."""
    parts = sorted(edited_kinds(st.armature).items()) if st.armature else []
    return json.dumps([st.armature.name if st.armature else "", _key(st.folder) if st.folder else "",
                       [(k, _key(a), _key(b)) for k, (a, b) in parts], st.trusted])


# --------------------------------------------------------------------------- operators


class MFB_OT_keep_edits_find(bpy.types.Operator):
    """List your edits of the character, to put on its new export: the neutral, each expression, the skin weights"""
    bl_idname = "mfb.keep_edits_find"
    bl_label = "Find Edits"
    bl_options = {"REGISTER"}

    @classmethod
    def poll(cls, context):
        st = _state(context)
        return st.armature is not None and bool(st.folder)

    def execute(self, context):
        st = _state(context)
        st.items.clear()
        st.notes.clear()
        st.found = st.found_prints = ""
        arm = st.armature
        if not edited_kinds(arm):
            self.report({"WARNING"}, f"{arm.name} has no edits: it is as it was assembled")
            return {"CANCELLED"}
        try:
            parts, files, prints = _three(arm, st.folder, st.trusted)
        except _Read as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        both = len(parts) > 1
        for kind, (o, e, n, *_) in parts.items():
            edits, notes = K.find_edits(o, e, n)
            for ed in edits:
                item = st.items.add()
                item.kind, item.edit, item.detail, item.overlap = kind, ed.id, ed.detail, ed.overlap
                item.label = f"{kind.title()}: {ed.label}" if both else ed.label
            for text in notes:
                st.notes.add().text = f"{kind.title()}: {text}" if both else text
        for kind in rigs(arm).keys() - files.keys():
            st.notes.add().text = f"The new export has no {kind} DNA: the new version is assembled without its {kind}"
        layers = _layers_note(rigs(arm).get("head"))
        if layers:
            st.notes.add().text = layers
        st.found = _signature(st)
        st.found_prints = json.dumps(prints)
        if not st.items:
            self.report({"WARNING"}, "No edits to carry" + (f": {st.notes[0].text}" if st.notes else ""))
            return {"FINISHED"}
        self.report({"INFO"}, f"{len(st.items)} edits found: untick any you don't want, then click Reapply")
        return {"FINISHED"}


class MFB_OT_keep_edits_reapply(bpy.types.Operator):
    """Write the new export with the ticked edits added, and fill the Character Assembler with it: then click
    Assemble"""
    bl_idname = "mfb.keep_edits_reapply"
    bl_label = "Reapply"
    bl_options = {"REGISTER"}

    @classmethod
    def poll(cls, context):
        st = _state(context)
        return bool(st.found) and st.found == _signature(st) and any(i.use for i in st.items)

    def execute(self, context):
        st = _state(context)
        arm = st.armature
        if bpy.data.filepath and _inside(bpy.path.abspath("//"), st.folder):
            self.report({"ERROR"}, "This .blend file is saved in the new export's folder, where the kept DNA would "
                                   "go: save it in another folder")
            return {"CANCELLED"}
        if not bpy.data.filepath:           # it would go to the temporary folder, which Blender deletes when it closes
            self.report({"ERROR"}, "Save the .blend file first: the kept DNA is written next to it")
            return {"CANCELLED"}
        try:
            parts, files, prints = _three(arm, st.folder, st.trusted)
        except _Read as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        before = json.loads(st.found_prints or '{"original": {}, "new": {}}')   # "": found by an earlier version
        if before["original"] and prints["original"] != before["original"]:     # one you vouched for, as it was then
            changed = next(k for k, p in prints["original"].items() if before["original"].get(k) != p)
            st.found, st.found_prints, st.trusted = "", "", False
            self.report({"ERROR"}, f"{edited_kinds(arm)[changed][0]} changed since Find Edits, so your edits can't be "
                                   f"told apart from what changed: put the earlier export back there, then tick "
                                   f"Original Unchanged and click Find Edits again")
            return {"CANCELLED"}
        if prints["new"] != before["new"]:              # the list and its overlap warnings are for other files
            st.found = st.found_prints = ""
            self.report({"ERROR"}, "The new export changed since Find Edits: click Find Edits again")
            return {"CANCELLED"}
        # all or nothing: each kept file is written beside its reserved name, and put in place once all are written
        made, reserved, staged, notes, results = {}, [], [], [], {}
        try:
            for kind, (o, e, n, *_) in parts.items():
                chosen = [i.edit for i in st.items if i.kind == kind and i.use]
                if chosen:                   # else this part as the new export has it
                    results[kind], more = K.reapply(o, e, n, chosen)
                    notes += [f"{kind.title()}: {t}" for t in more]
            if any(i.use and i.edit.startswith(K.NEUTRAL) for i in st.items) and files.keys() >= set(KINDS):
                new = {k: parts[k][2] if k in parts else _read(files[k], f"the new export's {k} DNA") for k in KINDS}
                K.join_seam(new["head"], new["body"], *(results.get(k, new[k]) for k in KINDS))
            for kind, result in results.items():
                new_path, stamp = parts[kind][3:]
                path = pose_ui.new_dna_path(Path(new_path).stem, "kept")
                reserved.append(path)
                staged.append(pose_ui._temporary(path, ".part"))
                write_dna(result, staged[-1])
                made[kind] = (path, new_path, stamp)
            for path, part in zip(reserved, staged):
                os.replace(part, path)
        except _Read as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        except OSError as exc:
            pose_ui._discard([*reserved, *staged])
            self.report({"ERROR"}, f"Can't write {reserved[-1] if reserved else 'the kept DNA'} "
                                   f"({exc.strerror or exc}): nothing was changed")
            return {"CANCELLED"}
        except BaseException:
            pose_ui._discard([*reserved, *staged])
            raise
        kept = _kept(context.scene)
        kept.update({_key(path): [new_path, stamp] for path, new_path, stamp in made.values()})
        context.scene[PROP_KEPT] = json.dumps(kept)           # paths are longer than a property name may be
        paths = dict(files) | {kind: str(path) for kind, (path, *_) in made.items()}
        s = context.scene.mfb_assembler
        s.head_dna, s.body_dna = paths.get("head", ""), paths.get("body", "")
        s.use_head, s.use_body = bool(s.head_dna), bool(s.body_dna)
        s.textures = asm.scan_folder(bpy.path.abspath(st.folder)).textures or ""
        written = [path.name for path, *_ in made.values()]
        for text in notes:
            self.report({"WARNING"}, text)
        self.report({"INFO"}, f"Wrote {', '.join(written)}: the Character Assembler has the new version, "
                              f"click Assemble" if written else "Nothing ticked: nothing written")
        return {"FINISHED"}


def _kept(scene) -> dict:
    try:
        return dict(json.loads(scene.get(PROP_KEPT) or "{}"))
    except (TypeError, ValueError):
        return {}


def originals_for(scene, head_dna: str, body_dna: str) -> tuple[dict[str, tuple[str, str]], list[str]]:
    """{kind: (the new export, its fingerprint when Reapply read it)} for the DNA files a Reapply wrote, so the
    character assembled from them records it as the DNA it started from, and the new exports that changed since
    (written over: the next Keep My Edits refuses them)."""
    kept, out, changed = _kept(scene), {}, []
    for kind, p in (("head", head_dna), ("body", body_dna)):
        entry = kept.get(_key(p)) if p else None
        if entry is None:
            continue
        source, stamp = (entry, "") if isinstance(entry, str) else (str(entry[0]), str(entry[1]))
        out[kind] = (source, stamp)
        if stamp and pose_ui.fingerprint(source) != stamp:
            changed.append(source)
    return out, changed


# --------------------------------------------------------------------------- panel


class MFB_PT_keep_edits(bpy.types.Panel):
    bl_label = "Keep My Edits"
    bl_idname = "MFB_PT_keep_edits"
    bl_parent_id = "MFB_PT_assembler"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "MetaHuman"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        st = _state(context)
        layout = self.layout
        layout.label(text="Put your edits on a new export")
        layout.label(text="of the character from MetaHuman Creator.")
        layout.prop(st, "armature")
        layout.prop(st, "folder")
        if st.armature is not None and not edited_kinds(st.armature):
            layout.label(text="No edits: as it was assembled", icon="INFO")
        elif st.armature is not None and unverified(st.armature):
            layout.label(text="Can't check the DNA it was assembled from:", icon="ERROR")
            layout.label(text="make sure no export was written over it")
            layout.prop(st, "trusted")
        layout.operator("mfb.keep_edits_find", icon="VIEWZOOM")
        if not st.found:
            return
        if st.found != _signature(st):
            layout.label(text="Character or folder changed: find again", icon="ERROR")
            return
        box = layout.box()
        for item in st.items:
            col = box.column(align=True)
            col.prop(item, "use", text=item.label)
            col.label(text=item.detail)
            if item.overlap and item.edit.startswith(K.SKIN):
                col.label(text=f"The new export reweighted {item.overlap} of these too: yours replace them",
                          icon="ERROR")
            elif item.overlap:
                col.label(text=f"The new export changed {item.overlap} of these too: both apply", icon="ERROR")
        for note in st.notes:
            box.label(text=note.text, icon="INFO")
        if not bpy.data.filepath:
            layout.label(text="Save the .blend file first:", icon="INFO")
            layout.label(text="the kept DNA is written next to it")
        row = layout.row()
        row.scale_y = 1.3
        row.operator("mfb.keep_edits_reapply", icon="FILE_REFRESH")


CLASSES = (MFB_KeepItem, MFB_KeepNote, MFB_KeepEdits, MFB_OT_keep_edits_find, MFB_OT_keep_edits_reapply,
           MFB_PT_keep_edits)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.mfb_keep = PointerProperty(type=MFB_KeepEdits)


def unregister():
    del bpy.types.Scene.mfb_keep
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
