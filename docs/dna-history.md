# DNA History

*Part of the [MetaHuman for Blender guide](HOW_TO_USE.md). Previous: [Body Animation Controls](body-animation-controls.md). Next: [Groom Exporter](groom-exporter.md).*

DNA History saves a character's DNA as a **version** while you work, with a short note, and puts any
version back on the character in the scene. The rest of the scene stays as it is: the animation, the
clothes, the lights and the materials.

**Open it:** in the 3D Viewport press <kbd>N</kbd>, open the **MetaHuman** tab and expand
**DNA History**, or use the **MetaHuman** menu in the top bar → **DNA History**.
Save your .blend file first: the versions are kept in a folder next to it.

## Save a version and restore it, step by step

1. **Pick the character** under **Character**, or leave it empty to use the selected armature (or the
   armature of the selected mesh). With separate skeletons, either armature will do: a version holds the
   head and the body.
2. **Click Save Version** and type a note, such as *before the jaw changes*. The version is a copy of
   the character's head and body DNA as they are now.
3. **Work on the character** in the Expression Editor, Body Shape or the Pose Editor.
4. **To go back, pick the version in the list and click Restore.** The list shows when each version was
   saved, its note and its size on disk, newest first. Restore offers to save the state you have now as
   a version first; that option is on by default, so you can come back to it. When a DNA file of the
   character is gone (deleted, or left behind when the project moved), there is no state to save: Restore
   puts the version back all the same, and the status line says the state before wasn't saved.

<kbd>Ctrl</kbd>+<kbd>Z</kbd> takes a restore back, DNA included. **Delete** (the bin) removes the chosen
version and its files, after you confirm. That can't be undone.

## What Restore puts back

The scene keeps its own copy of much of the DNA, so Restore updates the character in place, on every mesh
and LOD that was built:

- the neutral shape and the normals;
- the DNA's shape keys: ones an edit changed, ones an edit added (they go) and ones an edit removed
  (they come back);
- the skin weights of the DNA's joints;
- the rest position of the bones. On one skeleton, a joint the head and the body share follows the body,
  as when the character is assembled. [Extra bones](character-assembler.md#add-ears-horns-or-a-tail-extra-bones)
  move with the joint they hang from;
- the [edit layers](expression-poses.md#switch-off-fade-or-remove-a-sculpt-later-edit-layers): each is as it was
  in the version, one you removed since included. One made since is switched off, as its edit isn't in the DNA any
  more; switch it on and click **Apply Layers** to put it back. Layers merged since are separate again. A version
  saved by an older add-on doesn't have the list: layers made after it are switched off, and an older layer whose
  strength changed since leaves the list, while the face keeps what the version has of it. The status line says how
  many;
- the [Hand Shape](hand-shape.md) sliders, which start from the restored hands.

The live rig and the editors' lists are then refreshed. The character's DNA files become byte copies of
the version, in new working copies next to the .blend file: an edit after a restore never changes the
version.

**What stays:** the mesh objects themselves (clothes, materials and reports point to them), your own shape
keys with their offset from the neutral, your own vertex groups and colours, and the animation keys. A
pose can look different on the restored shape. Clothes keep their fit, so check them if the body's
neutral changed.

**Edits you haven't applied yet,** such as a Basis you reshaped without clicking **Apply Neutral**, are
not in the DNA, so they aren't in a version. Save Version says so, and Restore warns before it replaces
them. Sculpt meshes are separate objects and stay.

**With [Body Animation Controls](body-animation-controls.md) on,** a version that has the joints elsewhere is
refused: the controls were built for where the joints are now. **Bake and Remove Controls** first, and add them
again after.

Restore is all or nothing: if a file can't be written or a mesh can't be changed, the DNA and the scene
stay as they were.

## Where the versions are kept

In a folder named `DNA History` next to the .blend file, with one folder per character. Every
MetaHuman head from MetaHuman Creator is `head.dna`, so a character is told by an id it carries, not by
its name: a copy of the character, or the .blend file saved under another name in the same folder, sees
the same versions. Undo or an older .blend file never loses a version, as the list is read from the
folder. A head with its blend shapes is about 50 MB, so delete the versions you no longer need.

A version's files are never written again. They are plain DNA files: you can also load one in the
Character Assembler.

## When Save As is enough

**File → Save As** also keeps a version: the next edit in the new .blend file goes to a new working copy,
so the old .blend keeps its DNA. Going back that way means reopening the old .blend file, and losing
everything else done since. DNA History puts the DNA back in the scene you have open.
**File → Save Copy** and Blender's backups (`.blend1`) keep the DNA they were saved with too, but they
are whole files to reopen in the same way.

## If something doesn't work

- **"Save the .blend file first".** The versions are kept next to the .blend file: save it, then click
  **Save Version** again.
- **"… shares its mesh data with another object".** A linked duplicate shares the mesh: select it and use
  **Object → Relations → Make Single User → Object & Data**, or delete it.
- **"… no longer has the vertices of its DNA mesh, in their order".** The mesh's topology was changed
  (vertices added or deleted). Undo that change, or assemble the character again.
- **"… is in Edit Mode".** Go back to Object Mode and click **Restore** again.
- **"The version has the head DNA, and … has the head and body DNA".** The version is another
  character's, or the character was assembled again with other parts.
- **"… was assembled without its body rig, so its body DNA can't change".** Assemble the character again
  with **Body Rig** on (under **Advanced**).
- **"Finish editing the pose in the Pose Editor first".** Click **Finish Editing** in the Pose Editor.
- **A version shows a warning icon.** Its folder lost a file or its `version.json` can't be read; the
  reason shows under the list. It can't be restored: delete it.
- **The list misses a version.** Click the refresh button next to **Save Version**: the list is read
  from the folder.
