# Clean Up DNA Copies

*Part of the [MetaHuman for Blender guide](HOW_TO_USE.md). Previous: [Export for Other Apps](export-for-other-apps.md).*

Every edit in the Expression Editor, Body Shape or the Pose Editor writes a new working copy of the
DNA next to the .blend file: `<name>_edit.dna`, then `<name>_edit_2.dna` and so on. A head copy
takes 50 to 65 MB, and the add-on never deletes one. Clean Up DNA Copies finds the copies that no
.blend file uses any more and moves them out of the way, ready for you to delete.

**Open it:** in the 3D Viewport press <kbd>N</kbd>, open the **MetaHuman** tab and expand
**Clean Up DNA Copies**, or use the **MetaHuman** menu in the top bar → **Clean Up DNA Copies**.

## Clean up a folder, step by step

1. **Pick the Folder.** Leave it empty for the folder of the open .blend file. With **Read
   Sub-folders Too** on (the default), the .blend files in the folders below it count as well.
2. **Click Scan.** The add-on reads every .blend file and backup (`.blend1`, `.blend2`, …) in the
   folder, without opening them in Blender, and lists every DNA file there with its size. Blender
   stays usable while it reads; **Cancel** stops it.
3. **Check the list.** Click a row to see which files use it:
   - **In use** by a .blend file, or by the file open now (saved or not), or by this Blender
     session: <kbd>Ctrl</kbd>+<kbd>Z</kbd> can go back to any copy made since Blender started, so
     those count until you restart Blender.
   - **Only by backups**: only a `.blend1` or older backup uses it. It is kept, so the backup still
     opens.
   - **Not used**: none of the files read uses it.
   - **Not a working copy**: a DNA file no edit made, such as the `head.dna` a character was
     assembled from. It is listed and left where it is.
4. **Click Move Unused** and confirm. The copies that are not used move to the folder
   `Unused DNA` in the same folder. Nothing is deleted, and nothing is written over: a copy whose
   name is already in `Unused DNA` gets a number, such as `head_edit (2).dna`. The message says how
   much space that frees.
5. **Check, then delete.** Open your .blend files as usual. When all is well, delete the `Unused
   DNA` folder (**Open Unused DNA** shows it). If a file says its DNA is missing, move that copy back
   next to it.

**Before you click Move Unused,** close any other Blender that has a file of this folder open. Its
unsaved changes and its undo steps aren't in the files on disk, so the scan can't see what it uses.

## What counts

- A .blend file names the DNA files it uses in its objects' custom properties. The scan looks for
  each DNA file's name in each .blend file, compressed ones included.
- It compares names, not folders. A .blend file that names a copy of the same name in another
  folder, or one that was moved since it was saved, counts as using it. That can keep a copy you
  could delete; it never moves one a file uses.
- "Not used" means: by none of the .blend files read. A .blend file in another folder can still use
  a copy here, by its full path. If you keep .blend files elsewhere that use this folder's copies,
  don't move them, or move those files here first.

## If something doesn't work

- **"… couldn't be read … nothing is moved".** A .blend file in the folder is damaged, isn't a
  .blend file, or is open in a program that locks it. Until it can be read, what it uses is
  unknown, so nothing counts as unused. Repair it or move it out of the folder, then click **Scan**
  again.
- **"… has been saved since the scan" (or added, moved or deleted).** A .blend file changed after
  the scan, so the list may be out of date. Click **Scan** again.
- **"No .blend file in …".** The copies in that folder belong to .blend files elsewhere. Scan the
  folder the .blend files are in.
- **"Pick a folder, or save the .blend file".** The open file has never been saved, so it has no
  folder. Pick one.
- **A copy says "in use by this Blender session".** Undo can still go back to it. Restart Blender,
  open your file and scan again.
- **"Not moved: it has changed since the scan".** Click **Scan** again.
- **The list is gone.** Opening a file clears it, as what the open file uses has changed. Click
  **Scan** again.
