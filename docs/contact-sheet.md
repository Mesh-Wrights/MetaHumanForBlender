# Expression Contact Sheet

*Part of the [MetaHuman for Blender guide](HOW_TO_USE.md), Expression Editor. See also [Expression Poses](expression-poses.md).*

The **Contact Sheet** renders a set of expressions into one labelled image, to share for review. Each
expression can show twice, side by side: as the original DNA poses it, and as your edited head does
now. Each tile is captioned with the expression's name.

**Open it:** in the 3D Viewport press <kbd>N</kbd>, open the **MetaHuman** tab, expand **Expression
Editor**, then **Contact Sheet** at its bottom. Save your .blend file first: the sheet is saved next
to it.

## Render a contact sheet

1. **Pick the character's rig** at the top of the Expression Editor, and click the refresh button
   at its right.
2. **Pick the expressions:**
   - **Bookmarks**: one tile per bookmark, named after it (see *Bookmarks, Animation and Files*).
   - **Changed**: every expression whose shape differs from the DNA the head was assembled from,
     the combination shapes your edits changed included.
   - **All**: every expression, without the combination shapes.
3. **Pick the layout:**
   - **Edited Only**: each expression as the head shows it now.
   - **Original and Edited**: each expression twice, the original on the left. Pick which DNA is
     the original: **Assembled From** (the file the head was assembled from), or **DNA File** and
     a DNA of this head, such as one you saved earlier with **Save MetaHuman DNA**.
4. **Pick the camera** that sees the face. Leave it empty to use the scene's camera.
5. **Pick the render engine:** **EEVEE** shows the materials, lights and wrinkle maps; **Workbench**
   is a fast draft. Each uses the scene's own settings for that engine.
6. **Set the Tile Size** (width and height of each tile, in pixels) and the **Columns** (0 makes
   the sheet about square).
7. **Click Render Contact Sheet.** The top bar of the 3D Viewport counts the tiles; press
   <kbd>Esc</kbd> to stop. The sheet is saved as `<your .blend name>_contact_sheet.png` next to the
   .blend file, and the status line names it.

An earlier sheet is never overwritten: the next one is `_contact_sheet_2.png`, and so on. Over 64
expressions go on more than one sheet (`_contact_sheet_1.png`, `_contact_sheet_2.png`…).

When it ends, the face, its shape keys and your render settings are back as they were. Nothing is
added to the .blend file, and there is no undo step.

### What the original tiles show

The original DNA's rig poses the face, and the head's shape keys hold that DNA's shapes while the
original tiles render. The head keeps its neutral shape as it is now: after a change on the Neutral
Pose tab, the original tiles show the original expressions on the new neutral face.

## If something doesn't work

- **"Save the .blend file first".** The sheet is saved next to the .blend file. Save it, then
  click again.
- **"Pick a Camera that sees the face, or give the scene a camera".** Add a camera, point it at the
  face, and pick it in **Camera**.
- **The tiles show something other than the face.** The camera doesn't see it. Look through the
  camera (<kbd>Numpad 0</kbd>) and move it.
- **"No bookmarks".** Add bookmarks under *Bookmarks, Animation and Files*, or pick **Changed** or
  **All**.
- **"No expression differs from the DNA the head was assembled from".** Nothing was edited yet:
  pick **Bookmarks** or **All**.
- **"Can't read the DNA … was assembled from".** **Changed** and **Assembled From** compare with
  that file, and it was moved, deleted or damaged. Put it back at the path the message gives, or
  pick **DNA File** and another DNA of the head.
- **"… isn't a DNA of …'s head".** The **DNA File** picked has other meshes. Pick a DNA of this
  head.
- **"Finish editing the pose in the Pose Editor first".** Click **Finish Editing** in the Pose
  Editor, then render again.
- **"… shapes of the original DNA have no shape key on the head"** (a warning). The original DNA has
  shapes the head has no shape key for, so its tiles leave them out. Assemble the head again from
  that DNA to see them.
- **"Playing baked animation: Un-bake to edit".** The character plays its baked animation. Un-bake
  it in the Face Rig panel, then render again.
- **A caption is cut off.** Long names, such as those of combination shapes, run past the tile's
  edge. Set a bigger **Tile Size**.
- **It takes long.** Each tile is a render. Pick **Workbench**, a smaller **Tile Size**, or fewer
  expressions; press <kbd>Esc</kbd> to stop.
