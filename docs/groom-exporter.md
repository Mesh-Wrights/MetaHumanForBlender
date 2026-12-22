# Groom Exporter

*Part of the [MetaHuman for Blender guide](HOW_TO_USE.md). Previous: [DNA History](dna-history.md). Next: [Export to Unreal](export-to-unreal.md).*

The Groom Exporter writes Blender hair to Alembic files that Unreal imports as grooms.
It also attaches hair to the character, so the hair follows the face rig and the body as you animate.

**Open it:** in the 3D Viewport press <kbd>N</kbd>, open the **MetaHuman** tab and expand
**Groom Exporter**, or use the **MetaHuman** menu in the top bar → **Groom Exporter**.

The hair must be **Curves** objects, Blender's hair type (**Add → Curves**, then the hair tools).
Old particle-system hair and other curve types aren't listed: convert them to Curves first.
To start new hair on a MetaHuman head from a ready-made scalp, brow or beard region, use
[**Grow Hair**](grow-hair.md) at the bottom of the panel.

![The Groom Exporter with numbered steps: 1 the list of hair objects (two layers of long hair and the eyebrows), 2 Group ID and Group Name, 3 Set Group ID and Toggle Guides, 4 File, 5 Export Groom](images/howto/steps/groom.jpg)

## Export hair, step by step

1. **Click Refresh** to list the hair Curves objects in the scene, and **tick the ones to export**
   (**All** and **None** tick them all or none). Click Refresh again after you add hair.
2. **Name each groom:** click a row and set its **Group ID** and **Group Name** below the list.
   Hair with the same group ID becomes one groom group in Unreal.
3. **Set Group ID** gives one ID to every *ticked* row at once. **Toggle Guides** marks the
   selected row as guide curves (rows with "guide" in the name start as guides).
4. **Set File** to where the Alembic file goes. Left empty, it writes `groom.abc` next to the
   .blend file.
5. **Click Export Groom.** It writes the hair as it is at the current frame (attached hair at rest), in centimetres and
   Y-up by default (**Scale** 100), with the attributes Unreal's groom importer expects. The
   status bar says how many strands and grooms it wrote.

**Save** and **Open** at the top store and reload all these settings as a preset.

## Attach hair to the character

Hair made with Blender's hair tools stays where it was made. Attach it to the character, and its
strands move with the skin they grow from: brows rise with the brows, a beard opens with the jaw, a
ponytail turns with the head.

1. **Select the hair** Curves objects, and **the character** (its rig or one of its meshes). With
   one character in the scene, the hair alone is enough.
2. Under **Attach to Character**, pick where the hair **grows from**: **Auto** (the head or the body,
   whichever most of its roots are nearest), **Head** or **Body**. Each hair object grows from one
   of them: split beard and chest hair into two objects.
3. **Click Attach Hair.** The hair now uses the character's LOD 0 head (or body) as its surface,
   with its UV map, and gets a *MfB Attach Hair* modifier. It is parented to that mesh.
4. **Move the face board, pose the body or play an animation.** The strands follow the skin, blend
   shapes and joints alike. A chain icon in the list marks attached hair.
5. **Viewport Strands** shows a share of the strands in the viewport, so playback stays fast. Renders
   and Export Groom keep every strand. It is one setting for all attached hair in the file.
6. **Detach** takes it off again: the hair keeps its place, and gets back its parent and surface.

Attach measures the hair against the character **at rest**, so groom with the face board at neutral
and the body in its rest pose. You can attach empty hair and groom after: new strands follow too.
**Export Groom** always writes attached hair at rest, as Unreal expects, whatever the face and body
do on that frame. Root UVs come from the head (or body) UVs.

## Guides

Guides must share a group ID with the hair they guide. Unreal does not import a group that holds
only guides, so the exporter refuses to write one.

With **Z Up** instead of Y Up, set the import rotation to 0 in Unreal's groom import options.

## Refit hair to a changed head or another character

Hair is made on the head as it was. After you change the head's shape (Neutral From Mesh, Any
Topology, Apply Neutral, Body Shape), brows and beards float off or sink in. **Refit Groom** moves
the hair with the skin it grows from. It also moves hair made on one MetaHuman onto another.

1. **Apply your change to the head first** (Apply Neutral, or Apply Body for the body). Refit Groom
   reads the head as it is now.
2. **Select the hair** (one or more Curves objects). To move it to another character, also click
   that character's rig last, so it is active.
3. **Click Refit Groom** in the Groom Exporter.
4. **Choose From:**
   - **Skin As It Was** for a changed head. **DNA File** is the DNA the head had when you made the
     hair. It starts on the DNA the hair was last refit to, or else the DNA the character was
     assembled from. Pick an older working copy (`<name>_edit_2.dna`…) if you made the hair after
     an earlier change.
   - **Another Character** to move the hair from the character it was made on. Its head must have
     the same vertices as the other's: every MetaHuman head does.
5. **To** is the character the hair goes on. **Skin** is the mesh the hair grows on: **Auto** takes
   the hair's Surface (the head, or the body for body hair).
6. **Result:** **Replace** refits the hair itself. **Copy** makes a refit copy next to it, to
   compare.
7. **Follow Skin For** (30 mm): near the root, a strand turns with the skin around it; further
   along, with the whole head. Long hair then moves as one piece, and doesn't bend with each small
   change of the skin under its root. **Lift Gap** (0.2 mm): strands that end up under the skin
   are lifted out to this far above it.
8. **Click OK.** The status bar says how far the roots moved and how many points were lifted out.

Each root keeps its place on the skin, found by its UV (all MetaHuman heads share one UV layout),
and its height above it. The strands keep their length. Between characters, the hair's parent,
Surface and width go to the other character, in its units (metres or centimetres). Press
<kbd>Ctrl+Z</kbd> to take a refit back.

## If something doesn't work

- **The list is empty, or your hair is missing.** Click **Refresh.** Only Curves objects are
  listed: convert particle hair to Curves first.
- **"No grooms chosen for export".** Tick at least one row in the list.
- **"Group ID … has only guide curves".** Give the guides the same group ID as the hair they
  guide.
- **"&lt;object&gt;: no radius attribute, using 0.10 mm".** The hair has no width of its own; set
  **Default Width (mm)** to the width you want.
- **"… no surface with UVs, root UVs set to 0".** Give the hair a surface mesh with UVs (the hair
  tools' *Surface* setting) if you need root UVs in Unreal.
- **"Select the character … with the hair" or "Select one character".** Select the hair and one
  character's rig or mesh, then click **Attach Hair** again.
- **"Most roots are off the head at rest".** The hair was groomed away from the skin, or on a posed
  face or body. Strands keep that gap. Put the character at rest and groom there.
- **Attached hair jumps or stays behind.** The hair may have been groomed while the face was posed:
  Detach, put the face at neutral, groom and Attach again. Hair on overlapping UVs can't find its
  spot; Blender shows a warning on the modifier.
- **Playback is slow.** Lower **Viewport Strands**.
- **"Not in this scene: …" after Open.** The preset names hair objects this scene doesn't have;
  the rest of the preset is still applied.
- **"… don't have the same faces on the same vertices".** Refit Groom works between heads (or
  bodies) of the same topology. A head reshaped with Neutral From Mesh, Any Topology included,
  keeps it; a mesh rebuilt by hand doesn't.
- **"… doesn't have the faces of head_lod0_mesh on the same vertices"** with Skin As It Was. The
  DNA file is another character's part, or a body DNA for a head: pick the head DNA you made the
  hair on.
- **The hair moved, but not as you expected.** Check the **DNA File**: it must be the head as it
  was when you made the hair. Press <kbd>Ctrl+Z</kbd> and refit again from the right one.
- **"N strands have their roots over 5 mm from the skin".** Those strands don't grow from the
  skin, so they move with the whole head. If that's all the hair, check that From is the head you
  made it on.
- **"N points were under the skin before".** These were under the skin before the refit, so they
  stay there.
