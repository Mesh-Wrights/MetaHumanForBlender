# Hat Hair

*Part of the [MetaHuman for Blender guide](HOW_TO_USE.md). Part of the [Groom Exporter](groom-exporter.md).*

Hat Hair makes a copy of a groom that fits under a hat, hood or helmet. Strands inside the hat are
pressed down under its inner side and lie along the head. Strands that come out under the brim keep
falling as they did. The original groom stays as it is, so you can export both: one for the outfit
with the hat, one for the others.

**Open it:** in the 3D Viewport press <kbd>N</kbd>, open the **MetaHuman** tab, expand **Groom
Exporter**, then expand **Hat Hair** at its bottom.

You need the hair as **Curves** objects that grow from the head (their **Surface**, in the Object
Data properties), and the hat as a mesh, put on the head where it will be worn.

Put a posed character back at rest first, and the hat with it. Hair attached to the head moves with the pose, and
a groom is made at rest.

## Make hat hair, step by step

1. **Select the hair and the hat.** Select several hair objects to make a copy of each. If the hair
   has guide weights (Physics Guides), select its guides too. If the hair's Surface isn't the head,
   select the head too, and click the hat last so it is the active object.
2. **Set the Gap**: the room left between the hair and the inside of the hat, in mm. 1 mm by
   default.
3. **Set Shorten Up To**: how much shorter a strand may come out.
   - At **0%** (the default) the length the hat takes comes back below the brim, as with a real
     hat: more of each long strand hangs below it.
   - At **100%** every strand keeps its tip where it was, and comes out shorter.
4. **Bend Length**: below the brim, the hair bends in under the hat, then falls as before. This is
   how far along the strand (in mm) the bend fades out. 30 mm by default.
5. **Remove Hidden Strands** (on by default) leaves out the strands that are wholly under the hat.
   No one sees them, and the groom is lighter.
6. **Click Hat Hair.** The add-on makes `<hair>_hat` next to the hair, hides the original and
   selects the copy. The status bar says how many strands it pressed and removed.
7. **Change a setting** in the **Adjust Last Operation** panel (bottom left of the viewport) to
   make the copy again with it.
8. **Export the copy on its own.** It is in the Groom Exporter's list with the original's group,
   not ticked. Untick the original, tick the copy, set a new **File** and click **Export Groom**.
   Exported together into one file, the two would make one groom.

## In Unreal

Import the copy's file as a groom of its own. A groom binding is made for one groom, so make a
binding for the hat groom too (right-click the groom → **Create Binding Asset**, with the head's
skeletal mesh). For the outfit with the hat, set the Groom component's **Groom Asset** and
**Binding Asset** to the hat groom and its binding. In a Blueprint, **Set Groom Asset** swaps it.

## How it decides what is under the hat

From each hair point, the add-on finds the nearest point of the head and looks straight out from
the skin there. If it meets the hat, the point is under the hat, and the distance is the room
there. If it meets nothing (past the brim, at the face, at an open back), the point is free.

- An open hat's brim needs nothing else: hair is under the hat where the skin under it is.
- Hoods and helmets work the same way: the ears, cheeks and neck they cover are under them too.
- A thick hat, or one whose faces point inward, works too: the first side met from the head is
  the inside.

Hair under the hat keeps its height if it has room, and is bent ever closer to the hat, less the
Gap, if it hasn't. Strands keep their layers: a strand above another stays above it. Roots never
move, and no hair goes under the skin.

## If something doesn't work

- **"Select the hat too"** or **"Select one hat"**. Select the hair and exactly one hat. With a head
  that isn't the hair's Surface, select it too and click the hat last.
- **"… has no surface mesh to grow from".** Set the hair's **Surface** to the head (Object Data
  properties), or select the head with the hair and the hat.
- **"Nothing to press".** No hair is under the hat. Put the hat on the head first, where it will be
  worn, and check that it's over the hair.
- **"… points stay through the hat …".** The hat lies on the skin there, or closer than the Gap:
  the hair can't fit between. Make the Gap smaller, or move the hat out a little.
- **"… up to …% shorter where tips stay under it"**. Short hair under the hat has nowhere to put
  its length. That's expected; with Remove Hidden Strands on, most of it is removed anyway.
- **Hair pokes through the hat between strands.** Hat Hair moves each strand on its own and
  doesn't test strands against each other. Try a bigger Gap.
- **"… moves with the posed character …".** The copy would keep the pose. Put the character at rest, then
  click **Hat Hair** again.
- **"… has no guide weights: they were for …'s guides".** You copied the hair without its guides. Select them
  with the hair, or click **Make Guides** for the copy.
- **The copy keeps Attach Hair.** It follows the face or body as the original does. Other modifiers (Blender's
  hair node groups) are applied to the copy's strands.
