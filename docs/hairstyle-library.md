# Hairstyle Library

*Part of the [MetaHuman for Blender guide](HOW_TO_USE.md). Goes with the [Groom Exporter](groom-exporter.md).*

The Hairstyle Library saves hair as a style, and puts a style on any MetaHuman. Every MetaHuman head has
the same UV layout, so a style remembers where each strand grows on that layout, not the head it was
made on. A beard made for one character can go on the next one, in another .blend file, or on a
colleague's computer.

**Open it:** in the 3D Viewport press <kbd>N</kbd>, open the **MetaHuman** tab, expand **Groom
Exporter**, then **Hairstyle Library** inside it.

The hair must be **Curves** objects (Blender's hair type), on a character assembled with the
[Character Assembler](character-assembler.md).

## Save a style

1. **Select the hair** (one or more Curves objects) on the character. A style can hold several hair
   objects, for example the hair, the eyebrows and a beard. With several characters in the scene, also
   select the character (its rig or its head), unless the hair's surface is already its head.
2. **Click Save Style**, type a **Name** and click **OK**. To save over a style of the same name, tick
   **Replace**.
3. The style is saved in the **Styles Folder** with a small picture of it, and shows in the gallery.

The style keeps the strands, their attributes (width, colour and any others) and the names of their
materials. It doesn't keep the hair's modifiers: it saves the strands as you see them, but every strand,
also those a **Viewport Share** hides, and attached hair at rest. Guide weights aren't kept, as the guides
aren't in the style: make guides again on the new character.

**The Styles Folder** is set at the top of the panel, or in **Edit → Preferences → Add-ons →
MetaHuman for Blender → Hairstyles Directory**. Left empty, styles go to the add-on's own folder in
Blender's user folder. Click the folder button next to it to open it.

## Put a style on a character

1. **Select the character** you want the style on: its rig or its head. With only one character in the
   scene, you don't need to select it.
2. **Click a style** in the gallery. Type in the box above it to show only styles whose name contains
   that text.
3. **Set Fit Within** (20 mm at first). Hair closer to the skin than this keeps its height above the
   new head's skin, so a fringe lying on the forehead stays on it. The rest of each strand follows.
   At 0, every strand keeps its exact shape, turned with the skin where it grows.
4. **Click Add.** Each hair object of the style comes back as a new hair object, a child of the head,
   with the head as its surface. It grows from the same places as before, fitted to this head.

The new hair gets the style's materials if this .blend file has materials of those names. Use
<kbd>Ctrl</kbd>+<kbd>Z</kbd> to take it away again.

A style works on characters assembled in metres or in centimetres: it is saved in real sizes.

## Share styles

Each style is one `.mfbhair` file in the Styles Folder. Copy it to someone else's Styles Folder and
click **Refresh** (the arrows next to the filter box).

The add-on comes without styles: make your own. Don't share styles made from Epic's grooms unless
Epic's licence lets you.

## If something doesn't work

- **"Select the hair (Curves objects) to save as a style".** Select at least one hair Curves object.
- **"No assembled character with a head in this scene".** The hair has to be on a MetaHuman head made
  by the Character Assembler.
- **"Several characters in this scene".** Also select the character to use: its rig or its head.
- **"A style named … is already in the styles folder".** Choose another name, or tick **Replace**.
- **"… strands start more than 1 cm from the head".** Some strands don't grow from the head (for
  example from the shoulders). They are kept, placed from the nearest point of the head, so check
  them after you add the style.
- **"No thumbnail: it couldn't be rendered".** The style is saved without a picture. This can happen
  when Blender can't render on this computer.
- **"No thumbnail: Blender runs without a window".** A script saved the style with Blender in
  background mode, which may have no graphics to render with. Save it again from Blender's window
  for a picture.
- **"… was saved by a newer MetaHuman for Blender".** Update the add-on to use the style.
- **"… is not a hairstyle file, or it is damaged".** The file isn't a style, or it was cut short when
  it was copied. Copy it again.
- **"material … not in this file".** Append the material, or give the hair another one.
- **The hair doesn't follow the face when it moves.** The style is placed on the head at rest. Select the
  hair and click [**Attach Hair**](groom-exporter.md#attach-hair-to-the-character).
