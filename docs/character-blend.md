# Character Blend

*Part of the [MetaHuman for Blender guide](HOW_TO_USE.md), Expression Editor. See also: [Neutral Pose](neutral-pose.md).*

**Character Blend** makes a new face between two or more MetaHumans: a bit more of one
character's nose, the other's eyes, half of each for the rest. You set a mix per region: head
shape, jaw, mouth, nose and eyes. The regions fade into each other.

It works on finished characters, with the edits you made in Blender. MetaHuman Creator can blend
faces too, but only the ones it made, and going back to it loses your Blender edits. Use it for
families, look-alikes and crowd variations.

**Open it:** in the 3D Viewport press <kbd>N</kbd>, open the **MetaHuman** tab, expand
**Expression Editor**, then **Character Blend** inside it. Save your .blend file first: the result
goes into a working copy of the DNA next to it.

## What you need

- Two or more characters assembled with the [Character Assembler](character-assembler.md), in the
  same scene. They must come from the **same MetaHuman version**: their LOD 0 heads need the same
  vertices and faces.
- The character that changes, the **base**, picked as the Expression Editor's **Head Rig**.

## Blend faces, step by step

1. **Pick the base** in the Expression Editor's rig field at the top, and click the refresh button
   next to it.
2. **Click Add Character.** It takes the next character's rig in the scene. Pick another rig in
   its field if you want. Add more characters the same way. The cross removes one.
3. **Set the mixes.** Each character has five sliders, from 0 (all base) to 1 (all that
   character):
   - **Head Shape**: everything the other regions don't cover: the skull, forehead, cheeks, ears
     and neck.
   - **Jaw**: the chin and the jaw line.
   - **Mouth**: the lips and the skin around them, and the inside of the mouth.
   - **Nose**: the nose, its wings and nostrils.
   - **Eyes**: the lids and the corners of the eyes.

   With several characters, each takes its own share. Where their mixes add up to more than 1,
   they share the whole region and the base keeps none of it.
4. **Set Soft Edges** if you want: how far each region fades into the next. 1 is the default,
   0 the sharpest, 3 the softest.
5. **Check the settings under "Applies with".** They are the Neutral Pose tab's: **Match Joints**,
   **Update Lower LODs**, **Eyes and Teeth Follow** and **Neck**. Turn on **Eyes and Teeth
   Follow**, so the eyeballs and the teeth go with the new lids and lips. The panel warns you when
   it is off.
6. **Click Preview.** The base head shows the blend. Nothing is saved to the DNA yet. Change the
   sliders and click **Preview** again as often as you like: each preview starts from the base's
   own face. **Back to Base** shows the base's own face again.
7. **Click Apply Blend.** The base takes the blended face as its neutral, as
   [Neutral From Mesh](neutral-pose.md) does: the joints, the lower LODs, the eyes and teeth
   follow, and with **Neck** on **Keep Seam** the neck stays on the body. The status line says how
   far the face moved.

<kbd>Ctrl</kbd>+<kbd>Z</kbd> takes a Preview or an Apply back.

## How it blends

- **Each character is lined up with the base at the neck** first: the middle of the open edge
  where its head meets the body goes on the base's. So the faces mix, not how tall the characters
  are or where they stand.
- **The other characters' faces come from their DNA**: what you applied to them with Apply Neutral
  or Neutral From Mesh. A change still only on a character's head mesh is left out, and a warning
  says so.
- **The base keeps its own expressions.** They move with the new neutral face, as after any
  [Neutral Pose](neutral-pose.md) edit. The other characters' expressions are not mixed in.
- **The regions** are found on the head's UVs. Every MetaHuman head has the same UV layout, so
  they cover the same part of every face.

## Paint the regions

To see the regions, or to change one:

1. Click **Regions to Vertex Groups.** The base head gets four vertex groups: `MFB Blend Jaw`,
   `MFB Blend Mouth`, `MFB Blend Nose` and `MFB Blend Eyes`.
2. Paint a group in **Weight Paint** mode: 1 is all of the region, 0 none of it.
3. Click **Preview** again. While a group exists, the blend uses it for that region.
4. Delete a group to go back to the region as made.

The head shape region has no group: it is everything the other regions leave.

## If something doesn't work

- **"Add another character to blend with".** Click **Add Character**, and pick a rig in its
  field.
- **"Every mix is 0".** Raise at least one slider.
- **"… is the base".** The base can't be blended with itself. Pick another character.
- **"Can't blend … into …: its head has …".** The two characters come from different MetaHuman
  versions, or one head was changed in Edit Mode (vertices added or removed). Character Blend only
  mixes heads with the same vertices and faces.
- **"… has a reshaped neutral that isn't applied".** The base head has an edit on its Basis that
  isn't in its DNA yet. Click **Apply Neutral** to keep it, or undo it, then blend.
- **"… was changed after the Preview"** (Back to Base). You edited the head after the Preview.
  Undo that edit first, or click **Apply Neutral** to keep it.
- **The eyes look wrong after Apply Blend.** The lids moved but the eyeballs stayed: undo, turn on
  **Eyes and Teeth Follow**, and apply again.
- **A region looks too sharp or too soft.** Change **Soft Edges**, or paint the region (see
  above).
- **Anything else from Apply Blend** ("Can't keep the neck seam", a lower LOD that can't follow):
  it is Apply Neutral's message. See [Neutral Pose](neutral-pose.md#if-something-doesnt-work).
