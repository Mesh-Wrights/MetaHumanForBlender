# Grow Hair

*Part of the [MetaHuman for Blender guide](HOW_TO_USE.md). Part of the [Groom Exporter](groom-exporter.md).*

Grow Hair starts a groom on a MetaHuman head from a ready-made region: scalp, hairline, sideburns,
brows, beard, moustache, stubble or peach fuzz. The hair comes with a density, length, width and
direction that suit the region. You can paint the region, then style the hair with Blender's own
hair tools and export it with the Groom Exporter.

Every MetaHuman head has the same UV layout, so a brow or a beard sits at the same place on every
face. The regions are drawn once on that layout, so they fit every character.

**Open it:** in the 3D Viewport press <kbd>N</kbd>, open the **MetaHuman** tab, expand **Groom
Exporter**, then expand **Grow Hair** at its bottom.

You need a character assembled with a head (**Character Assembler**). It can be in metres or in
centimetres.

## Grow hair, step by step

1. **Pick the Character**: the armature with the head. Left empty, Grow Hair uses the active
   object's character, or the scene's only one.
2. **Pick a Style.** The styles and their regions:

   | Style | Region | Group in the Groom Exporter |
   |---|---|---|
   | Scalp, Short; Scalp, Buzz Cut | the scalp, down to the nape and round the ears | 0, Scalp |
   | Hairline | a band along the front hairline | 0, Scalp |
   | Sideburns | in front of the ears | 0, Scalp |
   | Short Brows; Full Brows | the brows | 1, Brows |
   | Full Beard; Short Beard; Stubble | cheeks, chin, jaw and upper neck, with the moustache | 2, Beard |
   | Moustache | the upper lip | 2, Beard |
   | Peach Fuzz | the face, without the eyes, nostrils and lips | 3, Peach Fuzz |

3. **Change Density, Length and Width** if you want. Picking a style sets them to its own values.
   - **Density** is strands per cm² where the region is full.
   - **Length** is the average strand length in mm. Each strand varies a little.
   - **Width** is the strand width at the root in mm. Strands get thinner toward the tip.
   - **Viewport Share** is the share of strands shown in the viewport. Export Groom always writes
     every strand.
   - **Seed** gives another random spread of the roots.
4. **Click Grow Hair.** The add-on makes a hair Curves object on the head's LOD 0, named after the
   character and the style. The status bar says how many strands it grew, and over how many cm².
5. The hair is now in the Groom Exporter's list, with the group ID and name from the table above.
   If another group in the list (your eyelashes, say) already has that ID, the hair gets a free one, as
   Unreal makes one group of hair with the same ID. Export it as usual.

Click **Grow Hair** again with the same style to grow that hair again, with your new settings. It
replaces the strands of the same object: its modifiers, material and Groom Exporter settings stay.
A different style makes a new object.

## Paint the region

The first Grow Hair of a region writes the region into a vertex group on the head, named
`MFB Hair <Region>` (for example `MFB Hair Beard`). After that, Grow Hair grows from that group as it
is. A weight of 1 gives the full density, 0.5 half of it, 0 none.

1. **Click Paint Region.** The head goes into Weight Paint with the style's group active. If the
   head has no such group yet, it is made from the ready-made region first.
2. **Paint** a hairline, a beard line, or a gap in the brows.
3. **Click Grow Hair** again to grow from what you painted.

**Reset Region** draws the group again from the ready-made region. What you painted in it is lost.

## Style the hair

The hair is set up the way Blender's own hair tools expect: its surface is the head, with the
head's UV map, and each strand knows the spot on the skin it grows from. So you can comb, cut and
add hair in **Sculpt Mode**, and add Blender's hair node groups from **Add Modifier → Hair**
(Clump, Curl, Frizz and the others). Sizes are real: a 20 mm beard is 20 mm long, on a character
in metres or in centimetres. In Sculpt Mode the viewport share applies too: set **Viewport Share**
to 1 and grow again to comb every strand.

Peach fuzz can mean over a hundred thousand strands. It shows 10% of them in the viewport by
default, through a modifier named *Viewport Share*. Don't apply that modifier, or the hidden
strands are gone.

## If something doesn't work

- **"Pick a character in Grow Hair".** Assemble a character with a head first, or pick its armature
  in **Character**.
- **"… is in Edit Mode: switch to Object Mode first".** Leave Edit Mode on the head, or on the hair,
  then click again.
- **"No strands to grow: … vertex group … has no weight on the skin".** The region's vertex group is
  empty. Paint it, or click **Reset Region**.
- **"… strands is more than 2,000,000: lower the density".** Lower **Density**, or paint a smaller
  region.
- **The hair is in the wrong place.** Grow Hair needs a MetaHuman head with its own UV layout. A
  head whose UVs were changed gets the regions in the wrong place.
- **The hair moves away from the face when you animate.** Grown hair sits on the head at rest. To make
  it follow the face, select it and click
  [**Attach Hair**](groom-exporter.md#attach-hair-to-the-character).
- **Your painting is gone.** **Reset Region** draws the ready-made region over it. Use
  <kbd>Ctrl+Z</kbd> to get it back.
