# Strand Look

*Part of the [MetaHuman for Blender guide](HOW_TO_USE.md), inside the [Groom Exporter](groom-exporter.md).*

Unreal reads the width, colour and roughness of every point of a strand, and a clump ID for every
strand, from the groom file. **Strand Look** sets them on the hair, and **Export Groom** writes them.

**Open it:** in the 3D Viewport press <kbd>N</kbd>, open the **MetaHuman** tab, expand
**Groom Exporter**, then **Strand Look** at its bottom. You need Object Mode.

1. **Select the hair** Curves object (or several: they all get the look of the active one).
2. **Strand Look** shows the active hair's settings: each hair object keeps its own.
3. **Width:** set **Root Width** and **Tip Width** in millimetres, and **Taper Start**: where along
   the strand it starts to narrow (0 at the root, 1 at the tip).
4. **Colour:** set the **Colour** at the root and the **Tip Colour**. **Variation** makes each strand a
   little lighter or darker. **Greys** turns that share of the strands **Grey**.
5. **Roughness:** set it at the root and the tip, with a **Variation** per strand.
6. **Clumps** gives each strand a clump ID. **From**: **Nearest Guide** (pick the guide curves; each
   strand joins the guide whose root is nearest), **Clump Node** (Blender's *Clump Hair Curves* or
   *Create Guide Index Map* on this hair) or **Count** (that many clumps, spread evenly).
7. **Seed** gives another random spread of the variation, greys and clumps.
8. **Click Apply Strand Look.** Untick a part (Width, Colour, Roughness, Clumps) to leave it as it is.
   Undo takes it back.

Apply again after you add or comb strands. The look is stored on the hair as the attributes
`radius`, `color`, `roughness` and `clump_id`. Export Groom writes them as the strand widths,
`groom_color`, `groom_roughness` and `groom_clumpid` (untick **Roughness** or **Clump IDs** under
Export to leave those out).

**MetaHuman's hair material** colours the hair from its own Melanin, Redness and Dye settings, and
takes roughness from its own settings too. The colour and roughness you set here show in Unreal with
a material that reads them from the **Hair Attributes** node. Width and clumps count with any material.

## If something doesn't work

- **"Pick the guide curves for the clumps".** Under Clumps, pick the guide Curves object in **Guides**,
  or set **From** to Clump Node or Count.
- **"… has no 'guide_curve_index' attribute".** Clump Node needs Blender's *Clump Hair Curves* or
  *Create Guide Index Map* modifier on the hair (**Add Modifier → Hair**).
- **"… modifiers make … strands from …".** A modifier makes new strands, so the look set on the
  strands you combed may not reach them. Check it on the result, or apply the modifier it names first.
- **Apply Strand Look is greyed out.** Switch to Object Mode.
