# Groom Exporter

*Part of the [MetaHuman for Blender guide](HOW_TO_USE.md). Previous: [Pose Editor](pose-editor.md). Next: [Export to Unreal](export-to-unreal.md).*

The Groom Exporter writes Blender hair to Alembic files that Unreal imports as grooms.

**Open it:** in the 3D Viewport press <kbd>N</kbd>, open the **MetaHuman** tab and expand
**Groom Exporter**, or use the **MetaHuman** menu in the top bar → **Groom Exporter**.

The hair must be **Curves** objects, Blender's hair type (**Add → Curves**, then the hair tools).
Old particle-system hair and other curve types aren't listed: convert them to Curves first.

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
5. **Click Export Groom.** It writes the hair as it is at the current frame, in centimetres and
   Y-up by default (**Scale** 100), with the attributes Unreal's groom importer expects. The
   status bar says how many strands and grooms it wrote.

**Save** and **Open** at the top store and reload all these settings as a preset.

## Guides

Guides must share a group ID with the hair they guide. Unreal does not import a group that holds
only guides, so the exporter refuses to write one.

With **Z Up** instead of Y Up, set the import rotation to 0 in Unreal's groom import options.

## Strand Look: width, colour, roughness and clumps

Unreal reads the width, colour and roughness of every point of a strand, and a clump ID for every
strand, from the groom file. **Strand Look** sets them on the hair, and **Export Groom** writes them.

1. **Select the hair** Curves object (or several: they all get the look of the active one).
2. Expand **Strand Look** inside the Groom Exporter. It shows the active hair's settings.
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

- **The list is empty, or your hair is missing.** Click **Refresh.** Only Curves objects are
  listed: convert particle hair to Curves first.
- **"No grooms chosen for export".** Tick at least one row in the list.
- **"Group ID … has only guide curves".** Give the guides the same group ID as the hair they
  guide.
- **"&lt;object&gt;: no radius attribute, using 0.10 mm".** The hair has no width of its own; set
  **Default Width (mm)** to the width you want.
- **"Pick the guide curves for the clumps".** Under Clumps, pick the guide Curves object in **Guides**,
  or set **From** to Clump Node or Count.
- **"… has no 'guide_curve_index' attribute".** Clump Node needs Blender's *Clump Hair Curves* or
  *Create Guide Index Map* modifier on the hair (**Add Modifier → Hair**).
- **"… modifiers make … strands from …".** A modifier makes new strands, so the look set on the
  strands you combed may not reach them. Check it on the result, or apply the modifier first.
- **Apply Strand Look is greyed out.** Switch to Object Mode.
- **"… no surface with UVs, root UVs set to 0".** Give the hair a surface mesh with UVs (the hair
  tools' *Surface* setting) if you need root UVs in Unreal.
- **"Not in this scene: …" after Open.** The preset names hair objects this scene doesn't have;
  the rest of the preset is still applied.
