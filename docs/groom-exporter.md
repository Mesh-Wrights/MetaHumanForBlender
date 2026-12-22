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

## Physics guides

Unreal's hair physics moves guide strands, and the rest of the hair follows them. A file without
guides gets guides that Unreal picks from the hair, which may be a short stray hair. **Make Guides**
makes one smooth guide through the middle of each clump of your hair instead. Open **Physics
Guides** under the Groom Exporter's list.

1. **Select the hair** (one or more Curves objects) in the viewport.
2. **Set how many guides:** **Per cm²** gives that many guides per square centimetre of the area the
   roots cover (2 by default). **Total** gives that many guides per hair object.
3. **Set Points per Guide** (16). Unreal resamples guides for its physics anyway.
4. **Brows, Lashes and Fuzz** stays off: eyebrows, eyelashes and peach fuzz are rarely simulated,
   so they are left out. Turn it on to make guides for them too.
5. **Write Guide Weights** (optional): also store, for each strand, its three nearest guides and
   how much each one counts.
6. **Click Make Guides.** The guides go in a new Curves object, `<hair>_guides`, which moves with
   the hair. It is in the list as guides, with the hair's group ID and name. The status bar says
   how many guides it made. Making them again replaces that object's guides.
7. **Click Export Groom.** The guides and the hair go in the same file.

Curly hair gets guides along the middle of its curls, not along each curl. Press <kbd>Ctrl+Z</kbd>
to take guides back.

**Write Weights** writes guide weights for the selected hair later, for example after you comb the
guides. It uses the hair's own guides, or the guides object you select last. **Clear Weights**
removes them. Making guides again without Write Guide Weights clears the old weights, which were for the
guides they replace.

In Unreal, keep the group's **Guide Type** on **Imported Guides** (the default) so it simulates
these guides. With **Generated Guides** Unreal makes its own guides and ignores these. Unreal uses
guide weights only with Imported Guides, and only when the file has strand IDs: Export Groom writes
them when there are guide weights, even with **Strand IDs** off. Unreal 5.7 follows the first two of
each strand's three guides.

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
- **"Only brows, lashes or fuzz are selected".** Make Guides leaves those out. Turn on **Brows,
  Lashes and Fuzz** to make guides for them.
- **"… has guide weights for …, but … isn't exported as guides in group …".** Tick the guides
  object in the list, mark it as guides and give it the hair's group ID. Or select the hair and click
  **Clear Weights** under Physics Guides.
- **"… has guide weights and … has none".** Once any strand in a file has guide weights, Unreal reads
  every strand with them, so hair without them would all follow one guide. Write weights for that
  hair too, export it in another file, or clear the weights.
- **"… changed since …'s guide weights were written".** The guides have fewer curves than when the
  weights were written. Select the hair and click **Write Weights** again.
- **"… its modifiers change the number of strands".** Guide weights are stored per strand, so apply
  the modifiers that add or remove strands first.
- **"Not in this scene: …" after Open.** The preset names hair objects this scene doesn't have;
  the rest of the preset is still applied.
