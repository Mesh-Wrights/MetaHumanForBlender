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

   Export Groom runs **Groom Check** first (below) and says in the status bar what it found. It
   writes the file anyway, except for a group of guides only.

**Save** and **Open** at the top store and reload all these settings as a preset.

## Groom Check

Groom Check finds what will go wrong with the ticked hair in Unreal, before you export it.

1. **Tick the hair** in the list, as for the export.
2. **Click Check** (above Export Groom). It reads the hair as the export would: at the current
   frame, with the export settings below the list.
3. **Read the lines.** There is one line per check. A red cross is an error, a warning sign is a
   warning, a tick is fine.
4. **Click Select** on a line to select its hair. Where the line is about some strands, Select
   also selects them and opens Curves Sculpt Mode, so you can comb or delete them. Click Check
   again after you fix something.
5. **Change a limit** with the gear button next to Check. The limits are kept with the scene.

The skin: roots are measured against the hair's **Surface** (the mesh it grows from). Hair with
no Surface is measured against the character's LOD 0 head and body. How deep strands go under the
skin is measured against the character's LOD 0 head and body when the hair belongs to a character,
else against its Surface. Hair with neither is not measured: set its Surface.

Short hair, such as peach fuzz and stubble, sits close to the skin, so it gets tighter limits.
Hair counts as short when most of its strands are shorter than **Short Hair Below** (5 mm).

| Line | What it finds | Limit | Whose rule |
| --- | --- | --- | --- |
| Groups | A group of guides only (an error). Two names on one group ID, one name on two IDs, a row without a name, Strand IDs off (warnings). | — | Guides alone: Unreal's. Epic: "It is not possible to import a guides-only Groom Asset" ([Using Groom Caches](https://dev.epicgames.com/documentation/en-us/unreal-engine/using-groom-caches-with-hair-in-unreal-engine)). Unreal names a group after its first strand (UE 5.7 engine code, GroomBuilder.cpp). The rest is our advice. |
| Strands and points | Strand and point counts per group. Strands with too many points; groups with too many strands or points. | **Points per Strand** 255; 16,777,215 points and 4,194,303 strands a group | Unreal's, from its engine code (UE 5.7 HairStrandsDefinitions.h): Unreal keeps 255 points of a strand and cuts the rest. Epic's docs give no limit. |
| Strand shape | Strands with one point, with no length, with two points in a row at one place, or at NaN. | — | Our advice. |
| Roots on the skin | Roots farther from the skin than the limit. | **Root Distance** 4 mm, **Short Hair Root** 1 mm | 4 mm is what Epic's MetaHuman groom verification uses (UE 5.7 MetaHumanSDK). Unreal's binding itself has no distance: it binds each root to the nearest triangle, so a far root still binds but floats. Short hair: our advice. |
| Under the skin | Strands with a point deeper under the skin than the limit (the root aside). | **Under the Skin** 0.5 mm, **Short Hair Under** 0.2 mm | Our advice. |
| Width | Hair with no width of its own, strands with a point of no width. | — | Our advice. Without a width Unreal uses 1 cm (Epic's [Alembic for Grooms](https://dev.epicgames.com/documentation/en-us/unreal-engine/using-alembic-for-grooms-in-unreal-engine)); the exporter writes **Default Width** instead. |
| Root UVs | Hair with no Surface with UVs (root UVs written as 0, 0), or Root UVs off. | — | Our advice. Without root UVs Unreal makes them by a spherical mapping (Epic's Alembic for Grooms). |
| Size | A **Scale** that writes the hair 10 or more times bigger or smaller than it is, hair bigger than 5 m or smaller than 1 mm across. | — | Our advice. |

The check changes nothing in your scene. Its lines stay until the next check; Select's strands
stay until you close Blender (then Select selects the hair objects only: click Check again).

## Guides

Guides must share a group ID with the hair they guide. Unreal does not import a group that holds
only guides, so the exporter refuses to write one.

With **Z Up** instead of Y Up, set the import rotation to 0 in Unreal's groom import options.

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
- **Groom Check: "… not measured: it has no Surface and the scene has no character".** Set the
  hair's Surface (in the hair's Object Data properties, or with the hair tools), then check again.
- **Groom Check lists roots far off the skin, "the hair isn't on it at all".** The hair is in the
  wrong place, at the wrong size, or has the wrong Surface. Check its location and scale, and
  the Size line.
- **Groom Check's Select selects the hair but no strands.** The strands are kept until Blender
  closes, and only while the hair has the strands it was checked with (a modifier that makes
  strands, such as Interpolate Hair Curves, changes them). Click Check again.
- **Check takes a while on a big groom.** It measures every point against the skin; the progress
  shows at the mouse pointer. Export Groom runs it too.
- **"Not in this scene: …" after Open.** The preset names hair objects this scene doesn't have;
  the rest of the preset is still applied.
