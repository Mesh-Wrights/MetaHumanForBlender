# Groom Exporter

*Part of the [MetaHuman for Blender guide](HOW_TO_USE.md). Previous: [DNA History](dna-history.md). Next: [Hair Cards](hair-cards.md).*

The Groom Exporter writes Blender hair to Alembic files that Unreal imports as grooms.
It also attaches hair to the character, so the hair follows the face rig and the body as you animate.

**Open it:** in the 3D Viewport press <kbd>N</kbd>, open the **MetaHuman** tab and expand
**Groom Exporter**, or use the **MetaHuman** menu in the top bar → **Groom Exporter**.

The hair must be **Curves** objects, Blender's hair type (**Add → Curves**, then the hair tools).
Old particle-system hair and other curve types aren't listed: convert them to Curves first.
To start new hair on a MetaHuman head from a ready-made scalp, brow or beard region, use
[**Grow Hair**](grow-hair.md) at the bottom of the panel.

To set the strands' width, colour, roughness and clumps before you export, use
[**Strand Look**](strand-look.md), inside the Groom Exporter.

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

   Export Groom runs **Groom Check** first (below) and says in the status bar what it found. It
   writes the file anyway, except for a group of guides only. Ticked hair that Blender doesn't
   evaluate (**Disable in Viewports** is on, or its collection is unticked in the Outliner) stops
   the export and the check, by name: it would be written without its modifiers. Hair hidden with
   <kbd>H</kbd> or the eye icon is written as it shows. Hair you deleted since Refresh is taken
   off the list and not written.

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
6. **Detach** takes it off again: the hair keeps its place, and gets back its parent and surface, also
   when you renamed them. If you deleted one since, a warning says so.

Attach measures the hair against the character **at rest**, so groom with the face board at neutral
and the body in its rest pose. You can attach empty hair and groom after: new strands follow too.
**Export Groom** always writes attached hair at rest, as Unreal expects, whatever the face and body
do on that frame. Root UVs come from the head (or body) UVs.
## Groom Check

Groom Check finds what will go wrong with the ticked hair in Unreal, before you export it.

1. **Tick the hair** in the list, as for the export.
2. **Click Check** (above Export Groom). It reads the hair as the export would: at the current
   frame, every strand, with the export settings below the list. Hair attached to a character is
   measured at rest, so a pose doesn't matter.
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
   compare. It is in the list with the same group, not ticked.
7. **Follow Skin For** (30 mm): near the root, a strand turns with the skin around it; further
   along, with the whole head. Long hair then moves as one piece, and doesn't bend with each small
   change of the skin under its root. **Lift Gap** (0.2 mm): strands that end up under the skin
   are lifted out to this far above it.
8. **Click OK.** The status bar says how far the roots moved and how many points were lifted out.

Each root keeps its place on the skin, found by its UV (all MetaHuman heads share one UV layout),
and its height above it. The strands keep their length. Between characters, the hair's parent,
Surface and width go to the other character, in its units (metres or centimetres). Attached hair is
then attached to that character, and Grow Hair and Eyelash Maker take the hair for that character's.
Press <kbd>Ctrl+Z</kbd> to take a refit back.

To copy hair that has guide weights, select its guides too: the copy of the hair then follows the copy
of the guides. Without them, the copy has no guide weights.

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
- **The groom doesn't follow the face or body in Unreal.** It needs a Groom Binding: tick
  **Binding** and see [Groom Binding](groom-binding.md).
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
- **"Only brows, lashes or fuzz are selected".** Make Guides leaves those out. Turn on **Brows,
  Lashes and Fuzz** to make guides for them.
- **"… has guide weights for …, but … isn't exported as guides in group …".** Tick the guides
  object in the list, mark it as guides and give it the hair's group ID. Or select the hair and click
  **Clear Weights** under Physics Guides.
- **"… has no guide weights: they were for …'s guides".** Hat Hair or Refit Groom copied hair without
  its guides. Select the guides with the hair, or make guides for the copy.
- **"… has guide weights and … has none".** Once any strand in a file has guide weights, Unreal reads
  every strand with them, so hair without them would all follow one guide. Write weights for that
  hair too, export it in another file, or clear the weights.
- **"… changed since …'s guide weights were written".** The guides have fewer curves than when the
  weights were written. Select the hair and click **Write Weights** again.
- **"… its modifiers change the number of strands".** Guide weights are stored per strand, so apply
  the modifiers the message names first. *Viewport Share* and *MfB Attach Hair* don't count: never
  apply those.
- **"Not in this scene: …" after Open.** The preset names hair objects this scene doesn't have;
  the rest of the preset is still applied.
- **"… is not a groom preset".** Open takes the .json files that **Save** writes. The message says
  what is wrong with the file; nothing is set from it.
- **"… isn't evaluated in the view layer" or "… isn't in the view layer".** A ticked hair has
  **Disable in Viewports** on (the monitor icon in the Outliner), or sits in a collection that is
  unticked there. Turn it on again, or untick the hair in the list.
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
