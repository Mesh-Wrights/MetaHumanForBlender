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

## Attach the groom to the face or body in Unreal (Binding)

In Unreal a groom follows a face or a body through a **Groom Binding** asset. Binding writes what
it needs next to the groom, with a script that makes it.

1. **Expand Binding** under the Groom Exporter and **tick it** (the box in its header).
2. **Choose Attach To:** **Face** for scalp hair, brows and beards; **Body** for body hair.
3. **Tick Made on Another Head** (or Body) only if the character in Unreal has another face or
   body shape than the mesh the hair was made on. Leave it off when you made the hair on this
   character. **Made On** is that mesh; left empty, it is the hair's surface mesh, else the
   character's head (Face) or body (Body). The panel names the mesh it found.
4. **Click Export Groom.** Next to `<name>.abc` it writes `<name>_binding.json` and
   `mfb_make_groom_binding.py`. With Made on Another Head ticked it also writes
   `<name>_binding_source.fbx`: that mesh as it shows, in centimetres. The status bar names the
   files.
5. **In Unreal, import the groom.** Then select the groom and the character's face (or body)
   Skeletal Mesh in the Content Browser.
6. **Open the Output Log**, set its command box to **Cmd** and run
   `py "<folder>/mfb_make_groom_binding.py" "<folder>/<name>_binding.json"`.
   It makes `<groom>_<mesh>_Binding` in the groom's folder, imports the source FBX there when there
   is one, builds the binding and saves it. Run it again after a new export to update it.
7. **Set the binding** as the Binding Asset of the groom component on the character.

**Binding Attribute** is optional: the name of a vertex attribute of the face or body Skeletal Mesh
in Unreal. The groom then binds only to triangles where it is above 0, the scalp for example. The
attribute must be on that mesh in Unreal, with *Enabled for Render* ticked in its LOD Info. Leave it
empty to bind to the whole mesh.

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
- **"Not in this scene: …" after Open.** The preset names hair objects this scene doesn't have;
  the rest of the preset is still applied.
- **"… strand roots are more than 5 mm from …".** The roots don't sit on the mesh in Made On.
  Pick the mesh the hair grows on, or bring the roots back to the skin. Unreal ties each root to
  the nearest triangle, so these may float.
- **"The groom was exported, but not its binding kit: …".** The groom file is fine; the message
  says what the kit needs, most often a mesh in **Made On**.
- **In Unreal: "Select one groom and the character's face or body Skeletal Mesh".** Select exactly
  those two assets, then run the script again. Nothing was changed.
- **In Unreal: "… could not be built".** The `[Groom]` lines above it in the Output Log say why.
  Roots far from the mesh: tick **Made on Another Head** if the character's face differs from the
  one the hair was made on. With a source mesh, the face's first material must be the skin: Unreal
  matches the two meshes through the UVs of that section.
