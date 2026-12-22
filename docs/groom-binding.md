# Groom Binding

*Part of the [MetaHuman for Blender guide](HOW_TO_USE.md). Part of the [Groom Exporter](groom-exporter.md).*

In Unreal a groom follows a face or a body through a **Groom Binding** asset. **Binding**, in the
Groom Exporter, writes what that binding needs next to the groom, with a script that makes it in
Unreal.

**Open it:** in the 3D Viewport press <kbd>N</kbd>, open the **MetaHuman** tab, expand
**Groom Exporter**, then **Binding** below it.

## Attach a groom to the face or body, step by step

1. **Expand Binding** under the Groom Exporter and **tick it** (the box in its header).
2. **Choose Attach To:** **Face** for scalp hair, brows and beards; **Body** for body hair.
3. **Tick Made on Another Head** (or Body) only if the character in Unreal has another face or
   body shape than the mesh the hair was made on. Leave it off when you made the hair on this
   character. **Made On** is that mesh; left empty, it is the hair's surface mesh, else the
   character's head (Face) or body (Body). The panel names the mesh it found.
4. **Click Export Groom.** Next to `<name>.abc` it writes `<name>_binding.json` and
   `mfb_make_groom_binding.py`. With Made on Another Head ticked it also writes
   `<name>_binding_source.fbx`: that mesh as it shows, in centimetres, or at rest for hair attached to
   the character, which is exported at rest too. The status bar names the files.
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

## Made on another head

Unreal's binding can move a groom made on one head to another: give it the head the groom was made
on as its *source mesh*. Unreal matches the two heads through their UVs, which every MetaHuman
head shares, and moves the hair roots from one shape to the other. When the hair was made on this
character, a source mesh doesn't help: leave **Made on Another Head** off.

## If something doesn't work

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
