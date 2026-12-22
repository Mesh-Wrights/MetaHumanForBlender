# Eyelash Maker

*Part of the [MetaHuman for Blender guide](HOW_TO_USE.md). It sits in the [Groom Exporter](groom-exporter.md).*

The Eyelash Maker grows strand eyelashes along the edges of a MetaHuman's lids. The lashes are
attached to the head, so they close with the blink. They go into the Groom Exporter as their own
group, `Eyelashes`.

**Open it:** in the 3D Viewport press <kbd>N</kbd>, open the **MetaHuman** tab, expand **Groom
Exporter**, then **Eyelash Maker** inside it.

You need a character from the [Character Assembler](character-assembler.md) with its LOD 0 head
and its eyes (`eyeLeft_lod0_mesh`, `eyeRight_lod0_mesh`).

## Make eyelashes, step by step

1. **Pick the character:** click its rig or its head. With one character in the scene, you can
   skip this. The panel shows the rig's name at the top.
2. **Choose a Style:** *Natural*, *Long* or *Sparse Lower*. A style sets all the values below;
   change any of them after.
3. **Set the lashes of each lid.** Under **Upper Lids** and **Lower Lids**:
   - **Count:** how many lashes per eye.
   - **Length (mm):** the length of the longest lashes.
   - **Curl (°):** how far a lash turns from root to tip. Upper lashes curl up, lower ones down.
4. **Set the curve from the inner corner to the outer one.** **Inner Corner** and **Outer Corner**
   are the length, curl and density there, as a share of the longest lashes. **Peak** is where
   the lashes are longest and densest: 0 at the inner corner, 1 at the outer one.
5. **Set the rest:** **Spread** fans the lashes out toward the corners. **Random** varies their
   length, angle and spacing; another **Seed** gives other variations. **Width (mm)** is a lash's
   width at its root.
6. **Click Make Eyelashes.** The lashes appear as one hair object, `<rig>_Eyelashes`, parented to
   the head. The status bar says how many lashes it made and their group in the Groom Exporter.

To change the lashes, change the settings and click **Make Eyelashes** again. The new lashes take
the place of the old ones, in the same object. Their row in the Groom Exporter keeps its settings.

**Remove Eyelashes** (the bin icon) deletes the lashes and shows the head's lash mesh again.

## The lashes and the head's lash mesh

Every MetaHuman head has a lash mesh of its own (`eyelashes_lod0_mesh`). Show only one of them:
both together look doubled.

- **In Blender,** **Hide Lash Mesh** (on by default) hides the lash mesh while the strand lashes are
  there. Remove Eyelashes shows it again.
- **In Unreal,** a MetaHuman's lashes are a groom of their own, the *Eyelashes* component. Export
  the strand lashes with **Export Groom** and import the file as a groom. If you also send the
  head with its lash mesh, hide the lash mesh where the groom shows.

## How the lashes follow the blink

The lashes grow from the edges of the lids. Each lash knows its place on the head's skin. A
*MfB Eyelashes Follow* modifier moves each lash with the skin it grows from, so the lashes go
with the lids when the face rig blinks. Make Eyelashes turns on the head's **Rest Position**
(Object Data properties → Shape Keys) for this.

**In Unreal,** bind the groom to the face with a groom binding. A groom follows the face's joints
on its own. To follow its blend shapes too, turn on **Support Compute Skin Cache** in the Project
Settings (Rendering → Optimizations) and restart the editor. The MetaHuman lids move with both.

**Export Groom** writes the lashes as they are at the current frame. Put the face at rest before
you export.

## If something doesn't work

- **"No assembled MetaHuman head in this scene".** Assemble a character with the Character
  Assembler first.
- **"Select the character (its rig or its head) first".** There is more than one character in the
  scene: click the rig or the head of the one you want.
- **"… has no eyeballs".** The lashes grow outward from the eyes. Assemble the head with its eye
  meshes.
- **"… doesn't have the MetaHuman head's LOD 0 topology".** The head's vertices or UVs were
  changed. Assemble the head again.
- **"… is in Edit Mode".** Switch the head to Object Mode.
- **"… lashes go into the eyeball".** Lower **Curl** or **Spread**, or make the lashes shorter.
- **The lashes don't move with the blink.** Check that the *MfB Eyelashes Follow* modifier is on
  and that the head's **Rest Position** is ticked.
- **The lashes look doubled.** Tick **Hide Lash Mesh** and click Make Eyelashes again.
