# Nail Maker

*Part of the [MetaHuman for Blender guide](HOW_TO_USE.md). Back: [Character Assembler](character-assembler.md).*

**Nail Maker** makes nail meshes for a character's fingers and toes: natural, round, square, almond,
stiletto or coffin, as long as you want. A MetaHuman body has no nail geometry: its nails are skin
and texture, so they can't reach past the fingertip. Nail Maker puts a real nail on each nail bed,
shaped to it, and weights it to its finger or toe joint, so it follows the hand and goes to Unreal
with the character.

**Open it:** in the 3D Viewport press <kbd>N</kbd>, open the **MetaHuman** tab, expand **Character
Assembler** and then **Nail Maker**. Work in **Object Mode**.

## Make nails, step by step

1. **Assemble the character with its body** at LOD 0. The nails are measured on the LOD 0 body.
2. **Select the character** (its armature or one of its meshes). With one character in the scene,
   the panel uses it. Its name shows in the panel.
3. **Click Make Nails** and choose the options:
   - **Rig**: the character's armature.
   - **Nails**: **Fingers**, **Toes** or **Both**.
   - **Shape**: the free edge's shape.
     - **Natural**: a soft oval, as a natural nail grows.
     - **Round**: a round free edge.
     - **Square**: straight sides and a straight free edge, with small rounded corners.
     - **Almond**: sides that narrow to a soft, rounded point.
     - **Stiletto**: sides that narrow to a sharp point.
     - **Coffin**: sides that narrow to a straight, narrower free edge (also called ballerina).
   - **Length (mm)**: how far the nail reaches past the tip of the finger or toe. 0 ends it at the
     tip; 2 mm (the default) is a short natural free edge.
   - **Thickness (mm)**: how thick the nail is (0.6 mm by default). It is thinner at the cuticle, so
     it meets the skin there.
   - **Curve**: how much the free edge arches down and curves across. 0 goes straight on from the
     nail bed; 1 is the most.
   - **Gap (mm)**: how far above the skin the nail's underside sits (0.1 mm by default).
4. **Click OK.** The status bar says how many nails were made, and on which objects.
5. **Change your mind:** open **Adjust Last Operation** (bottom left of the viewport) and change the
   options. The nails update.

You get one object for the fingernails, `<rig> Fingernails`, and one for the toenails,
`<rig> Toenails`. Each is parented to the rig with an **Armature** modifier.

## What you get

- **Each nail follows its last finger or toe joint**: `index_03_l`, `thumb_03_r`, `bigtoe_02_l` and
  so on. Every vertex of a nail is weighted fully to that joint, so the nail never stretches.
- **Each nail sits on its nail bed**, a hair above the skin. The beds are found on your
  character's own body every time, from its skin weights and finger and toe joints, so the nails fit
  any MetaHuman body, a body you reshaped with [Body Shape](body-shape.md) too.
- **The material `MFB Nails`**, a plain nail colour. Replace it with your own. Making the nails
  again keeps the material you gave them.
- **UVs, the same on every nail.** The top of each nail fills the left half of the UV square, the
  cuticle at the bottom and the free edge at the top. The underside fills the right half. The edge
  is a strip along the bottom. One texture paints all the nails.

Making the fingernails or the toenails again replaces those nails in the same object. Its material,
its modifiers and the other object stay as they are. Nails packed with
[Garment Atlas](character-assembler.md#one-material-for-the-outfit-garment-atlas) get their own
material back: pack them again. Make the fingernails and the toenails with
different options by making them one after the other.

## Send the nails to Unreal

[Export to Unreal](export-to-unreal.md) writes the nails with the character, skinned to the
skeleton, like any mesh bound to the rig. **Selected Meshes Only** with **Body Only** writes just
the nails, for a MetaHuman built in Unreal: the joints they follow are body joints.

In Unreal, the nails follow the animations you play there, also those sent with **Export to Unreal**'s
**Body Animation**.

## Things to keep in mind

- **The nails are made at rest.** Pose the character as you like before or after: the nails are
  always measured on the rest shape, and the rig moves them.
- **Long nails can cross each other, or go into the palm, in a fist.** Curled toes press on each
  other too, and a toenail can go into the next toe. Pose the hand or the foot, select the nails and
  run the **Penetration Report** (under **Bind to Body**) to see which nails go under the skin, and
  shorten them or bend them with **Curve**.
- **Toes that touch get narrower nails.** At rest, each nail keeps out of the next finger or toe.
- **The skin under the nails stays.** It is never seen, and hiding it with **Find Covered Skin**
  would open a gap at the nail's edge, so don't select the nails for it.
- **Edit the nails like any mesh.** Shape a nail in Edit Mode, or paint it. Making the nails again
  replaces your edits.
- Nail Maker reads the body's **Basis** shape. A shape key you didn't apply isn't read.

## If something doesn't work

- **The panel says "Select a character assembled with its body".** Select the character's armature
  or one of its meshes. A character assembled without its body, or without LOD 0, can't have
  nails: assemble it again.
- **"… has no … joint: the nail beds are found from a MetaHuman body's finger and toe joints".**
  The rig doesn't have a MetaHuman body's finger and toe joints, so the nail beds can't be found.
- **"… has no weights on the finger and toe joints".** The body's vertex groups for those joints
  were removed or renamed. Assemble the character again.
- **"No nail bed found for …: no nail there".** That finger or toe has no skin weighted to its last
  joint. The other nails are made.
- **A nail goes under the skin when the hand bends.** The skin around a nail moves with the knuckle
  next to it. Raise **Gap**, or check the pose with the **Penetration Report**.
- **Nothing changed.** A refused Make Nails changes nothing: the status bar says why.
