# Nails and Palms

*Part of the [MetaHuman for Blender guide](HOW_TO_USE.md). Back: [Character Assembler](character-assembler.md).*

**Nails and Palms** paints nail polish on a character's fingernails and toenails, and tints the palms
and soles. A MetaHuman body has no nail geometry, and its export has no nail mask: the nails are part
of the body's base colour texture. The tool finds each nail on the body for you, so the colour stays
on the nail.

**Open it:** in the 3D Viewport press <kbd>N</kbd>, open the **MetaHuman** tab, expand **Character
Assembler** and then **Nails and Palms**. Work in **Object Mode**.

## Paint the nails, step by step

1. **Assemble the character with its body and Textures on**, and save the .blend file. The painted
   texture is saved next to it.
2. **Select the character** (its armature or one of its meshes). With one character in the scene,
   the panel uses it. Its name shows at the top.
3. **Choose Fingernails, Toenails or both**, and a **Style**:
   - **Plain**: one colour.
   - **French**: a sheer base in **Colour** and a tip in **Second Colour**, with a curved smile line.
   - **Two Colour**: **Colour** from the cuticle, **Second Colour** at the tip.
   - **Chipped**: one colour, worn off in patches at the tip and the corners.
   - **Natural**: no polish. The nail bed turns a little pinker and the free edge paler.
4. **Set the colours and the cover:**
   - **Coverage**: how far the polish reaches from the tip. 1 covers the whole nail; less leaves bare
     nail at the cuticle, as when the nails have grown.
   - **Tip** (French and Two Colour): how deep the tip's colour goes.
   - **Gloss**: how shiny the polish is in Blender.
   - **Accent Nails**: the ring fingernails in the second colour, plain.
5. **Palms and Soles** (optional): turn on **Palms**, **Soles** or both. They move towards **Tint**
   by **Strength**, with a soft edge along the side of the hand and foot. The skin's detail stays.
6. **Click Apply.** The status bar says how many nails were painted and where the texture went.

Click **Apply** again after any change: each Apply paints a fresh copy of the original texture, so
the earlier polish doesn't add up.

## What Apply changes

- A new image, `<material>_nails_basecolor.png`, saved in a `textures` folder next to the .blend
  file. With an unsaved .blend file, it is packed into it.
- A nail mask, `<material>_nails_mask.png`, saved beside it: white on the polish, black elsewhere.
- The body material shows the new image through a node it adds (**MFB Nails Base Color**). The
  original base colour texture (`Body_Basecolor`) is not changed.
- **Gloss** drives the material's Roughness through the mask (two added nodes, **MFB Nail Mask** and
  **MFB Nail Gloss**). Elsewhere the skin keeps its own roughness.

**Restore** removes the added nodes and shows the original texture and roughness again. The painted
images stay in the file and on disk. <kbd>Ctrl</kbd>+<kbd>Z</kbd> undoes an Apply or a Restore too.

Neck Seam Match and [Hand Detail](hand-detail.md) change the texture under the nails. When you use or restore them
after an Apply, the nails are painted again on top, as they were. So the order doesn't matter, and **Restore** here
keeps what the other two did.

## In Unreal

[Export to Unreal](export-to-unreal.md#nail-polish-and-palms) writes the painted texture beside the
FBX as `<name>_body_basecolor.png`, and the mask as `<name>_body_nail_mask.png`.

- **The colour reaches Unreal.** Import the PNG and use it in place of the character's body base
  colour texture in its body material.
- **The gloss doesn't.** The export has no body roughness map, and the add-on doesn't change the
  Unreal material. To make the polish shine there, use the mask (with **sRGB** off) in your own
  material change.

## How the nails are found

The tool measures the character's own LOD 0 body each time you click Apply. For each finger and toe
it uses the last joint, the skin weights on the digit, and which side of the digit faces away from
the palm (or up, for a toe). The nail runs from the cuticle to the tip on that side, at a width
measured from the digit. Each texel of the texture gets its own point on the body, so the outline
is as sharp as the texture allows. Nothing is copied from Epic's textures.

The masks follow a reshaped body too, since they are measured on it. The bodies tested (Epic's
archetype and a MetaHuman Creator export) share one LOD 0 layout: 30,455 vertices, the same UVs.

## If something doesn't work

- **The panel says "Select a character assembled with its body".** Select the character's armature
  or one of its meshes. The tool needs its LOD 0 body: assemble the character with its body.
- **"… has no base colour texture to paint on".** Assemble the body with **Textures** on.
- **"… shows a texture Transfer Texture made".** Restore it first, then Apply.
- **"… is Unreal Look's preview material".** [Unreal Look](unreal-look.md) shows a material that goes when you
  turn it off. Turn it off, then Apply.
- **"… has no … joint".** The rig isn't a MetaHuman body rig: the tool needs its finger and toe
  joints, including the `_03_in` joints on the palm side of the last knuckles.
- **"The nodes Nails and Palms added … were changed".** A node it added was copied or rewired.
  Click **Restore**, then **Apply**.
- **"… was made over the painted nails and palms".** An older version of the add-on put a neck match or painted
  hands over the nails. Restore it where the message says, click **Apply**, then do it again.
- **Some nails aren't painted.** The warning names them: that digit has no skin weighted to its
  joints, or the body was edited there. Assemble the body again.
- **The painted texture is gone after moving the .blend file.** It is in the `textures` folder next
  to the .blend file: move that folder with it.
- **Two characters share one body material.** Apply paints the material, so both show the polish.
  Give each character its own material first.
