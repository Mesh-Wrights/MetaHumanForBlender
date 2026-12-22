# Hair Cards

*Part of the [MetaHuman for Blender guide](HOW_TO_USE.md). Previous: [Groom Exporter](groom-exporter.md). Next: [Export to Unreal](export-to-unreal.md).*

Hair Cards turns Blender hair into game hair cards: flat strips with a hair texture. Use them where
strands cost too much: in games, at lower levels of detail, and for crowds.

**Open it:** in the 3D Viewport press <kbd>N</kbd>, open the **MetaHuman** tab and expand
**Hair Cards**, or use the **MetaHuman** menu in the top bar → **Hair Cards**.

The hair must be a **Curves** object, the same hair the [Groom Exporter](groom-exporter.md) writes.

## Make cards, step by step

1. **Select the hair** (a Curves object). The panel names it.
2. **Choose how many cards.** **High**, **Medium** and **Low** set the cards, LODs and texture size
   for you. Or set them yourself:
   - **Cards:** the cards at LOD 0, one per clump of strands.
   - **LODs:** levels of detail. Each one has half the cards of the one before, wider, and a texture of
     its own.
   - **Segments:** quads along each card. Curly hair needs more.
3. **Choose the width.** With **Width (mm)** at 0, each card is as wide as its clump of strands;
   **Width Scale** makes all of them wider or narrower. Any other width makes every card that wide.
4. **Choose the Texture Size** of each LOD's texture.
5. **Click Make Cards.** It groups the strands into clumps by shape and place, lays one card along
   the middle of each clump, flat to the scalp, and draws the clump's strands into the card's part of
   the texture. Large hair takes a while: the progress shows in the status bar. The cards appear
   next to the hair as `<hair>_Cards_LOD0`, `_LOD1` and so on. The lower LODs are hidden.

The cards are made from every strand, also those a **Viewport Share** below 100% hides, and from the hair at
rest: a posed character gives the same cards.

Click **Make Cards** again to try other settings: it replaces the cards. **Undo** gives the earlier
ones back.

**Your own clumps:** put an integer attribute on the hair's curves (one value per strand) and type
its name in **Clump Attribute**. Strands with the same value make one card at LOD 0, and **Cards** is
not used. **Seed** groups the strands another way when you don't use an attribute.

## What the texture holds

Each LOD has one texture atlas, made from the strands themselves. The textures are packed into the
.blend file:

- **Coverage:** how much of each pixel the strands cover. This is the opacity.
- **Depth:** how far each strand is in front of the card or behind it. Mid-grey is on the card,
  darker is in front of it, white is where there is no hair.
- **Tangent:** which way the strands run across the card.
- **Attributes:** red and green hold the root's UV on the scalp, blue runs from 0 at the root to 1
  at the tip, alpha is a random number per strand.
- **Material:** the strands' colour, when the hair has a `color` attribute.

The preview material shows the coverage as opacity and the colour.

## Use the cards in Unreal as groom cards

1. **Click Export Cards** and choose a folder. For each LOD it writes `<hair>_Cards_LOD<n>.fbx` in
   centimetres, one PNG per texture, and a `.json` file with the settings.
2. In Unreal, **import the FBX** as a static mesh. Use the same import options as your character, so
   the cards sit on the groom.
3. **Import the PNGs.** Turn **sRGB** off on all of them except `_Material`.
4. Open the **groom asset** (from the [Groom Exporter](groom-exporter.md)), go to the **Cards** panel
   and add one entry per LOD. Set **Mesh** to the card static mesh, **Guide Type** to **Generated**,
   the **Group Index** and **LOD Index**, and the texture **Layout** to **Card Default**. Put the PNGs
   in the slots in this order: Depth, Coverage, Tangent, Attributes, Material. Leave Auxiliary empty.
5. Give the cards a **hair material**: Shading Model **Hair**, and **Use with Hair Strands** on.

## Use the cards as a mesh on the character

The cards are an ordinary mesh with a `hair` vertex group over all of it.

1. Select the cards and use **Bind to Body** with **Hair** set to **Whole Meshes** (or **Vertex
   Group**, `hair`). The cards follow the head joint.
2. Send them with **[Export to Unreal](export-to-unreal.md)**, with **Selected Meshes Only** if you
   want only them.

Bind the cards once you are happy with them: **Make Cards** replaces them, and the binding with them.

## If something doesn't work

- **Make Cards is greyed out.** Select a hair Curves object, or one of its cards.
- **"… has no surface mesh: cards face away from the middle of the roots".** The hair has no
  surface, so the cards guess which way the scalp faces. Set the hair's surface (the hair tools'
  *Surface* setting) for cards that lie flat to the scalp.
- **"… cards don't fit in a … texture".** Use fewer cards or a larger texture.
- **"… cards are too small in the texture for Unreal to tell their rows apart".** Unreal needs each
  row of a card at least 1/1024 of the texture apart. Use fewer cards or fewer segments.
- **"… has no per-strand (Curve domain) number attribute named …".** Check the name in **Clump
  Attribute**, or clear it to group the strands by shape.
- **"… lost its textures: click Make Cards again".** The card's images were deleted. Make the cards
  again.
- **The cards look see-through or too thin.** The coverage comes from the strands' own width. Make
  the cards narrower (**Width Scale** below 1) or the texture larger.
