# Unreal Look

*Part of the [MetaHuman for Blender guide](HOW_TO_USE.md). Back to the [Character Assembler](character-assembler.md).*

**Unreal Look** shows an [assembled character](character-assembler.md) close to how Unreal renders
it: skin that light passes into, wet eyes with depth, and a hair look for the lashes and hair. A
light setup lights the scene and shows it with colours like Unreal's. It works in EEVEE and in
Cycles. Switch back to the simple look when you need speed, for example while you sculpt.

**Open it:** in the 3D Viewport press <kbd>N</kbd>, open the **MetaHuman** tab, expand
**Character Assembler**, then **Unreal Look**.

## Show the Unreal Look, step by step

1. **Assemble the character** with **Textures** on. The look uses the textures in the character's
   `Maps` folder.
2. **Click Unreal** on the character's row. Each character in the scene has a row with
   **Simple** and **Unreal**. A 3D view in Solid shading switches to **Material Preview**.
3. **Pick a light setup:**
   - **Studio:** a soft key, fill and rim light on a dark grey background.
   - **Outdoor:** a sun and a blue sky, like a new level in Unreal made with **File → New Level
     → Basic**.
   - **Dark:** one low, warm light from the side and a cool rim, on black.
   - **Scene:** your scene's own lights, world and colour settings.
4. **Look at it in Material Preview or Rendered shading.** The setup turns on **Scene Lights**
   and **Scene World** in Material Preview, so you see its lights.
5. **Click Simple** to go back to the character's own materials.

You can also tick **Unreal Look** under **Advanced → Build** in the Character Assembler, so the
character shows the look as soon as it is assembled.

Each click is one undo step: <kbd>Ctrl</kbd>+<kbd>Z</kbd> takes it back.

## What changes

- **Skin** (head and body): the base colour, normal and wrinkle maps, as in the simple look. Light
  scatters under the skin, about as far as it does in real skin. The specular has a soft and a
  tight part, and a light sheen. The cavity map, where there is one, makes pores and creases less
  shiny.
- **Eyes:** a clear, wet surface over the whole eye. The iris sits a little deeper than the white
  of the eye and is less shiny.
- **Teeth:** a wet surface, with a little light scattering inside.
- **Lashes:** a dark, slightly sheeny colour, cut out by the strand mask in `Eyelashes_Color`.
- **Hair curves** on the character (Curves objects in its collections, or with the character's
  head as their surface or parent): Blender's Principled Hair BSDF in Cycles, in the hair
  material's own colour, and a similar plain material in EEVEE.
- **Eye shell, eye edge and cartilage** are hidden. **Saliva** is a thin, clear film.

Your own materials are kept. **Simple** puts each one back where it was. If you put another
material on a mesh while the look was on, that mesh keeps it, and the status bar names it. Meshes
you added yourself, such as clothes bound with **Bind to Body**, keep their materials all the time.

A light setup puts its lights in the collection **MFB Unreal Look Lights** and gives the scene a
world of its own. With **Unreal Colours** on (the default), it also sets **Color Management →
View Transform** to ACES and **Exposure** to 0. **Scene** gives back the world, the view
transform, the look and the exposure you had, and removes the setup's lights and world. Lights and
objects you put in that collection yourself stay: they move to the scene's own collection.

## How close it comes

The look comes close to Unreal, but it doesn't match exactly. Blender and Unreal calculate light
and colour differently, and Epic's shaders are not used:

- **Settings Unreal has but the export doesn't.** In Unreal the skin also uses a map for its
  specular, roughness and fuzz, and a map for how much light scatters. MetaHuman Creator's
  *Export to DCC* doesn't include them, so the look uses fixed values for the whole skin. Roughness,
  sheen, the second specular, and how far light scatters are chosen to look right, not read
  from Unreal. The head has no cavity map in the export.
- **Eyes.** Unreal's eye shader bends the light through the cornea onto the iris. Here a clear coat
  stands for the cornea and a bump sinks the iris. When you look from the side, the iris doesn't
  shift as it does in Unreal.
- **Colours.** Unreal's default tonemapper matches ACES, so the look uses Blender's ACES view
  (ACES 1.3, else ACES 2.0, AgX or Filmic). Unreal also adjusts the exposure by itself as the
  light changes; Blender keeps the exposure fixed.
- **Lights.** The setups are like Unreal's lighting, not copies of it. Outdoor has a sun and a
  sky; Unreal's Basic level also has atmosphere and fog, which the setup leaves out.

## Speed

The look is slower than the simple one, most of all in EEVEE with the live face rig running:
light scattering takes time. Click **Simple** while you sculpt or animate, and **Unreal** to check
the result. Cycles gives the better result for a still image.

## If something doesn't work

- **Nothing changes when I click Unreal.** The 3D view is in Solid shading: switch to **Material
  Preview** or **Rendered** (the buttons at the top right of the 3D view).
- **The light setup doesn't light the character.** In Material Preview, turn on **Scene Lights**
  and **Scene World** in the shading menu. Choosing the setup again turns them on.
- **"… isn't a character the Character Assembler built".** The character's collection was renamed
  or made another way. Assemble the character again.
- **"… has no MetaHuman meshes or hair to show".** The character's meshes were deleted, or moved out
  of its collection. Assemble it again.
- **"No textures found in its textures folder, so flat colours".** The character was assembled
  without textures, or its `Maps` folder moved. Set **Textures** in the Character Assembler, and
  assemble the character again.
- **The eyes look flat or the skin looks plastic.** Look in Rendered shading, or render with
  Cycles: Material Preview shows less of the scattering.
- **"… kept the materials you changed since on …".** You put another material on those meshes
  while the look was on. They keep it; put the material you want back by hand.
- **"… is Unreal Look's preview material…".** Transfer Texture, Neck Seam Match, the Wrinkle Map
  Baker, Hand Detail and Nails and Palms change the character's own material, so they don't work while
  the look is on. Click **Simple** first. The look itself is built from the textures in the `Maps`
  folder: it doesn't show what those tools made.
- **Export to Unreal writes the look's materials.** The exported meshes carry the materials they
  show. Click **Simple** before you export, so they carry the Character Assembler's materials.
- **The colours look different from before.** The light setup changed the view transform. Choose
  **Scene** to get your own colour settings back.
