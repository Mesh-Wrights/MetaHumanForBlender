# Hand Detail

*Part of the [MetaHuman for Blender guide](HOW_TO_USE.md). It is a box of [Body Shape](body-shape.md).*

Hand Detail lets you sculpt fine detail on the hands, such as knuckle creases, veins, palm lines,
age spots and scars, and bakes it into the body's textures. You can paint colour too. The shape of
the body stays as it is, and the face is left alone.

**Open it:** in the 3D Viewport press <kbd>N</kbd>, open the **MetaHuman** tab, expand **Body
Shape**, then **Hand Detail**. Save your .blend file first: the baked textures go into a `textures`
folder next to it.

The character must be assembled with its body, **Body Rig** on, **Materials** on and its textures
folder, which holds `Body_Normal`, `Body_Cavity` and `Body_Basecolor`.

## Sculpt the hands, step by step

1. **Pick the character** in the Body Shape field. With one character in the scene, or one
   selected, you can leave it empty.
2. **Choose the hands:** **Both**, **Left** or **Right** (the character's left and right).
3. Set **Detail Level** (1 to 3: each level has four times the faces) and click **Sculpt Hands**.
   You get a detailed copy of the hands at rest, `HANDS_<character>`, selected. The body is hidden
   while the copy lies on it.
4. **Sculpt the detail** on the copy in **Sculpt Mode**. Keep to fine detail: creases, veins,
   wrinkles, scars. A Multires modifier on the copy is fine.
5. **Paint colour if you like.** Use the **Paint** brush in Sculpt Mode, or **Vertex Paint** mode.
   The copy has an empty colour attribute for it, `MFB Hand Paint`. **Material Preview** shows the
   paint over the body's colour, as the bake will put it.
6. Click **Bake**. The detail goes into the body's normal map and cavity map, and the paint into
   its base colour. The body shows again with the new textures (Material Preview or Rendered), and
   the copy is hidden.
7. To sculpt more, click the eye next to the copy's name (**Sculpt More**), then **Bake** again.

What the settings do:

- **Strength** makes the detail in the normal map stronger or weaker.
- **Green Channel** says which way the body's normal map reads green: **Unreal (Y-)** for
  MetaHuman's own textures, **Blender (Y+)** for textures made in Blender. The baked texture keeps
  the same convention, so it imports into Unreal as the original did.
- **Cavity** puts the sculpt's creases and ridges into the cavity map, by its own **Strength**. Turn
  it off to change only the normal map.
- **Bake Size** is the size the detail is baked at, scaled to each texture's own size. **As the
  Texture** uses the texture's size, up to 4096.

## How a bake changes the textures

- Only the hands change, fading out across the wrist as the skin weights do. Everywhere else the
  textures stay exactly as they were, but for a border of 2 texels round the hands' UV islands,
  which keeps a seam from showing.
- **Normal map:** the detail is laid over what the map already has.
- **Cavity map:** MetaHuman Creator's cavity map has three channels: red for concave places, green
  for convex ones, blue for micro detail. Creases make red brighter, ridges make green brighter, and
  blue stays. A grey (single-channel) cavity map gets darker in the creases instead. The bake tells
  which kind your map is and says so.
- **Base colour:** only where you painted. Painting at half strength mixes half way. Nail polish from
  [Nails and Palms](nails-and-palms.md) stays on top of the paint.
- A 16-bit texture gives a 16-bit result, so soft detail doesn't show steps.
- Each bake makes new images (`Body_Normal_hands.png`...) in the `textures` folder, and the body
  material shows them in place of the originals. The original files are never overwritten.
- Sculpt or paint more and click **Bake** again: the bake replaces the last one of that copy, it
  doesn't add the earlier detail twice. The body can be in any pose then: the bake uses the hands
  at rest.
- **Restore Body Textures** puts the original textures back in the material, also after you save
  and open the file again. The baked files stay on disk.

## Take it to Unreal

[Export to Unreal](export-to-unreal.md) doesn't write textures. In Unreal, import the new files over
the character's body textures:

- `Body_Normal_hands.png` over the body normal map. Keep **Compression Settings** on **Normalmap**.
- `Body_Cavity_hands.png` over the body cavity map. Keep **Compression Settings** on **Masks** and
  **sRGB** off.
- `Body_Basecolor_hands.png` (if you painted) over the body base colour. With Nails and Palms on, use
  the texture it made instead (`<material>_nails_basecolor.png`, the newest one): it has the hand paint
  and the nails.

How much the cavity map shows depends on the body material. MetaHuman's skin material reads it
through **Use Cavity**, and its **Concavity** and **Convexity** settings set how much it changes the
base colour, specular and roughness. The baked body material (`MI_Body_Baked`) has no cavity map:
there, the normal map and the base colour carry the detail.

## Things to keep in mind

- **The detail is static.** It shows the same in every pose. The body has no wrinkle maps that
  switch on as the hand moves (the head has them), so creases that deepen when the hand closes would
  need a custom material in Unreal.
- **Neck Seam Match and Nails and Palms go together with Hand Detail**, in any order. Each can be done
  again, or restored, and what the others did stays.
- **Turn Unreal Look off first.** Its preview material goes when you turn it off, so Hand Detail doesn't
  change it.
- The copy is made from LOD 0. Lower LODs share the body's textures, so they get the detail too.
- The feet, arms and the rest of the body aren't covered yet.

## If something doesn't work

- **The Hand Detail box isn't there.** Pick the character in the Body Shape field. It needs its
  body, assembled with **Body Rig** on.
- **"… has no normal map: assemble the character with Materials on…".** The body material has no
  normal map texture. Assemble the character again with **Materials** on and its textures folder.
- **"… has no skin weights on the hand joints…".** The body mesh lost its vertex groups for the
  hand and finger joints (`hand_l`, `index_01_l`…). Assemble the body again.
- **"Go back to Object Mode first".** Leave Sculpt, Edit or Paint Mode before **Sculpt Hands**.
- **"… no longer has the vertices and faces it had when HANDS_… was made: Sculpt Hands again".**
  The body was assembled again or its topology changed. Delete the copy and click **Sculpt Hands**
  again.
- **"The character HANDS_… was made from is gone".** Its armature or body was deleted. Delete the
  copy.
- **"The bake covered no texel of the hands".** The body's UV map is missing or empty. Assemble the
  body again.
- **"No cavity map in …: only the normal map changed".** The textures folder has no `Body_Cavity`.
  Turn **Cavity** off to hide the note.
- **"The paint isn't baked: … has no base colour texture".** The body material has no base colour
  texture to paint on. Assemble with **Materials** on and its textures folder.
- **"… its nails and palms were painted by an older version of the add-on".** Click **Apply** under
  Nails and Palms once more. The bake can then put the hand paint under the nails.
- **The detail looks inside out in Unreal.** Set **Green Channel** to the other way and bake again.
- **The detail is too faint or too strong.** Change **Strength** and bake again. A larger **Bake
  Size**, or a higher **Detail Level**, keeps finer detail.
- **The paint covers more than you painted.** Erasing doesn't take the paint off. Undo the
  strokes, or delete the copy and click **Sculpt Hands** again.
