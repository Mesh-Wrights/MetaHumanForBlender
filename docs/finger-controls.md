# Finger Controls

*Part of the [MetaHuman for Blender guide](HOW_TO_USE.md), Body Shape. Previous: [Body Shape](body-shape.md). Next: [Pose Editor](pose-editor.md).*

Finger Controls put sliders on each hand: **Curl** and **Spread** for each finger, and **Fist**,
**Spread All** and **Thumb Across** for the whole hand. One slider bends the three joints of a finger
together, the last two a little less than the first, so fingers curl evenly. You key the sliders like
any property.

**Open it:** in the 3D Viewport press <kbd>N</kbd>, open the **MetaHuman** tab, expand **Body Shape**,
then **Finger Controls** inside it.

## Add the sliders, step by step

1. **Pick the character** in the field at the top of **Body Shape**. With one character in the scene,
   or one selected, you can leave it empty. It needs its body, assembled with **Body Rig** on.
2. **Click Add Finger Controls.** Each hand gets its sliders, all at 0: the fingers don't move yet.
3. **Drag a slider.** The panel shows a box per hand:
   - **Fist** (0 to 1) curls every finger, and the thumb half way and across the palm.
   - **Spread All** (−1 to 1) spreads the fingers apart; negative closes them together.
   - **Thumb Across** (−0.5 to 1) turns the thumb across the palm.
   - **Curl** of a finger (−0.25 to 1) bends it toward the palm; negative bends it back a little.
   - **Spread** of a finger (−1 to 1) turns it away from the middle finger. The middle finger turns
     toward the index, the thumb away from the index.

   A hand slider adds to the finger's own: **Fist** at 1 with a finger's **Curl** at 0.5 curls it
   fully, never further.
4. **Key the sliders.** Click **Key Sliders** to key all of them at the current frame, or hover over
   one and press <kbd>I</kbd>. They are also on the hand bones: select `hand_l` or `hand_r` in Pose
   Mode, then **Bone Properties → Custom Properties**. Edit their keys in the Graph Editor like any
   other.
5. **Bake to Bones** when the animation is done, before you export it. It turns what the sliders
   give into keys on the finger joints themselves, on every frame of the scene's range, and removes
   the sliders. If nothing of the hands is animated, it sets the pose once, without keys.

**Remove** takes the sliders off without baking: the fingers go back to their own rotation.
<kbd>Ctrl</kbd>+<kbd>Z</kbd> undoes Add, Bake to Bones and Remove.

## How it works

Each slider turns the finger joints `thumb_01` to `pinky_03` with a constraint (**MFB Finger Curl**,
**MFB Finger Spread**, **MFB Finger Thumb Across**) whose angle a driver reads from the sliders. The
axis each joint turns on is read from the body's joint frames when you click Add, so a reshaped body
works too. The drivers are plain expressions: they play with the add-on off and with **Auto Run
Python Scripts** off, and a .blend file you send to someone else plays the same.

The hand's helper joints (the bulges, the knuckles, the palm) follow the sliders: the body rig reads
each finger joint with its slider's turn, as it reads a keyed rotation.

## With poses and keys on the fingers

The sliders **add up** with whatever turns the finger joints themselves: keys you set on them, or a
pose from the **Hand Pose Library**. The slider turns each joint further, from where the pose or the
keys put it. So:

- Put the sliders at 0 to see a pose as it is.
- A pose of a fist with **Fist** at 1 curls the fingers twice: use one or the other, or a little of
  both.
- **Save Pose** saves the hand as you see it, the sliders' turn included. Put the sliders at 0 before
  you apply that pose to the same hand, or they turn the fingers further.

## Export

Other applications, and Unreal, don't run the sliders: click **Bake to Bones** before you export the
animation. The joints then carry the whole turn, in their keys.

To send the finger animation to Unreal, use **Bake to Bones**, then
[Export to Unreal](export-to-unreal.md) with **Body Animation** on. While the sliders are on, the export
refuses Body Animation: it writes the joints' own keys, not what the sliders add.

## If something doesn't work

- **The panel says "Pick a character assembled with a body".** There are several characters and none
  is picked, or the character was assembled without its body DNA or with **Body Rig** off.
- **Add Finger Controls is greyed out.** Both hands have their sliders already.
- **"… the joints of a MetaHuman hand are missing …".** The armature hasn't the finger joints of a
  MetaHuman body (`hand_l`, `thumb_01_l` … `pinky_03_l`, and the same with `_r`). If only one hand has
  them, it gets its sliders and a warning names the other.
- **"… its fingers are straight at rest …"** or **"… has no axis near the one it turns about …".**
  The body's fingers aren't bent at rest, or its joint frames aren't a MetaHuman's, so the axis to
  curl on can't be told.
- **"… Playing baked animation".** Un-bake the character in the [Face Rig](face-rig.md) panel first:
  while a bake plays, the helper joints wouldn't follow the sliders.
- **"Finish editing the pose of … in the Pose Editor first".** Click **Finish Editing** there.
- **"… is linked from another file".** Make the character local first.
- **A pose from the Hand Pose Library looks wrong.** Set the sliders to 0, or bake them first.
- **The fingers don't move in Unreal or in another application.** Click **Bake to Bones** before you
  export.
