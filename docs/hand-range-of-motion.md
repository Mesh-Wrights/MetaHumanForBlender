# Hand Range of Motion

*Part of the [MetaHuman for Blender guide](HOW_TO_USE.md), Body Shape. Previous: [Body Shape](body-shape.md). Next: [Pose Editor](pose-editor.md).*

Hand Range of Motion makes an animation that runs through the hands: each finger curls and bends
back, the fingers spread, the hand makes a fist, the thumb crosses the palm, and the wrist bends down,
up and to each side. Play it to check a hand you reshaped, a glove or a ring in many poses, or run the
**Penetration Report** over its frames.

The finger and wrist bends use the angles of the body's own corrective poses, so every hand corrective
of the character is reached at full strength once.

**Open it:** in the 3D Viewport press <kbd>N</kbd>, open the **MetaHuman** tab, expand **Body Shape**,
then **Hand Range of Motion** inside it.

## Make the animation, step by step

1. **Pick the character** in the field at the top of **Body Shape**. With one character in the scene,
   or one selected, you can leave it empty. It needs its body, assembled with **Body Rig** on.
2. **Choose the hand:** **Left**, **Right** or **Both**. With both, the two hands move at the same
   time.
3. **Set Frames per Pose** (20 by default): how long each pose takes, from the rest to the pose and
   back.
4. **Choose what to include:**
   - **Finger Curl and Push**: each finger curls into the palm, then its first joint bends back. The
     angles are those of the body's corrective poses: on a MetaHuman, 70°, 80° and 90° for the three
     joints of a finger, 50°, 50° and 90° for the thumb, and 90° back.
   - **Spread**: the fingers spread apart, and the thumb out.
   - **Fist**: every finger curled, the thumb half way across, over them.
   - **Thumb Across**: the thumb across the palm, toward the little finger's knuckle.
   - **Wrist**: the wrist down 90°, up 20° and up 90° (the body's corrective poses), then toward the
     thumb (20°) and toward the little finger (30°).
5. **Click Make Animation.** The poses are keyed on a new action, `<character> Hand ROM`, from the
   scene's start frame. The scene's end frame moves to the last pose. The status line says how many
   poses there are, on which frames, and how many hand correctives they reach.
6. **Play it** (<kbd>Space</kbd>), or run the **Penetration Report** (Character Assembler → Bind to
   Body) over those frames, with the glove or ring selected.
7. **Click Remove** when you are done. It deletes the animation, and gives back your own animation,
   the rotations the hand joints had before, and the scene's end frame.

To change the options, set them and click **Make Again**: the animation is made again, and your own
animation is still kept for **Remove**.

## Your own animation

The character's armature plays the new action instead of its own while the hand animation is there.
Your action isn't changed or lost, even if you save and close the file: **Remove** puts it back. Only
the hand joints are keyed. The rest of the body stays as it was when you clicked **Make Animation**.

The face board has an animation of its own, so the face keeps playing. A combined skeleton's raw face
controls are keyed on the armature's action: they pause until you **Remove** the hand animation.

## Things to keep in mind

- **It is for checking, not for keeping.** It plays in an action of its own, which **Remove** deletes.
  Tools that add keys to the character's animation, such as Import Animation, Retarget, **Key Face** and
  **Apply and Key**, ask you to click **Remove** first.
- **Keys you changed or added yourself are kept.** If you edited that action, **Remove** and **Make
  Again** leave it in the file and name it. The character plays your own animation again.
- **An action you gave the character since stays.** If it plays another action when you click
  **Remove**, it keeps playing that one, and the action it played before is kept and named.
- **The wrist needs the joints free.** With [Body Animation Controls](body-animation-controls.md) on,
  turn **Wrist** off, or bake and remove the controls first.
- **The push is far back.** A MetaHuman's corrective for the bent-back knuckle is made at 90°, so the
  animation goes that far. That is further than most hands bend.
- **A corrective you make in the [Pose Editor](pose-editor.md)** for a hand or finger joint is picked
  up the next time you click **Make Animation**: it gets a pose of its own if it isn't a curl, push,
  up or down.
- The finger joints' twist correctives (`index_l_01_half…`) follow the curl and push. They don't need a
  pose of their own.
- The spread, fist, thumb across and wrist to the sides aren't corrective poses of the body. Their
  angles are read from the hand's own joints, so they work on any MetaHuman body.

## If something doesn't work

- **The panel isn't there.** It is inside **Body Shape**, which needs a character assembled with its
  body and **Body Rig** on. With several characters, pick one at the top of Body Shape.
- **"Turn on at least one of…".** Every option under **Include** is off. Turn one on.
- **"The body has no index_01_l…".** The body isn't a MetaHuman body: it lacks a hand joint the
  animation needs. Pick the other hand if that one is complete.
- **"… Playing baked animation".** Un-bake the character in the [Face Rig](face-rig.md) panel first.
- **"Finish editing the pose of … in the Pose Editor first".** Click **Finish Editing** there.
- **"Go back to Object Mode or Pose Mode first".** Leave Edit Mode.
- **"… is in NLA tweak mode".** Leave it with <kbd>Tab</kbd> in the NLA editor.
- **"The body rig of … is off".** The hands move, but their corrective shapes don't show. The
  armature's custom property `mfb_body_rig` was turned off (Object Properties → Custom Properties):
  set it back to 1.
- **The hands don't move.** Another action or a constraint may hold the hand bones. Check that the
  armature plays `<character> Hand ROM` in the Action Editor.
