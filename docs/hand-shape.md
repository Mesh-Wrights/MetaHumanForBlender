# Hand Shape

*Part of the [MetaHuman for Blender guide](HOW_TO_USE.md). Back: [Body Shape](body-shape.md).*

**Hand Shape** reshapes the hands with sliders: longer or shorter fingers, bigger knuckles, thicker
or thinner fingers, a wider or longer palm, a longer thumb. It changes both hands at once, or one.
Then **Apply Body** gives the new hands to the body's DNA, as for any body edit: the finger joints
move to their new places and the lower levels of detail follow.

**Open it:** in the 3D Viewport press <kbd>N</kbd>, open the **MetaHuman** tab, expand **Body
Shape** and then **Hand Shape**. Work in **Object Mode**. Save your .blend file first: Apply Body
writes a working copy of the body's DNA next to it.

## Reshape the hands, step by step

1. **Pick the character** in the field at the top of **Body Shape**. With one character in the
   scene, or one selected, you can leave it empty. It needs its body, assembled with **Body Rig** on.
2. **Choose the hands:** **Both**, **Left Only** or **Right Only**. Each hand keeps its own values:
   with **Left Only**, the right hand keeps its shape. With **Both**, a slider gives both hands its
   value.
3. **Move the sliders.** The body's LOD 0 mesh shows the change at once. 1 keeps a part as it is;
   1.2 makes it 20% bigger, 0.8 20% smaller.
   - **Finger Length**: the four fingers. Each segment gets longer along its own bone, from the
     knuckle it starts at, so the knuckles stay at the joints.
   - **Index**, **Middle**, **Ring**, **Pinky**: one finger, on top of Finger Length. Finger Length
     1.1 with Index 1.2 makes the index finger 1.32 times as long.
   - **Thumb Length**: the thumb's two outer segments.
   - **Knuckle Size**: the knuckles swell (above 1) or slim (below 1).
   - **Finger Thickness**: the fingers and the thumb, around their bones.
   - **Palm Width**: across the knuckles. The wrist stays as it is.
   - **Palm Length**: from the wrist to the knuckles. The fingers move out with the knuckles and
     keep their length.
4. **Click Apply Body** (in **Body Shape**, above), with **Match Joints** and **Update Lower LODs**
   on. The finger joints go to their new places, the joints around them follow the skin, and the
   lower LODs get the same change.
5. **Check it in a pose:** curl the fingers, make a fist.

**Reset Hands** puts the sliders of the hands you chose back to 1: the hands go back to the shape
they had when you first moved a slider. Click **Apply Body** to store that.

<kbd>Ctrl</kbd>+<kbd>Z</kbd> undoes a slider move, and Apply Body, as any edit.

## How the sliders count

The sliders say how the hands differ from the ones the body had when you first moved a slider. They
keep that meaning after Apply Body: Finger Length 1.3, applied, then 1.4 gives fingers 1.4 times as
long as at the start, not 1.3 × 1.4.

- **A sculpt is kept.** If you sculpt the hands, then move a slider, your sculpt stays on top of the
  sliders' shape.
- **The arm can change.** If Apply Body moved the whole hand (a longer forearm), the sliders follow
  it.
- **Other changes to the hand joints start the sliders again.** If the hand joints moved some other
  way (Body From Mesh with other hands, say), the panel says *"Hand Shape
  starts again from the body as it is now"*: every slider goes back to 1, and the body keeps its
  shape. Move the sliders again from there.

The values are kept with the character in the .blend file.

## Things to keep in mind

- **The corrective poses aren't changed.** The joints around the knuckles follow the skin, and the
  hand's corrective poses keep working. They were made for a MetaHuman's proportions: after a large
  change, curl the fingers and check the knuckles, and touch them up in the
  [Pose Editor](pose-editor.md) if needed.
- **Animations aren't retargeted.** A hand animation made for the old hands still turns the same
  joints by the same angles: fingertips that touched (a pinch, a fist around a prop) may now cross or
  miss each other. Check your hand poses after a large change.
- **In Unreal:** [Export to Unreal](export-to-unreal.md) writes the new body DNA and the character
  FBX with the new hands. Body animations you have there were made for the old hands, as above.
- **Very large changes together** (Knuckle Size near 1.5 with Finger Thickness near 1.3 and Palm
  Length near 0.8, say) can fold the skin between the knuckles, on the palm side. Look at the
  palm, and ease one of them off if needed.
- **Clothes don't follow.** Gloves: fit them to the new hands, then use **Bind to Body**
  ([Character Assembler](character-assembler.md)). Rings: select them and click **Refit** in
  [Ring Fit](ring-fit.md). Nails: click **Make Nails** again ([Nail Maker](nail-maker.md)).

## If something doesn't work

- **The panel says "Pick a character in Body Shape".** There are several characters and none is
  picked, or the character was assembled without its body DNA or with **Body Rig** off.
- **"Not shown: …"** under the sliders. The body mesh can't take the change now, and kept its shape.
  The message says why, as Body Shape's would: the mesh is in Edit or Sculpt Mode (go back to Object
  Mode), it was moved in Object Mode (**Object > Apply > All Transforms**), its topology changed, or
  a copy of it is parented to the rig. Fix it and move a slider again: the mesh then shows every
  value.
- **"The body of … has no hands with a MetaHuman's joint names".** The body DNA doesn't have a
  MetaHuman's hand joints (`hand_l`, `index_metacarpal_l`, `index_01_l`…).
- **"The hand joints of … moved since the hands were shaped…".** See
  [How the sliders count](#how-the-sliders-count).
- **"The hands differ: a slider sets both to its value".** With **Both**, the panel shows the left
  hand's values. Moving a slider gives the right hand that value too; the other values of each hand
  stay. Use **Left Only** or **Right Only** to see each hand's values.
- **Apply Body says "The shape of body_lod0_mesh has not changed".** The sliders are all at 1, or
  their shape is already in the DNA.
- **The fingers look right, but bend in the wrong place.** Apply Body ran with **Match Joints** off:
  undo, turn it on and click **Apply Body** again.
