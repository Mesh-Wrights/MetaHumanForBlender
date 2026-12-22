# Hand Poses

*Part of the [MetaHuman for Blender guide](HOW_TO_USE.md). Previous: [Body Motion Retarget](motion-retarget.md). Next: [Pose Editor](pose-editor.md).*

Hand Poses puts a hand of the MetaHuman body in a pose in one click: a fist, pointing, relaxed, open,
a pinch, thumbs up, or a grip round a handle, a ball or something flat. It poses the left hand, the
right one or both, at a strength you choose, and can key the pose. You can save your own poses and
share them as a file.

A pose turns only the 15 finger joints of a hand (`thumb_01` to `pinky_03`). The body's live rig
moves the hand's many helper joints from them, as it does when you turn the fingers yourself, so
the knuckles keep their shape. Each joint turns from its rest pose, in its own frame, so a pose
works on every MetaHuman body.

**Hand poses are for animating in Blender.** Body animation doesn't go to Unreal yet: **Export to
Unreal** writes the body without its animation.

**Open it:** in the 3D Viewport press <kbd>N</kbd>, open the **MetaHuman** tab and expand **Hand
Poses**, or use the **MetaHuman** menu in the top bar → **Hand Poses**.

## Pose a hand, step by step

1. **Select the character**: its armature, or one of its meshes. It needs a body: the panel shows
   its name at the top. With one character in the scene, it is picked for you.
2. **Pick a pose** in the list. The built-in poses come first, then yours.
3. **Pick the hand: Left, Right or Both.** The other hand gets the pose mirrored.
4. **Set the Strength.** **1** gives the pose. Less goes only part of the way from the hand's
   current pose: **0.5** goes halfway. Apply twice at 0.5 and the hand goes three quarters of the
   way.
5. **Click Apply**, or **Apply and Key** to also key the finger joints' rotations at the current
   frame. Apply works in Object Mode and in Pose Mode. <kbd>Ctrl</kbd>+<kbd>Z</kbd> undoes it.

The built-in poses:

| Pose | What it does |
| --- | --- |
| **Rest** | Every finger as in the body's rest pose. Use it to start again. |
| **Relaxed** | A hand at ease, the fingers softly bent. |
| **Fist** | Every finger curled in, the thumb over the index and middle fingers. |
| **Point** | The index finger straight, the others curled. |
| **Open** | The fingers straight and spread, the thumb out. |
| **Pinch** | The tips of the thumb and the index finger together. |
| **Thumbs Up** | A fist with the thumb straight. |
| **Cylinder Grip** | Round a handle, a cup or a glass. |
| **Ball Grip** | The fingers spread round a ball. |
| **Flat Grip** | The fingers straight from the knuckles, the thumb opposite them: holding a book or a plate. |

To animate, go to a frame, apply a pose with **Apply and Key**, go to the next frame and apply the
next one. Blender blends between the keys. A pose made with the add-on is a starting point: turn
the finger bones further in Pose Mode and key them as usual.

## Your own poses

1. **Pose a hand** in Pose Mode: turn its finger bones.
2. **Click Save Pose.** Give the pose a name and pick the hand you posed. One of your poses with
   the same name is replaced.
3. Your pose is now in the list, after the built-in ones. Apply it to either hand, or both.

**Remove** takes the picked pose of yours out of the list. Built-in poses can't be removed.

Your poses are kept in a pose file, a JSON file. By default it is `hand_poses.json` in Blender's
config folder, which every .blend file shares. To keep them somewhere else, for one project say,
pick another file in the box under **Save Pose**: each .blend file remembers the file it uses.

- **Export Poses** writes your poses to another JSON file, to give to someone.
- **Import Poses** adds the poses of a JSON file to yours. One of yours with the same name is
  replaced.

Save Pose, Remove, Export and Import write the pose file at once: <kbd>Ctrl</kbd>+<kbd>Z</kbd>
doesn't bring a removed pose back.

## If something doesn't work

- **The buttons are greyed out, or "Select a character assembled with a body".** Select the
  character's armature or one of its meshes. A character assembled without its body has no finger
  joints. With separate skeletons, the fingers are on `<name>_body_rig`.
- **"Playing baked animation: Un-bake to edit".** The character plays its baked animation: click
  **Un-bake** in the Face Rig panel first.
- **"Finish editing the pose of … in the Pose Editor first".** The Pose Editor holds the body
  rig still: click **Finish Editing** there.
- **The hand went back to how it was when the frame changed.** Its finger joints have keys, which
  come back on every frame change. Use **Apply and Key**. Apply warns you when this happens.
- **The knuckles look wrong: "… has no live body rig".** The hand's helper joints follow the
  fingers only when the body rig runs. Assemble the character with its body DNA.
- **"… isn't a hand pose file of MetaHuman for Blender"**, or another problem with the pose file,
  shows in the panel. The add-on doesn't write over a file it can't read: fix the file, or pick
  another one.
- **"… is a built-in pose: give yours another name".** Your poses can't have the name of a
  built-in pose.
