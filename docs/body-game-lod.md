# Body Game LOD

*Part of the [MetaHuman for Blender guide](HOW_TO_USE.md). Previous: [Body Shape](body-shape.md). Next: [Pose Editor](pose-editor.md).*

Body Game LOD shows the body at the level of detail (LOD) a game shows it at: that LOD's mesh, moved
by the body rig as it runs at that LOD. A short report says what the LOD keeps of LOD 0's joints and
corrective poses, part by part.

Hands lose the most. In Epic's MetaHuman body, LOD 1 keeps 28 of the 172 finger helper joints
(the joints that bulge the knuckles and keep the fingers round) and 42 of the 72 corrective
solvers. LOD 2 and LOD 3 keep no finger helper joint and no corrective at all. Knuckles that look
right in Blender can collapse in the game: preview the hand at the game's LOD and see it.

**Open it:** in the 3D Viewport press <kbd>N</kbd>, open the **MetaHuman** tab, expand **Body
Shape**, then **Body Game LOD** inside it. On a character whose head and body share one skeleton,
the Expression Editor also has **Body LOD** and its **Preview** under its own **Game LOD**.

## Preview the body at a game LOD, step by step

1. **Pick the character** in the field at the top of **Body Shape**. With one character in the
   scene, or one selected, you can leave it empty. It needs its body.
2. **Set Body LOD** to the level of detail your game shows the body at. The first time, click
   **Show What It Keeps**: the panel reads the body's DNA.
3. **Read the report.** The first line is that LOD's mesh and its vertex count. Then one line per
   body part (fingers, hands, arms, torso, neck, legs, feet) says how many of LOD 0's
   - **Joints** the LOD has,
   - **Helpers** (the helper joints the body rig moves: correctives and twist joints) still move,
   - **Correctives** (the RBF solvers that move them) still run.

   A line in red keeps none of its helpers or correctives.
4. **Click Preview.** The body switches to that LOD's mesh, and the body rig runs at that LOD. Pose
   the hand, or play your animation, and see what the game will show. The status line says what
   is lost, such as "no finger helper joints, no finger correctives".
5. **Click Preview again** to go back to LOD 0.

Changing **Body LOD** while the preview is on moves the preview to the new LOD.

## What the preview does

- **The mesh** is the character's own mesh of that LOD if it was assembled with it, even from a
  hidden collection. Otherwise it is built for the preview from the body's DNA (your Body Shape
  changes included), and left out of [Export to Unreal](export-to-unreal.md). It can't be
  selected and doesn't render. The LOD 0 body is hidden until the preview ends.
- **The rig:** helper joints the body rig doesn't move at that LOD go to rest, as in the game. The
  LOD's mesh is skinned to that LOD's joints only.
- **When it ends,** every bone gets its pose back, unless a rig of the character drives it then,
  or you posed it during the preview.
- **The face stays as it is.** The head's meshes and face rig keep their own LOD.
- **One preview at a time.** The face's Game LOD preview ([Expression Poses](expression-poses.md))
  and the body's share one preview per character: starting one ends the other, also when the
  head and the body have a skeleton each.
- **Edits end it.** In the [Pose Editor](pose-editor.md), reading or editing a body pose, or any
  change to the body's DNA, ends the preview first: poses are made at full detail. So does
  **Apply Body**. **Bake Rig Animation** waits until you end it.
- The preview is saved with the .blend file; <kbd>Ctrl</kbd>+<kbd>Z</kbd> undoes it.

## In Unreal

- **Which LOD the game shows** depends on how big the character is on screen, as set on its
  LODs in Unreal. Epic's MetaHuman Blueprint keeps the face and body in step (its LODSync
  component): the face has 8 LODs and the body 4, so the body changes LOD once for every two
  changes of the face.
- **The correctives:** Epic's LOD specifications give the body correctives at LOD 0 and LOD 1 and
  none at LOD 2 and LOD 3, as the DNA does. What exactly runs in your project also depends on the
  body's post-process Anim Blueprint and your scalability settings: check in Unreal at the
  distances that matter.
- **Body animation doesn't reach Unreal from Blender yet.** Use the preview to check the body's
  shape and the DNA you export; posing the body in Blender is for looking at it here.

## If something doesn't work

- **The panel says "Pick a character assembled with a body".** There are several characters and
  none is picked in Body Shape, or the character was assembled without its body DNA.
- **The panel shows only Show What It Keeps.** The body's DNA isn't read yet: click it.
- **"The body DNA of … can't be read".** The body DNA file was moved or deleted. Put it back, or
  assemble the character again.
- **The status says *the body rig isn't running*.** The character was assembled with **Body Rig**
  off: the preview shows the LOD's mesh, but nothing moves its helper joints. Assemble it again with
  **Body Rig** on.
- **"Finish editing the pose in the Pose Editor first".** Click **Finish Editing** there.
- **"… Playing baked animation".** Un-bake the character in the [Face Rig](face-rig.md) panel. A
  preview that is already on can still be switched off.
- **The face's preview went off.** Only one game LOD preview runs per character. Start the face's
  again from the Expression Editor; that ends the body's.
- **The body still shows a lower LOD after reopening the file.** The preview is saved with the
  .blend file. Click **Preview** to end it.
