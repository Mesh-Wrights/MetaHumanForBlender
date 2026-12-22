# Export for Other Apps (ARKit Face Shapes)

*Part of the [MetaHuman for Blender guide](HOW_TO_USE.md). Previous: [Export to Unreal](export-to-unreal.md). Next: [Clean Up DNA Copies](clean-up-dna-copies.md).*

Engines and apps that don't run Epic's RigLogic, such as Unity, Godot, avatar and VTubing apps and web
viewers, move a face with the 52 ARKit shapes from Apple's face tracking (`eyeBlinkLeft`, `jawOpen`,
`mouthSmileRight`, …). **Make ARKit Shapes** gives a copy of your character's head those 52 shape keys.
Your character's own face rig makes each one, so the shapes are your character's face, with your
Expression Editor changes. **Export ARKit FBX** writes the copy as an FBX file.

Use your MetaHuman under the MetaHuman licence terms that apply to you.

**Open it:** in the 3D Viewport press <kbd>N</kbd>, open the **MetaHuman** tab and expand **Export for
Other Apps**. It is in the sidebar only, not in the top-bar menu.

## Make the shapes, step by step

1. **Pick the character** in **Character**. Left empty, the tool takes the active object's character,
   or else the scene's first.
2. **Set the LOD.** LOD 0 has the most vertices and the face's blend shapes, the finest wrinkles and
   lip shapes. A higher LOD is lighter, for games and the web: its face moves by its joints only.
3. **Helper Meshes:** leave it off to copy the head, teeth, eyes and eyelashes. Turn it on to copy the
   see-through meshes too (saliva, eye shell, eye edge, cartilage), which only shade the face in Unreal.
4. **Click Make ARKit Shapes.** A collection `<character> ARKit` appears, with one mesh per part, such
   as `<character>_arkit_head`. Each has the shape keys **Basis** and the 52 ARKit shapes, named as
   Apple names them. The status bar shows the progress, and says when it is done.
5. **Check each shape.** Select a copy, open **Object Data Properties → Shape Keys** and drag a
   shape's **Value** to 1. Hide the character's own head to see the copy better. To fix a shape,
   select it in the list, turn on **Shape Key Lock** (the pin button) to see it alone, and sculpt it
   in Sculpt Mode: sculpting changes the selected shape key.
6. **Click Export ARKit FBX** and choose the file. In the file browser's side panel, **With Body**
   writes the character's visible body and clothes too. The status bar says *Wrote … (… meshes)*.

The copy is skinned to your character's skeleton: it follows the neck and the head when you pose the
body. Its face moves by its shape keys only: moving the face board doesn't change it. Export to Unreal
leaves it out.

## What each shape is

Each shape poses the face controls that make that expression, the same way the face board does, and
keeps what the face rig does with them: the blend shapes and the face joints together. For example
`jawOpen` opens the jaw (`jawOpen` control), and `mouthSmileLeft` pulls the left mouth corner and raises
the cheek a little. Left and right are the face's own sides, as in Apple's names: `eyeBlinkLeft` closes
the character's left eye. The mapping is the add-on's own: Epic's is an Unreal asset that can't ship
with the add-on.

- **`mouthClose`** closes the lips on an open jaw. As in ARKit, it is meant to be used with `jawOpen`:
  with both at 1 the jaw is open and the lips are closed. On its own it moves the lips through each
  other.
- **The FBX** is in centimetres, Y up, with the skeleton at rest and no face joints. Its meshes keep
  the names they have in Blender.

## What doesn't come along

- **Turns become straight lines.** A shape stores where each vertex ends up, not how it got there. The
  jaw and the eyes turn on joints in the face rig, so halfway through `jawOpen` the chin moves on a
  straight line instead of an arc, and the eyes shrink slightly as they turn half way. At 0 and 1 the
  shapes are exact.
- **Wrinkle maps.** They are textures the face rig blends in, not shapes: they don't come along.
- **Corrective neck shapes.** The face rig reshapes the neck when the head turns. The copy follows the
  head bone without them.
- **Animation.** The FBX holds the mesh and its shapes. Drive the shapes in the other app. A shape you
  left on in Blender is off in the file; its slider in your scene stays where it is.

## If something doesn't work

- **"… has ARKit shapes already".** Delete the `<character> ARKit` collection and the meshes in it,
  then click **Make ARKit Shapes** again. This keeps you from losing shapes you fixed by sculpting.
- **"… has LODs 0 to …".** Set **LOD** to one of the LODs the head has.
- **"Can't read … head DNA".** The head's DNA file was moved or deleted. Put it back, or assemble the
  character again.
- **"Finish editing the pose in the Pose Editor first".** Click **Finish Editing** in the Pose Editor.
- **"… has no ARKit shapes".** Click **Make ARKit Shapes** before **Export ARKit FBX**.
- **"No body written".** The character has its body on another skeleton (**Combine Skeletons** was off
  in the Character Assembler), or its body is hidden. Assemble it with **Combine Skeletons** on, or show
  the body.
- **A shape looks wrong in the other app.** Check it on the copy in Blender first. If it is right
  there, check that the other app reads the shape keys by name. If it is wrong in Blender, fix it by
  sculpting the shape key, and tell us which shape it was.
