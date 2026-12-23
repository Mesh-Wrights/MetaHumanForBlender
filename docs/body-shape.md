# Body Shape

*Part of the [MetaHuman for Blender guide](HOW_TO_USE.md). Previous: [Photo Match](photo-match.md). Next: [Body Motion Retarget](motion-retarget.md).*

Body Shape gives your character the body you resculpted in Blender, or one from another mesh with
the body's topology: thicker or thinner anywhere, longer or shorter arms, hands, legs and feet. The joints of the limbs move with the new shape, so
the knee stays in the knee, and every level of detail follows.

**Open it:** in the 3D Viewport press <kbd>N</kbd>, open the **MetaHuman** tab and expand
**Body Shape**, or use the **MetaHuman** menu in the top bar → **Body Shape**.
Save your .blend file first: your changes go into a working copy of the body's DNA next to it.

## Reshape the body, step by step

1. **Pick the character** in the field at the top. With one character in the scene, or one
   selected, you can leave it empty. It needs its body, assembled with **Body Rig** on, with or
   without its head.
2. **Reshape the body.** Select the body mesh (`body_lod0_mesh`), switch to **Edit Mode** or
   **Sculpt Mode**, and move its vertices. Don't add or delete any: the DNA keeps a fixed vertex
   count for every mesh. Then **go back to Object Mode**.
3. **Choose what follows the new shape:**
   - **Match Joints** (on by default) moves the joints of the limbs with the skin. See
     [where the joints go](#where-the-joints-go).
   - **Update Lower LODs** (on by default) carries the change to the lower levels of detail. Each
     vertex of a lower LOD moves with the point of the LOD 0 skin it lies on, so a thigh never
     pulls on the other one, nor a finger on the next.
4. **Click Apply Body.** The status line says how far the shape moved, how many joints moved and
   which ones went the furthest. Warnings, if any, are in Blender's status bar and the Info
   editor.
5. **Check it in a pose:** bend the knee or the elbow you changed.

**From a mesh:** to take the body from a sculpt made in another application, or from a scan
wrapped to the body's topology, pick it in the field next to **Body From Mesh** and click **Body
From Mesh**, instead of steps 2 and 4. The mesh becomes the Basis of the body mesh (its other shape
keys, if any, move with it, as in Edit Mode), then Apply Body runs, with steps 3 and 5 as above. It
needs the body's LOD 0 vertex count, in the same vertex order: start from a copy of
`body_lod0_mesh` taken off the rig (**Object > Parent > Clear and Keep Transformation**), or from
the body exported with its vertex order kept. It is read as it shows, in
world space, with its modifiers and shape keys: place it over the character, keep it in the view
layer, and keep the character's rig at rest if the mesh follows the rig. Applying the same mesh again
changes nothing: the edge of the neck is held the same way each time.

<kbd>Ctrl</kbd>+<kbd>Z</kbd> gives back the body and its DNA as they were: each Apply Body, like every
edit, writes a working copy of its own (`<name>_edit.dna`, then `<name>_edit_2.dna`…).

## What can change, and what stays

| You can change | Stays where it is |
|---|---|
| The volume of any part: muscles, belly, chest, thighs… | The joints of the torso, the shoulders, the hips, the neck and the head |
| The length of the upper arms, forearms, hands, fingers, thighs, shins, feet and toes | The edge of the neck, which meets the head |

So wider shoulders or hips, a longer torso or a taller character aren't covered yet: the skin takes
the new shape, the joints inside it don't, and a warning says where the shape moved around them.

For the hands, [Hand Shape](hand-shape.md), under Body Shape, does it with sliders: finger length,
knuckle size, finger thickness, palm width and length, on both hands at once.

The torso's joints stay because the skin can't tell a thicker torso from one whose skeleton moved,
and because the head's DNA has 27 of the body's joints too (the top of the spine, the neck, the
head, the clavicles, the upper arms and their corrective joints): Unreal needs both files to agree.

**The edge of the neck** stays on the head, at every LOD. A sculpt that reaches it fades out over
the 2 cm next to it (over more if it moved the edge by over 1 cm), on the mesh too, so you see what
the DNA gets.

## Where the joints go

Apply Body compares the body with the one in the DNA, and places each kind of joint its own way:

- **Elbows, hands, fingers, knees, feet and toes** keep their place inside the skin around them. A
  thicker arm leaves the elbow in the middle; a longer forearm takes the hand along.
- **Twist joints** (`upperarm_twist_01`…) keep their share of the limb: a third and two thirds.
- **Corrective joints** lie on the skin and follow it.

A joint keeps its orientation. If you turn a limb instead of making it longer (an arm more open,
say), the joints follow but bend a little off the new line: a warning gives the angle.

The corrective poses aren't changed. After a large change, check the shoulders, elbows, hips and
knees in a few poses, and touch them up in the [Pose Editor](pose-editor.md) if needed.

## Things to keep in mind

- **Match Joints and Update Lower LODs follow the edit you're applying.** If you applied a shape
  with one of them off, turning it on later doesn't catch up: the joints, or the lower LODs, only get
  what you change next. Undo, turn it on and apply again.
- **Clothes don't follow.** Fit them to the new body, then run **Bind to Body** and the
  **Penetration Report** ([Character Assembler](character-assembler.md)). For rings, click **Refit** in
  [Ring Fit](ring-fit.md); for made nails, **Make Nails** again ([Nail Maker](nail-maker.md)).
- **An animation made for the old body isn't adjusted.** Longer legs on the same walk slide on the
  ground: retarget the clip onto the new body with [Body Motion Retarget](motion-retarget.md).
- [Export to Unreal](export-to-unreal.md) writes the new body DNA and the character FBX.
- To see the body at the level of detail your game shows it at, open **Body Game LOD** inside this
  panel: see [Body Game LOD](body-game-lod.md).

## If something doesn't work

- **The panel says "Pick a character assembled with a body and its Body Rig".** There are several
  characters and none is picked, or the character was assembled without its body DNA or with
  **Body Rig** off: assemble it again.
- **"The shape of body_lod0_mesh has not changed".** You reshaped another mesh, or another shape
  key than **Basis**, or the change is in a modifier (Multires, for example): apply it first.
- **"… has the shape of …, which the DNA already had"** or **"The body DNA already has the shape of
  …: nothing to apply"** (Body From Mesh). Nothing is written: the body DNA has what the mesh gives
  already. The body mesh shows it, in place of a sculpt you hadn't applied, if there was one.
- **"… has a scale of 0 on an axis…"** (Body From Mesh). The character's armature, or an object it
  is parented to, is flattened: the mesh's points can't be put in its space. Give it another scale.
- **"… isn't in the view layer…"** or **"… isn't evaluated in the view layer…"** (Body From Mesh).
  The mesh is in a collection excluded from the view layer, or disabled in viewports: Blender then
  keeps its last placement, without its modifiers. Include its collection (its checkbox in the
  Outliner), or turn off **Disable in Viewports** (its monitor icon).
- **"Pick a mesh with the body's LOD 0 topology…"** or **"… is …'s own body"** (Body From Mesh).
  Pick a mesh in the field next to **Body From Mesh**: a copy of the body, not the body itself.
- **"… has N vertices, the body of … M"** (Body From Mesh). The mesh doesn't have the body's LOD 0
  topology: vertices were added or deleted, or it is another mesh (another LOD, a garment).
- **"The faces of … suggest another vertex order than the body of …"** (Body From Mesh). The mesh
  has the body's vertex count, but its vertices were renumbered, by an export or a remesh for
  example. Start again from a copy of the body, and keep its vertex order (in another application,
  export and import with the vertex order kept).
- **"… has no edges: its vertex order couldn't be checked"** (a warning, Body From Mesh). The mesh
  is only points, so nothing tells whether they are in the body's order. Check the result in a
  pose.
- **"… is in Edit Mode" or "Go back to Object Mode first".** Leave Edit, Sculpt or Pose Mode.
- **"… its topology was changed".** Vertices or faces were added, deleted or reordered: assemble the
  body again.
- **"… was moved, turned or scaled in Object Mode, or its origin was…".** The DNA has the vertices
  where the armature is. Select the body mesh and use **Object > Apply > All Transforms**: its vertices
  stay where you see them. If the message stays, use **Object > Parent > Clear Parent Inverse**. To
  place the whole character, move its armature instead.
- **"… has 2 meshes for body_lod0_mesh".** A copy of the body is still parented to the rig: delete
  it, or unparent it.
- **"The character's skin can't be found…".** The body mesh the character was assembled with was
  deleted or taken off the rig, and what is left there is a copy of it. Put the body back on the rig,
  or assemble the character again.
- **"… shares its mesh with …" or "… shares its armature data with …".** Another object is a linked
  duplicate (<kbd>Alt</kbd>+<kbd>D</kbd>) and would change too. Use **Object > Relations > Make Single
  User > Object & Data** on one of them.
- **"… was reshaped on its own…".** You sculpted a lower LOD, and **Update Lower LODs** would replace
  that shape. Undo it and sculpt LOD 0, or turn the option off.
- **"Finish editing the pose of … in the Pose Editor first".** Click **Finish Editing** there, with
  that character picked.
- **"… Playing baked animation".** Un-bake the character in the [Face Rig](face-rig.md) panel.
- **"The edge of the neck stays on the head…".** Your sculpt reached the neck's edge. If you want
  another neck, reshape it on the head, with **Neck** on **Body Follows**: see
  [Reshape the neckline](neutral-pose.md#reshape-the-neckline).
- **"Joints outside the body's skin stay where they are…".** In this DNA those joints aren't inside
  the mesh to start with, so the skin can't place them.
- **"The joints were left where they are…".** The body DNA doesn't have a MetaHuman's joint names:
  its shape is applied, its joints aren't moved.
