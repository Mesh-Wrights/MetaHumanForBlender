# Expression Poses

*Part of the [MetaHuman for Blender guide](HOW_TO_USE.md), Expression Editor. Previous: [Neutral Pose](neutral-pose.md). Next: [Skin Weights](skin-weights.md).*

The **Expression Poses** tab of the Expression Editor changes how an expression moves the face:
how far the brows lift, how the lips purse, how the cheeks fold in a smile.

**Open it:** in the 3D Viewport press <kbd>N</kbd>, open the **MetaHuman** tab and expand
**Expression Editor**, or use the **MetaHuman** menu in the top bar → **Expression Editor**.
Save your .blend file first: your changes go into a working copy of the DNA next to it.

The Expression Editor has four tabs; the others have their own pages:
[Neutral Pose](neutral-pose.md), [Skin Weights](skin-weights.md) and
[Joints Matching](joints-matching.md).

![The Expression Editor on its Expression Poses tab with numbered steps: 1 the rig picker, 2 the tabs, 3 the expression list, 4 Sculpt Expression and Apply Sculpt, 5 Propagation](images/howto/steps/expression.jpg)

## Change an expression, step by step

1. **Pick the character's rig** in the field at the top, then click the refresh button at its
   right (**Refresh Expressions**) to fill the list.
2. **Open the Expression Poses tab.**
3. **Pick an expression** in the list, for example `browDownL`. **Preview Selected** shows it on
   the face; **Neutral** returns the face to rest.
4. **Sculpt it:**
   1. Click **Sculpt Expression.** You get a new object, `SCULPT_<expression>`, a copy of the head
      in that expression. The head itself is hidden meanwhile.
   2. Select `SCULPT_<expression>` in the Outliner and switch to **Sculpt Mode** (the new object
      isn't selected for you).
   3. Sculpt the change, then **go back to Object Mode.**
   4. Click **Apply Sculpt.** The change becomes the expression's corrective shape, the sculpt
      object is deleted (tick **Keep Sculpt Mesh** to keep it) and the head comes back. It uses
      the sculpt object made for the character picked in the editor, never another character's.
      If that character has several, it uses the active object, or else the one made for the
      selected expression.
5. **Before you apply, choose the Propagation.** It decides what happens to the combination
   shapes that build on this expression:
   - **Keep Combinations** takes the change out of them again, so combined poses look the same as
     before (a three-way combination takes back only what its two-way combinations didn't);
   - **Carry Into Combinations** leaves them alone, so the change shows in every combination.

   **Propagation Strength** sets how much of the change Keep Combinations takes out. Expressions
   you lock with **Toggle Lock** are never changed.

   **What Keep Combinations keeps:** the pose of each combination shape, with exactly its own
   expressions at full weight. It can't keep a pose where two of these combination shapes fire
   together and no combination shape exists for all of their expressions: both take the change
   out, so it is taken out twice. With `mouthCornerPullL` edited by +1 cm, `jawOpen` and
   `mouthCornerPullR` at full weight with it (a yawn) leave −1 cm: the DNA has
   `mouthCornerPullL+jawOpen` and `mouthCornerPullL+mouthCornerPullR`, but no shape for all
   three. A locked combination shape doesn't balance the smaller ones inside it either, so its
   own pose can take the change out twice too.

   Before you apply, the panel says under **Propagation Strength** how many such poses there
   are (*mouthCornerPullL: can't keep N poses*), for the selected expression and for the one
   **Apply Sculpt** would change, if that's another, and once the head's DNA is loaded (click the
   refresh button if it isn't). With a collection picked for **Apply Collection**, the
   *Poses Keep Can't Keep in …* button lists them for each expression it would apply, in the order
   it applies them. The button next to a count lists them in the Text Editor, worst first, each
   with how much of the change it shows with all its expressions at full weight (−1.00 × is the
   change reversed). At other weights the result can differ in size
   and even in direction: in the yawn above, `jawOpen` and `mouthCornerPullR` at 0.25 leave
   +0.5 cm. Only combinations of two shapes are checked, so the count is a minimum. To check a
   pose, set its expressions with the [Face Board](face-rig.md) or raw attributes. A
   **Propagation Strength** of 0.5 halves the change in each combination's own pose, and leaves
   nothing in most poses where two of them meet.

When you're done, click **Face Board** in the [Face Rig](face-rig.md) panel: these buttons switch
the face to Raw Attributes, so the board doesn't drive the face until you do.

## Mirror an expression

Most expressions come in a left and a right version. Sculpt one side, then copy it to the other:

1. Apply the sculpt to one side, such as `mouthCornerPullL`.
2. Pick **Left to Right** or **Right to Left** next to **Mirror**, and a **Strength**: 1 gives
   the other side the whole movement, 0.9 a little less, which can look more natural. Strength is
   for **Mirror** and **Mirror All Changed** only.
3. Select the expression, or its partner, and click **Mirror.** The expression on the side you
   copy to (`mouthCornerPullR`) gets the mirrored movement. A combination shape goes to the
   combination of the partners (`mouthCornerPullL+jawOpen` to `mouthCornerPullR+jawOpen`).

For an expression in the middle of the face, such as `jawOpen`, the button reads **Make
Symmetrical**: it copies the half of the face on the side you copy from onto the other half,
whole, whatever the Strength, and the vertices on the middle line move straight, with no sideways
part.

**Mirror All Changed** mirrors, in one go, every expression and combination shape on the side you
copy from whose shape differs from the DNA the head was assembled from. It leaves out those whose
partner is locked, and combination shapes driven by a pose of the neck joints. An expression you
sculpted and then put back as it was doesn't count as changed. If that DNA file is gone, it says
where it was and changes nothing.

What is copied is how the face moves in the expression, from both its joints and its shape. The
partner's joints stay as they are, and its shape makes up the difference, so the face moves the
same way even where the joints of the two sides differ. Propagation works as it does for **Apply
Sculpt**. In a combination shape, its expressions in the middle (`jawOpen` in
`mouthCornerPullL+jawOpen`) are neither mirrored nor weakened by Strength: the jaw opens as far on both
sides. The face isn't mirrored at rest, so a lopsided face stays lopsided, and the movement is
mirrored across the face's own left-right axis. That needs the face at rest with every expression
at 0: with the head or neck turned, Mirror refuses and says so. Clear the pose of the head and
neck bones (**Pose > Clear Transform**) and mirror again.

Mirror copies what the DNA moves, the joints and the shapes, and nothing else: while it works, it
turns off the head's modifiers other than its Armature modifier (a Displace, a Lattice, a
Subdivision…) and its **Shape Key Lock**, and turns them back on after. What the modifiers do to
the face isn't mirrored, and they still act on the result. In every pose Mirror measures or
changes, the head must then move exactly as its DNA moves it, or Mirror refuses and says why (see
below). It also refuses a head whose Armature modifier doesn't move it as the DNA skins it, a head
hidden from the view layer, and, like **Apply Sculpt**, a modifier that a driver turns on in one of
those poses and that changes the head's vertex count or order there.

Which vertex on the left matches which on the right comes from the head's faces, not from where
the vertices are: no face is perfectly symmetrical, so the nearest vertex across the middle is
often the wrong one. The editor starts at an edge on the middle line and walks over the faces,
taking each face on one side to the matching face on the other, until every vertex has its
partner. This needs a head with the MetaHuman topology, whose two halves are built alike. The
table is built once per topology.

## Switch off, fade or remove a sculpt later: Edit Layers

Each **Apply Sculpt**, **Apply From Mesh**, **Mirror**, **Apply Collection** and
[**Transfer**](#copy-expressions-to-another-metahuman) adds a layer to the **Edit Layers** list
under the expression tools, named after the expression (*jawOpen*, or *jawOpen and 2 more* for
several) and dated. A layer holds what that edit changed: the expression's shape, the joint
movement a Transfer copied, and the combination shapes Keep Combinations changed with it.

- **The tick box** switches a layer on or off; **Strength** makes it weaker (0.5 is half) or
  stronger (up to 2).
- **Click Apply Layers** to change the face. Until then the panel says how many changes wait,
  and the face, the working copy and Export to Unreal (which warns about it) have the layers as
  last applied. **Revert** puts the list back as the face has it. Ticking and sliding several
  layers, then applying once, is one undo step.
- **Double-click a name** to rename it.
- **Merge Down** joins the selected layer with the one below it, at the strengths they have
  now, into one layer at strength 1. The face doesn't change. Both must be on, with a strength
  above 0: merging a layer that adds nothing now would lose it.
- **Remove Layer** (the **X**) takes what the layer adds out of the face, and the layer out of
  the list.

The face is what it was before the layers, plus each layer that is on: expression shapes are
stored as differences from the neutral face, so switching a layer off gives back the shape it
had without it. Edits made before this version, and the neutral, skin weight and joint
editors, aren't layers. A sculpt made on top of a layer keeps only what it changed: remove the
layer under it and that change stays, on the shape without the layer. If the head no longer
has a layer's shape (another DNA was loaded), that part is left out and the status bar says so.

The layers are saved in the .blend file, with the character's armature, so
<kbd>Ctrl</kbd>+<kbd>Z</kbd> gives them back with the working copy they belong to. While the
character plays a [bake](face-rig.md#bake-the-animation-for-playback-and-rendering), **Un-bake** it
before you change its layers.

## Copy expressions to another MetaHuman

A smile or a blink you sculpted on one character can go to another, fitted to its face. Both
characters need heads of the same MetaHuman version, which share one topology: each vertex has the
same place on every face. Assemble both in the scene.

1. Select the character that gets the expressions as the editor's **Head Rig**, and open
   **Expression Transfer** under **Expression Poses**.
2. Under **From**, pick the other character's Head Rig.
3. Pick a **Fit**:
   - **Turn and Scale** (the default) moves each vertex the way the skin around it maps from one
     face to the other: turned with the skin, and stretched where this face is wider, taller or
     larger. A smile on a narrow face pulls the corners of a wide mouth further out.
   - **Turn Only** turns each vertex's movement with the skin, at its own size.
   - **Scale Only** scales it by the size of the face around it, in its own direction.
   - **As Is** copies the movement as it is, millimetre for millimetre.
4. Set a **Strength**: 1 copies the whole fitted movement, 0.5 half of it, up to 2.
5. Leave **Copy Joints** on to give this face the source's joint movement for each expression,
   its translations scaled to this face's size, with the shape making up the rest. **Keep
   Combinations** then takes the change in the joints out of the combinations too, so combined
   poses look the same as before. Off, this face's joints stay as they are and the shape makes up
   the whole difference.
6. Select an expression and click **Transfer**, or click **Transfer All Changed** to copy every
   expression and combination shape of the source whose shape differs from the DNA it was
   assembled from.

Expressions are matched by name. What is copied is how the source face moves in the expression,
from its joints and its shapes, as its DNA poses it; the source doesn't need to be posed or even
shown. This face is measured as **Mirror** measures it, so the same rules hold: the face must be
at rest with every expression at 0, its modifiers other than the Armature modifier and its **Shape
Key Lock** are turned off while it works, and every pose must move as its DNA does. Propagation works
as it does for **Apply Sculpt**, and locked expressions are left as they are. Nothing changes unless
every expression can be transferred.

A face very unlike the source can cross the lips or push a lid through the eye in a pose where
the source doesn't. Transfer checks each expression for skin turned inside out and, when it finds
some, names the worst after it finishes: lower **Strength**, or fix the expression with **Sculpt
Expression**.

## Apply shapes from other meshes

A shape doesn't have to come from **Sculpt Expression**: a scan wrapped to the head's topology,
a shape from another sculpting tool, or another character's head with the same topology can
become an expression's shape too. The mesh needs the head's LOD 0 vertex count, in the same
vertex order. It is read as it shows in the viewport (modifiers and shape keys applied), in
world space; a mesh in a collection excluded from the view layer is read without its modifiers.
The meshes are never deleted.

- **One expression:** pick the mesh in the field next to **Apply From Mesh**, select the
  expression in the list, and click **Apply From Mesh.** It works like **Apply Sculpt**, with the
  same Propagation.
- **Many at once:** put the meshes in a collection, each named after its expression
  (`browDownL`, or `SCULPT_browDownL`; Blender's `.001` endings are fine). Pick the collection next
  to **Apply Collection** and click it. Each expression is applied before the combination shapes
  that also fire in its pose (a two-way combination before the three-way one that contains it),
  whatever order the collection lists them in, so each mesh shows in its own expression. The status
  line lists what was left out: meshes named after no expression, locked expressions, and
  combination shapes driven by a pose of the neck joints, which the editor can't set. If any mesh
  can't be applied (two meshes for one expression, another vertex count or order, a file that
  can't be written), nothing is, and the face goes back to the pose it had.
- **Long names:** Blender 4 cuts object names to 63 characters, and some combination shapes have
  longer names. A name of exactly 63 characters may have been cut: it matches when only one
  expression's name starts with it. Otherwise, add a custom property `mfb_expression` to the mesh,
  set to the expression's full name. Sculpt meshes made by **Sculpt Expression** for this character
  match their expression whatever their name.

Shapes are measured with the Face Rig at LOD 0: set its **LOD** to 0 in the
[Face Rig](face-rig.md) panel first, and finish any edit in the Pose Editor.

### Calibrate a face from scans

To fit a character to a real person, apply the changes in this order:

1. the neutral: **Neutral From Mesh** or **Apply Neutral** on the [Neutral Pose](neutral-pose.md)
   tab, with **Update Lower LODs** and **Match Joints** on. This fits the joints to the new face.
   The scan of the neutral can have [any topology](neutral-pose.md#from-a-head-of-any-topology);
   the expression shapes below need the head's own;
2. the [skin weights](skin-weights.md), if they need changing;
3. the expression shapes: **Apply Collection**, or **Apply From Mesh** one at a time.

Don't run [Joints Matching](joints-matching.md) after this: it fits the joints to the neutral
only, which **Match Joints** already did, and each run moves them by the whole difference again.
Run it once, instead of **Match Joints**, only if you applied the neutral with **Match Joints**
off.

## Sculpt wrinkles for an expression

The **Wrinkle Maps** box, under the Expression Poses tab, puts fine wrinkles into the character's
wrinkle maps: the textures the skin blends in as an expression switches on (the forehead lines of
raised brows, the folds of a squint). The shape of the face stays as it is; the wrinkles are in the
textures, so they show in Unreal when the face makes that expression.

The character must be assembled with **Materials** on and its textures folder, which holds the
wrinkle textures (`head_wm1_normal`, `head_cm1_color`...) and their masks.

1. **Pick the expression** in the list, for example `browRaiseInL`.
2. Set **Detail Level** (1 to 3: each level has four times the faces) and click **Sculpt
   Wrinkles**. The face takes the expression's pose and you get a detailed copy of the head in that
   pose, `WRINKLES_<expression>`, selected. The head is hidden while the copy lies on it.
3. **Sculpt the wrinkles** on the copy (Sculpt Mode). Keep to fine detail: creases and folds. A
   Multires modifier on the copy is fine.
4. Click **Bake**. The detail goes into the normal wrinkle maps the expression drives and, with
   **Darken Colour**, its creases darken the colour wrinkle maps too. The face shows the new
   wrinkles straight away (Material Preview or Rendered), and the head shows again.

What the settings do:

- **Strength** makes the baked detail stronger or weaker.
- **Green Channel** says which way your wrinkle textures read a normal map's green: **Unreal
  (Y-)** for MetaHuman's own textures, **Blender (Y+)** for textures made in Blender. The baked
  texture keeps the same convention, so it imports into Unreal as the original did.
- **Bake Size** is the size the detail is baked at, scaled to each texture's own size.

How a bake changes the textures:

- A wrinkle texture is shared by many expressions, each in its own part of the face. A bake only
  changes a texture where the masks of the expression's regions cover it; everywhere else it stays
  exactly as it was.
- The detail is laid over the wrinkles the texture already has.
- Each bake makes new images (`head_wm1_normal_wrinkles.png`...) in a `textures` folder next to
  the .blend, and the head material shows them in place of the originals. The original files are
  never overwritten. In Unreal, import the new files over the character's wrinkle textures.
- Sculpt more and click **Bake** again: the bake replaces the last one of that copy, it doesn't add
  the earlier detail twice. The face can be in any pose then: the bake uses the pose the copy was
  made in.
- A 16-bit texture gives a 16-bit result, so soft detail doesn't show steps.
- **Restore Wrinkle Maps** puts the original textures back in the material. The baked files stay
  on disk.
- [Neck Seam Match](neutral-pose.md#match-the-head-and-body-textures-at-the-neck) can be used before
  or after a bake. Each can be done again, or restored, and the other's change stays.

Wrinkle maps only show at LOD 0 and 1, in Unreal and in the [game LOD preview](#see-the-face-as-the-game-shows-it).

## See the face as the game shows it

You sculpt on LOD 0, but a game can show the face at a lower level of detail. There RigLogic runs
fewer corrective shapes, joints and wrinkle maps, and a level of detail can have no corrective
shapes at all: a sculpt then doesn't show in the game, while the joints still move the face.

- **Game LOD**, under the tabs: set it to the level of detail your game shows the face at. The
  lines below it count what that level keeps of LOD 0's shapes, joints and wrinkle maps. A line in
  red means it keeps none.
- **The selected expression:** the box under the list says what it still moves at the game LOD.
  For a corrective expression, the count is for its own correction only: **Preview Selected** also
  turns on the expressions it corrects. In the list, a closed eye marks an expression that moves
  the face at LOD 0 but not at all at the game LOD.
- **Sculpt box:** a warning tells you when the game LOD doesn't use the selected expression's
  shape, so a sculpt of it won't show in the game.
- **Preview**, next to Game LOD: shows the face at that level of detail, with its own meshes and
  RigLogic running at that level. Click it again to go back.
  - The meshes are the character's own meshes of that level if it was assembled with them, even
    from a hidden collection. Otherwise they are built for the preview and left out of
    [Export to Unreal](export-to-unreal.md).
  - The preview shows them through a collection of its own, hidden from the scene's other view
    layers, and removes that collection when it ends. Anything you put in that collection then
    moves to the scene's collection; a copy of a preview mesh becomes an ordinary mesh. A view
    layer you add while the preview is on shows both levels of detail until it ends.
  - The meshes the preview brings in can't be selected and don't render. The character's sculpt
    mesh is hidden until the preview ends. The meshes it hides keep their shapes as they were.
  - Joints the game doesn't move at that level of detail are at rest, as in the game. When the
    preview ends, bones it moved or put at rest get their pose back, unless a rig of the character
    drives them then, or you posed them during the preview.
  - **Sculpt Expression**, **Apply Sculpt** and the other tools that work on the head's meshes end
    the preview first, because you sculpt on LOD 0. In the [Pose Editor](pose-editor.md), so do
    **Edit Selected** for a head pose, any other change to the head's DNA, and **Export DNA** with
    **Include Geometry**.

The LOD setting of the [Face Rig](face-rig.md) panel stays as it was. While the preview is on, that
panel says which level of detail the face shows.

On a character whose head and body share one skeleton, **Body LOD** and its **Preview**, under Game
LOD, show the body at its game LOD instead: see [Body Game LOD](body-game-lod.md). One preview runs
at a time, so starting the body's ends the face's, and the other way round.

## Find the poses where the skin breaks

An edit can look right in the pose you made it in and break in another one: a sculpted smile that
tears once the jaw opens too, or a reshaped elbow that folds when the arm bends. The **Pose Stress
Test**, a sub-panel under the Expression Editor, goes through the rig's poses for you and lists the
ones where the skin is stretched, crushed or turned inside out.

1. Pick the character at the top of the Expression Editor.
2. Open **Pose Stress Test** and choose **Face**, **Body** or **Both**.
3. Choose the poses to test:
   - **Expressions**: each expression of the face at full strength, alone.
   - **Combinations**: each group of expressions the face has a combination shape for, together.
   - **Joint Poses**: each pose of the [Pose Editor](pose-editor.md): the neck for the face; the
     arms, legs, spine and fingers for the body. The body has these only.
4. Click **Run Test**. A face takes about half a minute for all its poses, a body a few seconds.
5. The list shows the poses that break, the worst first, with what goes wrong and how badly:
   *stretched 2.3x* (an edge that long against the reference), *crushed to 7%* (a triangle that
   small), *inside out*, each with the number of vertices it touches.
6. Click a line to see that pose on the character. With **Colour Problems** on, the head or body
   is coloured where it breaks: orange stretched, blue crushed, magenta inside out. To see the
   colours, set the viewport to Solid shading with **Color > Attribute**.
7. Click **Rest Pose** to put the face and the posed joints back at rest and remove the colours.

Some stretching is normal: the lips stretch in a smile, and a MetaHuman's inner lips fold in on
purpose. So the test compares each pose with the same pose of a **reference**, the DNA the
character had before your first edit. A pose counts as broken where your character does it at
least **Limit** times worse than the reference, and also that far beyond its own neutral. Raise
**Limit** to see only the worst problems.

- **Compare With:** leave it empty to compare with the DNA from before your edits. To compare with
  another, pick a DNA file of the same MetaHuman topology (with **Both**, one for the face and one
  for the body).
- The test reads the DNA, not the scene: your edits once applied, without the shape keys or
  modifiers you add yourself. After another edit, the panel asks you to run the test again.
- Showing a pose puts the face's controls in Raw mode, like **Preview Selected**, and turns the
  joints the poses drive (the neck, and the body's arms and legs) to that pose, after putting
  every one of them back at rest. Key or note a pose you want to keep before you test.
- The colours are in a colour attribute of their own, `MFB Stress`, which
  [Export to Unreal](export-to-unreal.md) leaves out.

## Working with the expression graph

Expressions build on each other: a combination shape such as a smile with the jaw open depends on
the smile and on the open jaw.

- **Correctives** shows the combination shapes in the list too.
- **Upstream**, **Downstream** and **Both** mark the expressions the selected one depends on, the
  ones that depend on it, or both. **Isolate** then shows only that branch in the list, and
  **Highlight** picks out the expression you selected last. The colour menu next to **Toggle Lock**
  gives an expression a colour of its own.
- **Preview Selected** shows the selected expression on the face, with every other control at
  zero; **Neutral** returns the face to rest.
- **Preview Downstream** makes preview meshes (`PREVIEW_<name>`, in the `MFB_Previews`
  collection) of up to 24 combination shapes that depend on the selected expression
  (**Unlocked Only**: just the unlocked ones), in a row next to the head; the bin button deletes
  them.

## Bookmarks, Animation and Files

- Save groups of expressions as **Bookmarks**. Eye and full-face presets are included.
- Make a **Range-of-Motion Animation** to check every expression. It replaces the keys the
  face's raw attributes have from the scene's first frame on, an earlier range of motion included.
- Save and load a **Settings File**.

## Saving your work

- Each change goes into a working copy of the DNA of its own, next to your .blend file
  (`<name>_edit.dna`, then `<name>_edit_2.dna`…), which the live rig reads. <kbd>Ctrl</kbd>+<kbd>Z</kbd>
  gives back the DNA too, so you can undo Apply Sculpt, correct the sculpt and apply it again.
- **Save MetaHuman DNA** writes them to a DNA file of your own: set **File** to a path ending in
  `.dna` first.
- **Export FBX** writes the head as Y-up or Z-up, to a **File** path ending in `.fbx`.

To use the new DNA in Unreal, see [Export to Unreal](export-to-unreal.md).

## If something doesn't work

- **The buttons are greyed out** and the panel says *Load or pick an assembled head*. Pick the
  rig at the top (step 1).
- **The list is empty, or a button gives a Python error.** Click the refresh button next to the
  rig picker so the list fills, and select an expression in it.
- **"No sculpt mesh for …".** The character picked in the editor has no sculpt object: click
  **Sculpt Expression** before **Apply Sculpt**. A sculpt object made for another character
  doesn't count.
- **"… has 2 sculpt meshes".** Click the one to apply in the Outliner so it's the active object,
  or select its expression in the list. Or delete the ones you kept from earlier (**Keep Sculpt
  Mesh**).
- **A sculpt object from an earlier version isn't used.** Older sculpt objects don't say which
  character they belong to. With more than one character in the file, make a new one with
  **Sculpt Expression**.
- **"A modifier on … changes its vertex count"** or **"… its vertex order".** A modifier on the
  head (Subdivision Surface, Decimate, Weld, a Geometry Nodes modifier that sorts…) gives it more
  or fewer vertices than the shape you apply, or puts them in another order. Turn it off in the
  viewport, then try again.
- **"… has N vertices, the head of … M".** The picked mesh doesn't have the head's LOD 0
  topology. A scan has to be wrapped to the head first, keeping its vertex order.
- **"… has changes not applied"** when you export. A layer was ticked or its Strength changed
  after the last **Apply Layers**: click it in the Expression Editor's Edit Layers, then export
  again.
- **"… part no longer fit the head"** after Apply Layers or Remove Layer. The head no longer has
  a shape the layer changed, or has fewer vertices: another DNA was loaded. The rest of the layer
  was applied.
- **"Can't merge: … is off or at strength 0, and merging would lose it".** Switch the layer on, with
  a **Strength** above 0, click **Apply Layers**, then **Merge Down**. To drop it instead, use
  **Remove Layer**.
- **"… was deleted from this .blend file".** What a layer adds is kept in a text block named
  `.mfb_layer`, and that block was deleted: undo that, or use **Remove Layer**, which leaves the face
  as it is.
- **"The faces of … suggest another vertex order than the head of …".** The mesh has the right
  number of vertices, but its edges join other ones than the head's do, so its points would land on
  the wrong vertices. Vertices change order with **Mesh > Sort Elements**, after a Separate and
  Join, or in another app. Start again from a copy of the head (or a new **Sculpt Expression**),
  and only move its vertices. Triangulated faces, deleted faces and a filled hole are fine; an area
  whose faces were rebuilt with other edges is refused too, because it can't be told from another
  order.
- **"… has no edges: its vertex order couldn't be checked"** (a warning). The mesh is only points,
  so nothing tells their order. The shape was applied: check that the face looks right. To have the
  order checked, use a mesh that keeps the head's faces.
- **"… is …'s own head".** Pick a copy of the head, not the head itself.
- **"Set the Face Rig LOD … to 0 first"** or **"Finish editing the pose in the Pose Editor
  first".** Shapes are measured on the face RigLogic poses at LOD 0: set the **LOD** in the Face
  Rig panel to 0, or finish the edit in the Pose Editor, then apply again.
- **"… has N vertices and its DNA mesh M"** or **"The faces of … suggest another vertex order than
  its DNA mesh".** The head's own topology was changed in Blender. Assemble the character again.
- **"The expression list isn't …'s: click Refresh".** You picked another **Head Rig** since the
  list was filled. Click **Refresh**, then select the expression again.
- **"… has 2 LOD 0 head meshes".** A copy of the head is parented to the armature. Delete it, or
  unparent it (a copy you unparent can still be picked as the mesh to apply).
- **"… has no shape key for N of its DNA's blend shapes".** The character was assembled with
  **Blend Shapes** off, so its posed face leaves those shapes out. Assemble it again with them on.
- **"… doesn't follow the joints of … as its DNA skins it".** The head must have one Armature
  modifier on in the viewport, with the character's rig as its **Object**, **Vertex Groups** on and
  **Preserve Volume**, **Bone Envelopes**, **Multi Modifier** and a vertex group mask off. The
  message says which of these is wrong; with *in* and an expression's name, a driver turns the
  modifier off in that expression's pose. Shapes are measured on the face its joints move, so put
  the modifier right (Modifier Properties) or remove the extra one, then try again.
- **"… has no edits yet, so there is nothing to compare it with"** (Pose Stress Test). The test
  compares your character with the DNA from before your first edit, and there is none yet. Pick a
  DNA under **Compare With** to compare with that one.
- **"Can't find …, the DNA to compare … with"** (Pose Stress Test). The DNA the character was
  assembled from, or the one picked under **Compare With**, isn't at its path any more. Put it
  back, or pick another.
- **"… can't be compared with the face: its head mesh has another topology"** (Pose Stress Test).
  The reference isn't a MetaHuman of the same topology. Pick another.
- **"The face changed since the test: run it again"** (Pose Stress Test). You edited the
  character after the test. Click **Run Test** again: the list and its colours would show the old
  DNA otherwise.
- **"… can't be posed from raw controls".** A pose of the neck joints drives this combination
  shape, and the Expression Editor can't set it.
- **"The face of … isn't at rest with every expression at 0"** (Mirror). The head or neck bones
  are posed, so the face's left and right aren't where Mirror expects them. Select the rig, go to
  Pose Mode, select the head and neck bones and use **Pose > Clear Transform**, then mirror again.
- **"… isn't in the view layer"** or **"… isn't evaluated in the view layer"** (Mirror). The head is
  in a collection excluded from the view layer, or **Disable in Viewports** is on for it, so Blender
  doesn't pose it. Tick its collection in the Outliner, or turn off its monitor icon, then mirror
  again.
- **"… doesn't move as its DNA does in …"** (Mirror). In that pose, something besides the joints and
  the DNA's shapes moves the head, and Mirror would copy it into the shapes. The message says what:
  a modifier a driver turns on, which Mirror can't turn off (remove the driver, from the right-click
  menu of the modifier's monitor icon, or the modifier), **Shape Key Lock**, or a shape key muted or
  given a vertex group (in the head's Shape Keys). Otherwise the head's vertex weights or shape
  keys, or a driver on them, aren't the DNA's: undo that change, or assemble the head again.
- **"… has no partner on the other side"** or **"… has no side"** (Mirror). The expression's name
  has no partner in this DNA (for a combination shape: no combination of its expressions'
  partners), or its expressions are on both sides. Sculpt the other side yourself.
- **"Can't mirror …: the mesh's two halves aren't built alike"**. The head's faces don't give a
  left/right vertex table: its topology isn't the MetaHuman one any more. Assemble the head again.
- **"… is locked"** (Mirror). The expression Mirror would change is locked: unlock it with
  **Toggle Lock**, or mirror the other way.
- **"Can't read the DNA … was assembled from, to see what changed"** (Mirror All Changed). It
  compares each shape with the DNA file the head was assembled from, and that file was moved,
  deleted, replaced or damaged. The message ends with its path: put the original file back there.
  **Mirror** on one expression works without it.
- **"No expression on the left side was changed"** (or *right*, Mirror All Changed). No shape on
  the side you copy from differs from the original DNA. Check **Left to Right** or **Right to
  Left**.
- **"Nothing to mirror"**, or **"N left out"** (Mirror All Changed). The changed expressions have
  no partner, their partner is locked, or a pose of the neck joints drives them. Unlock the
  partners you want changed.
- **"Pick the character to copy from"** or **"… is this character"** (Expression Transfer). Pick
  another character's Head Rig under **From**.
- **"… has other face controls than this character"** or **"The head of … has another
  topology"** (Expression Transfer). The two characters aren't MetaHumans of the same version, so
  their vertices don't match. Transfer works only between heads of the same version.
- **"No expression of … was changed"** (Transfer All Changed). No shape of the source differs from
  the DNA it was assembled from. Select an expression and use **Transfer** to copy it as it is.
- **"Nothing to transfer"**, or **"N left out"** (Expression Transfer). The expressions are locked
  here, this character has no expression of that name, or a pose of the neck joints drives them.
- **"Check …: the transfer turns skin inside out there"** (Expression Transfer). The expression was
  transferred, but on this face it turns some triangles inside out that the source's doesn't: lips
  crossing, a lid through the eye. Lower **Strength** and transfer again, or fix it with **Sculpt
  Expression**.
- **"Several meshes for one expression".** Two meshes in the collection are named after the same
  expression (`browDownL` and `SCULPT_browDownL.001`, say). Rename or remove one.
- **A mesh in the collection was left out.** The status line lists the meshes whose name matches
  no expression, the locked expressions and the joint-posed combinations it skipped. Names must match
  the list exactly, or use the `mfb_expression` property (see *Long names* above).
- **"… may be cut from N expression names".** The mesh's name has 63 characters, and several
  expression names start with it. Add an `mfb_expression` property with the full name.
- **The sculpt didn't take.** Go back to Object Mode before you click **Apply Sculpt**.
- **The face stays in an expression, and the board doesn't move it.** Click **Neutral**, then
  **Face Board** in the Face Rig panel.
- **The Game LOD box says *Refresh the expressions to see what it keeps*.** Click the refresh
  button next to the rig picker.
- **The face still shows a lower level of detail after reopening the file.** The game LOD preview
  is saved with the .blend file. Click **Preview** next to Game LOD to end it.
- **The status says *the face rig isn't running*.** The preview shows the meshes of that level of
  detail, but nothing moves them: the face has no face board, and nothing has switched it to its
  raw attributes yet. Click **Preview Selected** or **Neutral** in the Expression Editor, which drive
  the face from its raw attributes: the preview stays on and the face moves at that level of detail.
  Or assemble the character with its face board.
- **"Finish editing the pose in the Pose Editor first".** The Pose Editor holds the head while you
  edit a pose, and its face rig doesn't run: **Preview** (Game LOD), **Preview Selected** and
  **Neutral** refuse until you click **Finish Editing** there.
- **"Set File to a .dna path"** (or *.fbx path*). Fill in **File** under *Bookmarks, Animation
  and Files* with the right extension.
- **"... has no wrinkle textures"** (Sculpt Wrinkles). Assemble the character with **Materials** on
  and a textures folder holding the wrinkle textures and their masks.
- **"... drives no wrinkle map"**. Not every expression switches a wrinkle map on (the tongue's, for
  one). Pick another.
- **"... no longer has the vertices it had"** (Bake). The head changed since **Sculpt Wrinkles**:
  make a new copy and sculpt on that.
- **The bake shows streaks around the eyes or the mouth.** The copy's surface there is far from
  the head's (a sculpt pulled across the lids or the lips). Keep the sculpt close to the surface.
