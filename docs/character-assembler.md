# Character Assembler

*Part of the [MetaHuman for Blender guide](HOW_TO_USE.md). Next: [Face Rig](face-rig.md).*

The Character Assembler brings a MetaHuman into Blender: it builds the rig, the meshes and the
materials from the character's DNA files. It reads files in either handedness: those Unreal exports
from an assembled MetaHuman declare left-handed axes (`left, down, front`), and are written back
that way when you export or edit them. Files Unreal exports with its Default axes (`left, front,
up`, with their own rotation signs) are read too.

**Open it:** in the 3D Viewport press <kbd>N</kbd>, open the **MetaHuman** tab and expand
**Character Assembler**. Or use the **MetaHuman** menu in the top bar → **Character Assembler**,
which opens it as a floating panel. Work in **Object Mode**.

![The Character Assembler with numbered steps: 1 the MetaHumans Directory, 2 the character's picture, 3 Head, Body, Textures and Combine Skeletons, 4 Advanced, 5 Assemble](images/howto/steps/assembler.jpg)

## Build a character, step by step

1. **Set the MetaHumans Directory** to the folder that holds your exported characters, one folder
   per character. Blender remembers it between sessions. A single character's folder works too.
2. **Click the character's picture.** Type in **Filter** to narrow a long list, and click the
   refresh button next to it (**Refresh Characters**) after you add a new export.
3. **Choose what to build:**
   - **Head** and **Body**: one or both halves.
   - **Textures**: materials with the character's maps, including the wrinkle maps.
   - **Combine Skeletons**: one armature for head and body. With it off you get two armatures,
     `<name>_head_rig` and `<name>_body_rig`, and the head follows the body.
     **Turn it on if you plan to use [Export to Unreal](export-to-unreal.md):** with two
     armatures, Export to Unreal finds only the body.
4. **Open Advanced** if you need more control:
   - Set the DNA and texture paths by hand, or use **Load MetaHuman Folder**.
   - Choose the name, which LODs to build, and single meshes.
   - Switch blend shapes, the face board, materials or the light rig on or off.
   - Build into a new scene, or choose the scene units.
5. **Click Assemble.** The status bar says *Assembled &lt;name&gt;: &lt;N&gt; meshes in &lt;t&gt;s*.

> **Tip:** save your .blend file before you edit the character with the Expression Editor or the
> Pose Editor. Each change goes into a new working copy of the DNA next to the .blend file; with an
> unsaved file it lands in Blender's temporary folder.

## What you get

- **The armature:** the face joints are in a hidden bone collection called *Face Joints*.
- **The meshes:** with shape keys and skin weights.
- **Materials:** with wrinkle maps.
- **The face board and eye aim controls.**
- **A live rig:** RigLogic drives the face and body, including the correctives and twist joints,
  so the character moves the way it does in Unreal.

## Dress the character: Bind to Body

**Bind to Body** skins your own meshes (clothes, hair cards or shells, jewellery) to an assembled
character's rig, with the skin weights of its body. Open **Bind to Body** under **Character
Assembler**. Work in **Object Mode**, on a character assembled with its body.

1. **Place your meshes on the character at rest**, as they should sit on the body: they are
   bound where they stand.
2. **Select them**, then the character's rig last if the file holds more than one character.
3. **Click Bind to Body** and choose the options:
   - **Rig**: the character's armature.
   - **Copy From Head Too**: vertices nearer the head than the body take the head's weights,
     face joints included (a mask, a beard). It needs a character assembled with
     **Combine Skeletons**.
   - **Hair**: which vertices follow the `head` joint above the neck: none, the vertices of a
     vertex group (**Hair Group**, `hair` by default, by its weight), or the whole selected
     meshes. **Band Start** and **Band End** place the hand-over along the neck, from 0 at
     `neck_01` to 1 at `head`: below the start, hair keeps the body's weights; above the end, it
     follows the head joint only. The band follows the joints, so it fits any character's size.
   - **Influences per Vertex**: the joints kept per vertex, the largest weights first, then
     scaled to add up to 1. **0** uses the body DNA's limit (12 for Epic's archetype).
   - **Hide Body**: hide the body under the clothes, in the viewport and in renders.
4. **Click OK.** The status bar says how many meshes and vertices were bound. Pose the
   character to check that they follow.

Each vertex takes the weights of the nearest point on the body, blended over the triangle it
lands in, where the mesh's shape keys put it. Your meshes are parented to the rig where they stand.
A mesh that already has an **Armature** modifier keeps it where it is in its stack, set to the rig
and to deform the whole mesh; otherwise a new one goes first in the stack. Their vertex groups named
after a joint are replaced; other vertex groups (such as `hair`) stay. The face rig leaves the shape
keys of bound meshes alone.
The character's own meshes are never changed, and a hidden body stays in the rig:
**Export to Unreal** still writes it. Run Bind to Body again after you move or reshape a mesh.

### Buttons, pockets and belts: Bind to Garment

Bind to Body gives a button the weights of the skin under it. Once you paint or smooth the shirt's
own weights, the two disagree, and the button floats off the cloth or sinks into it as the arm
bends. **Bind to Garment** (under **Bind to Body**) gives small pieces the weights of the garment
they sit on.

1. **Bind the garment** with Bind to Body, and paint its weights as you like.
2. **Place the pieces on it**, with the character at rest.
3. **Select the pieces, then the garment last**, so that it is the active object. Work in **Object
   Mode**.
4. **Click Bind to Garment** and choose the options:
   - **Same Weights per Part** (on by default) is for buttons and buckles: each separate part of a
     piece takes the weights of one point, the garment's nearest to the part's middle, so it no
     longer bends with the cloth. Several buttons can be in one mesh. Turn it off for soft pieces
     (pockets, patches, belts): each vertex then takes the weights of the garment's nearest point.
     For both kinds, bind them in two goes.
   - **Influences per Vertex**: as in Bind to Body.
5. **After you change the garment's weights, click Update.** It copies them again, with the options
   each piece was bound with: for the selected pieces, and for every piece of the selected
   garments.

Each piece remembers its garment, even renamed; the panel shows it for the active piece. A piece can
be the garment of another one, such as a buckle on a belt: Update then does the belt first, and the
buckle takes the belt's new weights. With the belt selected, Update replaces the belt's own weights
too: if you painted them by hand, select the buckle instead. Bind to Body on a piece removes the link.

Only the weights are copied. A piece follows the cloth closely, not exactly: where the weights change
across a large face, the two can part a little. Near a joint, a button can still flatten, since its
weights blend the rotations of the bones. A piece doesn't follow the garment's shape keys, its other
modifiers (Cloth, Corrective Smooth) or a later edit of its shape: move the piece yourself, then click
Update.

### Dress another character: Refit to Character

**Refit to Character** (under **Bind to Body**) makes a copy of your garments, made on one character,
fitted to another character's body: each vertex keeps its distance to the skin, so cloth 5 mm above
the first body is 5 mm above the other. MetaHuman bodies share one topology, so each point of one
body has its match on another. The garments themselves don't change.

1. **Assemble both characters** with LOD 0. Their LOD 0 bodies must have the same faces, in the same
   vertex order: every MetaHuman body has them, unless its topology was edited.
2. **Select the garments** made on the first character (bound to it with Bind to Body, or not bound
   yet), in **Object Mode**.
3. **Click Refit to Character** and choose the options:
   - **From**: the character the garments were made on (by default, the rig they are bound to).
   - **To**: the character to fit them to (by default, the active rig, or the only other one).
   - **Keep Weights**: the copies keep the garments' own weights (painted by hand, say) instead of
     taking the new body's. The new rig must deform with every joint they use: a garment weighted on
     face joints can't keep its weights on a rig without the head's joints.
   - **Copy From Head Too** and **Influences per Vertex**: without Keep Weights, as in Bind to Body.
   - **Rigid Parts**: a vertex group whose separate parts (buttons, buckles, armour plates) are moved
     and turned as a whole, so they keep their shape. Blank: none.
   - **Loose At (mm)** and **Smooth Over (mm)**: where the cloth is loose, its moves are smoothed
     along it, so that a skirt doesn't tear between the legs, where neighbouring vertices sit nearer
     different legs. The smoothing grows from none on the skin to its full amount at **Loose At**
     (20 mm) from it, and spreads over **Smooth Over** (50 mm; 0: no smoothing), however fine the
     garment's mesh. A longer Smooth Over takes longer: the mouse cursor shows the progress.
4. **Click OK.** The copies are named after the garment and the character (`Shirt_Bea`), go in the
   garments' collections, are bound to the new rig, and are selected. The status bar says how much
   their edges stretch: an edge's new length divided by its old one. It also names a garment that is
   more than 100 mm from the first character's skin (as a median): check that you picked the
   character it was made on as **From**.
5. **Run the Penetration Report on the copies.** Where the new body leaves less room (armpits, inner
   thighs), a copy can go under the skin or through itself. The report checks it against the skin,
   and **Push Out** moves it back above. Check by eye that the cloth doesn't cross itself.

Both bodies are read at rest, by their LOD 0 meshes' Basis, each in its own rig's space: where the
characters stand and how they are posed doesn't matter, nor whether one was assembled in metres and
the other in centimetres. A body reshaped in Blender counts as it is. When both characters have a
LOD 0 head with the same faces, the heads are used too (a collar needs the neck above the seam); when
only one has a head, the status bar says that only the bodies were used.

The garments are read at rest too: their mesh, and each of their shape keys, which move with them.
Each vertex goes from its nearest point on the first body to the same point on the other, and its
offset from the skin turns as the skin turned there. Something far from the skin (a hat, a cape)
moves with the skin nearest to it, and a very different body stretches the cloth. A copy keeps the
garment's modifiers, drivers, materials and UVs. A modifier or a driver that reads the first
character's rig, body or head (a Shrinkwrap on its body, a corrective shape key driven by its elbow)
reads the other character's on the copy, and one that reads another garment refit with it reads that
garment's copy. The settings a modifier holds are read too (a Cloth's collisions and forces, a Dynamic
Paint canvas's brushes): a collection there, as on a Boolean, can't be swapped for the other
character's, so one that holds the first character's objects is refused. When one character is in metres and the other in centimetres, the
copy's modifiers have their distances in its units (a Shrinkwrap's offset, a Cloth's collision
distance, a Collision's thickness); sizes inside a node tree or a texture, and a simulation's speeds
and forces, aren't changed, and a distance past Blender's limit for it stays at that limit. The status
bar names them all. Without Keep Weights, the copies are bound as Bind to Body binds them, with no hair
band: bind hair again with Bind to Body and its **Hair** options. A piece bound with Bind to Garment
and refit with its garment follows the garment's copy: with Keep Weights it keeps its own weights,
otherwise it takes the copy's, with the options it was bound with. A piece refit without its garment
has the new body's weights (or keeps its own), and the status bar says it no longer follows it.

### Check where the skin shows through: Penetration Report

**Penetration Report** (under **Bind to Body**) finds the vertices of your meshes that go under
the character's skin, at the current frame or over a range of frames. The skin is the character's
LOD 0 body mesh and LOD 0 head mesh (on the same rig, or on the head rig with separate skeletons),
hidden or not.

1. **Select your meshes** (the ones you bound, or any others, a copy of the body too), in
   **Object Mode**.
2. **Click Penetration Report** and choose the options:
   - **Rig**: the character's armature (the active one, the only one in the scene, or the one your
     meshes are bound to).
   - **Frame Range**: check each frame from **Start** to **End**, every **Step** frames, as the
     animation poses it. It starts on the frame range of the rig's action, or of the scene. Off: the
     current frame only, as it shows, changes you haven't keyed included.
   - **Count Crossing Faces**: also count the faces of your meshes that cut through the skin with
     none of their vertices under it.
   - **Colour the Garments** and **Red At (mm)**: colour each mesh at the worst frame, in an
     `MFB Penetration` colour attribute. Blue-grey is above the skin, yellow to red is under it (red
     at Red At and deeper), magenta is ambiguous. Show it with **Viewport Shading → Color →
     Attribute**.
3. **Click OK.** The status bar says how many vertices go under the skin, the deepest one (its
   mesh, its vertex number and its depth in mm), the frame where it is deepest, and the skin meshes
   it checked against. The same figures are stored on the armature, as `mfb_penetration_report`.

Each vertex is measured, as the meshes show at that frame (pose, shape keys, modifiers), to the
nearest point of the skin's surface: under the skin when it lies on the inner side of the skin
there, deeper than 0.01 mm. The head and the body meet at the neck, where they make one closed
skin. Where the skin has an open edge (the body's neck without the head, or a neck seam an edit
moved), a vertex nearest that edge could be on either side: it is counted as **ambiguous**, never
as under the skin. The report gives back the frame, every value the animation writes (with your
changes that aren't keyed), and the skin's visibility.

The character's own LOD 0 body and head stay the skin even when selected: the Character Assembler
records them on the rig. A copy of them (Shift+D) can be checked as a garment. A character assembled
with an earlier version has no such record: with copies of its body or head on the rig, the report
can't tell them from the original and refuses.

A modifier that isn't a deformer (Subdivision, Triangulate, Geometry Nodes…), on in the viewport,
may add, remove or reorder a mesh's vertices. At the current frame, such a mesh is measured as it
shows (its vertex numbers are those of that mesh) and not coloured. Over a range it is refused,
since a vertex number must mean one vertex at every frame. A mesh that shares its data with other
objects isn't coloured either. The report's colour attribute (**MFB Penetration**, or
**MFB Penetration.001** when you already have one of that name) is a diagnostic: it stays the
report's even if you paint over it or edit the mesh, the next report replaces it, and **Export to
Unreal** leaves it out. Don't paint in it: add a colour attribute of your own, under another name,
which the report never touches and which still goes to Unreal. The report keeps the name it used: a
point colour attribute you make under that name is the report's too. To give that name back, run
the report with **Colours** off.

### Move the garment back above the skin: Push Out

**Push Out** (under **Bind to Body**, below the Penetration Report) moves the vertices of your
meshes that go under the skin back above it, and the cloth around with them, in one step. It
measures them as the Penetration Report does.

1. **Select your meshes**, in **Object Mode**. Each one is either bound to the rig with Bind to Body
   (its Armature modifier is the only modifier on in the viewport), or not bound at all (no modifier
   on, and Frame Range off).
2. **Click Push Out** and choose the options:
   - **Rig**: the character's armature, as for the report.
   - **Frame Range**: push each vertex out at the frame of the range where it is deepest. Off: the
     current frame only, as it shows, changes you haven't keyed included.
   - **Gap (mm)**: how far above the skin a pushed vertex goes, at least (1 mm by default).
   - **Falloff (mm)**: how far around the vertices under the skin the cloth moves with them, less
     and less (20 mm by default; 0 moves only the vertices under the skin).
   - **Protect**: a vertex group whose vertices never move (a waistband, a seam): those with a
     weight above 0 in it. Blank: none. With several meshes, nothing is protected on one that has no
     such group.
   - **Crossing Faces**: also push out the faces that cut through the skin while all their vertices
     are outside it (a large face over the top of the head, say). Push Out moves their corners, and
     the cloth around them, in up to six rounds, so some faces can still cross afterwards: the status
     bar says how many. Off by default.
3. **Click OK.** The status bar says how many vertices were pushed out and how many are still under
   the skin. The details are in the **Info** editor: the longest move, why a vertex stayed, the
   meshes left out.

The cloth moves as one smooth bulge, so that folds and creases keep their shape. Vertices at the same
place move together: a seam split for its UVs or its normals doesn't open, and a separate piece
over the cloth (a pocket, a button) moves with it. Where the skin faces itself (between two fingers,
under the arm) a vertex that can't get to the gap keeps the best place found, or stays where it is
if none is better. No vertex that was above the skin ends under it.

With **Crossing Faces** on, a face that crosses the skin with no vertex under it moves out by its
corners. Push Out finds the point of the face deepest under the skin and moves its corners to take
that point toward the gap above the skin, along the face's own normal, so its own move doesn't shear
it. A corner that two faces share takes the longer of their moves, which tilts the other face; a move
that would turn a face over is dropped. Then it measures
the faces again and repeats, up to six times. It stops sooner once no face crosses, so a face that
clears the skin may stay closer to it than the gap, and a round that leaves the crossing faces neither
fewer nor less deep is given back.
Each round measures the whole mesh, over every frame of the range, and so does each pass that gives
back a push (below): after twelve passes in all, Push Out stops and keeps the last round that held.
The cursor shows how many passes it has made.

A protected corner doesn't move: the face's other corners move more. Pushing faces never undoes the
vertices' push: a corner whose move would take a vertex back under the skin, at any frame of the
range, or below the gap it was pushed to, stays where it was, and the face's other corners move. A
face that crosses a thin part of the skin edgewise (an ear, the edge of a finger) asks no move of its
own, as moving it along its normal can't clear it: it moves only with a face it shares a corner with,
or with the cloth around. The Info log counts apart the faces left, and why. A large
face over a curved skin may end up bent at its diagonal, because only its corners move: subdivide it
for a smoother result.

Over a range, each vertex is moved for its deepest frame only, so it may still be under the skin at
another frame, or even a little deeper there than it was: the Info log counts those apart. A vertex
that would end deeper, over the whole range, than it started gets its place back.

Push Out changes only your meshes' vertices, in one undo step (**Ctrl+Z** gives them back). It
rebuilds the report on the armature (`mfb_penetration_report`) from a new measurement, and a mesh
that carries the report's colour attribute gets it refreshed, with the **Red At** it was made with.
The skin, the rig, the frame, the pose and your other colour attributes are left as they were.

For now, Push Out supports plain linear skinning. A mesh it can't push is left out, with its name in
the status bar and the reason in the Info log, and the others are pushed: one with another modifier on
in the viewport (Subdivision, Smooth…), an Armature on another rig (the head rig of a character with
separate skeletons included), Preserve Volume or Bone Envelopes, bones with B-Bone segments or
Multiply Vertex Group by Envelope, shape keys, animated or driven vertex positions or weights, a mesh
shared with other objects, or a driver that reads its mesh or its dimensions. The character's own meshes
(any LOD) are left alone even when selected.

**Subdivision and Solidify**: turn them off in the viewport to push the mesh, then on again. Push Out
moves the mesh itself. What these modifiers show around it (the rounder surface, the inner side of the
thickness) can still go under the skin: choose a larger gap, or check it with the Penetration Report.

What follows your mesh in Blender (an object parented to its vertices, another object's Shrinkwrap)
follows the push, as it follows any edit. Once the meshes and the report are written, Push Out checks
every frame again, and gives everything back if the skin, the rig or a mesh doesn't show as it should,
because something on it depends on what was pushed or on the report.

### Hide the skin under an outfit: Find Covered Skin

However well an outfit fits, some movement ends up pushing the skin through it. Unreal can remove the
body's skin where the clothes hide it, and needs a mask to know where. **Find Covered Skin** (under
**Bind to Body**) marks that skin, and [Export to Unreal](export-to-unreal.md#hide-the-skin-under-the-clothes)
writes the mask from the mark.

1. **Dress the character in the whole outfit** with [Bind to Body](#dress-the-character-bind-to-body),
   and put the character in its rest pose.
2. **Select every garment of the outfit that hides the skin**, in **Object Mode**: skin is marked under
   the selected garments only. Leave out see-through garments: the tool reads the shape of a mesh, not
   its material, so the skin that shows through lace, mesh or a cutout texture would be marked too.
3. **Click Find Covered Skin** and choose the options:
   - **Rig**: the character's armature.
   - **Max Distance**: how far from the skin a garment still covers it. Raise it for loose clothes.
   - **Start Depth**: a tight garment that goes under the skin by less than this still covers it.
   - **Margin**: the band of skin kept along the garments' edges. The mark fades in across it.
   - **Replace** (when the body is already marked): delete the vertex group of the earlier mark, with
     the corrections painted in it. Off: it stays. It is for the character the dialog opened on: if you
     change **Rig**, the box goes away. To replace the other character's mark, cancel, make its rig the
     active object and open the dialog again.
4. **Click OK.** The status bar says how many vertices are marked. The mark is a vertex group of the
   LOD 0 body, **MFB Hidden Skin**: 1 is hidden, 0 stays.
5. **Check the mark, and correct it.** Select the body, switch to **Weight Paint** and pick that
   group. Then pose the character and look at the cuffs, the neckline and the waist: skin that a
   movement uncovers must not be marked, or Unreal will show a hole there. Neither must skin that shows
   through a see-through part of a garment. Paint it to 0, or run the tool again with a larger
   **Margin**.

A spot of skin is covered when a garment stands in front of it and all around it, up to 60° from
straight out. So the skin just inside an open sleeve stays, and so does the skin under a skirt that
doesn't close around each leg. The body can close the view on the sides too, in a fold of the skin. A
garment counts for the skin it is worn on only: a hand resting on the trousers isn't marked.

The tool reads the garments in the current pose, as **Export to Unreal** writes them: the rig moves
them, their other modifiers (Mirror, Subdivision, Solidify…) are left out, and their shape keys are
at 0. The status bar names the garments where that makes a difference: apply a modifier to have it
count. The skin along the body's open neck always stays.

Run the tool again after you move or reshape a garment, or for another outfit: one body holds one
mark, the latest. Unless you tick **Replace**, the vertex group of the earlier mark stays, with your
corrections, and the new mark takes the next free name (**MFB Hidden Skin.001**), which the status bar
gives. Delete the earlier group yourself if you no longer need it. Deleting or renaming the mark's own
group removes the mark. The export finds the mark by that name, so don't give it to a group of your
own: it would be used as the mark. When the group isn't as the tool left it, the export says so beside
the mask's name.

## Keep your edits on a new export: Keep My Edits

Changed the character in MetaHuman Creator after you edited it in Blender (a new nose, say)? A new
export is a new DNA file without your Blender work. **Keep My Edits** puts that work back on it: your
sculpted expressions, neutral changes, joints, skin weights and the Pose Editor's driven joints.

**Open it:** under **Character Assembler**, expand **Keep My Edits**.

1. **Character**: the character you edited. With head and body on skeletons of their own, either
   armature will do: both parts are read.
2. **New Export**: the folder MetaHuman Creator exported the changed character to.
3. **Click Find Edits.** The list shows each of your edits, ticked:
   - **Neutral shape and joints**: the vertices and joints you moved at rest (Apply Neutral,
     Update Lower LODs, the neck seam);
   - **one line per expression** you sculpted or whose joints you changed, a corrective or a body pose
     included;
   - **Skin weights**: the vertices you weighted again.

   Where the new export changed the same vertices or joints, the line says how many: both changes are
   added there. Skin weights are the exception: on a vertex you weighted again, yours replace the new
   export's.
4. **Untick** what you don't want, and **click Reapply.** Each edit goes on the new export as a
   difference, so what MetaHuman Creator changed stays. The result is written next to your .blend file
   as `<name>_kept.dna` (the export folder is left as it was), and the Character Assembler is filled with
   it, the new export's other DNA and its textures.
5. **Click Assemble** to build the new version.

The new character remembers the new export as the DNA it started from. Run Keep My Edits on it after the
next change in MetaHuman Creator, and these edits come along again, with any you made since.

Your edits are what the character's working copy changed against the DNA it was assembled from, so that
file must still be there, as it was. **Export the new version to another folder** than the one you
assembled from: a new export written over it can't be told apart from your edits, and is refused. Save
the .blend file outside the export folder too.

Keep My Edits knows the file was written over by a fingerprint it records with the character's first
edit, and when Reapply reads the new export. **A character first edited with an earlier version of the
add-on has no fingerprint**, so Keep My Edits can't check its original: it asks you to tick **Original
Unchanged** first. Tick it only if no export was written over that file. If one was, put the earlier
export back first (from a backup, or export it again from MetaHuman Creator's history). Otherwise the
changes made in MetaHuman Creator since are taken for edits of yours, and undone.

If the new export changes after **Find Edits**, Reapply asks for Find Edits again. If it changes between
Reapply and Assemble, Assemble warns that the next Keep My Edits of that character will refuse it.

Keep My Edits checks that the new export has the same joints, meshes, levels of detail, vertex counts,
axes and units. Another character with the same rig passes that check: make sure the new export is the
same character. **Not carried**, and listed under the edits: shapes, joints, controls or poses
you added or removed, twist/swing setups you added, removed or changed, and the Pose Editor's solver and
pose settings (set them again on the new character).

## If something doesn't work

- **Assemble is greyed out.** Switch to Object Mode, and make sure **Head** or **Body** is ticked
  with a DNA file found for it. The tick boxes stay greyed out while their file is missing.
- **"No MetaHumans in this folder".** The directory must hold the character folders directly
  (`MetaHumans/Melanie/head.dna`), not deeper. Each character folder needs a `.dna` file or an
  `ExportManifest.json` at its top level.
- **"&lt;file&gt; looks like a body DNA, not a head DNA"** (or the other way round). A file is in the
  wrong slot: open **Advanced** and swap the Head DNA and Body DNA paths.
- **"… is not a DNA file"** or **"… uses DNA file version …; only 2.2 to 2.5 are supported".**
  Export the character again from MetaHuman Creator with *Export to DCC* (UE 5.6 or newer).
- **"… stores its joint rotations in another order".** The file was imported in Unreal with a
  rotation order other than XYZ. Import the .dna again in Unreal, choose *MetaHuman Assembly
  Compatible* (Left, Down, Front), and export the DNA asset again.
- **"… declares left-handed axes and its … use a joint quaternion directly".** The file reads a
  joint's rotation somewhere the add-on can't convert to right-handed axes (MetaHuman files don't).
  Use the right-handed source DNA (MetaHuman Creator's *Export to DCC*), or remove that connection
  before exporting from Unreal.
- **"… give the joints they share other axes".** The neck joints that the head and the body share
  have other local axes in one file than in the other, for example a head exported with Unreal's
  Default axes beside a MetaHuman body. Export both with the same axes. A left-handed head in
  MetaHuman axes (`left, down, front`) on a right-handed body is fine.
- **"… has no edits: it is as it was assembled".** Keep My Edits finds the edits in the working copy the
  Expression Editor or Pose Editor wrote. A character you haven't edited has none: assemble the new export.
- **"The new export's head can't take the edits: …".** The new export has other joints, meshes, LODs,
  vertex counts, axes or units than the one you started from. Keep My Edits carries edits between exports
  of the same character, written with the same settings.
- **"… in the new export is the head DNA … was assembled from"** or **"… changed since … was assembled
  from it".** The new export is the file the character started from, or was written over it. Put the
  earlier export back where it was, export the new one to another folder, and pick that one.
- **"This .blend file is saved in the new export's folder".** Save the .blend file elsewhere, so the
  kept DNA doesn't land in the export.
- **"Can't find … the head DNA … was assembled from"** or **"Can't read the head DNA … was assembled
  from".** The file the character was assembled from has moved or was deleted: put it back where it was,
  so the edits can be told apart from the rest.
- **"… was first edited before Keep My Edits recorded what … was"** or **"Keep My Edits couldn't read …
  when … was first edited".** Keep My Edits has no fingerprint to check the original against. Make sure
  no export was written over it (put the earlier export back if one was), tick **Original Unchanged**,
  and click **Find Edits** again.
- **"The new export changed since Find Edits".** Click **Find Edits** again, so the list and its
  warnings are for the files that are there now.
- **"… changed since Keep My Edits made the kept DNA from it"** (when you click Assemble). The new export
  was written over after Reapply. The character still builds, but the next Keep My Edits refuses that
  export: put it back, or click **Reapply** again before Assemble.
- **The character's picture is missing.** The gallery uses `<name>.png`, `<folder>.png`,
  `thumbnail.png` or `preview.png` from the character folder; the character still builds without one.
- **Bind to Body is greyed out.** Switch to Object Mode, select your meshes, and assemble the
  character with its body. The character's own meshes can't be bound.
- **"&lt;mesh&gt; shares its mesh with …".** Another object, selected or not, uses the same mesh
  data, which holds one set of weights: make it single user (**Object → Relations → Make Single
  User**).
- **A mesh is refused before anything changes.** Nothing is changed until every selected mesh can
  be bound. Fix what the status bar names, then bind again:
  - *has a Mirror modifier*: apply it, so each side takes the weights of its own side of the body;
  - *has 2 active Armature modifiers*: keep one on, or remove the others;
  - *is moved by object constraints*: apply them (**Object → Constraint → Apply**) or turn them off;
  - *has absolute shape keys*: Bind to Body reads relative shape keys only;
  - *shape keys … are masked by vertex groups named after joints*: rename those groups, since
    binding replaces the groups named after joints;
  - *has a scale of zero*: fix the mesh's or the rig's scale.
- **Bind to Garment is greyed out.** Select the pieces, then the garment last, in Object Mode.
  **Update** needs a piece, or a garment that has pieces, in the selection.
- **Refit to Character refuses.** Nothing is made. Fix what the status bar names, then refit again:
  - *don't have the same faces on the same vertices*: the two LOD 0 bodies don't share a topology,
    or one character's was edited (the message names it then): assemble that character again;
  - *has no LOD 0 body mesh*: assemble both characters with LOD 0;
  - *is bound to …, not …*: pick that character as **From**, or bind the garment to it first;
  - *uses joints that … doesn't have*: turn **Keep Weights** off, or refit to a character
    assembled with its head and **Combine Skeletons**;
  - *uses joints that don't deform on …* or *vertex groups … don't move it on …*: with Keep Weights,
    the copy must move on the same joints as the garment. Turn Keep Weights off, or rename the vertex
    groups that aren't weights;
  - *modifier … reads …, which has no match on …*, or *reads the collection …*: the modifier reads an
    object of the first character other than its rig, body and head (a garment, a LOD 1 body, an empty
    under its rig, a mesh its rig deforms), or a collection that holds one (a Boolean's, or a Cloth's
    collisions or forces).
    Refit that garment with it, point the modifier at another object, apply it, or turn it off in the
    viewport and in renders. One that is off is kept as it is, and the status bar names it;
  - *… inside its node tree …*: a node in the Geometry Nodes tree reads an object of the first
    character. The copy shares the tree, so it can't read the other's there: make the tree read it
    through an input of the modifier, which Refit changes, or turn the modifier off;
  - *driver of … reads …*: a driver of the garment, its mesh or its shape keys reads an object of the
    first character that the other has no match for, or a joint or a property the other doesn't have.
    Point it at another object, or mute it;
  - *modifier … has its … animated or driven*: one character is in metres and the other in centimetres,
    and keyframes or a driver set that distance, which would go back to the first character's units on
    the copy. Remove or mute them, refit, then animate the copy's;
  - *modifier … is bound to …*: a Surface Deform, Mesh Deform or Hook modifier is bound to the first
    character as it was, and can't be bound again: apply it or turn it off;
  - *is parented … by Bone*: parent the garment to the rig as an object (**Object → Parent →
    Object**);
  - *has a Mirror modifier*, *is moved by object constraints*, *has absolute shape keys*: as for
    Bind to Body;
  - *isn't in the view layer* or *isn't evaluated in the view layer*: show the garment's or the rig's
    collection, or turn off its **Disable in Viewports**.
- **A refit skirt tears or bunches between the legs.** Raise **Smooth Over**, or lower **Loose
  At**, then refit again from the garment.
- **The status bar says a garment is … mm from the skin.** Most of the garment is further than
  100 mm from the first character's skin: it was made on another character, or it is far from the
  body (a hat when only the bodies are used). Pick the right **From**, or check the copy by eye.
- **A piece no longer follows its garment.** It was refit without the garment: select both and refit
  again, or bind the piece to the copy of its garment with **Bind to Garment**. When the status bar
  says the pieces *don't follow their garments' copies*, fix what it names on the garment's copy,
  then bind them with Bind to Garment.
- **Bind to Garment or Update refuses the garment.** Nothing is changed until every piece can be
  bound. Fix what the status bar names, then try again:
  - *isn't bound to a character's rig*: run Bind to Body on the garment first;
  - *uses Preserve Volume*, *Bone Envelopes*, *Multi Modifier* or a *vertex group as a mask*: turn
    it off in the garment's Armature modifier, since the pieces couldn't deform the same way;
  - *is off in renders* or *off in the viewport*: turn the garment's Armature modifier on in both, as
    it will be on the pieces;
  - *has modifiers that change its weights*: apply or remove the Data Transfer or Vertex Weight
    modifier placed before the Armature modifier, on the garment or on the piece;
  - *has no weight on the rig's bones*: paint the garment there; the message gives the first vertices;
  - *follow each other in a loop*: bind one of the pieces named to another garment or to the body;
  - *isn't in the view layer* or *isn't evaluated in the view layer*: show the garment's collection, or
    turn off its **Disable in Viewports**. Blender doesn't keep the place of an object it doesn't show.
    Update leaves a piece in that state as it is, names it, and updates the others.
- **"… 's garment was deleted".** The piece keeps its weights. Bind it to another garment, or to the
  body.
- **A glove or a shoe moves with the wrong finger or toe.** A vertex between two fingers or toes
  can be nearer the next one, and takes its weights (the body's toes touch). Paint those vertices
  by hand in Weight Paint.
- **The Penetration Report counts vertices at the toes or between the fingers.** The body's toes
  touch at rest, so a mesh that follows the skin closely there is under the next toe. Look at the
  colours: what counts is where the skin shows through your garment.
- **The Penetration Report finds little at a bent elbow or knee.** A mesh bound with Bind to Body
  follows the skin, so it stays above the skin nearest to it even where the arm folds into itself.
  Faces that cut through the skin with no vertex under it are counted apart: keep **Count Crossing
  Faces** on.
- **"… vertices are nearest an open edge of the skin".** The rig has no head mesh (assemble with
  **Combine Skeletons**), or the head's neck no longer meets the body's (an edit of one of them
  alone). Those vertices are left out of the count.
- **Find Covered Skin refuses.** Nothing is changed. Fix what the status bar names, then run it again:
  - *isn't skinned to …* or *has no weight on the exported bones*: bind the garment with Bind to Body.
    It must follow the body in Unreal, or the skin it hid would be a hole;
  - *isn't in the view layer*: tick its collection in the Outliner;
  - *isn't evaluated in the view layer*: turn off its **Disable in Viewports** in the Outliner;
  - *shares its mesh with other objects*: make the body single user (**Object → Relations → Make
    Single User**);
  - *its modifiers change or reorder its vertices*: turn those modifiers of the body off.
- **Find Covered Skin leaves patches of skin under a garment.** The garment is farther than **Max
  Distance** there, crosses itself, or goes deeper under the skin than **Start Depth**. Raise them, or
  paint the patches to 1.
- **"… not coloured"** or **"… its colours aren't changed".** A modifier may change or reorder the
  mesh's vertices (turn it off in the viewport to colour the mesh), or the mesh shares its data with
  other objects (make it single user: **Object → Relations → Make Single User**).
- **"… may change or reorder its vertices from frame to frame".** Over a range, turn off in the
  viewport the modifiers that aren't deformers, or check one frame at a time.
- **Push Out: "Left out: …".** That mesh can't be pushed; the others were. The Info log (the **Info**
  editor, or **Window → Toggle System Console**) says why:
  - *"… on in the viewport: Push Out supports one Armature modifier on the rig and no other"*: turn
    the other modifiers off in the viewport (their screen icon), or apply them. A modifier that
    animation turns on within the range counts.
  - *"… uses Preserve Volume"*, *"… bones with B-Bone segments…"*, *"… has shape keys"*: Push Out
    supports plain linear skinning for now. Turn Preserve Volume off, set the bones' B-Bone segments
    to 1, or apply the shape keys.
  - *"… is bound to the head rig"*: the character was assembled with separate skeletons. Bind the
    mesh to the body rig, or assemble with **Combine Skeletons**.
  - *"… has no Armature modifier on: over a frame range…"*: bind the mesh with Bind to Body, or turn
    **Frame Range** off to push it out as it shows.
  - *"… doesn't show where its skinning puts it"*: something other than its Armature modifier and its
    object's transform moves its vertices. Push Out can't carry the move back to the mesh.
  - *"… mesh is read by a driver…"*: mute that driver, push, then turn it on again.
- **Push Out: "the skin or the rig changes…" or "… doesn't show where Push Out put it".** The skin,
  the rig or a mesh follows the vertices that were pushed, or the report (a driver, a constraint, a
  parent). Everything was given back: turn that link off, push, then turn it on again.
- **Push Out: "… garment faces cross the skin with no vertex under it".** Turn on **Crossing Faces**
  to push those faces out by their corners. If some still cross after that, the Info log says why:
  - *"… can't be moved out by their corners free to move"*: a corner is protected, nearest an open
    edge of the skin, or held back because moving it took the cloth back toward the skin or turned a
    face over. Free that corner (take it out of the **Protect** group), or move the face by hand.
  - *"… cross a thin part of the skin edgewise"*: the face cuts through an ear or the edge of a
    finger. Move it by hand.
  - *"subdivide … and push again"*: the rounds ran out, or the last one didn't help. Subdivide those
    faces (in Edit Mode, select them and use **Subdivide**), then push again.
- **Push Out: "… other faces cross it now".** Pushing the faces out, or the cloth around them, made
  other faces cross the skin. They're counted apart from those that crossed before. Push again with
  Crossing Faces on, or subdivide them.
- **Push Out: some vertices stay under the skin, or are "short of the … mm gap".** The skin faces
  itself there (between the arm and the body at a bent elbow, between two fingers), or the pose folds
  the mesh so much that a move can't be carried back. Lower the gap, or fix those vertices by hand in
  Sculpt Mode.
- **"The character has no LOD 0 … mesh".** Assemble the character with LOD 0.
- **"The character's skin can't be found".** The LOD 0 body or head that the Character Assembler
  built was taken off the rig, moved out of its LOD 0 collection, or deleted. The report never takes
  another mesh in its place: parent it to the rig again, in its LOD 0 collection, or assemble the
  character again.
- **"… are all LOD 0 body meshes of the character, and this rig doesn't record which is its
  own".** The character was assembled with an earlier version: delete the copies of the body or
  head, or take them off the rig (**Object → Parent → Clear Parent**), or assemble it again.
- **"… isn't in the view layer".** Include the collection that holds the mesh or the rig's body
  (its checkbox in the Outliner).
- **Hair stretches at the neck, or a collar turns with the head.** Move **Band Start** and
  **Band End**, or mark only the hair with a vertex group (**Hair: Vertex Group**).

Next, animate the face with the [Face Rig](face-rig.md).
