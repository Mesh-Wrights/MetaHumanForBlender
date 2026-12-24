# Neutral Pose

*Part of the [MetaHuman for Blender guide](HOW_TO_USE.md), Expression Editor. Previous: [Face Rig](face-rig.md). Next: [Expression Poses](expression-poses.md).*

The **Neutral Pose** tab of the Expression Editor changes the shape of the face at rest: a wider
jaw, a longer nose, fuller lips. Every expression is built on top of the neutral face, so the
expressions follow the new shape.

**Open it:** in the 3D Viewport press <kbd>N</kbd>, open the **MetaHuman** tab and expand
**Expression Editor**, or use the **MetaHuman** menu in the top bar → **Expression Editor**.
Save your .blend file first: your changes go into a working copy of the DNA next to it.

![The Expression Editor on its Neutral Pose tab with numbered steps: 1 the rig picker, 2 the tabs, 3 the mode menu, 4 Match Joints, Update Lower LODs, Eyes and Teeth Follow and Neck, 5 Apply Neutral, 6 Preview Selected and Neutral](images/howto/steps/expr_neutral.jpg)

## Reshape the face, step by step

1. **Pick the character's rig** in the field at the top (`<name>_rig`, or `<name>_head_rig`
   with separate skeletons), then click the refresh button at its right to fill the expression
   list. The folder button loads a head DNA file instead.
2. **Open the Neutral Pose tab.**
3. **Reshape the head.** Select the head mesh (`head_lod0_mesh`), switch to **Edit Mode** or
   **Sculpt Mode** in the mode menu, and change its **Basis** shape key: move vertices, or use the
   sculpt brushes. Keep the Basis as the active shape key. Then **go back to Object Mode**:
   Blender only stores Edit Mode changes when you leave it.
4. **Choose what follows the new shape:**
   - **Match Joints** (on by default) moves the face joints with the skin, so the rig still fits
     the face. See [how joints are matched](joints-matching.md#how-joints-are-matched). The joints
     the head shares with the body (spine, neck, head, clavicles, upper arms) never move: the body
     DNA has them too, and both files have to agree. Nor do the joints inside the eyes and the
     teeth, which stay with them, unless **Eyes and Teeth Follow** moves them.
   - **Update Lower LODs** (on by default) carries the change to the lower levels of detail. Each
     vertex of a lower LOD moves by a blend of the four nearest LOD 0 vertices, weighted by how
     close they are.
   - **Eyes and Teeth Follow** (off by default) moves the eyeballs with the lids around them, and
     the teeth, tongue and saliva with the line between the lips, the joints inside them too. Leave
     it off for a change that shouldn't move the eyes, such as a raised lid crease: moving an
     eyeball changes where the lids close over it. The eyelashes, the eye edge, the eye shell and
     the other small parts on the skin always follow the skin under them.
   - **Neck** says what gives way where the head meets the body:
     - **Keep Seam** (the default): the head. Its open edge at the neck stays where the body's open
       edge is, at every LOD, and your change fades in over the 2 cm next to it (over more if it
       moved the edge by over 1 cm). The head mesh is given the same shape, so you see what the DNA
       gets.
     - **Body Follows**: the body. It is for
       [reshaping the neckline on purpose](#reshape-the-neckline): the head keeps your change, and
       the body's neck edge moves to meet it.
     - **Free**: neither. Your change is applied as it is, and a warning says how far it leaves the
       head off the body.

     A head assembled alone has no seam, so nothing holds its neck: a warning says how far the edge moved. If
     the head goes on a body later, in MetaHuman Creator too, assemble it with that body first.
5. **Click Apply Neutral.** The status line says how far the face moved and how many LODs and
   joints were updated. If you changed nothing, it only puts the neck seam right where it isn't (the
   files of a MetaHuman can have a tiny gap there), and says so. Edits you made by hand to the
   lashes and the other small parts on the skin are kept: Apply Neutral moves them by how far the
   skin under them moved.
6. **Check the result:** pick an expression in the list and click **Preview Selected** to see it
   on the new face, then **Neutral** to go back to rest.

**From a mesh:** to take the neutral from a scan wrapped to the head's topology, or from another
head with the same topology, pick it in the field next to **Neutral From Mesh**, leave the choice
under it on **Same Topology** and click **Neutral From Mesh**, instead of steps 3 and 5. The mesh
becomes the head's Basis (the other shape keys move with it, as in Edit Mode), then Apply Neutral
runs, with steps 4 and 6 as above. It needs the head's LOD 0 vertex count, in the same vertex
order, and is read as it shows, in world space. A head with a topology of its own goes through
[landmarks](#from-a-head-of-any-topology) instead. To calibrate a whole face from scans, see
[Calibrate a face from scans](expression-poses.md#calibrate-a-face-from-scans).

When you're done checking, click **Face Board** in the [Face Rig](face-rig.md) panel: the preview
buttons switch the face to Raw Attributes, so the board doesn't drive the face until you do.

## From a head of any topology

A sculpt, a raw scan or a generated model has vertices of its own, so the head can't take their
places. With **Any Topology**, Neutral From Mesh wraps the MetaHuman head onto it instead: you
click a few points on your head, and the MetaHuman head takes its shape, skull and ears included,
keeping its own vertices, rig and expressions.

1. **Place your head over the character's:** same direction, same place, about the same size. Line
   up the eyes, the nose and the mouth first. Size matters: expressions move the face by the
   distances they had on the original head, so on a much larger head the eyes no longer close.
   Your head needs its eyes open, and works best with its mouth closed.
2. **Pick it** in the field next to **Neutral From Mesh**, and choose **Any Topology**.
3. **Click Place Landmarks.** The viewport shows your head alone, names a point and circles about
   where it goes: click that point on your head, and the next one is asked for. Turn and zoom the
   view as usual. <kbd>←</kbd> <kbd>→</kbd> go to another point (click again to move it),
   <kbd>Delete</kbd> removes it, and <kbd>Enter</kbd> or <kbd>Esc</kbd> finishes and keeps them.
   - Left and right are the **character's** own.
   - 30 points are needed: the nose, the chin, the edges of the eyelids and of the lips. 16 are
     optional: the ears, the nostrils, and the lower lip of an open mouth. The ears need theirs to
     land in the right place. The three *Open mouth only* points go together: place all three on an
     open mouth, none on a closed one: the lower lip then stays about as close to the upper one as it
     is on your MetaHuman, whose lips are up to about 1 mm apart at rest. If your MetaHuman's own
     mouth is open, it closes. On a sculpt with its lips sealed, that small gap can show: to guide the
     lower lip yourself, place the three there too, along the line between the lips.
   - Take care with the eyelids: click the very **edge** of the lid, zoomed in, from below for the
     upper lid. They decide whether the eyes still close.
   - The points stay on your head's object and are saved with the file. Click **Place Landmarks**
     again to add or correct some; the cross removes them all.
   - **From empties:** name an empty after each landmark's key, as [the table](#the-landmarks)
     gives it, select the empties and click the empty icon next to **Place Landmarks**. Each
     landmark goes where its empty is, and the others stay, unless you turn on **Replace** in the
     Adjust Last Operation panel. **Replace** is off again at the next click. A copy's `.001`
     doesn't count: `nose_tip.001` places `nose_tip`. The status line names up to three of the
     selected empties it left out, those close to a key first, with that key (`Nose_Tip`:
     `nose_tip`).
4. **Click Neutral From Mesh.** It takes about 15 seconds. Then Apply Neutral runs, with the same
   options as above. The eyeballs, teeth, tongue and eyelashes, and their joints, go with the new
   face. The joints inside the eyes and the teeth always follow them: with **Match Joints** off,
   only the face's own joints stay where they were. The lower lip's turn is the exception: it sits on
   the jaw's hinge and moves with the jaw, not the teeth. The eyes and the teeth move at every LOD, even
   with **Update Lower LODs** off, because all their LODs share those joints.
5. **Read the status line.** It gives the [Fit Report](#measure-the-fit-to-a-reference-mesh)
   against your head, then says whether the eyes and the mouth still close. If not, a warning gives
   the gap left, in mm: correct the landmarks of that eye or of the mouth and click again, or close
   the rest with [a sculpt](expression-poses.md) of the blink.

**Try again as often as you like:** a wrap takes the place of the one before. It starts from the
head as it was before the first, so once its landmarks are right, the result is the one you would
have had at once. This holds until you change the neutral or its joints in another way (a sculpt
and **Apply Neutral**, Joints Matching): the next wrap then starts from your new neutral, unless
the last one left faces turned over.

**Take a wrap back:** press <kbd>Ctrl+Z</kbd>. The head and its DNA go back to what they were,
because each wrap, like every edit, writes a working copy of its own (`<name>_edit_2.dna`, and so
on) and leaves the one before as it was. A copy takes 50 to 65 MB with a MetaHuman Creator head:
[Before you start](HOW_TO_USE.md#before-you-start) says which ones you can delete.

**Hair on your head:** the skull takes the shape of what covers it. Turn on **Face Region Only**,
and only the face takes your head's shape (the region Fit Report measures, or your `MFB Fit Region`
vertex group); the skull, the ears and the neck follow smoothly. For a little hair over the ears,
skip their points.

The head's open edge at the neck doesn't move, and your head's shape fades in from there to the
jaw. The fit follows the surface you give it, noise included: smooth a rough scan first.

### Set the landmarks from a script

Place Landmarks takes clicks in a 3D Viewport. Run from a script, in background mode
(`blender -b`) or outside a 3D Viewport, it stops with an error that says what to use instead:
`set_landmarks`.

```python
import bpy
# "user_default" is the extension repository the add-on is installed in
from bl_ext.user_default.mfb.blender import wrap

rig = bpy.data.objects["Ada_rig"]       # the character's head armature
head = bpy.data.objects["Scan"]         # the head to wrap it onto
points = {                              # in world space, one point for each key of the table below
    "nose_tip": (0.0, -0.118, 1.652),
    "chin": (0.0, -0.097, 1.531),
    # ... and the other needed ones
}
st = bpy.context.scene.mfb_expr
st.armature, st.source_mesh, st.source_topology = rig, head, "ANY"
missing = wrap.set_landmarks(head, points, space="WORLD")
if missing:
    print("Still needed:", missing)
else:
    bpy.ops.mfb.expr_neutral_from_mesh()
```

- The keys are those of [the table](#the-landmarks). `set_landmarks` replaces every landmark
  placed before and returns the needed keys still missing: `[]` once they are all there. Neutral
  From Mesh then checks where they are, as it does for clicked ones, and can still refuse them:
  see [If something doesn't work](#if-something-doesnt-work). To add to those placed, pass
  `{**wrap.landmarks(head), **new}` in `"LOCAL"`.
- `space="LOCAL"`, the default, takes the points in the object's own space, as they are stored.
  `"WORLD"` reads them through the object's `matrix_world` as it is then: if the script has just
  moved the object, call `bpy.context.view_layer.update()` first.
- A point doesn't have to be exactly on the surface. Neutral From Mesh moves each one to the
  nearest point of the mesh, and refuses one further than 2% of the face's height (from the bridge
  of the nose to the chin).
- It raises `ValueError` for a key that isn't in the table, a point that isn't three finite
  numbers, another space, or in `"WORLD"` an object scaled to nothing (its `matrix_world` can't be
  inverted), and `TypeError` for an object that isn't a mesh or points that aren't a mapping.
  Nothing is changed then. A mapping is a dict, or another head's `mfb_wrap_landmarks`, which
  copies its landmarks in that head's own space: they land in the same place only if both heads
  have the same transform. Otherwise pass them through that head's transform, in world space:
  `{k: other.matrix_world @ Vector(p) for k, p in wrap.landmarks(other).items()}` (`Vector` from
  `mathutils`) with `space="WORLD"`.
- With empties instead, select them and run `bpy.ops.mfb.expr_wrap_from_empties()`. Unlike
  `set_landmarks`, it keeps the landmarks no empty is named after, unless you pass
  `replace=True`, and it returns `{'FINISHED'}`: what is placed and what is still needed is on the
  status line, `bpy.context.scene.mfb_expr.status`. It reads where the empties are at that moment,
  so it works right after a script has made or moved them.

The landmarks are stored on the object as the custom property `mfb_wrap_landmarks`:
`{key: [x, y, z]}`, in the object's own space and units. `wrap.landmarks(head)` reads them back.

### The landmarks

In the order Place Landmarks asks for them. Left and right are the character's own: its left is
on the right of the screen when it faces you. The 30 *needed* ones are needed for every wrap. The
three *open mouth* ones go together: place all three on an open mouth, and none on a closed one,
unless you want to guide its lower lip yourself.

| Key | Where | Needed |
|---|---|---|
| `nose_tip` | Tip of the nose | needed |
| `nose_bridge` | Bridge of the nose, between the eyes | needed |
| `chin` | Front of the chin | needed |
| `eye_in_l` | Left eye: inner corner | needed |
| `lid_up_l0` | Left eye: edge of the upper lid, inner side | needed |
| `lid_up_l1` | Left eye: edge of the upper lid, middle | needed |
| `lid_up_l2` | Left eye: edge of the upper lid, outer side | needed |
| `eye_out_l` | Left eye: outer corner | needed |
| `lid_low_l0` | Left eye: edge of the lower lid, inner side | needed |
| `lid_low_l1` | Left eye: edge of the lower lid, middle | needed |
| `lid_low_l2` | Left eye: edge of the lower lid, outer side | needed |
| `eye_in_r` | Right eye: inner corner | needed |
| `lid_up_r0` | Right eye: edge of the upper lid, inner side | needed |
| `lid_up_r1` | Right eye: edge of the upper lid, middle | needed |
| `lid_up_r2` | Right eye: edge of the upper lid, outer side | needed |
| `eye_out_r` | Right eye: outer corner | needed |
| `lid_low_r0` | Right eye: edge of the lower lid, inner side | needed |
| `lid_low_r1` | Right eye: edge of the lower lid, middle | needed |
| `lid_low_r2` | Right eye: edge of the lower lid, outer side | needed |
| `mouth_l` | Mouth: left corner | needed |
| `mouth_r` | Mouth: right corner | needed |
| `line_up_l` | Line between the lips: halfway to the left corner | needed |
| `line_up_c` | Line between the lips: middle | needed |
| `line_up_r` | Line between the lips: halfway to the right corner | needed |
| `line_low_l` | Open mouth only, edge of the lower lip: left half | open mouth |
| `line_low_c` | Open mouth only, edge of the lower lip: middle | open mouth |
| `line_low_r` | Open mouth only, edge of the lower lip: right half | open mouth |
| `lip_up_l` | Upper lip, its border with the skin: left peak | needed |
| `lip_up_c` | Upper lip, its border with the skin: dip in the middle | needed |
| `lip_up_r` | Upper lip, its border with the skin: right peak | needed |
| `lip_low_l` | Lower lip, its border with the skin: left half | needed |
| `lip_low_c` | Lower lip, its border with the skin: middle | needed |
| `lip_low_r` | Lower lip, its border with the skin: right half | needed |
| `nose_base` | Base of the nose, where it meets the upper lip | optional |
| `wing_l` | Left wing of the nose: widest point | optional |
| `wing_r` | Right wing of the nose: widest point | optional |
| `nostril_front_l` | Left nostril: front of its rim | optional |
| `nostril_back_l` | Left nostril: back of its rim | optional |
| `nostril_front_r` | Right nostril: front of its rim | optional |
| `nostril_back_r` | Right nostril: back of its rim | optional |
| `ear_top_l` | Left ear: top | optional |
| `ear_back_l` | Left ear: rearmost point | optional |
| `ear_lobe_l` | Left ear: bottom of the lobe | optional |
| `ear_top_r` | Right ear: top | optional |
| `ear_back_r` | Right ear: rearmost point | optional |
| `ear_lobe_r` | Right ear: bottom of the lobe | optional |

## Reshape the neckline

With **Neck** on **Keep Seam**, the neckline can't move. To make the neck thicker or thinner, or to
place the edge where the head meets the body elsewhere, let the body follow:

1. **Reshape the head's neck**, as in step 3 above.
2. **Set Neck to Body Follows.** Leave **Update Lower LODs** on.
3. **Click Apply Neutral** (or **Neutral From Mesh** with **Same Topology**: with Any Topology, the
   head's neck edge doesn't move). The body's neck edge goes exactly where the head's now is, at every
   LOD. The change fades out over the 2 cm of body next to the edge, or over twice the move if you
   moved the edge by more than 1 cm. The rest of the body stays as it was.
   Where the head and the body had the same normal at the edge in the files you assembled, as they do
   in a MetaHuman Creator export, they still share one. The status line says how far the neck went.
4. **Set Neck back to Keep Seam** for your next edits: it now keeps the head on the new neckline.

The head's DNA and the body's are both changed, each in its own working copy next to your .blend
file, and they are written together: if one can't be, neither changes. No joint of the body moves;
with **Match Joints** on, the face's own joints follow the head as usual. Clothes don't follow: if a collar now touches the neck, the
[Penetration Report](character-assembler.md#check-where-the-skin-shows-through-penetration-report)
shows where.

If an earlier edit left a gap at the neck, you don't have to sculpt again: with **Neck** on **Body
Follows**, **Apply Neutral** brings the body to the head.

## Measure the fit to a reference mesh

**Fit Report**, under Neutral From Mesh, tells how close the head is to another mesh: a head
conformed in MetaHuman Creator, a head wrapped by another tool, a scan. The reference can have
any topology.

1. **Pick the reference mesh** in the field next to **Fit Report**.
2. **Click Fit Report.** For each vertex of the face, from the forehead to under the chin and
   between the ears, it measures the distance to the nearest point of the reference's surface.
   The status line gives the median, the 90th percentile and the largest distance in mm, and the
   number of vertices measured. The armature keeps the last report (`mfb_fit_report`).
3. **See where the fit is off:** with **Colour the Head** on, the head shows the distances, blue
   at 0 mm to red at **Red At**. Set the viewport's **Solid** shading to **Color > Attribute** to
   see them. Vertices outside the region are grey.

The head is measured at its neutral (its Basis), whatever expression the face shows; the
reference as it shows, modifiers included. Both are read in world space, and the distances are in
mm whether the character was assembled in metres or in centimetres. The face region is defined on the head's UVs, which every MetaHuman head shares, so the
same vertices are measured on every character, whatever its size or placement, and after an
edit.

**Your own region:** click **Region to Vertex Group**. The head gets an `MFB Fit Region` vertex
group holding the face region; paint it in Weight Paint mode. While the group exists, the report
measures its vertices with a weight of 0.5 or more. Delete the group to go back to the face
region. The colours and the group stay out of [Export to Unreal](export-to-unreal.md) and the DNA.
A colour attribute of your own keeps its name and goes to Unreal as before.

## Check the eyes and the mouth

After a neutral edit, a wrap or Neutral From Mesh, the lids can lift off the eyeballs and show a
dark line, or cut into them, and the teeth can show through closed lips. **Eyes and Mouth Fit**,
a sub-panel of the Expression Editor on the Neutral Pose tab, finds these and can put the lids
back.

1. **Click Check Eyes and Mouth.** It takes a few seconds. For each lid and each lip it measures
   how far the skin behind its edge stands off the eyeball, or the teeth and gums, at rest and in
   eight poses: blink, look up, down, left and right, lips closed (pressed together while the jaw
   opens) and lips pressed.
2. **Read the list.** It has a line for the gap and one for the overlap of each lid and lip, the
   worst first, in mm, with the pose where it is worst:
   - a **gap**: the lid or lip stands off further than in the reference, so a dark line shows
     between lid and eyeball;
   - an **overlap**: it goes in deeper than in the reference: the lid cuts into the eyeball, the
     teeth show through the lip.
   The **reference** is the DNA the character was assembled from, before your edits, unless you
   pick another in **Reference**. A MetaHuman's lids sit a little into the eyeballs and stand off
   at the corners by design, so only what is worse than the reference counts. Lines up to
   **Tolerance** (0.2 mm) have a check mark; those beyond it a warning sign.
3. **Click a line** to see it: the face takes that pose, and with **Colour the Head** on the head
   is coloured, blue where the lids or lips stand off further than the reference's, red where they
   go in deeper, white where they sit as in the reference. Set the viewport's **Solid** shading to
   **Color > Attribute** to see the colours.
4. **Click Fit Lids** to put the lids back on the eyeballs. Each part of a lid's edge gets the
   distance to the eyeball the reference has at rest, moved straight towards or away from the
   eyeball's centre, and the skin around it follows over a few rows of vertices. It is applied as
   a neutral edit, with the options of [step 4](#reshape-the-face-step-by-step): the joints and
   the lower LODs follow, the eyelashes, the eye edge and the eye shell follow the skin. The
   eyeballs stay where they are, even with **Eyes and Teeth Follow** on. The list is filled again.
5. **Click Clear** to take the colours off and put the face back to rest.

After you reopen the .blend file the list is still there, and the panel says it is from before the
file was opened: check again before you rely on it.

The check reads the DNA, which has your last **Apply Neutral**. Fit Lids changes the neutral only:
the blink and the other expressions keep their own shapes on top of it, so a blink that gapes
because the neutral does is fixed too, but one whose own shape gapes needs a
[sculpt](expression-poses.md) of the blink. The lips are checked, not fitted: move them in Edit
Mode, or sculpt the lip pose the list names. The colours stay out of
[Export to Unreal](export-to-unreal.md) and the DNA. **Ctrl+Z** takes Fit Lids back, like any edit.

## Transfer a painted texture to the head

**Transfer Texture**, under Fit Report, bakes the base colour of other meshes onto the head's
UVs: a head painted in another tool and conformed onto this one, say. The source meshes can have
any topology and any UVs.

1. **Select the painted mesh or meshes** in the 3D Viewport, in Object Mode. They need their
   material, with the shader that holds the paint connected to the Material Output: its base
   colour is what gets transferred, without lighting.
2. **Set the resolution** of the new texture, and the **Ray Distance**: how far from the head's
   surface, outside and inside, the source is looked for. A source about 1 cm from the head needs
   more than 10 mm.
3. **Click Transfer Texture.** Cycles bakes the source onto the head at its neutral (its Basis),
   whatever expression the face shows. Each point of the head takes the colour of the source
   surface nearest to it along its normal, outside or inside, dark paint included; where no source
   lies within the ray distance (a hole, a wider gap), the head keeps its own base colour. The
   status line gives what the rays hit, in % of the head's UV area and of the region.

   Each texel of the new texture sends two rays from the head, one out and one in, along the
   head's normal there, and takes the colour of the nearer surface they meet. So a second layer
   close behind the first (a strip over the lips, a lining under the lids) doesn't show through,
   and a piece smaller than one face of the head is found, down to about a texel. Where a farther
   layer folds back over the nearer one in a tight crease, or comes out through a thin lid, it is
   the nearest surface there, and its colour shows.

Only the face region takes the transferred colour, the same region as Fit Report's, with a border
that fades over **Feather** rings of vertices: a collar or a strand of hair on the source stays
out of the head's texture. **Region to Vertex Group** (next to Restore Base Colour) puts the
region into an `MFB Texture Region` vertex group to paint: while it exists, its weights say how
much of the transferred colour each part of the head takes. Delete the group to go back to the
face region.

The result is a new image, `<material>_transferred_basecolor`, saved in a `textures` folder next
to the .blend (packed into the .blend if it isn't saved yet). The head material shows it on every
LOD through a few nodes the transfer adds; the base colour texture (`Head_Basecolor`) and the
wrinkle maps stay as they were and are never overwritten. An expression's wrinkles show on the
transferred paint as they did on the original, and where the transfer kept the base colour the
head looks as before. A later transfer only changes the new texture; **Restore Base Colour**
removes the added nodes.

## Match the head and body textures at the neck

The head and the body have textures of their own, which meet at the neck. After Transfer Texture,
or any repaint of the head, their colours no longer match and a line shows there, in Blender and
in Unreal. **Neck Seam Match**, under Transfer Texture, takes the line away. The character needs
its body, assembled with its textures.

1. **Click Check.** The status line gives how far the head and the body differ along the seam,
   in levels of 255 (the largest and the average). Both meshes show it around the neck in an
   `MFB Neck Seam Difference` colour attribute: blue where they match, red at 16 levels or more
   (Solid shading, **Color > Attribute**).
2. **Choose what changes:** **Body** (the default: a painted head stays as it is), **Head**, or
   **Both**, which meet halfway.
3. **Set the Band**: how far from the seam the change fades out, measured across the mesh (3 cm by
   default).
4. **Click Match.** At the seam, the side that changes takes the other's colour; further away it
   takes less and less of the change, and from the band on, none. The texture's own detail (pores,
   paint) stays: each colour channel is made lighter or darker, not painted over. The colours are
   averaged over about 2 cm along the seam, so a detail right at the seam doesn't count.
5. **Restore** shows the original textures again, also after you saved and reopened the file.

Match goes together with Nails and Palms, Hand Detail and the Wrinkle Map Baker, in any order: a new
Match, or Restore, keeps what they painted and baked.

Match makes a copy of each texture that changes, `<texture>_neck_matched`, saved in a `textures`
folder next to the .blend (packed into the .blend if it isn't saved yet), and the material shows
it on every LOD. The original files are never changed. On the head, Match changes the texture its
Base Color shows: the one Transfer Texture made, if any, else the base colour texture and the
wrinkle colour maps blended over it, so an expression's wrinkles keep the new tone. Match always
starts from the original textures: click it again with another band or side to replace the last
match. Check's colours stay out of [Export to Unreal](export-to-unreal.md).

Only the base colour changes. The normal map stays as it is: its colours are directions in each
mesh's own UV layout, so the same colour on both sides of the seam isn't the same direction, and
changing its brightness would bend the normals. Roughness and specular maps stay too.

## Things to keep in mind

- Move vertices, but don't add or delete them: the DNA keeps a fixed vertex count for every mesh.
- If you reshaped with **Match Joints** off, run [Joints Matching](joints-matching.md) once
  afterwards.
- Each change goes into a working copy of the DNA of its own, next to your .blend file
  (`<name>_edit.dna`, then `<name>_edit_2.dna`…), which the live rig reads. <kbd>Ctrl</kbd>+<kbd>Z</kbd>
  gives back the DNA too. **Save MetaHuman DNA** (under *Bookmarks, Animation and Files*) writes
  it to a DNA file of your own, and [Export to Unreal](export-to-unreal.md) takes it to Unreal.

## If something doesn't work

- **"… has an edit not applied yet"** (Eyes and Mouth Fit). The head's Basis differs from its DNA:
  click **Apply Neutral** first. Check Eyes and Mouth still runs, on the DNA, and warns; Fit Lids
  doesn't run.
- **"Can't find …, the DNA to compare with"** (Eyes and Mouth Fit). The DNA file the character was
  assembled from was moved or deleted. Put it back, or pick another head DNA in **Reference**.
- **"… can't be compared with …: it has another head mesh"** (Eyes and Mouth Fit). The reference
  isn't a MetaHuman head with the same topology. Pick the head DNA the character came from.
- **Every lid shows a small gap or overlap**, though you didn't touch the lids. The distances are
  compared in mm: another head picked in **Reference**, or eyes made larger or smaller by a wrap,
  stand the lids off by other amounts. Look at the face in that pose before you click Fit Lids.
- **The buttons are greyed out** and the panel says *Load or pick an assembled head*. Pick the
  rig in the field at the top (step 1). Only a rig with a head works: the combined rig or the
  `_head_rig`.
- **"The neutral face has not changed".** You are still in Edit Mode (switch to Object Mode and
  click again), or you changed another shape key than **Basis**, or another mesh than
  `head_lod0_mesh`.
- **"… has N vertices, the head of … M"** (Neutral From Mesh). The mesh doesn't have the head's
  LOD 0 topology. Choose **Any Topology** and place its [landmarks](#from-a-head-of-any-topology).
- **"The faces of … suggest another vertex order than the head of …"** (Neutral From Mesh). The
  mesh has the right number of vertices, but its edges join other ones than the head's do, so
  its points would land on the wrong vertices. Vertices change order with **Mesh > Sort Elements**,
  after a Separate and Join, or in another app. Start again from a copy of the head, and only move
  its vertices, or choose **Any Topology**. Triangulated faces, deleted faces and a filled hole are fine; an area whose faces
  were rebuilt with other edges is refused too, because it can't be told from another order.
- **"The faces of … suggest another vertex order than its DNA mesh"**. The character's own head, or
  one of its lower LODs, was reordered in Blender. Assemble the head again; for a lower LOD, you
  can also turn off **Update Lower LODs**.
- **"Eyes and Teeth Follow can't find the lids and lips of the head …"**. The head's LOD 0 isn't
  the MetaHuman topology, or its UVs were changed, so the edges around the eyes and between the
  lips can't be found. Turn off **Eyes and Teeth Follow** and click **Apply Neutral** again: the
  eyes and teeth then stay where they are.
- **A warning names the lashes, the eye edge, the eye shell or another small part.** That part was
  duplicated under the rig, or has another vertex count or vertex order than its DNA mesh, so Apply
  Neutral left it where it was and applied the rest. Delete the copy, or assemble the head again
  for the part to follow the skin.
- **"… has no edges: its vertex order couldn't be checked"** (a warning). The mesh is only points,
  so nothing tells their order. The neutral was applied: check that the face looks right. To have
  the order checked, use a mesh that keeps the head's faces.
- **"… landmarks still to be placed"** (Any Topology). Click **Place Landmarks**: it starts at the
  first one missing.
- **"… times the size of the head"**, **"… away from the head"** or **"… is turned by …"** (Any
  Topology). Your head isn't over the character's: scale, move or turn the object. Its landmarks
  go with it.
- **"… left and right landmarks are swapped"** or **"… this landmark is far from where the others
  put it"** (Any Topology). Click **Place Landmarks**, go to the point named with the arrow keys
  and click its place again. Left is the character's left, on the right of the screen when it
  faces you.
- **"two landmarks are swapped"**, **"… in the wrong order"** or **"two edges cross"** (Any
  Topology). Two clicks are the wrong way round, or the upper edge of a lid or lip runs below the
  lower one. Place the points named again, then the others of the same edge if it still says so.
- **"… faces turned over"** (Any Topology). The skin folds over itself near the landmark named,
  most often because it is a few millimetres off. The neutral is applied all the same: correct the
  landmarks there and click **Neutral From Mesh** again. The message comes back as long as folds are
  left. <kbd>Ctrl+Z</kbd> takes the wrap back.
- **"…, the DNA from before the last wrap, is gone or has changed"** (Any Topology). That file was
  deleted, moved or replaced. The wrap is done all the same, but over the last one: the folds and
  stretches the last one left may stay, without a message.
- **"… is one of …'s own meshes"** (Any Topology). The mesh picked belongs to the character the wrap
  changes, or shares its mesh data. Pick another mesh.
- **"… has changed under its landmarks, or one is off its surface"** (Any Topology). The mesh was
  edited after you placed them, or a landmark set from a script or an empty is further from the
  surface than 2% of the face's height: place again the one named.
- **"Place Landmarks takes clicks in a 3D Viewport"**. It was run from a script, in background
  mode or outside a 3D Viewport: [set the landmarks from a script](#set-the-landmarks-from-a-script)
  instead.
- **"Select empties named after the landmarks …"**. Landmarks From Empties found no selected empty
  named after a key of [the table](#the-landmarks). Keys are lower case. The message names up to
  three of the selected empties it left out, those close to a key first, with that key, and up to
  three objects named after a key that aren't empties.
- **"… are both for the landmark …"**. Two selected empties are for one key (`nose_tip` and
  `nose_tip.001`): select one empty for each landmark.
- **"The eyes or the mouth no longer close fully"** (Any Topology). See step 5. Eyes wider open, or
  larger, than the original head's leave a gap even with exact landmarks.
- **"Closing not checked"** (Any Topology). The character's DNA lacks the controls that close the
  eyes or the mouth, so nothing is said about them: check them by eye.
- **"… doesn't have the MetaHuman head's LOD 0 topology"** (Any Topology). The character's DNA has
  a head of another topology or UV layout: its landmarks can't be found.
- **The lower lip opens around the wrong point after a wrap made with 1.1.0.** That version moved
  the lower lip's turn with the teeth, off the jaw's hinge. Click **Neutral From Mesh** again, or
  **Apply Neutral** after your next edit, with **Match Joints** on: the turn goes back on the hinge.
  This needs the DNA file the character was assembled from, at the same place, to know which joints
  share a pivot.
- **The expression list is empty.** Click the refresh button next to the rig picker.
- **"Pick a reference mesh…"**, **"… is the head itself"** or **"… has no faces"** (Fit
  Report). Pick another mesh than `head_lod0_mesh`, one with faces.
- **"… isn't in the view layer"** or **"… isn't evaluated in the view layer"** (Fit Report). The
  reference's or the head's collection is excluded (its checkbox in the Outliner is off), or the
  object is disabled in viewports (its monitor icon). Turn it back on, so the mesh is measured
  where it is and as it shows, modifiers included.
- **"… is in Edit Mode"** (Fit Report, Region to Vertex Group). Switch the head to Object Mode:
  Blender stores Edit Mode changes only when you leave it.
- **"… has 2 LOD 0 head meshes"**. A copy of the head is still parented to the rig: delete it, or
  unparent it (an unparented copy can be the reference).
- **The head shows no colours after Fit Report.** Set the viewport's Solid shading to **Color >
  Attribute**, or check that **Colour the Head** is on.
- **The Fit Report numbers are large where the reference has no surface** (inside the mouth,
  behind the eyelids): those vertices measure to whatever lies nearest. Leave them out by painting
  your own region.
- **"Select the source mesh(es)…"** (Transfer Texture). Select the painted meshes, not the
  character's own: the head and the meshes parented to its rig are left out.
- **"… has no material…"** (Transfer Texture). Give the source its painted material.
- **"… Base Color comes from …"** or **"… surface isn't a Principled BSDF"** (Transfer Texture).
  The head material isn't the one the assembler made: its Base Color must come from a texture,
  through the wrinkle blend and the cavity and AO multiplies if any, or from nothing.
- **"… surface is Mix Shader…, not one shader with a base colour"** (Transfer Texture). Connect
  the shader that holds the paint to the source's Material Output.
- **"… reads mapped coordinates"** (Transfer Texture). The head's base colour texture has a UV Map
  or Mapping node on its Vector input: the transfer bakes onto the head's UVs as they are. Remove
  that node, or bake the texture into those UVs first.
- **"The nodes Transfer Texture added … were changed"**. One of them was deleted: click **Restore
  Base Colour**, then transfer again. Renaming them is fine.
- **"… is a copy of a node Transfer Texture added or relinked"**. A duplicated node carries the
  transfer's mark too: delete the copy, then transfer again (or Restore).
- **"… no longer comes from the nodes Transfer Texture added … as they were wired"**. A link to
  or between the transfer's nodes was changed by hand: put it back, or click **Restore Base
  Colour** and transfer again.
- **"… the link into … is muted"**. A muted link on the way to the head's Base Color would be
  replaced by the transfer and couldn't be given back: unmute or remove it first.
- **"… is sheared"**. The source is turned under a parent scaled unevenly: apply its transform
  (Object > Apply > All Transforms), then transfer again.
- **Wrong colours inside the mouth or the nostrils, at the eyelid rims or between the lips**
  after Transfer Texture. There another part of the face lies within the ray distance, and its
  paint can be as near as the right one. Lower the Ray Distance, or paint those parts out of the
  `MFB Texture Region` group.
- **The transferred texture is gone after moving the .blend.** It is saved in `textures/` next to
  the .blend, with a relative path: move that folder with it.
- **"… has no body"** (Neck Seam Match). The character was assembled without a body: there is no
  seam to match.
- **"… has no base colour texture"** (Neck Seam Match). Assemble the character with its textures
  folder: Match changes textures, not a flat colour.
- **"Can't find the neck seam: …"** (Neck Seam Match). The DNA files the character was assembled
  from are needed to find the seam, at the same place; or the head or body mesh no longer has the
  vertex count of its file.
- **"… is a UDIM tile set"** (Neck Seam Match). Match reads one image per material.
- **"… showed before Neck Seam Match … is gone"**. The original image isn't in the file any more, and
  its file isn't where it was, nor beside the material's other textures. Put the file back, or pick
  the original in the image node by hand.
- **"… is Unreal Look's preview material"**. Click **Simple** in [Unreal Look](unreal-look.md) first:
  its material goes when you turn it off, and the match or the transfer would go with it.
- **A faint line is left after Match.** The tone matches at the seam, but the detail can still
  differ (pores, a painted pattern). Try a wider Band, or **Both**. A line in the shading, not the
  colour, comes from the normal maps, which Match doesn't change.
- **The face board stopped moving the face.** Click **Face Board** in the Face Rig panel.
- **The neck changed back near the body.** That is **Neck** on **Keep Seam**: the seam stays on the body.
  To move the neckline itself, see [Reshape the neckline](#reshape-the-neckline).
- **"The neck seam is up to … cm off the body".** You applied with **Neck** on **Free**, and the head
  no longer meets the body at the neck. Click **Apply Neutral** again (no need to sculpt anything)
  with **Neck** on **Keep Seam** to put the head's neck back, or on **Body Follows** to bring the body
  to it.
- **A line shows at the neck after an edit made with 1.0.9.** That version kept the head's neck
  edge in place but turned its normals. Click **Apply Neutral** again, with **Neck** on **Keep Seam**
  and nothing to sculpt: they go back to the body's. This needs the DNA files the character was
  assembled from, at the same place, to know which normals the head and the body shared: if they
  moved, put them back first.
- **"Can't keep the neck seam: …".** The seam can't be found: a head or body mesh no longer has
  the vertex count of the DNA file the character was assembled from, that file is gone and the
  seam has moved since, or the body mesh covers the neck itself (a body DNA that includes the
  head). Set **Neck** to **Free** to apply anyway; a warning then says the seam wasn't checked.
- **"The body can't follow the neck: …".** Nothing was changed. The message gives the reason: the
  seam can't be found (see above), the rig has no body, the body has no live rig, so no working DNA to
  change (assemble the character again), **Update Lower LODs** is off, a head or body mesh no longer
  has its DNA's faces and vertex order, the body mesh is in Edit Mode, or the body plays a baked
  animation.
- **"body_lod…_mesh didn't follow the neck".** The other levels of detail did. This one has no LOD of
  the head to meet, and no open edge at the neck to move: it keeps its old neckline.
