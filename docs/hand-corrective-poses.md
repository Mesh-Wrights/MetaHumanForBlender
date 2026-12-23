# Hand Corrective Poses

*Part of the [MetaHuman for Blender guide](HOW_TO_USE.md). A panel inside the [Pose Editor](pose-editor.md).*

The MetaHuman body fixes the skin of each finger joint when it curls or pushes back, and of the
wrist when it bends up or down. It has nothing for a **spread hand**, a **thumb across the palm** or a
**wrist bent sideways**: there the skin pinches or thins. Hand Corrective Poses adds those poses,
and fits the hand's helper joints to a shape you sculpt, so you don't move each one by hand.

The hand's correctives are joints only: the body has no blend shapes. Each pose moves small
helper joints (`index_01_side_inn_l`, `index_01_palm_l`, `wrist_inner_l`…) that pull the skin.

**Open it:** open the [Pose Editor](pose-editor.md), set the rig to **Body**, click **Unpack
RigLogic**, and expand **Hand Corrective Poses** at the bottom of the Pose Editor.
Save your .blend file first: your edits go into a working copy of the body's DNA next to it.

## Add the poses

1. **Click Add Hand Poses.** A small window opens.
2. **Tick the poses** you want: **Finger Spread**, **Thumb Across**, **Wrist Side-Bend**, and the
   hands: **Left**, **Right**.
3. **Set the angles**, or keep them (see the table below). Click **OK.**

The poses go on the body's own solvers (the index finger's spread on `index_l_01_UERBFSolver`, next
to its curl), with nothing driven yet: they change nothing until you fit them. The log says what it
added. A pose that is already there is not added again.

| Pose | Names (left hand) | Turns | By default |
|---|---|---|---|
| Finger Spread | `index_l_01_spread_020`, `ring_l_01_spread_020`, `pinky_l_01_spread_020` | the finger's first joint, away from the middle finger | 20° |
| Thumb Across | `thumb_l_01_across_045` | the thumb's first joint, toward the little finger | 45° |
| Wrist Side-Bend | `hand_l_side_thumb_20`, `hand_l_side_pinky_30` | the hand, toward the thumb, and toward the little finger | 20° and 30° |

The right hand's poses have `_r` for `_l`. The middle finger has no spread pose: the hand spreads
around it.

## Fit a pose to a sculpt

1. **Pick the pose** in **RBF Poses**, for example `index_l_01_spread_020`, and **click Edit
   Selected.** The hand goes into the pose and the body rig holds still.
2. **Click Sculpt Hand.** It makes `SCULPT_<pose>`, a copy of the body as it is now, and hides the
   body.
3. **Sculpt the hand** on the copy as it should look in this pose: select it, switch to
   **Sculpt Mode** and shape the skin. Don't add or delete vertices. Then **go back to Object
   Mode.**
4. **Choose what may move:** **Location**, **Rotation** and **Scale** of the helper joints, and how
   far: **Most a Joint Moves** (cm), **Most a Joint Turns** (degrees), **Most a Joint Scales**.
   **Stiffness** keeps the joints calmer: 0 follows the sculpt as closely as the joints can.
   **Driven Joints Only** fits only the joints listed under **RBF Driven Joints**; off, it uses
   every helper joint the sculpted skin follows.
5. **Click Fit Helper Joints.** It finds the helper joint moves that bring the skin closest to your
   sculpt, given how much each vertex follows each joint, and stores them as the pose's driven
   joints. The status line says how far the skin still is from the sculpt. The sculpt is hidden and
   the body shown again.
6. **Click Finish Editing** in the Pose Editor, then turn the finger or the hand into the pose to
   see the correction at work.

Not happy with it? Edit the pose again, show `SCULPT_<pose>` (it is kept), sculpt more and fit
again. You can also move single joints by hand and click **Update**, as with any pose.

A sculpt the joints can't make (a crease, a lone vertex pulled far) is matched as well as they
can: the skin around it, which you didn't sculpt, holds the joints back, and the limits stop a joint
from flying off to fix a few vertices. The log names the joints a limit held back.

## The other hand

Pick a fitted pose and **click Mirror to Other Hand.** It copies the pose to the other hand: the
driver's rotation and every driven joint, mirrored through the joints' rest frames. It replaces the
other hand's pose if it is there.

Use this button for hand poses, not the Pose Editor's **Mirror**: the body's right joints aren't
its left ones mirrored across a single axis, so **Mirror** with its axis settings gives the wrong
moves on the hand.

## In Unreal

The poses go into the body's DNA, like every Pose Editor edit: **Export to Unreal** writes them in
`<name>_body.dna`. In Unreal, the body's RigLogic runs them when the hand is posed there.

- **They work with any hand animation in Unreal,** made there or sent with **Export to Unreal**'s
  **Body Animation**.
- **MetaHuman Creator can't take them back.** **Validate for MetaHuman Creator** warns of added
  poses and solvers: Creator builds its own correctives, so a DNA with new poses is for Unreal,
  not for Creator.

## If something doesn't work

- **Every button is greyed out, or the panel says "Pick Body and click Unpack RigLogic above".**
  Set the Pose Editor's rig to **Body** and unpack it.
- **"Pick the pose and click Edit Selected first".** Sculpt Hand and Fit work on the pose being
  edited: pick it and click **Edit Selected.**
- **"No sculpt mesh for …: click Sculpt Hand first".** The sculpt was made in another pose, or
  deleted: edit the right pose and click **Sculpt Hand.**
- **"… is the body as it is: sculpt the hand on it first".** The sculpt hasn't changed, or you are
  still in Sculpt Mode: go back to Object Mode.
- **"Go back to Object Mode first".** Blender keeps sculpting to itself until you leave Sculpt Mode.
- **"… shows … points and has …: turn off …".** A modifier such as a Subdivision adds or removes points:
  turn it off in the viewport, sculpt and fit, then turn it on again.
- **"No helper joint follows the skin the sculpt moved".** You sculpted skin no helper joint moves
  (the back of the hand, say), or **Driven Joints Only** is on with no driven joints: untick it.
- **The skin is still far from the sculpt.** A limit held joints back (the log says which): raise
  **Most a Joint Moves**, **Turns** or **Scales**, or lower **Stiffness**. Some shapes the joints
  can't make at all.
- **"No pose to add: … already there".** Those poses were added before. Delete one in **RBF Poses**
  to add it again, or pick another angle.
- **"… has no left/right marker to mirror".** Mirror to Other Hand needs `_l` or `_r` in the pose
  and solver names.
