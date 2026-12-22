# Ring Fit

*Part of the [MetaHuman for Blender guide](HOW_TO_USE.md). Back: [Character Assembler](character-assembler.md).*

**Ring Fit** puts a ring, or several, on a character's finger: sized to the finger there, set
between the knuckles, and weighted fully to that finger segment's joint. The ring turns with the
finger and never bends or stretches. [Bind to Body](character-assembler.md#dress-the-character-bind-to-body)
would give a ring the weights of the skin around it, so it would bend with the knuckle.

**Open it:** in the 3D Viewport press <kbd>N</kbd>, open the **MetaHuman** tab, expand **Character
Assembler** and then **Ring Fit**. Work in **Object Mode**, on a character assembled with its body.

## Fit a ring, step by step

1. **Make or import the ring** anywhere in the scene, at any size. It can have a stone or a
   signet's face. It needs a hole: a loop around an opening.
2. **Select the ring**, then the character's rig, in **Object Mode**. Select several rings to put
   them side by side on one finger.
3. **Click Fit Ring** and choose the options:
   - **Rig**: the character's armature.
   - **Hand**: **Left** or **Right**, the character's own.
   - **Finger**: **Thumb**, **Index**, **Middle**, **Ring** or **Pinky**.
   - **Segment**: **Base**, **Middle** or **Tip**. The dialog shows the joint the ring is weighted
     to, such as `ring_01_l` for the base of the left ring finger. The thumb has a **Base**
     (`thumb_02`) and a **Tip** (`thumb_03`), no middle segment.
   - **Slide**: where along the segment the ring sits, from **0** nearest the hand to **1** at the
     far knuckle. On the base segment, 0 is where the finger leaves the palm.
   - **Gap (mm)**: the room between the finger and the ring's inside, all round (0.3 mm by default).
   - **Turn**: turns the ring around the finger. At 0, its top faces the back of the hand. Its top is
     its farthest point from the hole: the stone, or a signet's face.
   - **Spacing (mm)**, with several rings: the room between them (0.5 mm by default).
4. **Click OK.** The status bar says which joint the ring is on and how wide its inside is.
5. **Pose the hand** to check that the ring follows.

The ring is moved, turned and scaled evenly to fit, as an object: its mesh doesn't change. It is
parented to the rig with an **Armature** modifier, as Bind to Body does, and all its vertices go in
one vertex group, the joint's, at full weight. Its other vertex groups named after a joint are
replaced; any others stay.

Several rings go side by side in the order of their names, the first nearest the hand. A ring that
reaches over the next knuckle gets a warning: it can cut into the finger when the finger bends. A
ring whose middle is past that knuckle is weighted to the next joint, the one nearer its middle.

## Refit after the fingers change

After **Body Shape** changes the fingers, the rings no longer fit them.

1. **Select the rings**, or the character's rig for all its rings.
2. **Click Refit.** Each ring is sized again with the options it was fitted with. Rings fitted
   together are refitted together.

The panel names the joint the active ring is on. To change a ring's options, select it and click
**Fit Ring** again: the dialog starts from its options.

## How the finger is measured

The finger is measured on the character's LOD 0 body at rest: its rest shape and its rest pose,
which no helper joint has moved. Rays go out across the finger from the line between its joints, in
slices over the ring's width. The first skin each ray meets is the finger's own, even where the next
finger lies close to it. The smallest circle around those points is the finger there: the ring is
centred on that circle's middle (the joints don't run through the middle of the finger), and its
inside is that circle plus the gap.

## In Unreal

**Export to Unreal** writes the rings with the character, as it does the clothes bound with Bind to
Body: each ring is skinned to its finger joint. In Unreal, the ring follows the finger in any
animation played on the body. Body animation made in Blender doesn't reach Unreal yet: export the
rings for the character's look, and animate the body in Unreal.

## If something doesn't work

- **Fit Ring is greyed out.** Switch to Object Mode, assemble the character with its body, and
  select the ring. The character's own meshes can't be fitted.
- **"… has no hole to go on a finger".** Ring Fit looks for an opening through the mesh. A solid
  shape, or a ring whose hole is closed by a face or a vertex in the middle, has none: remove what
  fills the hole.
- **"The thumb has a base and a tip segment, no middle one".** Pick **Base** or **Tip** for the
  thumb.
- **"… too wide for the fingertip …".** The rings don't fit between the last knuckle and the
  fingertip. Pick fewer or narrower rings, or another segment.
- **"the skin isn't closed around the finger there".** The finger couldn't be measured at that
  place. Slide the ring nearer the hand.
- **"… has no … joint: Ring Fit needs a MetaHuman body's hand".** The rig's body isn't a MetaHuman
  body, or its finger joints were renamed.
- **A ring is refused before anything changes.** Nothing is changed until every selected ring can
  be fitted. The reasons are those of Bind to Body (*shares its mesh with …*, *has a Mirror
  modifier*, *is moved by object constraints* and so on): fix what the status bar names, then fit
  again.
- **The ring sits the wrong way round.** Its top is its farthest point from the hole. Change
  **Turn**, or move the stone so that it sticks out most.
- **The ring cuts into the skin when the finger bends.** Slide it away from the knuckle, make it
  narrower, or raise the **Gap**. For a wide band across a knuckle, run
  [Push Out](character-assembler.md#move-the-garment-back-above-the-skin-push-out) on the ring with a
  **Frame Range** over the bend: it moves the ring's vertices that go under the skin out, so the ring
  changes shape a little. Run it again after each Refit, which puts the ring back to its own shape.
- **The ring no longer fits after Body Shape.** Click **Refit**.
