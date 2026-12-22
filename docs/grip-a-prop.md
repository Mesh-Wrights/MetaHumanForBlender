# Grip a Prop

*Part of the [MetaHuman for Blender guide](HOW_TO_USE.md), Body Shape. Previous: [Body Shape](body-shape.md). Next: [Pose Editor](pose-editor.md).*

Grip a Prop closes a hand around an object: a cup, a sword's grip, a phone, a railing. Each finger
curls until its skin touches the object, then stops there, so no finger sinks into it or floats above
it. The thumb closes last. **Release** opens the hand again.

**Open it:** in the 3D Viewport press <kbd>N</kbd>, open the **MetaHuman** tab, expand **Body Shape**,
then **Grip a Prop** inside it.

## Grip, step by step

1. **Place the hand on the prop.** Pose the arm and the hand so the palm is roughly where it holds the
   prop, with the fingers open around it. The prop can be any mesh (with its modifiers).
2. **Select the prop and the character.** Click the prop, then <kbd>Shift</kbd>-click the character's
   armature or its body. The panel shows which prop is in which character's hand. If several meshes are
   selected, the active one is the prop.
3. **Choose how to grip:**
   - **Hand:** **Nearest** (the hand nearer to the prop), **Left** or **Right**.
   - **The fingers to close:** **Thumb**, **Index**, **Middle**, **Ring**, **Pinky**. Leave one off to
     keep it as it is, a pointing index for example.
   - **Gap:** how far the skin stops from the prop's surface, in millimetres (0.5 by default). 0
     touches exactly.
   - **Parent Prop to Hand:** the prop becomes a child of the hand bone, where it is, so it moves with
     the hand.
   - **Key:** keys the finger joints at the current frame, so the grip plays in your animation. With
     **Parent Prop to Hand** on, the hand holds the prop from this frame on, and the prop stays where
     it was before it (see [Pick up a prop and put it down](#pick-up-a-prop-and-put-it-down)).
4. **Click Grip.** The status line says which fingers touch, at how many millimetres, and which closed
   all the way without touching. It takes a second or two.
5. **Check it** from a few angles. To change it, move the hand or the prop and click **Grip** again:
   the hand opens to the pose it had before the first grip, then closes again.

**Release** opens the hand to the pose it had before **Grip**, and gives the prop the parent it had
(it stays where it is). With **Key** on, it keys that pose at the current frame: grip at one frame,
release at a later one. With **Hand** on **Nearest**, it opens every hand that grips.
<kbd>Ctrl</kbd>+<kbd>Z</kbd> undoes Grip and Release.

## Pick up a prop and put it down

1. Turn on **Parent Prop to Hand** and **Key**.
2. Go to the frame where the hand takes the prop, and click **Grip**.
3. Go to the frame where the hand lets go, and click **Release**. The prop stays there from then on.

Before the first frame the prop is where you put it, between the two it moves with the hand, and after
the second it stays where the hand left it. The hand can take it again later, and the other hand can
take it over: grip it with that hand at a later frame. The prop keeps its own parent: a **Child Of**
constraint named **MFB Grip**, with a keyed influence, holds it, and its place is keyed when it is taken
and let go. Keep the constraint for as long as the animation needs it.

## How the fingers close

- Each finger's three joints close together, toward the palm. When part of the finger touches the
  prop, the joint before it and the ones before that stop, and the joints after it keep closing, until
  they touch too. A finger round a cup touches with its base first, then its middle, then its tip, as
  a real grip does.
- A joint stops at how far a finger bends: 90° at the base, 100° in the middle and 80° at the tip for
  the fingers, less for the thumb. A finger that reaches it without touching stays there.
- Each finger bends the way it is already bent at rest, read from the character's own skeleton.
- A finger that starts closer to the prop than the **Gap**, or in it, first opens (up to 20° past
  straight at its base) until it is out, then closes. A finger too deep in the prop to open out of it
  stays as it was, and a warning names it.
- Only the finger's own skin is measured, the character's most detailed body mesh (`body_lod0_mesh`)
  as Blender shows it. Once the fingers are set, the body rig moves the helper joints of the knuckles,
  which bulge the skin a little. The finger is then measured again, and opened back to the **Gap**
  where the bulge took it past.
- Props with holes (a mug's handle) and thin edges (a blade) work: no finger goes through a surface,
  however thin. An edge thinner than the spacing of the finger's vertices (2 to 3 mm apart) can still sink
  in between two of them.

## Things to keep in mind

- **One frame at a time.** Grip sets the pose at the current frame. For a grip that lasts, turn
  **Key** on, grip at the first frame, then grip again at later frames if the hand or the prop moves.
- **Fingers don't feel each other.** A finger closing all the way can go through another finger or the
  palm. Leave the fingers that have nothing to hold off.
- **The thumb curls the way it is bent.** It doesn't turn across the palm to oppose the fingers: pose
  `thumb_01` across the palm first for a grip that needs it, then **Grip** with the thumb on.
- **One prop per hand.** Gripping another prop with the same hand releases the first: it gets its
  parent back and stays where it is.
- **With Finger Controls on,** the grip turns the finger joints and leaves the sliders as they are: what
  the sliders add is counted, so the fingers still stop at the **Gap**.
- **In Unreal:** a keyed grip goes with [Export to Unreal](export-to-unreal.md)'s **Body Animation**.
  The prop isn't part of it: attach it to the hand in Unreal.

## If something doesn't work

- **"Select the character … and the prop".** Select the character's armature (or its body) together
  with the prop. With one character in the scene, selecting the prop is enough.
- **"Select one prop (a mesh) with the character".** No mesh other than the character's own is
  selected, or several are: make the prop the active object.
- **"The … is in … too deep to open out of, and stayed as before".** The palm or the base of that
  finger is in the prop. Move the hand out of it a little and grip again.
- **"… has no grip to release".** That hand (or, with **Hand** on **Nearest**, the character) wasn't
  gripping: nothing to open.
- **"Still past the gap, opened as far as they may".** The hand was placed in the prop. Move it out a
  little and grip again.
- **"… are keyed …: the grip lasts until the frame changes".** Those finger joints have keys, which
  set them again at the next frame change. Turn **Key** on and grip again.
- **"… plays its Hand Range of Motion…"**, **"… also plays elsewhere…"** or **"… plays an action from a
  linked file…".** **Key** would write in an animation that is deleted later, or that others play. Click
  **Remove** in [Hand Range of Motion](hand-range-of-motion.md), or give the character (or the prop) an
  action of its own.
- **"… also moves by its parent…"** (a warning). The prop's own parent, or its own later keys, are
  animated: that adds to the hand's move while the hand holds it. Clear the parent first, or grip
  with **Key** off.
- **"… closed all the way without touching".** The prop is out of that finger's reach: place the hand
  closer to it.
- **"… shows no faces: nothing to grip".** The prop has no faces (only vertices or edges), or its
  modifiers remove them.
- **"… isn't in the view layer…"** or **"… isn't evaluated in the view layer…".** The prop, the
  character or its body is in a collection excluded from the view layer, or disabled in viewports.
  Include its collection (its checkbox in the Outliner), or turn off **Disable in Viewports** (its
  monitor icon).
- **"… holds no LOD 0 body mesh"** or **"The character's skin can't be found…".** Grip needs the
  most detailed body mesh: assemble the character with LOD 0.
- **"… isn't skinned to … by its Armature modifier alone…".** The body mesh has a modifier that adds
  or removes vertices: turn it off in the viewport.
- **"… Preserve Volume on…".** Turn off **Preserve Volume** on the body's Armature modifier.
- **"… hand can't grip: the joints of a MetaHuman hand are missing…".** The character's skeleton
  hasn't the finger joints of a MetaHuman (`index_01_l` and so on).
- **"Finish editing the pose of … in the Pose Editor first".** Click **Finish Editing** there.
- **"Go back to Object Mode or Pose Mode first".** Leave Edit Mode.
- **"… Playing baked animation".** Un-bake the character in the [Face Rig](face-rig.md) panel.
