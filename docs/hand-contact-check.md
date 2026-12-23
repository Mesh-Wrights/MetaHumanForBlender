# Hand Contact Check

*Part of the [MetaHuman for Blender guide](HOW_TO_USE.md). Back: [Character Assembler](character-assembler.md).*

**Hand Contact Check** finds where the character's fingers go into its face, its body, its other
hand or a prop, at one frame or over a range of frames. It lists each contact: the finger, what it
goes into, how deep in mm, and at which frame. A finger sunk into a cheek is clear in a close-up and
hard to see while you animate.

It only reports. To fix a contact, change the animation.

**Open it:** in the 3D Viewport press <kbd>N</kbd>, open the **MetaHuman** tab, expand **Character
Assembler**, then **Bind to Body**, then **Hand Contact Check**. Work in **Object Mode**.

## Check the hands, step by step

1. **Select the character** (its armature, or its body), and any props the hands hold or touch: a
   cup, a phone, a chair. Make the armature or the body the active object.
2. **Click Hand Contact Check** and choose the options:
   - **Rig**: the character's armature (the active one, or the only one in the scene).
   - **Against**: what the hands are checked against.
     - **Face**: the head mesh (the face, the scalp, the ears and the neck).
     - **Body**: the body, without the forearm each hand belongs to.
     - **Other Hand**: each hand against the other.
     - **Props**: each selected mesh that isn't the character's. A sculpt copy a tool made (Hand
       Detail's, a clothing corrective's) isn't a prop.
   - **Frame Range**: check each frame from **Start** to **End**, every **Step** frames, as the
     animation poses it. It starts on the frame range of the rig's action, or of the scene. Off: the
     current frame only, as it shows, changes you haven't keyed included.
   - **Min Depth (mm)**: a contact counts from this depth (0.5 mm). Less is a finger resting on the
     skin.
3. **Click OK.** The status bar says how many contacts there are and the deepest one. Each contact
   is listed in the **Info** editor and in the panel, the deepest first: for example *Left index in
   the face: 4.2 mm at frame 37 (frames 30-41)*.
4. **Click a contact in the panel.** Blender goes to its deepest frame and colours its vertices on
   the body: yellow just under the surface, red at 5 mm and deeper, blue-grey elsewhere. Show the
   colours with **Viewport Shading → Color → Attribute**.

The panel shows the 20 deepest contacts. The **X** next to the report removes it, and the colours.

## What a contact is

One part of one hand in one thing over frames in a row. The parts are the **thumb**, **index**,
**middle**, **ring** and **pinky** fingers and the **palm**. A finger in the face from frame 30 to
41 is one contact, shown at its deepest frame. If it comes out and goes in again later, that is a
second contact.

The hands are found on the character's LOD 0 body by its skin weights: a vertex belongs to the hand
and finger joint that moves it most. Each vertex of a hand is measured to the nearest point of what
it is checked against, as the scene shows it at that frame (pose, shape keys, modifiers). It is in
when it lies on the inner side of that surface, deeper than **Min Depth**.

- **A hand and its own arm.** A hand always touches its own wrist. Each hand is checked against the
  body without its own forearm, from the elbow down. The upper arm and the shoulder are still
  checked.
- **The two hands.** Each hand is checked against the other. When they clasp, you get both: the left
  fingers in the right hand, and the right fingers in the left.
- **The fingers of one hand** are not checked against each other.
- **Open edges.** Where a surface has an open edge (a prop that is a single plane, a hole in a
  mesh), a vertex nearest that edge could be on either side. It isn't counted as a contact; the
  status bar says how many there were.

The check gives back the frame, the animated values and the skin's visibility, as the
[Penetration Report](character-assembler.md#check-where-the-skin-shows-through-penetration-report)
does.

## The colours

A click on a contact adds a colour attribute to the body, **MFB Hand Contact**, and makes it the
active one. It is a diagnostic:

- the next click replaces it, and the next check removes it;
- **Export to Unreal** leaves it out.

Don't paint in it: add a colour attribute of your own under another name.

## In Unreal

The check runs in Blender only, and it changes nothing. The contacts you fix in the body's keys go to
Unreal with **Export to Unreal**'s **Body Animation**.

## If something doesn't work

- **"Pick the character's rig".** Make the character's armature, or its body, the active object, or
  set **Rig** in the dialog.
- **"... has no lowerarm_l and hand_l ... joints".** The rig isn't a MetaHuman body rig: the hands
  are found from its arm and hand joints.
- **"... has no vertices weighted to the hand joints".** The body has lost its skin weights.
  Assemble the character again.
- **"... modifiers change its vertices".** Turn off, in the viewport, the body's modifiers that
  aren't deformers (Subdivision, Geometry Nodes...): the hands are found by the body's vertex numbers.
- **"no prop is selected".** Select the props together with the character.
- **"... has no head mesh: the face isn't checked".** The character was assembled without its head.
- **"The body has changed since the check".** A click needs the body as it was when checked. Run the
  check again.
- **A hand in the hip at every frame.** Raise **Min Depth** to leave out a hand resting on the body,
  or lower it to see the lightest touches.
