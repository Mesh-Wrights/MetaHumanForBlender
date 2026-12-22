# Body Motion Retarget

*Part of the [MetaHuman for Blender guide](HOW_TO_USE.md). Previous: [Body Shape](body-shape.md). Next: [Hand Poses](hand-poses.md).*

Body Motion Retarget plays a ready-made body animation on your character: a Mixamo clip, a BVH file,
or a mocap suit's export. It copies the motion of the clip's armature onto the MetaHuman body,
whatever its bone names, rest pose and size.

**Open it:** in the 3D Viewport press <kbd>N</kbd>, open the **MetaHuman** tab and expand
**Retarget**, or use the **MetaHuman** menu in the top bar → **Retarget**.

The animation is keyed on the character's joints: play it and render it in Blender, or send it to Unreal
with **Export to Unreal**'s **Body Animation**.

## Retarget a clip, step by step

1. **Import the clip** with Blender's own importer: **File → Import → Motion Capture (.bvh)**, or
   **File → Import → FBX (.fbx)**. For a BVH file in centimetres (most are), set **Scale** to 0.01.
   The clip comes in as an armature with its animation.
2. **Pick the clip's armature** in **Source**, and the character in **Target**. With one character
   in the scene, or one selected, you can leave Target empty. It needs its body, assembled with
   **Body Rig** on.
3. **Check the bone map.** Picking the Source picks the preset that fits its bone names best:
   **Mixamo**, **BVH (CMU)**, **Rokoko** or **Unreal Mannequin**. Each row pairs a body joint with
   a clip bone. Joints without a bone have a dot: tick **Unmapped Only** to list just those, and
   pick a bone from the clip's for any you want. The line under the list names the clip's bones
   that no joint uses.
4. **Click Match Rest Pose** (optional). The character takes the clip's rest pose: a T-pose clip
   raises the MetaHuman's arms from its A-pose. Each arm, leg and finger should point the way the
   clip's do in its rest pose. If one points elsewhere, its row has the wrong bone.
5. **Click Retarget.** The body gets a key on every frame of the clip, on the same frame numbers.
   The status line says how many joints got keys and how much longer the character's legs are than
   the clip's. Warnings, if any, are in Blender's status bar and the Info editor.
6. **Play it.** The twist and corrective joints of the shoulders, elbows, knees and so on follow
   through the live body rig, as for any pose. Set the scene's **Start** and **End** to the clip's
   frames (shown under Source) to see all of it.

<kbd>Ctrl</kbd>+<kbd>Z</kbd> takes the keys back.

## Options

- **Fingers and Toes** (on): key the fingers and toes too. Turn it off for a clip whose fingers you
  don't want, or to animate the hands yourself: they keep the pose they have.
- **Scale Root Motion** (on): the hips move as far as the clip's, times the character's leg length
  over the clip's. Longer legs take longer steps, so the feet don't slide.
- **Keep Feet on Ground** (on): on each frame, the hips are set at the height that puts the lowest
  foot as high above the floor as the clip's (scaled). The feet don't sink into the floor or float
  above it, whatever the legs' length.

## Bone maps

- **Presets:** **Mixamo** (FBX, with or without the `mixamorig:` prefix), **BVH (CMU)** (the CMU
  motion capture library, and BVH files with Biovision names such as `LeftCollar` and
  `LeftElbow`), **Rokoko** (Rokoko Studio's Newton skeleton) and **Unreal Mannequin** (UE5 Manny
  and Quinn, UE4, and other MetaHumans). Picking one fills the map again. The **↻** button does the
  same for the preset shown.
- **Your own map:** edit the rows, then **Save Bone Map** (the disk button) writes them to a JSON
  file. **Load Bone Map** (the folder button) reads one back, as a **Custom** map. Share the file
  with anyone who uses the same clips.
- A map file pairs body joints with clip bones. Names match without their prefix (`mixamorig:`),
  case or punctuation. A joint can list several names: the first one the clip has wins.

```json
{
  "name": "My suit",
  "bones": {
    "pelvis": "Hips",
    "spine_01": ["Spine", "LowerBack"],
    "upperarm_l": "LeftArm"
  }
}
```

## How it works

- **Only the body's main joints get keys:** the pelvis, the spine, the neck and head, the
  clavicles, arms, hands, fingers, legs, feet and toes. The twist and corrective joints follow
  them through the body rig. The root joint, the face and the face board aren't touched.
- **Each joint turns as its clip bone turns, from the rest pose.** First the clip is turned about the
  vertical to face the way the character faces. Then each mapped joint is lined up with the
  direction of its clip bone at rest. From there, each frame turns it as the clip turns its bone. So the two skeletons'
  bone axes and rest poses (T-pose or A-pose) don't have to agree.
- **A joint between two mapped joints keeps its rest bend.** Mixamo has three spine bones and the
  MetaHuman five: `spine_02` and `spine_04` follow the joints around them.
- **The keys go into the character's own action** (a new one if it has none), on the clip's frames.
  Keys of the same joints on those frames are replaced. Every other key stays: your face board,
  raw attributes and keys outside the clip.

## Limits of this version

- **Not over Body Animation Controls or Hand Range of Motion.** Both play over keys on the joints: bake
  and remove the controls, or remove the hand animation, first.
- **The clip is read from its action.** Constraints, drivers and NLA strips on the clip's armature
  aren't read.
- **No foot locking.** The feet keep their height above the floor, and steps scale with the legs.
  A planted foot can still slide a little when the two skeletons' proportions differ a lot.
- **Fingers need matching names.** Clips without fingers, or with fewer, leave those rows empty:
  the fingers keep their pose. Map any others by hand.
- **The Rokoko preset** follows Rokoko's documented Newton skeleton names. Check the rows of an
  export from another version.

## If something doesn't work

- **The panel says "Pick a character assembled with a body".** There are several characters and
  none is picked, or the character was assembled without its body DNA or with **Body Rig** off.
- **The buttons are greyed out.** Pick the clip's armature in **Source**.
- **"… has no animation: import the clip with its animation, or give it an action".** The clip's
  armature has no action. Import the file again, or pick the armature that has the animation.
- **"pelvis has no bone in the map: map it to the clip's hips".** Pick the clip's hips bone in the
  `pelvis` row. Every other joint follows the hips.
- **"… has no bone of the map for …"** (a warning). The map names bones the clip doesn't have,
  often after loading a map made for another skeleton. Those joints keep their pose: pick their
  bones, or load another map.
- **"The clip isn't turned to face the way the body faces…"** or **"The feet aren't kept on the
  ground…"** (warnings). Map both thighs, calves and feet, so the retarget can measure the legs.
- **A limb points the wrong way, or twists.** Click **Match Rest Pose** and compare with the clip
  in its rest pose (Armature properties → **Rest Position**). The row of that limb has the wrong
  bone, or the clip's left and right are swapped.
- **The character walks off sideways or backwards.** The clip's left and right thighs are swapped
  in the map, or its rest pose doesn't face forward. Check the `thigh_l` and `thigh_r` rows.
- **The clip is huge or tiny, or lies on its back.** It was imported with the wrong scale or axes.
  Import it again with **Scale** 0.01 (for centimetres) or the right **Forward** and **Up** axes.
- **"… also plays elsewhere…".** The character's action is shared with another object or played
  by an NLA strip. Give the character an action of its own first.
- **"Finish editing the pose of … in the Pose Editor first".** Click **Finish Editing** in the Pose
  Editor.
- **"… Playing baked animation".** Un-bake the character in the [Face Rig](face-rig.md) panel,
  retarget, then bake again.
- **"… is in Edit Mode".** Go back to Object or Pose Mode.
