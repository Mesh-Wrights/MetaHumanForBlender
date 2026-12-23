# Body Animation Controls

*Part of the [MetaHuman for Blender guide](HOW_TO_USE.md). Previous: [Pose Editor](pose-editor.md). Next: [DNA History](dna-history.md).*

Body Animation Controls put simple controls on a character's body, so you can animate it by hand:
feet and hands with IK, knee and elbow targets, and controls for the root, the body, the hips, the
chest, the neck and the head. Plant a foot and move the hips: the knee bends and the foot stays.
Put a hand on a table: the arm follows.

The controls are an armature of their own. The character's skeleton, its bone names and its DNA stay
as they are, and the body's corrective poses and twist joints still work while you animate.

**Open it:** in the 3D Viewport press <kbd>N</kbd>, open the **MetaHuman** tab and expand
**Body Animation Controls**, or use the **MetaHuman** menu in the top bar → **Body Animation
Controls**.

## Animate the body, step by step

1. **Select the character:** its armature, one of its meshes, or, once it has them, its controls.
   It needs its body (assembled with a body DNA). The panel shows the character's name.
2. **Click Add Animation Controls.** A second armature, `<name>_controls`, appears over the body,
   in Pose Mode. The body doesn't move. To come back to the controls later, click **Pose Controls**.
3. **Pose and key the controls** as you would any bones (select, <kbd>G</kbd>, <kbd>R</kbd>,
   <kbd>I</kbd> to insert a key). The body follows them:
   - **CTRL_root**, the large circle on the floor: the whole character.
   - **CTRL_body**, the circle at the hips: the body, without the feet and hands that are in IK.
   - **CTRL_hips:** the pelvis alone. **CTRL_chest:** bends the spine, a little at each joint.
     **CTRL_neck** and **CTRL_head.**
   - **CTRL_foot_ik_l** and **_r**, the rectangles under the feet, and **CTRL_hand_ik_l** and **_r**,
     the boxes at the hands: where each foot and hand goes, and how it turns.
   - **CTRL_knee_** and **CTRL_elbow_**, the small diamonds: where each knee and elbow points.
   - **CTRL_clavicle_** for the shoulders, **CTRL_toes_** for the balls of the feet.
   - In FK, **CTRL_thigh_fk_**, **CTRL_calf_fk_**, **CTRL_foot_fk_** and **CTRL_upperarm_fk_**,
     **CTRL_lowerarm_fk_**, **CTRL_hand_fk_**: turn each joint of the limb.

   The fingers and toes have no controls here: pose their bones on the character's armature.
4. **Switch a limb between IK and FK** with the **To FK** or **To IK** button on its row. The
   controls of the other mode are put where the limb is, so the pose doesn't jump. With Auto
   Keying on, the switch and the moved controls are keyed. The slider next to it is the switch
   itself (1 is IK, 0 is FK): key it to blend from one to the other.
5. **Show** **Body**, **IK** or **FK** to hide the controls you don't use.
6. **When the animation is done, click Bake and Remove Controls.** Every frame of the scene's range
   is keyed on the body's joints, in the character's own action, then the controls are removed.
   The animation plays as before, and the file is clean for export.

**Remove Controls** removes the controls without keys: the body's joints go back to their own keys
and pose, and what you animated the controls with is lost. Blender asks first.

## How it works

Each of the body's 26 main joints (the root, the pelvis, the spine, the neck, the head, the
clavicles, the arms, the legs, the hands, the feet and the balls of the feet) gets a **Copy
Transforms** constraint named **MFB Controls** to the control it follows. No other joint does: the
twist and corrective joints stay with the body's live rig.

On each frame, Blender moves the controls and the joints first. Then the live rig reads the joints
as the controls leave them and moves the twist and corrective joints, which no control moves. So the
correctives see the final pose, and no joint is moved by both.

In IK, a foot or a hand stays on the end of the leg or arm. When its control is out of reach, the
limb points straight at it and the foot or hand turns as the control does.

## Things to keep in mind

- **To send the animation to Unreal, bake it first.** **Bake and Remove Controls**, then
  [Export to Unreal](export-to-unreal.md) with **Body Animation** on. While the controls are on, the
  export refuses Body Animation: it writes the joints' own keys, not what the controls do. The
  controls never go into the FBX or the DNA.
- **Tools that key the body's joints ask you to bake first too:** Import Animation, Retarget, Live
  Link Face with the head's rotation, and Hand Range of Motion with **Wrist** on. Restoring a version
  in [DNA History](dna-history.md) that has the joints elsewhere does as well.
- **While the controls are on, they decide the body's pose.** Keys you had on the body's joints
  don't play, and come back with **Remove Controls**. **Bake and Remove Controls** replaces the keys
  of those joints in the frame range, and leaves the keys outside it.
- **The controls start at rest.** Adding them puts a posed body back at rest until you pose the
  controls.
- **Bake Rig Animation** in the [Face Rig](face-rig.md) panel works with the controls on, and
  keys the correctives they give.
- To change the body's shape with **Body Shape** (with **Match Joints**), bake and remove the
  controls first, then add them again: they are built for where the joints are.

## If something doesn't work

- **"Select a character assembled with a body…".** Select the character's armature or one of its
  meshes. A character assembled with a head only has no body to control.
- **"… lacks N joints of a MetaHuman body".** The armature isn't a MetaHuman body's skeleton.
- **"… has its controls already".** Use them, or remove them first.
- **"The joints of … follow the controls of …".** The character is a copy (<kbd>Shift</kbd>+<kbd>D</kbd>)
  whose joints still follow the original's controls. Click **Remove Controls** on the copy, then
  add its own.
- **"… Playing baked animation".** Un-bake the character in the [Face Rig](face-rig.md) panel first.
- **"Finish editing the pose in the Pose Editor first".** Click **Finish Editing** there.
- **"Go back to Object Mode first".** Leave Edit or Sculpt Mode.
- **The Pose Editor's Edit Selected says a joint "follows the Body Animation Controls".** The pose
  can't be put on joints the controls move. Pose the controls and use **Create Pose**, or remove the
  controls first.
- **Apply Body says the joints "follow its Body Animation Controls".** Bake and remove the controls
  (or turn **Match Joints** off), apply, then add the controls again.
- **"… is in NLA tweak mode".** Leave tweak mode in the NLA editor (<kbd>Tab</kbd>), then bake.
- **A foot slides a little when the hips move.** The leg is straight and the foot is out of
  reach: lower **CTRL_body** a little, so the knees bend.
- **The controls don't show.** Click **Pose Controls**. If they are still hidden, show
  `<name>_controls` and its collection in the Outliner.
