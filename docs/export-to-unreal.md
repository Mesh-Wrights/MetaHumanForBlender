# Export to Unreal

*Part of the [MetaHuman for Blender guide](HOW_TO_USE.md). Previous: [Hair Cards](hair-cards.md). Next: [Export for Other Apps](export-for-other-apps.md).*

Export to Unreal sends the character, its DNA and its face animation back to Unreal Engine 5.

**Open it:** in the 3D Viewport press <kbd>N</kbd>, open the **MetaHuman** tab and expand
**Export to Unreal**. It is in the sidebar only, not in the top-bar menu.

**Before you export:**

- Click **Check** to find what would go wrong in Unreal
  ([Ready for Unreal Check](#ready-for-unreal-check)).
- With more than one character in the file, pick the one to export in **Character**. Left empty, the
  export takes the first assembled rig, by name. With **Selected Meshes Only**, it takes the rig that
  deforms the selected meshes, whatever **Character** says.
- Build it with **Combine Skeletons** on in the [Character Assembler](character-assembler.md).
  With two armatures (`_body_rig` and `_head_rig`), the export finds the body rig first and writes
  no head DNA and no face animation.
- Set the scene's **frame range** to the animation you want: it is what the face curves cover.
- To have Unreal hide the skin under the clothes, mark it first with
  [Find Covered Skin](character-assembler.md#hide-the-skin-under-an-outfit-find-covered-skin).
- You don't need to [bake](face-rig.md#bake-the-animation-for-playback-and-rendering) first: the
  export reads the face board or the raw attributes, as Unreal's RigLogic does.

![The Export to Unreal panel with step 1 marked: the Export to Unreal button](images/howto/steps/export.jpg)

## Export, step by step

1. **Click Export to Unreal.** A file browser opens. Nothing needs to be selected first.
2. **Choose what to write** in the file browser's side panel (open it with the gear button, or
   <kbd>N</kbd>, if it is hidden):
   - **DNA Files:** `<name>_head.dna` and `<name>_body.dna`, with your Expression Editor, Body Shape and
     Pose Editor changes.
   - **Character FBX:** `<name>.fbx` in centimetres, with every morph target named the way
     Unreal's RigLogic expects (`<mesh>__<channel>`). It holds every mesh the rig deforms: the
     character's meshes and LODs, hidden ones included, and the clothes bound to it, whether they
     are parented to the rig or only have an Armature modifier on it (turned on in the viewport or
     in renders).
     - **Selected Meshes Only:** only the selected meshes among those. The status bar names the
       selected meshes the rig doesn't deform, which are left out. With no head mesh among them, the
       head DNA and the face curves are left out too.
     - With skin marked by **Find Covered Skin**, the mask `<name>_body_hidden_faces.png` too
       ([Hide the skin under the clothes](#hide-the-skin-under-the-clothes)).
     - **Skeleton:** **Full** writes every bone of the rig. **Body Only** writes the joints of the
       body DNA, with its hierarchy, and leaves out the face joints (`FACIAL_*`). Weights on face
       joints are dropped: the status bar names each mesh with vertices left without any weight.
       Bones added with [Extra Bones](character-assembler.md#add-ears-horns-or-a-tail-extra-bones)
       are kept in both.
     - **Extra Bones Part** (on by default): the meshes bound to extra bones go in
       `<name>_extra_part.fbx`, with the same skeleton plus the extra bones, and `<name>.fbx` leaves
       them and the extra bones out. Off, `<name>.fbx` holds them all. With **LOD Files** on, their
       lower levels go in `<name>_extra_part_LOD1.fbx`, `<name>_extra_part_LOD2.fbx`… With **Selected
       Meshes Only** and only such meshes selected, there is no `<name>.fbx`.
     - **LOD Files:** each lower level of detail in a file of its own, `<name>_LOD1.fbx`,
       `<name>_LOD2.fbx`…, with the LODs [Make Garment LODs](character-assembler.md#lower-levels-of-detail-for-clothes-make-garment-lods)
       made and the character's LOD meshes; `<name>.fbx` then holds LOD 0 only. Off: the garment LODs
       are left out, and the status bar says so
       ([Clothes with levels of detail](#clothes-with-levels-of-detail)).
   - **Face Animation Curves:** `<name>_face_curves.json`, plus the Unreal script
     `mfb_import_face_curves.py`. **Start** and **End** set the frames; -1 uses the scene's range.
     The curves come from the face rig run on each frame: a baked character must be un-baked first
     ([Bake](face-rig.md#bake-the-animation-for-playback-and-rendering)), and a head pose you are editing
     in the [Pose Editor](pose-editor.md) finished (**Finish Editing**).
   - **Body Animation** (off by default): `<name>_body_anim.fbx`, the rig's own bone animation from
     **Start** to **End**, the skeleton only, in centimetres. Import it in Unreal as an Animation
     Sequence of the character's skeleton. Joints the rigs drive (twist and corrective joints, the
     face's joints) are written at rest: Unreal's RigLogic works them out from the others. A character
     you move in Object Mode has that movement on the root bone in the file, on top of the root bone's
     own keys. [Body Animation Controls](body-animation-controls.md) and
     [Finger Controls](finger-controls.md) move the joints over their keys, so the export refuses while
     they are on: click **Bake and Remove Controls**, or **Bake to Bones**, first.
3. **Pick the output folder and click Export to Unreal** at the bottom right. The status bar says
   *Wrote … to …*. The export runs the [Ready for Unreal Check](#ready-for-unreal-check) too, with the
   settings you chose: if it finds a problem, it says so, and writes the files all the same.

## Ready for Unreal Check

**Check**, under **Export to Unreal** in the panel, finds what would go wrong in Unreal before you
export. It looks at the character the export would take (**Character**, or the scene's first by name), with
the export's default settings: every mesh the rig deforms, the **Full** skeleton and the scene's frames.
**Character** offers the rigs of the scene you are in: the export writes that scene's meshes and frames.
When you export, the check runs again with the settings you chose, and reads only the DNA files that export
reads.

Each line is an error, a warning or fine:

| Line | What it looks for |
|---|---|
| **Characters** | Several characters in the scene, and none picked in **Character**: the export takes the first by name. |
| **Skeletons** | A character assembled with **Combine Skeletons** off: the body's skeleton writes no head DNA and no face animation, the head's leaves out the body. |
| **Clothes** | Meshes the FBX writes without skinning, vertices without weights on the rig's bones (with **Body Only**, on the body's joints and the bones above them, the only weights the FBX keeps), meshes bound with Bind to Body or Bind to Garment that no rig deforms now, so no export writes them, and, with **Selected Meshes Only**, selected meshes the rig doesn't deform. |
| **Meshes** | A character mesh with vertices added or removed, so it no longer matches its DNA. |
| **DNA** | A DNA file the export reads that is missing or can't be read (the head and body DNA, and the one that names the morph targets), what **Validate** in the [Pose Editor](pose-editor.md) finds for RigLogic, and joints, meshes or LODs that differ from the DNA the character was assembled from, or that DNA gone, so they weren't compared. Also a head and a body DNA that don't put the joints they share at the same place. The check reads the files on disk, as the export does. |
| **Animation** | The End frame before the Start frame, a baked character, a head pose still being edited, face keys all outside the frame range, or Body Animation Controls or Finger Controls to bake before an export with **Body Animation**. Only keys on what drives the face count: the board's knobs, the eye aim while the eyes may look at it, or the raw controls. A face with no keys at all is fine: the curves hold the face as it is, as for a character exported for its look. |
| **Level of detail** | Shapes you changed in the Expression Editor that the **Game LOD** doesn't show ([See the face as the game shows it](expression-poses.md#see-the-face-as-the-game-shows-it)). Not looked at for an export that writes no head. |

**Select** shows what a line is about: the meshes, or, in Edit Mode, the vertices of the exported meshes
that won't follow the rig. **Fix** is there only where the fix is safe: it picks the active object's character, turns on
**Combine Skeletons** in the Character Assembler for the next assembly, or sets the scene's frame range
to the face keys. The result stays in the panel until the next check, or the next export.

**Errors and warnings.** An error means Unreal gets a character that can't work as written, or the
export leaves out a part it would write: a missing DNA, a DNA RigLogic can't run, a mesh that no longer
fits its DNA, separate skeletons, or an animation the export refuses: a baked character, a head pose still
being edited, controls that move the joints, an End frame before the Start frame. A warning
means the export writes it, but it may not be what you meant: another character, clothes that won't
follow the body, a DNA that differs from the original, a head and a body whose shared joints are apart, keys
outside the frames, shapes the game LOD hides. The check never stops an export: Export to Unreal stops
only where it always did (no character,
End before Start, a baked character or a head pose being edited with Face Animation Curves on, a baked
character or controls on the body with Body Animation on, the selection, Body Only without a body DNA,
a DNA file it can't read, a rig name a file name can't hold).

Before writing anything, the export reads every DNA file it needs: the head and body DNA, and the DNA
that names each mesh's morph targets. If one of them can't be read, the export stops with nothing
written: without it, the morph targets would lose the names Unreal's RigLogic looks for. With **Face
Animation Curves** on and a character that has no head (a body only), the status bar warns *No face
curves written*: turn the option off to export without the warning. When nothing is left to write, it
says *Nothing was written*.

## Export clothes for a MetaHuman built in Unreal

To keep the face exactly as Unreal builds it, build the MetaHuman in Unreal and bring in only the
clothes made in Blender:

1. Bind the clothes to the rig with [Bind to Body](character-assembler.md#dress-the-character-bind-to-body).
2. Select the clothes.
3. Click **Export to Unreal**, and in the side panel turn on **Character FBX** and **Selected Meshes
   Only**, and set **Skeleton** to **Body Only**.
4. In Unreal, import the FBX as a skeletal mesh on `metahuman_base_skel`, leaving the skeleton's
   reference pose as it is, and add it to the MetaHuman Blueprint as a garment that follows the body.

The export works on copies: the clothes in your scene keep their vertex groups, parent and
modifiers.

## Clothes with levels of detail

Make the clothes' lower levels with [Make Garment LODs](character-assembler.md#lower-levels-of-detail-for-clothes-make-garment-lods)
first. Then:

1. Click **Export to Unreal** and turn on **LOD Files** (with **Selected Meshes Only** and **Body Only**
   for clothes on their own, as above: select the garments, and their LODs come with them).
2. The folder gets `<name>.fbx` with LOD 0 and `<name>_LOD<n>.fbx` for each level.
3. In Unreal, import `<name>.fbx` as a skeletal mesh as usual.
4. Open the skeletal mesh. In its details, under **LOD Settings**, use **LOD Import** and pick
   `<name>_LOD1.fbx` for LOD 1, then the next file for the next level.

Each level file holds the same skeleton as `<name>.fbx`, so Unreal adds it to the same mesh. Blender's
FBX exporter can't write the LOD groups that Unreal's **Import Mesh LODs** reads from one file, hence a
file per level.

If you export the whole character with LOD Files on, assemble it with the same LODs as the clothes:
a level file without a body mesh would give Unreal a level with clothes and no body, and the status
bar names those levels.

## Export several characters at once (Batch Export)

Batch Export runs Export to Unreal on a list of .blend files, with the same settings, and writes each
file's character into a folder of its own. Importing the files into Unreal stays a separate step.

**Open it:** under **Export to Unreal**, expand **Batch Export**.

Each file needs one character, assembled with **Combine Skeletons** on, as for Export to Unreal. Batch
Export doesn't run the [Ready for Unreal Check](#ready-for-unreal-check): open a file and click
**Check** to see what it would find.

1. **Add the files.** Click **+** to choose .blend files, or the folder button to add every .blend
   file of a folder (not those of its sub-folders). **−** takes the selected file out of the list, and the
   bin empties it; the files themselves stay where they are.
2. **Name each folder.** A file's folder is named after it. Click the name in the list to change it:
   `Ada_v12.blend` can keep writing to `Ada`. Two files can't share a folder (Windows doesn't tell
   `Ada` from `ada`).
3. **Choose what to write,** once for all the files: **DNA Files**, **Character FBX** with its
   **Skeleton**, and **Face Animation Curves**. The face curves of each file cover its own scene's frame
   range. To give them all the same frames, turn on **Same Frames for All** and set **Start** and **End**.
   **Time Limit per File** (30 minutes) stops a file still exporting after that long, so a Blender that
   hangs doesn't hold up the batch: the file fails, and the next one starts. 0 sets no limit.
4. **Choose the Output Folder and click Export All.** A folder given relative to the open file
   (`//exports`) is kept as the full path it names then, since the settings serve every file. The files
   are exported one after the other, each by a Blender started in the background. You can keep working
   meanwhile, and the file you have open is left as it is. If that file is in the list with unsaved
   changes, Blender asks to save it first: the batch exports each file as it is saved on disk.
5. **Read the list.** Each file shows **Waiting**, **Exporting**, **Done**, **Done with Warnings** or
   **Failed**. Select a file to read what was written and the warnings, or why it failed. One failure
   doesn't stop the other files.
6. **Cancel** stops the file being exported and those still waiting. The files already exported are kept.

What to expect:

- A character's folder holds the files Export to Unreal writes for it, named the same way.
- The files of a character go into its folder only once its whole export has worked. A failed or
  cancelled export leaves the files of an earlier one as they were.
- When the folder still holds a file this export didn't write, such as face curves from an earlier
  export, the warnings name it. Delete it, or don't use it with this export.
- The list and the settings are kept with Blender's preferences, so the next export of the same cast
  starts from them. Blender saves them when it quits if **Auto-Save Preferences** is on; otherwise use
  **Save Preferences**.
- The Blender that exports a file starts with Blender's factory settings: other add-ons and the
  scripts saved in the file don't run in it. It runs at a lower priority, and asks for one thread fewer
  than the processor has, so that Blender stays usable meanwhile.
- If Blender crashes or is closed in the middle of a batch, the Blender exporting a file ends with it.
  The folders the batch was working in (`.mfb_batch_…` in the Output Folder, `mfb_batch_…` in the
  temporary folder) are removed by the next batch you start on that computer. A folder that holds a
  character's earlier files (`.mfb_batch_backup_…`, named in a failure's message) is never removed: move
  its files back by hand. The output a failure names is kept until then too.
- A file whose character has nothing to write with the settings chosen (only **Face Animation Curves**,
  and no head) fails, and gets no folder.
- Not in this version: several characters in one file, and **Selected Meshes Only**.

In a script run with `blender -b`, `bpy.ops.mfb.batch_export()` exports the whole list before it
returns `{'FINISHED'}`, with a warning if some files failed. When no file could be exported, it raises a
`RuntimeError` that says so, as it does when it refuses to start: catch it to go on. When the add-on
isn't enabled (a script that imports it), the list is kept for the session only.

## Hide the skin under the clothes

With skin marked by
[Find Covered Skin](character-assembler.md#hide-the-skin-under-an-outfit-find-covered-skin), the export
writes a mask beside the FBX: `<name>_body_hidden_faces.png`, black where the body is hidden. Unreal
removes the body's triangles there when it builds the character, at every level of detail.

1. Import the PNG in Unreal, open the texture and turn **sRGB** off. Left on, the mask's greys read
   darker, and Unreal removes more skin than you marked.
2. Open the MetaHuman clothing item (the outfit or skeletal mesh you add to the character's wardrobe)
   and set the PNG as its **Body Hidden Face Map Texture**.
3. Build the character again, then move it: look at the cuffs, the neckline and the waist for holes.

In the same setting, **Max Shrink Distance** pulls the skin inwards in the mask's grey band, next to
the edge of the clothes. It is 0 by default, which leaves that skin where it is.

- The mask works on characters built with MetaHuman clothing items only. A garment added by hand to a
  MetaHuman Blueprint has no such setting.
- The mask is made for the whole outfit, as it was when you ran Find Covered Skin. When you change the
  clothes, run Find Covered Skin again, export, and set the new mask; don't use it with other ones.
- It is written only when every garment it was made with is in the FBX, with all its vertices
  skinned. Otherwise the status bar says why.

## Send to Unreal: straight into your open project

**Send to Unreal** puts the character into the Unreal project you have open: it exports as Export to
Unreal does, then Unreal imports the files. Sending again updates the same assets instead of adding copies.

**Turn it on once:**

1. In Blender, open **Edit → Preferences → Add-ons → MetaHuman for Blender** and turn on **Allow Send to
   Unreal**. Until then the add-on never talks to Unreal.
2. In Unreal, open **Edit → Project Settings → Plugins → Python** and turn on **Enable Remote Execution**.
   The project also needs the **RigLogic** plugin, for the DNA (a MetaHuman project has it).

Send to Unreal only talks to an Unreal Editor on this computer, through Unreal's own Python remote execution.
It sends nothing over the network to other computers.

**Send:**

1. Open **Export to Unreal → Send to Unreal** in the sidebar.
2. Click the search button beside **Unreal Project**. It lists the Unreal Editors that are open and fills in
   the project when only one is. Left empty, Send to Unreal uses the only editor that is open.
3. Set **Folder**, the content folder in Unreal (`/Game/MetaHumanForBlender` at first). Each character goes into
   a folder of its own in it, named after the character.
4. Choose what to send: **Character FBX**, **DNA** and **Face Animation** (the scene's frame range, as the face
   curves of Export to Unreal).
5. Click **Send to Unreal**. Blender stays usable while Unreal imports, and the panel shows how long it has
   taken so far. A whole character can take several minutes the first time. Press <kbd>Esc</kbd> to stop
   waiting; Unreal still finishes the import.

For a character named `Ada`, in the folder `/Game/MetaHumanForBlender`, Unreal ends up with:

| Asset | What it is |
|---|---|
| `/Game/MetaHumanForBlender/Ada/Ada` | The skeletal mesh, from the character FBX, with its skeleton and physics asset. The head DNA is on it, for RigLogic (the body DNA, for a character without a head). |
| `/Game/MetaHumanForBlender/Ada/Ada_FaceAnim` | An Animation Sequence on that skeleton, with the `CTRL_expressions_*` face curves. Sending again sets its length to the new curves and removes face curves the new send doesn't have. Curves you added yourself are kept. |

A character with meshes on [extra bones](#extra-bones-in-unreal) also gets `Ada_extra_part`, a skeletal mesh with
a skeleton of its own: give it an Animation Blueprint as described there.

The files themselves are written to the Unreal project's `Saved/MetaHumanForBlender/<name>/` folder. The panel
lists what was sent and any warning or error, and Unreal's **Output Log** shows the same.

Unreal saves the assets it changed. Before it changes anything, it checks that no asset in the character's
folder has unsaved changes: those would be lost, so the send stops with nothing changed. An asset editor open
on the skeletal mesh or the animation is closed first, so it shows the new version when you open it again.

A skeletal mesh holds one DNA. With a head, it gets the head DNA, which drives the face. The body DNA is in
the `Saved` folder if you need it.
## Nail polish and palms

When the body shows a texture painted by [Nails and Palms](nails-and-palms.md), the export writes it
beside the FBX: `<name>_body_basecolor.png`, and the nail mask, `<name>_body_nail_mask.png` (white on
the polish).

1. Import `<name>_body_basecolor.png` in Unreal and use it in place of the body's base colour texture
   in the character's body material.
2. The polish's **Gloss** stays in Blender: Unreal gets the colour only. To make the polish shine,
   import the mask with **sRGB** off and use it in your own change to the material.

After **Restore**, the export writes neither file.

## Export from a script

The operator takes the same settings as the side panel:

```python
bpy.ops.mfb.export_unreal(directory="//unreal", armature="Ada_rig", selected_only=True,
                          skeleton="BODY", dna=False, animation=False)
```

`character`, `dna` and `animation` turn the three outputs on or off. `frame_start` and `frame_end`
set the frames, -1 for the scene's. The export's [check](#ready-for-unreal-check) is kept in
`bpy.context.scene.mfb_unreal_check.lines`, one item per line, with its `check`, `level` (`ERROR`,
`WARNING` or `OK`) and `text`.

To choose the meshes yourself, call the function the operator uses. These stay stable:

```python
# "user_default" is the extension repository the add-on is installed in
from bl_ext.user_default.mfb.blender import export_ue

meshes, _ = export_ue.export_meshes(rig, bpy.context.scene)         # what the operator would export
lost = export_ue.export_character_fbx(path, rig, meshes)            # every bone
lost = export_ue.export_character_fbx(path, rig, meshes, export_ue.body_joints(rig))   # Body Only
```

`export_character_fbx` works on copies and leaves the scene as it was. It returns
`{mesh name: vertices left without weights}` for Body Only, and `{}` otherwise. It skins each mesh
through its Armature modifiers on the rig you pass; a mesh with none keeps its other Armature
modifiers, pointed at that rig, so you can pass a prepared copy of the rig. `strict=True` skins
meshes only through modifiers on the rig you pass, as **Export to Unreal** does. `body_joints`
raises `ValueError` when the rig has no body DNA, or when its bones don't match it.

## In Unreal

1. Import the FBX, or apply the DNA files to your MetaHuman as usual.
   Garments packed with [Garment Atlas](character-assembler.md#one-material-for-the-outfit-garment-atlas)
   share one material: import its images from the `textures` folder beside the .blend, and set the
   normal map's texture to **Normal Map** compression. The FBX gives them the atlas as their first UV
   map, the one Unreal's materials read.
2. To bring the face animation across:
   1. Select the Animation Sequence in the Content Browser, and only that one: the script changes
      and saves every Animation Sequence that is selected.
   2. In the **Output Log**, with the command box on its left set to **Cmd**, run:

      ```
      py "<folder>/mfb_import_face_curves.py" "<folder>/<name>_face_curves.json"
      ```

      With the box set to **Python**, type the same line without `py`. **Tools → Execute Python
      Script** can't run it: it doesn't pass the JSON file's path.

   This adds the `CTRL_expressions_*` curves to the sequence and replaces any curves of the same
   name that are already there. The script checks the whole JSON file first: if it can't use the
   file, the Output Log says why and nothing is changed.

With the head's DNA on the skeletal mesh and the MetaHuman face post-process anim blueprint on it,
Unreal's RigLogic turns those curves into the same face as in Blender.

## Bring animation back from Unreal (Import Animation)

Performance capture and most animation work happen in Unreal. To fix a blink, a lip or an elbow in
Blender, bring the animation onto the character, fix it, and export it back.

1. **In Unreal, export the animation:**
   - **Face:** click the script button next to **Import Animation** in the panel (**Save Unreal
     Scripts**) and choose a folder: it saves `mfb_export_face_curves.py` (and
     `mfb_import_face_curves.py`). In Unreal, select the Animation Sequence in the Content Browser
     and, in the Output Log set to **Cmd**, run:

     ```
     py "<folder>/mfb_export_face_curves.py" "<folder to write to>"
     ```

     It writes `<sequence>_face_curves.json` with the sequence's `CTRL_expressions_*` curves, one value
     per frame.
   - **Body:** right-click the Animation Sequence → **Asset Actions** → **Export**, as FBX, with
     **Export Preview Mesh** on, so the file holds the skeleton's rest pose.
2. **In Blender, click Import Animation** (in the Export to Unreal panel) and choose:
   - **Rig:** the character's armature.
   - **Face Curves** and **Body FBX:** either or both.
   - **Start Frame**, and **Set Frame Range** to set the scene's frames to the animation.
3. **Click OK.** The status bar says how many bones and face curves were keyed.
   - **Face:** each curve becomes keys on the face's raw attribute of that control, one per frame,
     and the face rig switches to **Raw Attributes**, as Unreal's RigLogic reads them. A control the
     file doesn't have, and that has no keys, goes to neutral. If the import before this one keyed it,
     those keys are removed (the status bar says from how many controls); keys you made yourself stay.
     A file at another frame rate is resampled to the scene's frames.
   - **Body:** each bone with a bone of the same name in the file gets location and rotation keys on
     every frame. The file can be in other units and axes: it is fitted onto the rig by the joints'
     rest positions. Joints the rigs drive (twist and corrective joints, the face's joints) aren't
     keyed, at any Face Rig LOD: the rigs work them out from the others. A file at another frame rate
     plays at the same speed, and the scene keeps its own rate.
   - On a character with two skeletons (assembled with **Combine Skeletons** off), the face goes on the
     head's and the body on the body's, whichever you pick as **Rig**.
   - The keys of the channels it keys are replaced; other keys stay, except those an earlier import
     gave face controls that this file doesn't have. If the armature is also moved in
     Object Mode, that movement and the file's add up: a warning says so. Clear the object's own keys if the
     file holds the movement, as one exported from this character does.
4. **Fix the animation:** change the keys in the Graph Editor or the Dope Sheet. For the face, the
   raw attributes are on the `FACIAL_C_FacialRoot` bone.
5. **Send it back** with Export to Unreal: **Face Animation Curves** for the face (added to the
   sequence with `mfb_import_face_curves.py`, as in [In Unreal](#in-unreal)), **Body Animation** for
   the body.

What it refuses, with nothing changed:

- a character whose [Body Animation Controls](body-animation-controls.md) hold the body, or that plays
  its [Hand Range of Motion](hand-range-of-motion.md): both play over the new keys;
- a character whose action comes from a linked file, or also plays elsewhere (on another object, or in an
  NLA strip): give it an action of its own first;
- a file that isn't a face curves file, or holds no curve of this character's face;
- an FBX with no animation, or whose skeleton shares few joint names with the rig;
- an FBX whose skeleton isn't the character's at rest: another character's skeleton, or a file
  exported without the rest pose (turn **Export Preview Mesh** on).

The face is keyed in Raw Attributes, not on the Face Board: not every combination of curves matches
a position of the board's knobs.

## Extra bones in Unreal

A MetaHuman's body in Unreal uses its own skeleton, without the bones you added. The meshes bound to
them come in as an extra part that follows the body:

1. **Import** `<name>_extra_part.fbx` as a Skeletal Mesh, with **Skeleton** empty: Unreal makes a new
   skeleton for it, with the extra bones.
2. **Make an Animation Blueprint** for that skeleton. In its Anim Graph:
   - **Copy Pose From Mesh**, with **Use Attached Parent** on: the part takes the body's pose.
   - For bones that swing (a tail, a ponytail), an **AnimDynamics** or **Spring Controller** node
     on the chain.
   - For a bone an expression drives in Blender: read the curve (`CTRL_expressions_browDownL`)
     from the Face component's Anim Instance with **Get Curve Value**, and turn the bone with
     **Transform (Modify) Bone** (Rotation, **Add to Existing**) by the same angle.
3. **In the MetaHuman's Blueprint**, add a **Skeletal Mesh** component as a child of **Body**, set its
   mesh to the part and its **Anim Class** to that Animation Blueprint.

## Level of detail

Unreal runs RigLogic at the mesh's display LOD. The template head has blend shapes only at LOD 0
and wrinkle maps only at LODs 0 and 1, so a head far from the camera loses them. To see in Blender
what a level of detail keeps, use **Game LOD** in the Expression Editor
([See the face as the game shows it](expression-poses.md#see-the-face-as-the-game-shows-it)).

## If something doesn't work

- **"Send to Unreal is off".** Turn on **Allow Send to Unreal** in the add-on's preferences (see
  [Send to Unreal](#send-to-unreal-straight-into-your-open-project)).
- **"No Unreal Editor answered".** Open the project in Unreal and turn on **Enable Remote Execution** in
  **Project Settings → Plugins → Python**.
- **"No Unreal Editor has … open" or "Several Unreal Editors are open".** Type the project's name in
  **Unreal Project**, as it appears in Unreal's title bar, or click the search button to fill it in.
- **"… has unsaved changes in Unreal".** Save or revert that asset in Unreal, then send again. Nothing was
  changed.
- **"Unreal … didn't connect back".** Unreal answered but didn't open the connection: it may be busy (a long
  import, a dialog open) or have closed. Try again when it is idle.
- **"There is no … yet to put the DNA and face curves on".** The first send needs **Character FBX** on, to make
  the skeletal mesh.
- **"No painted body base colour written: the nodes Nails and Palms added … were changed".** Click
  **Restore** in [Nails and Palms](nails-and-palms.md), then **Apply** again, and export.
- **"Left out … garment LODs … turn on LOD Files".** The scene has LODs made with Make Garment LODs, and
  LOD Files is off: `<name>.fbx` holds LOD 0 only. Turn LOD Files on to write the levels.
- **"No body mesh in LOD 2, LOD 3".** Those level files hold clothes only. Assemble the character with
  those LODs, or export the clothes on their own (Selected Meshes Only, Body Only).
- **"LOD Files needs the LOD 0 meshes too".** Only LOD copies were selected: select the garments
  themselves.

- **"No assembled character found".** Assemble the character with the
  [Character Assembler](character-assembler.md) first.
- **No head DNA, no `_face_curves.json`, or only body meshes.** The character has two armatures:
  assemble it again with **Combine Skeletons** on.
- **The wrong character was exported.** The export takes the first assembled rig by name: export
  from a file with only that character, or select its meshes and turn on **Selected Meshes Only**.
- **"Can't read …'s head DNA …" or "Can't read … body DNA …".** The DNA file the character was
  assembled from, or the copy the editors made, was moved or deleted. Put it back where the message
  says, or assemble the character again. Nothing was written.
- **"Can't read the DNA that names …'s morph targets".** The DNA file a mesh takes the names from (the
  character's head or body DNA as it is now, with your edits; for a mesh of neither, the file it was built
  from) is gone: without it, its morph targets wouldn't have the names Unreal's RigLogic looks for. Put it
  back, or assemble the character again. Nothing was written.
- **"No face curves written: … has no head".** The character has no head DNA: it was assembled from
  a body alone, or with **Combine Skeletons** off and the body rig was exported. Turn **Face Animation
  Curves** off to export without them.
- **"No head mesh in the FBX: … left out".** None of the meshes exported is a head mesh: the head DNA
  and the face curves would drive nothing. With **Selected Meshes Only**, select the head too.
- **"No selected mesh is deformed by …".** With **Selected Meshes Only**, select the meshes to
  export. A mesh counts when it is parented to the rig, or has an Armature modifier on it. Nothing
  was written.
- **"Left out, not deformed by …".** Those selected meshes have no Armature modifier on the rig and
  aren't its children: bind them with [Bind to Body](character-assembler.md#dress-the-character-bind-to-body).
- **"Vertices left without weights on the body skeleton".** With **Body Only**, those vertices were
  weighted to face joints only. Unreal's importer weights them to the root bone, so they won't
  follow the body: bind the mesh again without **Copy From Head Too**, or export with the **Full**
  skeleton.
- **"… has no body DNA" or "… lacks … joints of its body DNA".** **Body Only** needs a character
  assembled with its body DNA. Nothing was written.
- **"The selection belongs to several characters".** Select the meshes of one character only.
- **"Written without skin weights".** Those meshes have no Armature modifier on the rig that is
  turned on and uses vertex groups, or no weight in a group named after a bone, so the FBX holds
  them unskinned. Turn the modifier and its **Vertex Groups** on, or bind them with
  [Bind to Body](character-assembler.md#dress-the-character-bind-to-body).
- **"Bone envelopes don't go into the FBX".** Those meshes' Armature modifier deforms them by bone
  envelopes, which FBX can't carry: only their vertex group weights are written. Bind them with
  [Bind to Body](character-assembler.md#dress-the-character-bind-to-body) for weights to export.
- **"No body mask written".** The skin is marked, and the message says what is missing:
  - *isn't in this export*: with **Selected Meshes Only**, select every garment of the outfit, or run
    **Find Covered Skin** again with the garments you export;
  - *isn't skinned to …* or *has no weight on the exported bones*: bind the garment with
    [Bind to Body](character-assembler.md#dress-the-character-bind-to-body). With **Body Only**,
    weights on face joints don't count;
  - *has no faces* or *was deleted*: run **Find Covered Skin** again with the garments you export.
- **"… changed since the covered skin was marked".** The mask is written, but it was made for the
  garment's earlier shape or place: a shortened sleeve would leave a hole. Run **Find Covered Skin**
  again and export, unless the change is too small to bare any skin.
- **"… there is from an earlier export: don't use it with this one".** The folder holds a mask that
  this export didn't write. It may hide skin that these clothes leave bare: delete it, or use it only
  with the FBX it came with.
- **Holes in the body in Unreal.** Skin that a movement uncovers is marked. Paint it to 0 in the **MFB
  Hidden Skin** vertex group, or run Find Covered Skin with a larger **Margin**, and export again.
- **The mask does nothing in Unreal.** Check that it is set on a MetaHuman clothing item, and that the
  character was built again since.
- **The face animation is too short.** Set **Start** and **End**, or the scene's frame range,
  before exporting.
- **"End frame … is before Start frame …".** Swap **Start** and **End**, or fix the scene's frame
  range. Nothing was written.
- **"…: Playing baked animation: Un-bake to edit (Face Rig panel), or turn Face Animation Curves
  off".** The character is baked, and its face rig doesn't run while it plays the bake. Click
  **Un-bake** in the Face Rig panel, export, then bake again; or export without the curves. Nothing
  was written.
- **"Ready for Unreal Check: … The Export to Unreal panel lists them".** The export found problems and
  wrote the files all the same. Open **Export to Unreal** in the sidebar: the lines below **Check** say
  what they are. The entries below say what to do about each.
- **"Ready for Unreal Check couldn't run (…)".** The files were written, but not checked. Click **Check**
  in the panel to see the error, and report it as a bug.
- **"… characters in this scene: the export takes …, the first by name".** Pick the character in
  **Character**, or click **Fix** to pick the active object's.
- **"… is the body's skeleton only" or "… is the head's skeleton only".** The character was assembled
  with **Combine Skeletons** off. Turn it on (**Fix** does) and assemble the character again.
- **"Not skinned to …, so they won't move with it".** Bind those meshes with
  [Bind to Body](character-assembler.md#dress-the-character-bind-to-body), or turn their Armature
  modifier and its **Vertex Groups** on.
- **"Vertices without weights, which stay behind in Unreal".** Click **Select** to see them, then weight
  them in Weight Paint, or bind the mesh again with Bind to Body.
- **"Selected, but … doesn't deform them, so this export leaves them out".** **Selected Meshes Only** writes
  only the selected meshes the rig deforms. Bind those meshes to the character, or leave them unselected.
- **"Vertices without weights on the body skeleton".** With **Body Only**, the FBX keeps only the weights
  on the body's joints: a vertex weighted only to face joints stays behind. Click **Select**, and weight it
  to a body joint (the head, the neck).
- **"Bound once, but no rig deforms them now, so they are left out".** Those meshes were bound, but have
  no Armature modifier on a rig now and aren't its children. Bind them again, or delete them if you don't
  need them.
- **"Vertices were added or removed, so the DNA no longer fits".** A character mesh must keep the
  vertices of its DNA: undo the change (edit its shape instead, and keep its vertex count), or assemble the
  character again.
- **"Missing: …" or "Can't read: …".** The DNA file has moved or was deleted: put it back, or assemble
  the character again. For *the DNA that names the morph targets*, the morph targets would keep Blender's
  shape key names, which Unreal's RigLogic doesn't find.
- **"head DNA: …" or "body DNA: …".** What **Validate** finds for RigLogic in the DNA the export
  writes. Open the [Pose Editor](pose-editor.md), click **Validate**, and undo the edit it points at.
- **"Not compared with the original DNA: …".** The DNA the character was assembled from has moved or was
  deleted, so the check couldn't tell whether the joints and meshes are still its. Put it back to compare.
- **"Differs from the original DNA: …".** The DNA's joints, hierarchy, meshes or LODs aren't those the
  character was assembled from. Unreal can still use it, MetaHuman Creator can't take it back.
- **"The head and body DNA put … of the … joints they share at different places …".** The head and the body
  share the joints of the neck, the shoulders and the upper chest. When the two files disagree on them by more
  than a millimetre, MetaHuman Creator can show gaps between the head and the body once both are imported with
  their rig. Nothing shows in Blender, where both follow one skeleton. Unreal's own archetype head and body
  (`SKM_Face.dna` and `SKM_Body.dna`) are up to 3.5 cm apart, before any edit; a head taken from one MetaHuman
  and a body from another may be too. Start from a head and a body that MetaHuman Creator exported together, for
  the same character.
- **"No face keys in frames …: they are at …".** Set the frame range to the animation, or **Start** and
  **End** in the export, or click **Fix**.
- **"Not checked: …".** That check couldn't run, often on a malformed file it reads; the other lines are
  checked all the same. Report it as a bug, with the message.
- **"Game LOD … doesn't show … of the … shapes you changed".** At that level of detail the face has no
  such shapes: your edit shows only closer up. See
  [See the face as the game shows it](expression-poses.md#see-the-face-as-the-game-shows-it).
- **"Nothing to select: hidden or gone".** The meshes of that line are hidden, can't be selected, are
  linked from another file, or were deleted since the check. Show them, or click **Check** again.
- **"… is no longer an assembled rig: check again".** The character the Fix would pick was deleted or
  changed since the check: click **Check** again.
- **"Can't read … (…): nothing was exported".** A DNA file the export needs can't be read: the head or
  body DNA, or the one that names a mesh's morph targets (*the DNA that names …'s morph targets*). It was
  moved, deleted, or isn't a DNA file. Put it back, or assemble the character again. Nothing was
  written.
- **"No face curves written: … has no head".** The character has a body only. Turn **Face Animation
  Curves** off to export without the warning.
- **"The export stopped (…)".** A file couldn't be written (a full disk, a file open in another
  program), or Blender's FBX exporter failed. The files written before that are in the folder: export
  again once the cause is fixed.
- **Batch Export: a file failed.** Select it in the list to read why. Its folder was left as it was.
  - *Two rigs, … (assembled with Combine Skeletons off)*: assemble the character again with **Combine
    Skeletons** on.
  - *… characters in this file*: keep each character in a file of its own, or export them one at a time
    with Export to Unreal.
  - *No assembled character in this file*: the file has no rig built by the Character Assembler. Take
    it out of the list.
  - *… is linked from …*: the rig comes from another .blend file. Add that file to the list instead.
  - *… is in the scene …, not in …*: open the file, show the character's scene in the window, and save.
  - *File not found* or *Blender can't open the file*: the file was moved, renamed or isn't a .blend
    file. Take it out of the list and add it again.
  - *Blender stopped before the export ended*, or *Blender ended with exit code …*: the Blender that
    exported it closed, crashed or reported an error. Its files weren't used. The message names the file
    that holds its output. Open the .blend file and run Export to Unreal on it to see what goes wrong.
  - *Stopped: still exporting after …, the Time Limit*: the Blender that exported it took longer than
    **Time Limit per File**. A long face animation can take a while: raise the limit, or set it to 0. If
    the file always stops, open it and run Export to Unreal on it to see where it hangs. The message
    names the file that holds its output.
  - *Not exported: the Blender that would export it wouldn't end with this one*: the Blender started for
    the file can't watch the one you work in (security software may block it), so it would go on if that
    one crashed. Nothing was exported. Export the file with Export to Unreal, or allow Blender to open its
    own processes.
  - *Its Blender (process …) didn't stop*: the Blender stopped (by Cancel or the Time Limit) was still
    running a minute later, so the batch went on without it. Its folder, which the message names, is
    removed once it ends, and it ends when you quit Blender at the latest. If it stays, end it in the Task
    Manager.
  - *… nothing was written (No face curves written: … has no head)*: only **Face Animation Curves** is
    on, and the character has no head. Turn on what you want written.
  - *The files are named after …: rename the rig*: the rig's name has a character a file name can't
    hold, such as `/`. Rename the rig in that file and save it.
  - *Can't put the files in …*: a file of the folder is open in another program, Unreal for example.
    Close it and export again. If the message says a file *is a folder or a link*, move it out of the
    character's folder. If it says the earlier files *couldn't go back*, they are in the folder it names:
    move them back by hand. If it says a new file *couldn't be taken out*, delete that file from the
    character's folder.
- **Batch Export: "Files would write to the same folder".** Give each file its own folder in the list.
  Nothing was written. When the names differ, one of them is a link or a junction to the other.
- **Batch Export: "A folder of the list can't be the character's own".** A link or a junction of that
  name in the Output Folder leads out of it, or a file of that name is where the folder goes. Give the
  file another folder, or move the link or the file. Nothing was written.
- **Batch Export: "The output folder //… is relative to a file".** It was set while the open file wasn't
  saved, so it has no full path. Choose the Output Folder again. Nothing was written.
- **Batch Export: "… has unsaved changes".** The open file is in the list: save it, or click **Save
  and Export All** when Blender asks.
- **Batch Export: "… also holds what this export didn't write".** Those files are in the character's
  folder from an earlier export, or were put there by hand. Delete them, or don't use them with this
  export.
- **The Output Log says the face curves come from a newer MetaHuman for Blender.** Use the
  `mfb_import_face_curves.py` from the same export folder as the JSON file: an older copy of the
  script can't read files from newer versions.
- **The Output Log shows `Usage: py …`.** The script was run without the JSON file's path: run the
  whole line from step 2.
