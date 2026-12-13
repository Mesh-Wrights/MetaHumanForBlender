# Export to Unreal

*Part of the [MetaHuman for Blender guide](HOW_TO_USE.md). Previous: [Groom Exporter](groom-exporter.md).*

Export to Unreal sends the character, its DNA and its face animation back to Unreal Engine 5.

**Open it:** in the 3D Viewport press <kbd>N</kbd>, open the **MetaHuman** tab and expand
**Export to Unreal**. It is in the sidebar only, not in the top-bar menu.

**Before you export:**

- Have **one character** in the file. The export takes the first assembled rig, by name. With
  **Selected Meshes Only**, it takes the rig that deforms the selected meshes.
- Build it with **Combine Skeletons** on in the [Character Assembler](character-assembler.md).
  With two armatures (`_body_rig` and `_head_rig`), the export finds the body rig first and writes
  no head DNA and no face animation.
- Set the scene's **frame range** to the animation you want: it is what the face curves cover.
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
     - **Skeleton:** **Full** writes every bone of the rig. **Body Only** writes the joints of the
       body DNA, with its hierarchy, and leaves out the face joints (`FACIAL_*`). Weights on face
       joints are dropped: the status bar names each mesh with vertices left without any weight.
   - **Face Animation Curves:** `<name>_face_curves.json`, plus the Unreal script
     `mfb_import_face_curves.py`. **Start** and **End** set the frames; -1 uses the scene's range.
     The curves come from the face rig run on each frame: a baked character must be un-baked first
     ([Bake](face-rig.md#bake-the-animation-for-playback-and-rendering)).
3. **Pick the output folder and click Export to Unreal** at the bottom right. The status bar says
   *Wrote … to …*.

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

## Export from a script

The operator takes the same settings as the side panel:

```python
bpy.ops.mfb.export_unreal(directory="//unreal", armature="Ada_rig", selected_only=True,
                          skeleton="BODY", dna=False, animation=False)
```

`character`, `dna` and `animation` turn the three outputs on or off. `frame_start` and `frame_end`
set the frames, -1 for the scene's.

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

## Level of detail

Unreal runs RigLogic at the mesh's display LOD. The template head has blend shapes only at LOD 0
and wrinkle maps only at LODs 0 and 1, so a head far from the camera loses them. To see in Blender
what a level of detail keeps, use **Game LOD** in the Expression Editor
([See the face as the game shows it](expression-poses.md#see-the-face-as-the-game-shows-it)).

## If something doesn't work

- **"No assembled character found".** Assemble the character with the
  [Character Assembler](character-assembler.md) first.
- **No head DNA, no `_face_curves.json`, or only body meshes.** The character has two armatures:
  assemble it again with **Combine Skeletons** on.
- **The wrong character was exported.** The export takes the first assembled rig by name: export
  from a file with only that character, or select its meshes and turn on **Selected Meshes Only**.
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
- **The face animation is too short.** Set **Start** and **End**, or the scene's frame range,
  before exporting.
- **"End frame … is before Start frame …".** Swap **Start** and **End**, or fix the scene's frame
  range. Nothing was written.
- **"…: Playing baked animation: Un-bake to edit (Face Rig panel), or turn Face Animation Curves
  off".** The character is baked, and its face rig doesn't run while it plays the bake. Click
  **Un-bake** in the Face Rig panel, export, then bake again; or export without the curves. Nothing
  was written.
- **The Output Log says the face curves come from a newer MetaHuman for Blender.** Use the
  `mfb_import_face_curves.py` from the same export folder as the JSON file: an older copy of the
  script can't read files from newer versions.
- **The Output Log shows `Usage: py …`.** The script was run without the JSON file's path: run the
  whole line from step 2.
