# Export to Unreal

*Part of the [MetaHuman for Blender guide](HOW_TO_USE.md). Previous: [Groom Exporter](groom-exporter.md).*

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
   - **Face Animation Curves:** `<name>_face_curves.json`, plus the Unreal script
     `mfb_import_face_curves.py`. **Start** and **End** set the frames; -1 uses the scene's range.
     The curves come from the face rig run on each frame: a baked character must be un-baked first
     ([Bake](face-rig.md#bake-the-animation-for-playback-and-rendering)).
3. **Pick the output folder and click Export to Unreal** at the bottom right. The status bar says
   *Wrote … to …*. The export runs the [Ready for Unreal Check](#ready-for-unreal-check) too, with the
   settings you chose: if it finds a problem, it says so, and writes the files all the same.

## Ready for Unreal Check

**Check**, under **Export to Unreal** in the panel, finds what would go wrong in Unreal before you
export. It looks at the character the export would take (**Character**, or the first by name), with the
export's default settings: every mesh the rig deforms, the **Full** skeleton and the scene's frames.

Each line is an error, a warning or fine:

| Line | What it looks for |
|---|---|
| **Characters** | Several characters in the file, and none picked in **Character**: the export takes the first by name. |
| **Skeletons** | A character assembled with **Combine Skeletons** off: the body's skeleton writes no head DNA and no face animation, the head's leaves out the body. |
| **Clothes** | Meshes the FBX writes without skinning, vertices without weights on the rig's bones, and meshes bound with Bind to Body or Bind to Garment that no rig deforms now, so no export writes them. |
| **Meshes** | A character mesh with vertices added or removed, so it no longer matches its DNA. |
| **DNA** | A DNA file that is missing or can't be read (the head and body DNA, and the one that names the morph targets), what **Validate** in the [Pose Editor](pose-editor.md) finds for RigLogic, and joints, meshes or LODs that differ from the DNA the character was assembled from. |
| **Animation** | The End frame before the Start frame, a baked character, or face keys all outside the frame range. |
| **Level of detail** | Shapes you changed in the Expression Editor that the **Game LOD** doesn't show ([See the face as the game shows it](expression-poses.md#see-the-face-as-the-game-shows-it)). |

**Select** shows what a line is about: the meshes, or, in Edit Mode, the vertices of the exported meshes
that won't follow the rig. **Fix** is there only where the fix is safe: it picks the active object's character, turns on
**Combine Skeletons** in the Character Assembler for the next assembly, or sets the scene's frame range
to the face keys. The result stays in the panel until the next check, or the next export.

**Errors and warnings.** An error means Unreal gets a character that can't work as written, or the
export leaves out a part it would write: a missing DNA, a DNA RigLogic can't run, a mesh that no longer
fits its DNA, separate skeletons, a baked character, or an End frame before the Start frame. A warning
means the export writes it, but it may not be what you meant: another character, clothes that won't
follow the body, a DNA that differs from the original, keys outside the frames, shapes the game LOD
hides. The check never stops an export: Export to Unreal stops only where it always did (no character,
End before Start, a baked character with Face Animation Curves on, the selection, Body Only without a
body DNA).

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
- **"… characters in this file: the export takes …, the first by name".** Pick the character in
  **Character**, or click **Fix** to pick the active object's.
- **"… is the body's skeleton only" or "… is the head's skeleton only".** The character was assembled
  with **Combine Skeletons** off. Turn it on (**Fix** does) and assemble the character again.
- **"Not skinned to …, so they won't move with it".** Bind those meshes with
  [Bind to Body](character-assembler.md#dress-the-character-bind-to-body), or turn their Armature
  modifier and its **Vertex Groups** on.
- **"Vertices without weights, which stay behind in Unreal".** Click **Select** to see them, then weight
  them in Weight Paint, or bind the mesh again with Bind to Body.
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
- **"Differs from the original DNA: …".** The DNA's joints, hierarchy, meshes or LODs aren't those the
  character was assembled from. Unreal can still use it, MetaHuman Creator can't take it back.
- **"No face keys in frames …: they are at …".** Set the frame range to the animation, or **Start** and
  **End** in the export, or click **Fix**.
- **"Game LOD … doesn't show … of the … shapes you changed".** At that level of detail the face has no
  such shapes: your edit shows only closer up. See
  [See the face as the game shows it](expression-poses.md#see-the-face-as-the-game-shows-it).
- **"Nothing to select: hidden or gone".** The meshes of that line are hidden, can't be selected, are
  linked from another file, or were deleted since the check. Show them, or click **Check** again.
- **"… is no longer an assembled rig: check again".** The character the Fix would pick was deleted or
  changed since the check: click **Check** again.
- **The Output Log says the face curves come from a newer MetaHuman for Blender.** Use the
  `mfb_import_face_curves.py` from the same export folder as the JSON file: an older copy of the
  script can't read files from newer versions.
- **The Output Log shows `Usage: py …`.** The script was run without the JSON file's path: run the
  whole line from step 2.
