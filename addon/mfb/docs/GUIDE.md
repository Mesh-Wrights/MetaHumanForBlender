# MetaHuman for Blender guide

Everything is in the 3D Viewport sidebar (**N**), tab **MetaHuman**, and in the
**MetaHuman** menu in the top bar (it opens each tool as a floating panel). Once a day, when
Blender's Allow Online Access is on, the add-on looks for a newer version and offers to install
it (**MetaHuman → Check for Updates** at any time; turn the daily check off in the add-on
preferences).

## Character Assembler
1. **MetaHumans Directory**: the folder with your exported MetaHumans (MetaHuman Creator's
   Export to DCC: one sub-folder per character with `head.dna`, `body.dna`, `Maps` and a
   picture). The folder is remembered between sessions. A single character's folder works too.
   DNA files with left-handed axes (Unreal's exports of an assembled MetaHuman: `left, down, front`)
   are read as their right-handed mirror and written back left-handed, as are Unreal's Default
   axes (`left, front, up`). A left-handed head works with a right-handed body. A file whose joint
   rotations use another order than XYZ is refused, and so is a head whose neck joints have other
   local axes than the body's (a head with Unreal's Default axes beside a MetaHuman body).
2. Click a character in the grid (type in **Filter** to narrow it; the refresh button looks again).
3. **Head**, **Body**, **Textures**, **Combine Skeletons** (off: two armatures, the head
   following the body).
4. **Advanced** (optional): DNA and texture paths by hand or **Load MetaHuman Folder**, name,
   LODs, single meshes, blend shapes, face board, materials, light rig, new scene, units.
5. **Assemble**. You get the armature (face joints in the hidden "Face Joints" bone
   collection), meshes, shape keys, skin weights, materials with wrinkle maps, the face board,
   eye aim controls, and live RigLogic for face and body (correctives and twist joints).

**Unreal Look** (under Character Assembler): **Simple** / **Unreal** per character swaps in preview materials
close to Unreal's and back: skin with light scattering at the size of skin, two specular lobes, a light sheen
and the cavity map on specular and roughness (base colour, normal and wrinkle maps as before); eyes with a
clear coat at the cornea's IOR and the iris sunk with a bump; wet teeth; lashes cut out by their strand mask;
hair curves on the character with Principled Hair BSDF (Cycles) in their material's colour and a stand-in for
EEVEE; eye shell, eye edge and cartilage hidden. Each slot's own material comes back on Simple, unless it was
changed meanwhile (then it stays, named). **Light Setup**: Studio, Outdoor or Dark lights (collection `MFB
Unreal Look Lights`) and a world of their own, with the ACES view transform (Unreal's tonemapper matches ACES)
and exposure 0; **Scene** gives back the world and colour settings and removes them (not your own objects in that
collection). The tools that change textures ask for Simple first. Also as **Unreal Look**
under Advanced → Build. It approximates: the export has no specular, roughness, fuzz or scatter maps, so those
are fixed values; Unreal's eye refraction is a coat and a bump here. Slower than the simple look in EEVEE: use
Simple while sculpting.
**Bind to Body** (under Character Assembler): skins the selected meshes (clothes, hair,
jewellery) to the rig with the body's weights, from the nearest point on the body. Options:
**Copy From Head Too** (face joints; Combine Skeletons), **Hair** (none, a vertex group, or whole
meshes) handed over to the `head` joint along a band from `neck_01` (0) to `head` (1),
**Influences per Vertex** (0: the body DNA's limit) and **Hide Body** (still exported). The meshes
get an Armature modifier on the rig; the character's own meshes are left alone.
**Bind to Garment** (under Bind to Body): gives buttons, pockets and belts the weights of the garment
they sit on, so they follow the cloth. Select the pieces, then the garment last. **Same Weights per
Part** (on) is for hard pieces: each separate part takes the weights of one point. Turn it off for soft
pieces. **Update** copies the weights again after the garment's are painted, for the selected pieces and
every piece of the selected garments, with each one's options.
**Clothing Correctives** (panel under the Character Assembler): pose the body, select a bound garment,
**Sculpt Garment** makes a copy in the pose (`CORRECTIVE_<garment>`), sculpt the fix, **Apply**. The fix
is a shape key named after the body's RBF pose (`lowerarm_l_in_90`; the panel lists the poses the body
is in, or the strongest is taken), added at rest through the garment's skinning and divided by the
pose's weight. The body rig plays it at its pose's weight, live; Export to Unreal writes it as a morph
target of that name (drive its curve in Unreal, e.g. with a Pose Driver). Sculpting again adds to it, and a copy
kept with **Keep Copy** adds only what is new on it; the X removes it. Refused: a pose below 0.1, a garment other
modifiers move.

**Ring Fit** (under Character Assembler): slides the selected rings onto a finger (**Hand**, **Finger**, **Segment**:
**Base**, **Middle** or **Tip**; the thumb has no middle), sized to the finger there with a **Gap** (0.3 mm), at
**Slide** between the knuckles (on the base segment, from where the finger leaves the palm), with their top (the
stone) towards the back of the hand, turned by **Turn**. Each ring is weighted fully to the segment's joint
(`ring_01_l`), so it turns with it and never stretches; several go side by side, **Spacing** apart, and one whose
middle is past the next knuckle takes the next joint. The finger is measured on the LOD 0 body at rest, by rays
from the joints' line; the ring is centred on the finger, not on that line. The ring's object is moved, turned and
scaled evenly (its mesh isn't changed), parented to the rig with an Armature modifier. **Refit** sizes the selected
rings, or all those of a selected rig, again with their options, after Body Shape changes the fingers. Rings are
exported with the character.
**Refit to Character** (under Bind to Body): copies the selected garments, made on one character
(**From**), onto another character's body (**To**), each vertex at the same distance from the skin, and
binds the copies to its rig; the garments don't change. Both LOD 0 bodies need the same faces in the same
vertex order. They are read at rest, by their Basis, each in its own rig's space and units, with the LOD 0
heads when both have matching ones. Shape keys move with the garments; modifiers and drivers that read the
first character's rig, body or head read the other's on the copies, and the modifiers' distances follow the
other's units (metres or centimetres); a collection that holds the first character's objects (a Boolean's, a
Cloth's collisions or forces) is refused. **Keep
Weights** keeps the garments' own weights (the new rig must deform with every joint they use); otherwise the
copies take the new body's, as Bind to Body gives them. A piece refit with its garment follows the garment's
copy. **Rigid Parts**: a vertex group whose separate parts keep their shape. **Loose At** (20 mm) and
**Smooth Over** (50 mm, however fine the mesh) smooth the moves of loose cloth, so that a skirt doesn't tear
between the legs. The status bar gives how much the edges stretch, and names a garment more than 100 mm
from the first skin (is From right?); then run the Penetration Report.
**Penetration Report** (under Bind to Body): counts the selected meshes' vertices under the skin
(the LOD 0 body and head meshes, hidden or not), at the current frame or over a frame range, and names the
deepest one, its depth in mm and its frame. Vertices nearest an open edge of the skin are counted
apart (ambiguous), and so are faces crossing the skin with no vertex under it. Optionally colours
the meshes at the worst frame (`MFB Penetration`, left out of Export to Unreal). That attribute is a
diagnostic: it stays the report's even painted over, so paint in an attribute of your own under another
name; running the report with Colours off removes it. The frame and the pose are given back.
**Push Out** (under Bind to Body): moves the selected meshes' vertices that go under the skin back
above it, by at least **Gap (mm)** (1 mm), and the cloth around with them over **Falloff (mm)** (20 mm), as
one smooth bulge: split seams stay closed and separate pieces follow. Never those of the **Protect**
vertex group. With **Crossing Faces** on, faces that cut through the skin with all their vertices outside
it are pushed out too, along their normal by their corners, in up to six rounds (a round that doesn't
help is given back); one that crosses a thin part edgewise (an ear) asks no move. At the current frame, or
each vertex at its deepest frame of a **Frame Range**. One undo step; the report on the armature and
its colour attribute are refreshed. For meshes bound with Bind to Body (one Armature modifier, plain
linear skinning) or not bound at all (current frame only); any other is left out, by name, and the rest
are pushed (the reasons are in the Info log). With Subdivision or Solidify off in the viewport, the mesh
itself is pushed: what they render around it can still go under.
**Layer Check** (under Bind to Body): select the inner garments, then the outer one last (active). Finds the
inner vertices that poke out through the outer garment, at the current frame or over a **Frame Range**: how
many, the furthest one in mm and its frame, stored on the outer garment (`mfb_layer_report`); optionally
colours the inner garments (`MFB Layer Check`, left out of Export to Unreal). The outer garment's faces must
face out; where it doesn't cover a vertex (past its hem, cuffs or open front) the vertex is uncovered, not
checked, unless it lies beside the cloth within 45 degrees of its normal. An outer garment inside out, or the
selection the wrong way round, is refused, and so is a Solidify on it. **Push In**: Push Out's move against the
outer garment turned inside out: the inner vertices that poke out go back under it by **Gap (mm)**, the cloth
around with them; **Move: Outer Garment** moves the outer garment out over them instead. What moves must be a
garment Push Out can push; the other is read as it shows (shape keys included). The layers are measured again
for the report; one undo step.
**Hand Contact Check** (under Bind to Body): finds where the character's fingers go into its face (the LOD 0
head mesh), its body, its other hand or the selected props, at the current frame or over a frame range. The hands are
the LOD 0 body's vertices its hand and finger joints weight most; each hand is measured against the skin without its
own forearm (elbow down), and against each prop. A contact is one part (a finger or the palm) of one hand in one thing
over frames in a row, deeper than **Min Depth (mm)** (0.5 mm): the panel lists the deepest 20, the Info log all of
them, with the depth and the deepest frame. Vertices nearest an open edge are counted apart, never as contacts.
Clicking a contact goes to its frame and colours its vertices on the body (`MFB Hand Contact`, left out of Export to
Unreal; the next check removes it). The report is stored on the armature (`mfb_hand_contacts`); the frame and the
pose are given back. It only reports: fixing means changing the animation.
**Find Covered Skin** (under Bind to Body): marks the LOD 0 body's skin that the selected garments
cover, in the vertex group `MFB Hidden Skin` (1 = hidden), for Export to Unreal to write the mask Unreal
removes it with. Select the whole outfit but its see-through garments, in the rest pose.
**Max Distance**: how far a garment still covers; **Start Depth**: how far it may go under the skin;
**Margin**: the band of skin kept along the garments' edges. Garments are read without their modifiers other than Armature. Correct the mark in
Weight Paint, and check cuffs, neckline, waist and see-through parts in other poses. Run it again after
you reshape a garment: the earlier mark's group stays beside the new one (`MFB Hidden Skin.001`) unless
**Replace** is ticked.
**Nails and Palms** (under the Character Assembler): paints nail polish (**Plain**, **French**, **Two Colour**,
**Chipped**, **Natural**) on the **Fingernails** and **Toenails**, and tints the **Palms** and **Soles**, on a copy of
the body's base colour texture: `<material>_nails_basecolor.png` in `textures/` next to the .blend, which the body
material shows through an added node. The nails are found on the character's own LOD 0 body at each Apply, from its
finger and toe joints, skin weights and UVs; nothing comes from Epic's textures. **Coverage**, **Tip** and **Accent
Nails** shape the polish; **Gloss** sets its roughness in Blender through the nail mask
(`<material>_nails_mask.png`). Each Apply paints from the original texture. When Neck Seam Match or Hand Detail
changes that one, the nails are painted again on top. **Restore** removes the added nodes;
`Body_Basecolor` is never overwritten. Export to Unreal writes the painted texture and the mask beside the FBX:
the colour reaches Unreal, the gloss doesn't.

**Extra Bones** (under Character Assembler): bones of your own on the character (ears, horns, a tail, a
ponytail), out of the DNA files. **Add Bones** with a preset (Ears, Horns, Tail, Ponytail, Custom): name
(`<name>_01`..., `_l`/`_r` for a pair), the joint it hangs from, bones, length, start (from the joint, or
the 3D cursor), direction, curl, pair. **Bind Selected** skins the selected meshes to a chain by how far
along it each vertex is (the part before its start on its joint; **Blend** 0 for rigid pieces); for a pair
by the side of the character. **Drive** turns a bone with a face expression's raw attribute (degrees at
1). **Remove Bones**: the bound meshes follow its joint. The bones go with their joint when Body Shape
moves it. Export to Unreal keeps them with Body Only too and, with **Extra Bones Part**, writes their
meshes to `<name>_extra_part.fbx` (the skeleton plus the extra bones) for a component of its own in
Unreal (Copy Pose From Mesh from the body).
**Make Garment LODs** (under Bind to Body): makes `<garment>_LOD1` up to the body's last level (LOD 3 for the
MetaHuman body) of each selected bound garment, in the character's `<name>_LOD<n>` collection (made and hidden if
missing). Each copy is reduced by Decimate to a share of the faces (**LOD n Keeps**; by default what the body's own
levels keep), with **Keep Seams and Borders** holding the vertices on open edges, UV and marked seams and material
edges where they are. It takes the full garment's weights; a joint the body DNA drops at that level gives its weight
to the nearest joint above it that stays, then the weights are cut to the level's joints per vertex (**Influences per
Vertex**, 0: the body DNA's). With **Push Out**, vertices under that level's body (assembled, else from the body DNA)
go above it by **Gap (mm)**. No shape keys on the copies; making them again replaces them. Export to Unreal writes
them with **LOD Files**.

**Nail Maker** (under the Character Assembler): **Make Nails** puts a nail mesh on each nail bed of the
**Fingers**, the **Toes** or **Both**: a **Shape** (**Natural**, **Round**, **Square**, **Almond**, **Stiletto**,
**Coffin**), a **Length (mm)** past the tip, a **Thickness (mm)** (thinner at the cuticle), a **Curve** that arches
the free edge down and across, and a **Gap (mm)** above the skin. The beds are measured on the character's own LOD 0
body at rest (Basis, skin weights, finger and toe joints), so any MetaHuman body fits. You get `<rig> Fingernails`
and `<rig> Toenails`, bound to the rig, each nail weighted fully to its last joint (`index_03_l`, `bigtoe_02_l`...),
with the `MFB Nails` material and the same UVs on every nail (top left half, underside right half, edge along the
bottom). Making them again replaces those nails in the same object and keeps its material. Export to Unreal writes
them with the character (Body Only and Selected Meshes Only too). Check
long nails in a fist with the Penetration Report.
**Garment Atlas** (under Bind to Body): packs the selected garments into one material for Unreal, one
draw call. Their UV islands go into one square, at the same texels per metre of surface, turned to fit and
**Margin** texels apart, in a new UV map `MFB Atlas`; their textures are copied texel by texel into one image
per map (**Base Color**, **Normal**, **Roughness**, **Metallic**, **Opacity**), saved next to the .blend in
`textures/` (or packed into an unsaved one), and a new material shows them. Each material must be one
Principled BSDF whose inputs are plain values or images read through the mesh's UVs (also through a Mapping
node, Separate Color, or a tangent-space Normal Map); anything else is refused by name. Normal maps turn with
their islands; **Normal Map for Unreal** writes them green down and the material flips them back. Without
Opacity, see-through garments are left out and named. **Keep Stacked Islands** keeps the halves of a mirrored
garment on the same texels. The status bar names a garment that keeps less than half its texels per metre.
Modifiers other than deforming ones, shared meshes and the character's own meshes are refused. **Restore**
gives the old materials, slots, faces' slots and UV maps back, also after saving. Export to Unreal writes
`MFB Atlas` as the first UV map, in the garment's LODs too; make those again after packing or restoring.

**Keep My Edits** (under the Character Assembler): puts your Blender edits on a newer export of the same
character from MetaHuman Creator. Pick the **Character** and the **New Export** folder, click **Find Edits**
(the neutral, each expression, the skin weights, each ticked), untick any you don't want, and click
**Reapply**: it writes `<name>_kept.dna` next to the .blend file with your edits added as differences (the new
export's changes stay; on a vertex you weighted again, your weights replace the new export's), and fills the
Character Assembler with it. Click **Assemble**. Export the new version to another folder than the one the
character was assembled from: a new export written over it is refused. A character first edited with an earlier
version has no fingerprint to check that by: tick **Original Unchanged** only if no export was written over its
original. Save the .blend file before Reapply. Joints, solvers or poses you added, twist/swing setups, Pose
Editor settings and the list of Edit Layers aren't carried; the list says so.

## Face Rig
- **Face Board / Raw Attributes**: animate the board knobs, or the raw control attributes on
  `FACIAL_C_FacialRoot` (the curves Unreal reads).
- The face board stands beside the head. Select it and switch to Pose Mode; the knobs are yellow.
  Each knob sits over the part of the face it moves (brows, eyes, nose, mouth, jaw, neck). The panels
  on the left hold sticky lips, lip shapes (towards, purse, funnel) and lip tension (bite, press,
  tighten). The panels on the right hold the tongue, lips together and press, and cheeks blow. The
  **TWEAKERS** head holds the fine controls: face scrunch, eyelashes, eyelids, nasolabial, lip
  thickness, roll, corner sharpness, push/pull, teeth, lip shift, lips towards teeth and the mouth
  corners. Each frame shows how far its knob can move.
- **Eyes Look at Aim**, **Board/Aim Follows Head**, **Key Face**, **Reset Face**.
- **Import Live Link Face**: keys a take of Epic's Live Link Face iPhone app (its `.csv` file) on the
  character: the 52 ARKit values go on the face root's raw attributes, one key per frame at the
  scene's frame rate, through our own mapping table (Save Mapping File writes it as JSON to edit and
  choose as the Mapping File), and the face is set to Raw Attributes. The head turn goes on the
  `neck_01`, `neck_02` and `head` bones (on a split skeleton, the body's). Options: Start Frame, Head
  Turn, Eyes, Neutral (a frame at rest taken off the take), Smooth, a Strength per region, Mirror,
  Set Frame Range, Timecode Rate. Dropped samples are filled in; keys within the take's frames are
  replaced, the others kept, and a control without a key goes to neutral; one undo takes it back.
- Tools that add keys (Key Face, Import Animation, Import Live Link Face, Import Lip Sync, Retarget, Apply
  and Key, Grip with Key, Key Sliders, the bakes of the Body Animation Controls and Finger Controls) refuse
  the hand range-of-motion animation, an action that also plays elsewhere and one from a linked file, and say
  what to do.
- **Blink and Eye Life**: keys natural blinks (fast close, slower open, random intervals around
  **Blinks per Minute**, some half blinks, optional **Double Blinks**) and small eye jumps with slow
  drift (**Eye Movement**: None, Subtle, Lively) over a frame range, from a **Seed** (the same seed
  gives the same take). The keys animate three properties of the rig (`mfb_life_blink`,
  `mfb_life_look_x`, `mfb_life_look_y`) in an `MFB_life_<rig>` action on the **MFB Blink and Eye
  Life** NLA track, and the rig adds them on top of the board, the eye aim or the raw attributes: your
  keys stay, and the track mutes or is removed in one click. Blinks you keyed yourself are kept clear;
  **Blink on Head Turns** adds one as the head starts a fast turn. Add again replaces the keys inside
  the range only. Export to Unreal's face curves and Bake Rig Animation carry them.
- **Import Lip Sync**: keys the mouth shapes of a lip sync tool's file on the character: Rhubarb Lip
  Sync's TSV, JSON or XML, or a Moho switch file (`.dat`) from Rhubarb or Papagayo. The add-on ships
  no tool and runs none: the user runs one and imports its file. Each mouth shape is a face board pose
  from the mouth shapes table (the built-in `data/lip_sync_shapes.json`, or the user's **Shapes
  File**), keyed on the board's knobs in Face Board mode or the raw attributes in Raw Attributes mode;
  only the controls the shapes use are keyed. Shapes cross-fade over **Smooth** frames, scaled by
  **Strength**, from the **Start Frame**; keys go where the curve bends, with auto clamped handles.
  **Add Sound** puts the recording in the Video Sequencer. **Lip Sync Shapes** (under the Face Rig
  panel): **Show Shape**, **Store Shape** (the board's mouth into the Shapes File), **Save Shapes
  File**.
- **Bake Rig Animation**: keys what the face and body rigs give on every frame of the scene's range
  (driven bones, head shape keys, wrinkle values) in `MFB_bake_*` actions played by **MFB Bake** NLA
  tracks, so playback and rendering need no rig running. Your own keys stay. A baked character
  plays its bake and its rigs stop (*Playing baked animation: Un-bake to edit*): the controls don't
  move it, and the editors, the game LOD preview and the face-curve export refuse it. **Un-bake**
  removes the bake and runs the rigs again; bake again after editing. <kbd>Esc</kbd> stops a bake
  and changes nothing.
- Dark marks along the eyelid crease when the eyes close: assemble the character again. Characters
  assembled with 1.0.7 or earlier keep normals of the DNA that point into the skin when the face folds.

## Expression Editor
- **Neutral Pose**: edit or sculpt the head's Basis, then **Apply Neutral**. Joints follow
  (least-squares matching; the joints the head shares with the body stay, and so do those inside
  the eyes and teeth unless **Eyes and Teeth Follow** moves them) and lower LODs are updated. The
  lashes and the other small parts on the skin follow it; **Eyes and Teeth Follow** moves the
  eyeballs, teeth and tongue with the lids and lips too. **Neck** says what
  gives way where the head meets the body: on **Keep Seam** the head's neck edge stays on the
  body's, at every LOD; on **Body Follows**, to reshape the neckline on purpose, the
  body's goes where the head's is, and both DNAs are written together; on **Free**, neither.
  **Neutral From Mesh** takes the neutral from a mesh with the head's LOD 0 topology (a wrapped scan,
  say), or, with **Any Topology**, from any head (a sculpt, a scan, a generated model): place it over
  the character's, click **Place Landmarks** and then the points it asks for (left and right are the character's; <kbd>Enter</kbd>
  finishes), then **Neutral From Mesh**. The head is wrapped onto it, with its eyes, teeth and
  lashes (the joints inside the eyes and teeth go with them, even with Match Joints off, but the
  lower lip's turn, which sits on the jaw's hinge and stays with the jaw), and the
  status line gives the fit and whether the eyes and mouth still close. **Face
  Region Only** leaves out the skull, for a head with hair. Correct the landmarks and click again:
  the new wrap replaces the last one. The empty icon next to **Place Landmarks** places them at
  the selected empties named after their keys (see *Landmarks* below; **Replace** removes the
  others). **Fit Report** measures how far
  the head's neutral lies from a reference mesh of any topology, over the front of the face: median,
  90th percentile and largest distance in mm, and, with **Colour the Head**, the distances on the
  head (Solid shading, Color > Attribute). **Region to Vertex Group** makes the measured region a
  vertex group, `MFB Fit Region`, to paint. **Eyes and Mouth Fit** (a sub-panel on this tab):
  **Check Eyes and Mouth** measures how the lids sit on the eyeballs and the lips over the teeth, at
  rest and in the blink, look and lip poses, against the DNA the character was assembled from (or
  a **Reference** picked), and lists per lid and lip the worst gap and overlap beyond it, in mm,
  with the pose; a line clicked shows its pose and colours the head (blue a gap, red an overlap).
  **Fit Lids** gives the lids the reference's distance to the eyeballs at rest, as a neutral edit:
  the joints and lower LODs follow, the eyeballs stay. **Transfer Texture** bakes the base colour of the
  selected meshes (a painted head conformed onto this one) onto the head's UVs, within the face
  region or an `MFB Texture Region` vertex group, into a new texture the head material shows
  through a few added nodes; where no source lies within the ray distance, the head keeps its own
  colour. The wrinkle maps keep working, `Head_Basecolor` is never overwritten, and **Restore Base
  Colour** removes the added nodes. **Neck Seam Match**, under it, makes the head's and the body's
  base colour meet at the neck without a line: **Check** measures how far they differ along the
  seam and colours the band on both meshes (`MFB Neck Seam Difference`); **Match** changes a copy
  of the body's texture (or the head's, with its wrinkle colour maps, or both halfway) by a gain per
  colour channel, the whole difference at the seam fading out over the **Band**, measured across
  the mesh. The copy is saved in `textures/` next to the .blend and the material shows it; no file
  is overwritten, and **Restore** shows the originals again. What Hand Detail, Wrinkle Maps and Nails
  and Palms did to the same textures stays, in any order. Normal, roughness and specular maps
  stay as they are.
- **Expression Poses**: pick an expression, **Sculpt Expression**, sculpt the copy, **Apply
  Sculpt**. The sculpt becomes the expression's corrective shape. Propagation can keep the
  combination shapes as they were (locked expressions are never changed). It keeps each
  combination's own pose, but not a pose where two of them fire with no shape for both: the
  panel counts those (*Can't keep N combined poses*), and its button lists them. **Apply From Mesh**
  takes the shape from any mesh with the head's LOD 0 topology; **Apply Collection** applies a
  collection of them, each named after its expression (`<expression>` or `SCULPT_<expression>`, or
  an `mfb_expression` property with the full name), expressions before the combination shapes that
  fire in their pose; nothing changes unless every mesh can be applied. To calibrate from scans:
  neutral (with Match Joints), skin weights, then expression shapes. **Mirror** copies the
  selected expression's movement to its partner on the other side (`mouthCornerPullL` to
  `mouthCornerPullR`), in the direction picked next to it, **Strength** times; for an expression in
  the middle, such as `jawOpen`, it reads **Make Symmetrical** and copies one half of the face onto
  the other, whole. The face must be at rest (head and neck not turned). **Mirror All Changed**
  mirrors every expression on that side that differs from the DNA the head was assembled from,
  which must still be at its path. The left/right vertex pairs follow the head's faces, not its
  shape. Sculpting, applying and mirroring need the head's Armature modifier on, alone and as
  the DNA skins it. Mirror turns the head's other modifiers and its Shape Key Lock off while it
  works, and refuses a pose where the head still doesn't move as its DNA does. **Expression
  Transfer** (a sub-panel) copies the selected expression, or every one sculpted on it, from
  another MetaHuman of the same version picked under **From**, fitted to this face: each vertex's
  movement turned with the skin and scaled to the size of the face around it (**Fit**), **Strength**
  times, with the source's joint movement or this face's own (**Copy Joints**).
- **Edit Layers**: each Apply Sculpt, Apply From Mesh, Mirror, Apply Collection and Transfer adds a layer
  (the expression's name and the date). Tick a layer off, or set its **Strength** (0 to 2), then
  click **Apply Layers**: the face is what it was before the layers plus each layer that is on.
  **Revert** undoes changes not applied, **Merge Down** joins the selected layer with the next one
  (the face doesn't change; both must be on, with a strength above 0), **X** removes a layer and what
  it adds. Double-click to rename. Saved in the .blend file; Export to Unreal warns about changes not
  applied. A sculpt made on top of a layer keeps only what it changed.
- **Wrinkle Maps** (Expression Poses): pick an expression, **Sculpt Wrinkles** makes a detailed copy
  of the head in its pose (`WRINKLES_<expression>`), sculpt fine wrinkles on it, **Bake**. The detail
  goes into the normal wrinkle maps the expression drives (and, with **Darken Colour**, darkens the
  colour wrinkle maps in its creases), only where their masks cover, over what they already have.
  The results are new images in `textures/` next to the .blend, shown by the head material at once;
  the originals are never overwritten, and **Restore Wrinkle Maps** puts them back. **Green
  Channel**: **Unreal (Y-)** for MetaHuman's own textures. Baking the same copy again replaces its
  last bake. Wrinkle maps show at LOD 0 and 1 only.
- **Skin Weights**: weight-paint, then **Apply Skin Weights**.
- **Joints Matching**: fit joints to the current neutral; copy joint motion between expressions.
- **Character Blend** (under Expression Editor): mixes other characters' faces into the Head Rig's,
  with a mix per region (head shape, jaw, mouth, nose, eyes) that fades into the next (**Soft
  Edges**). The others are head rigs of the same MetaHuman version; their neutral comes from their
  DNA, lined up with the base at the neck. **Preview** shows the blend on the head's Basis, **Back
  to Base** takes it off, **Apply Blend** makes it the neutral as Neutral From Mesh does, with the
  Neutral Pose tab's Match Joints, Update Lower LODs, Eyes and Teeth Follow and Neck. The base
  keeps its own expressions. **Regions to Vertex Groups** puts the regions in `MFB Blend <Region>`
  vertex groups on the head; while one exists, the blend uses its painted weights.
- **Game LOD**: see what each expression still moves (shapes, joints, wrinkle maps) at the level
  of detail the game shows, and **Preview** the face at that level. Sculpting, and changing the
  head's DNA or exporting geometry in the Pose Editor, end the preview.
- **Pose Stress Test** (a sub-panel): runs the face's expressions, combinations and neck poses,
  and the body's joint poses, against the DNA from before your edits (or a DNA picked under
  **Compare With**), and lists the poses where the skin stretches, is crushed or turns inside out
  at least **Limit** times worse, the worst first. Click a line to see the pose, coloured on the
  head or body (`MFB Stress`, left out of Export to Unreal); **Rest Pose** puts it back.
- Branch selection, isolate, colours, previews of downstream shapes, bookmarks (with eye and
  full-face presets), range-of-motion animation, settings files, **Save MetaHuman DNA**,
  **Export FBX** (Y-up or Z-up).
- **Contact Sheet**: renders the bookmarks, the changed expressions or all of them into one labelled
  image next to the .blend file, through a camera you pick, in EEVEE or Workbench: the edited face
  only, or the original DNA's next to it (the DNA the head was assembled from, or another DNA file
  of the head). The original tiles run that DNA's rig with its shapes in the head's shape keys;
  the face, the shape keys and the render settings are given back afterwards. Esc stops it.

### Landmarks (Neutral From Mesh, Any Topology)
Place Landmarks needs clicks in a 3D Viewport. From a script or in background mode, set them with
`wrap.set_landmarks(obj, {key: (x, y, z)}, space="LOCAL")` (from `bl_ext.user_default.mfb.blender`;
`space="WORLD"` reads the points through the object's `matrix_world`). It replaces the landmarks
placed before and returns the needed keys still missing, `[]` once they are all there (Neutral From
Mesh still checks where they are). A wrong key or point, or in `"WORLD"` an object scaled to
nothing, raises `ValueError`; an object that isn't a mesh, or points that aren't a mapping,
`TypeError`; nothing changes then. `bpy.ops.mfb.expr_wrap_from_empties()` places them at the
selected empties instead, keeping those no empty names unless `replace=True` (off again at the next
run), and puts what is still needed, and the empties it left out, on the status line. They are
stored on the object as `mfb_wrap_landmarks`, `{key: [x, y, z]}` in its own space (copied to another
head, they land in the same place only if both have the same transform), and Neutral From Mesh
moves each to the nearest point of its surface. Left and
right are the character's. The three *open mouth* points go together: all three, or none.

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

## Photo Match
Line up a camera with each photo of a person, to sculpt their likeness. Pick the head's LOD 0 in
**Head** (empty: the Expression Editor's head), **Add Photo** (a camera with the photo as its
background image, in the **Photo Match** collection; the render takes the photo's size), then
**Place Points** and click the points it asks for on the photo, in the camera view (left and right
are the person's own; arrow keys skip, <kbd>Delete</kbd> removes, <kbd>Enter</kbd> finishes). From
5 points (4 with **Keep Lens**) the camera's place and focal length are solved after each click,
and the fit is given in pixels. **Solve Camera** solves again, after sculpting say. **Opacity** and
the menu next to it fade the photo over the head or put it behind. Click a photo's name to look
through its camera. Each point is a vertex of the head's LOD 0 (their keys and vertices
are on the guide's Photo Match page). From a script: `photo_match.add_photo(context, path, head)`,
`photo_match.set_points(camera, {key: (u, v)})` in pixels from the photo's top-left corner, then
`bpy.ops.mfb.photo_solve()`. Only use photos you have the right to use; nothing leaves the
computer.

## Body Shape
Resculpt the body's LOD 0 mesh (its Basis; same vertices), go back to Object Mode, then **Apply
Body**: the body DNA gets the shape.
- **Match Joints**: the joints of the arms, hands, legs and feet move with it, so limbs can get
  longer or shorter. The joints of the torso, shoulders, hips, neck and head stay, as does the
  edge of the neck, which meets the head (a sculpt that reaches it fades out over 2 cm, or more if
  it moved the edge by over 1 cm).
- **Update Lower LODs**: they get the same change.
- Warnings tell when the shape moved around joints that stay, when a limb turned (its joints keep
  their orientation), and which bound clothes to fit again.
- **Body From Mesh** takes the shape from another mesh with the body's LOD 0 topology, in the same
  vertex order (a sculpt from another application, a scan wrapped to the body): pick it in the field
  next to the button. It becomes the body's Basis, then Apply Body runs. It is read as it shows, in
  world space.
- **Hand Range of Motion** (a panel inside Body Shape): **Make Animation** keys an animation that
  bends the hands on a new action (`<armature> Hand ROM`), one pose after another, each from the rest
  to the pose and back over **Frames per Pose**, from the scene's start frame; the end frame follows.
  **Hand**: Left, Right or Both (together). **Include**: **Finger Curl and Push** and **Wrist** take
  the angles of the body DNA's own hand correctives (RBF poses of the hand and finger joints), so each
  is reached at full weight: on a MetaHuman, each finger curled and its knuckle bent back, the wrist
  down 90° and up 20° and 90°. Correctives made in the Pose Editor count too; twist solvers (`_half`)
  don't need a pose. **Spread**, **Fist**, **Thumb Across** and the wrist toward the thumb and the
  little finger come from the hand's rest frames. The character's own action is set aside (kept by the
  add-on) while it plays; **Remove** deletes the animation and gives back that action, the hand
  joints' rotations and the end frame (an animation you edited is kept in the file). Run the Penetration
  Report over its frames to check gloves and rings.
- Each apply writes a working copy of its own, so undo gives back the DNA too.

**Finger Controls** (under Body Shape): **Add Finger Controls** puts sliders on each hand, custom
properties of `hand_l` and `hand_r` that key like any property: **Curl** (−0.25 to 1) and **Spread**
(−1 to 1) per finger, **Fist**, **Spread All** and **Thumb Across**. A Curl bends a finger's three
joints together, the last two a little less than the first; a hand slider adds to the finger's own, up
to its range. The axis each joint turns on is read from the body's joint frames. Each turn is a
Transformation constraint (`MFB Finger …`) driven by a plain expression, so it plays with the add-on
off; it comes after the joint's own rotation, so keys and a Hand Pose Library pose on the fingers add up
with the sliders. The body rig reads the turned joints: the hand's helper joints follow. **Key Sliders**
keys them all at the current frame. **Bake to Bones** keys the finger joints on every frame of the
scene's range with what the sliders give (once, without keys, when nothing of the hands is animated),
then removes the sliders; do it before exporting the animation. **Remove** takes them off without
baking.

**Grip a Prop** (under Body Shape): place the hand on an object, select the object and the character,
then **Grip**. Each finger picked (thumb, index, middle, ring, pinky) curls toward the palm until its
skin is the **Gap** (mm) from the object's surface, the thumb last: its three joints close together,
and when a segment touches, its joint and the ones before it stop while the next keep closing. Only
each finger's own vertices of the LOD 0 body are measured, against the object as it shows; once set,
the body rig runs and a finger its knuckle bulges take past the Gap opens back to it. A finger that
starts in the object opens out of it first. **Hand**: the nearer one, or left or right. **Parent Prop
to Hand** parents the object to the hand bone where it is; **Key** keys the finger joints at the
current frame; with both, the hand holds the object from that frame to the one you **Release** it at (a
keyed Child Of constraint, `MFB Grip`), and before it stays where it was, after where it was let go.
**Release** gives the hand its pose before the grip and the object its parent. One
frame at a time; fingers don't collide with each other. Gripping another prop with the hand releases the first.

## Hand Poses
Pick a pose (Rest, Relaxed, Fist, Point, Open, Pinch, Thumbs Up, Cylinder, Ball or Flat Grip, then
your own), the hand (**Left**, **Right**, **Both**: the other hand gets it mirrored) and a
**Strength** (from the hand's current pose: 1 gives the pose), then **Apply**, or **Apply and Key**
to key the finger joints' rotations at the current frame. Only the 15 finger joints of a hand turn,
from their rest pose in their own frames, so a pose works on any MetaHuman body; the live body rig
moves the hand's helper joints. **Save Pose** stores a hand's pose in your pose file
(`hand_poses.json` in Blender's config folder, or the file picked in the panel); **Remove**,
**Export Poses** and **Import Poses** (JSON, to share) change that file at once, without undo.

## Retarget
Plays a Mixamo, BVH or mocap clip on the body. Import the clip with **File → Import** (Motion Capture
(.bvh) or FBX), pick its armature as **Source** and the character as **Target**. Picking the Source
picks the bone map preset that fits its names (**Mixamo**, **BVH (CMU)**, **Rokoko**, **Unreal
Mannequin**); edit any row, tick **Unmapped Only** to see the joints without a bone, and **Save** or
**Load** a map as JSON. **Match Rest Pose** poses the character in the clip's rest pose, to check the
map (not keyed). **Retarget** keys the body's main joints on every frame of the clip, in the
character's own action: each joint turns as its clip bone turns from its rest pose, after the clip is
turned to face the way the character faces, so T- or A-pose and bone axes don't matter. The twist
and corrective joints follow through the body rig. **Scale Root Motion** scales the hips' motion by
the legs' length; **Keep Feet on Ground** keeps the lowest foot as high above the floor as the clip's;
**Fingers and Toes** off leaves them as they are. The animation plays in Blender: Export to Unreal
writes the character FBX without it.

## Hand Detail
**Sculpt Hands** makes `HANDS_<character>`: the faces the hand and finger joints move, at rest,
subdivided by **Detail Level**, with the body's UVs and an empty colour attribute to paint on
(`MFB Hand Paint`); the body hides. Sculpt (and paint) it, then **Bake**: two Cycles normal bakes,
of the sculpt and of the same copy unsculpted, give only the sculpted detail. It goes into the
body's normal map (**Strength**, **Green Channel**), its cavity map (**Cavity**: a three-channel map
gets creases in red and ridges in green, a grey one darker creases), and the paint into the base
colour, faded across the wrist by the skin weights; the rest of each texture stays as it was. The
results are new images in `textures/` next to the .blend, shown by the body material; baking the
copy again replaces its last bake. Painted nails stay on top. A 16-bit texture gives a 16-bit result.
**Restore Body Textures** puts the originals back. The detail is
static, and Export to Unreal doesn't write textures: import them over the body's in Unreal.

## Hand Shape
Sliders under Body Shape reshape the hands of the body's LOD 0 mesh at once: **Finger Length** (and
**Index**, **Middle**, **Ring**, **Pinky** on top of it), **Thumb Length**, **Knuckle Size**, **Finger
Thickness**, **Palm Width** and **Palm Length**, on **Both** hands, **Left Only** or **Right Only**.
Each finger segment scales along its own bone from its knuckle, the palm from the wrist; the skin
follows the joints it is skinned to. Then **Apply Body** (Match Joints and Update Lower LODs on)
moves the finger joints and updates the lower LODs. The sliders count from the hands the body had
when one was first moved, also after Apply Body; a sculpt made since is kept. **Reset Hands** puts
them back to 1. Animations made for the old hands aren't retargeted.

## Body Game LOD
Inside Body Shape. Set **Body LOD** to the level of detail the game shows the body at: the report gives, per body
part, how many of LOD 0's joints, helper joints (correctives and twists) and RBF correctives it keeps (LOD 2 of a
MetaHuman body: no finger helper joints, no finger correctives). **Preview** shows that LOD's body mesh (built for the
preview if the character wasn't assembled with it, left out of the export), run by the body rig at that LOD; helper
joints it doesn't move go to rest. Click it again to go back; every bone gets its pose back. It shares one preview with
the face's Game LOD (starting one ends the other), and the Expression Editor has the same row for a character with one
skeleton. Pose Editor edits of the body and Apply Body end it.

## Pose Editor
- **Unpack RigLogic** for the body (or the neck correctives of the head).
- Pick a solver and a pose; **Edit Selected** poses the drivers and holds the rig still; move the
  driven joints; **Update**. Create, rename, delete, mirror, in-betweens, copy/paste, multiplier,
  mute, driver and driven joints, solver settings.
- Swing/twist setups: select the twist bones, then the driver bone last, **Twist Setup**.
- Find and replace names, **Validate for RigLogic / MetaHuman Creator**, log, **Export DNA**
  (all, selected solver only, with geometry).
- **Hand Corrective Poses** (a panel inside the Pose Editor, Body): **Add Hand Poses** puts finger
  spread, thumb across the palm and wrist side-bend poses on the body's own solvers, left and right,
  with nothing driven yet. **Edit Selected** one, **Sculpt Hand** copies the posed body, sculpt the
  hand on the copy, and **Fit Helper Joints** finds the helper joint moves (location, rotation,
  scale, within the limits you set) that best match the sculpt and stores them as the pose's driven
  joints. **Mirror to Other Hand** copies the pose through the joints' rest frames.

Each edit writes a new working copy of the DNA next to the .blend (`<name>_edit.dna`, then
`<name>_edit_2.dna`…), which the live rig reads. A copy is never written again, so <kbd>Ctrl+Z</kbd>
gives back the DNA with the scene, and **Save Copy** or a `.blend1` backup keeps the DNA it was saved
with. Copies add up (50 to 65 MB each for a MetaHuman Creator head) and are never deleted by an edit:
**Clean Up DNA Copies** moves the ones no file uses any more out of the way. The armature's custom
properties name the DNA files it uses: `mfb_head_dna`, `mfb_body_dna`, `mfb_dna_path`, those ending in
`_original` and `mfb_wrap_from`.

## DNA History
- **Save Version** copies the character's head and body DNA, with a note, into `DNA History` next to the
  .blend file (save it first). The character carries an id, so a copy of it, or the .blend saved under
  another name in the same folder, sees the same versions. A version's files are never written again.
- **Restore** puts the chosen version back on the character in the scene, offering to save the current
  state first (on by default): the neutral and the normals, the DNA's shape keys (changed, added or
  removed by an edit), the skin weights of the DNA's joints and the bones' rest positions (on one skeleton,
  a joint the head and body share follows the body) and the Edit Layers list as it was then; a layer made
  since stays in it, off. Your own shape keys keep their offset from the
  neutral; your vertex groups, animation and clothes stay. All or nothing; <kbd>Ctrl+Z</kbd> takes it
  back. A Basis not applied yet isn't in a version, and a restore replaces it: Save Version and Restore
  say so.
- Refused, with the reason: a mesh whose topology changed, mesh data shared with another object, a version
  that lost a file, a baked character, a pose being edited.
- **Delete** removes a version and its files, after you confirm. **Save As** keeps a version too, but
  going back means reopening that .blend file.

## Body Animation Controls
Select the character (its armature, a mesh of it, or its controls), then **Add Animation Controls**:
`<name>_controls`, an armature of its own, opens in Pose Mode. Feet and hands in IK (`CTRL_foot_ik_*`,
`CTRL_hand_ik_*`) with knee and elbow targets, FK chains for the arms and legs, and `CTRL_root`,
`CTRL_body`, `CTRL_hips`, `CTRL_chest` (bends the spine, a fifth at each joint), `CTRL_neck`, `CTRL_head`,
`CTRL_clavicle_*`, `CTRL_toes_*`; no finger controls. The body's 26 main joints follow them by **Copy
Transforms** constraints named **MFB Controls**; the twist and corrective joints stay with the live body rig,
which reads the joints as the constraints leave them, so the correctives see the final pose. **To FK** / **To
IK** switch a limb with the pose kept (the slider is the switch: 1 IK, 0 FK; keyed with Auto Keying).
**Bake and Remove Controls** keys the joints on the scene's frame range in the character's own action, then
removes the controls; **Remove Controls** removes them without keys. The skeleton and DNA never change, and the
controls stay out of Export to Unreal; bake before exporting Body Animation. Remove the controls before Body
Shape's Apply Body with Match Joints; the Pose Editor's Edit Selected refuses drivers the controls move.

## Groom Exporter
Lists hair Curves objects. Set group IDs, names and guides, then **Export** Alembic with
Unreal's groom attributes (cm, Y-up by default). Every strand carries its group's name
(`groom_group_name`; the group ID when it has no name), which Unreal shows as the group's name. Presets save and load the settings.

**Strand Look** (inside the Groom Exporter) sets the active hair's look on the selected hair:
width tapering from **Root Width** to **Tip Width** after **Taper Start**, colour from **Colour** to
**Tip Colour** with a per-strand **Variation** and a share of **Greys**, roughness from root to tip with
a per-strand variation, and clump IDs from the **Nearest Guide** root, Blender's clump node
(`guide_curve_index`) or a **Count** of clumps. It writes the attributes `radius`, `color`, `roughness`
and `clump_id`, which Export writes as widths, `groom_color`, `groom_roughness` (per point) and
`groom_clumpid` (per strand). Colour and roughness are always written per point: Unreal ignores them per
strand. MetaHuman's hair material takes colour and roughness from its own settings, so they show with a
material that reads the Hair Attributes node.

Guides must share a group ID with the hair they guide: Unreal does not import a group of guides
on their own, so the exporter refuses that.
**Attach Hair** ties the selected hair to the selected character's LOD 0 head or body (Auto: the
one most roots are nearest at rest): it sets the hair's surface and UV map, stores each root's UV
(`surface_uv_coordinate`), turns on the mesh's Rest Position and adds a modifier with Blender's
Deform Curves on Surface first in the stack, so the strands follow blend shapes and joints. A
surface deform modifier the hair already had is turned off. **Viewport Strands** thins attached
hair in the viewport only. **Detach** puts back the parent, surface, UVs and modifiers. Export
writes attached hair at rest.

**Refit Groom** moves the selected hair with the skin it grows from: after the head or the body changed
shape (Neutral From Mesh, Any Topology, Apply Neutral, Body Shape), with **From** set to *Skin As It Was*
and the DNA file the skin had, or onto another character of the same topology (*Another Character*). The
skin is the LOD 0 head, or the LOD 0 body for body hair (**Skin**: Auto takes the hair's Surface), at rest.
Each root keeps its place on the skin, by its surface UV or its nearest point, and its height above it;
each strand turns with the skin around its root, then, over **Follow Skin For** (30 mm), with the whole
head, so long hair moves as one piece. Segments keep their lengths. Points that end up under the skin are
lifted out to **Lift Gap** (0.2 mm); points that were under it before stay. Between characters the hair's
parent, Surface and widths go to the other character, in its units, and Attach Hair, Grow Hair and Eyelash
Maker take it for that character's. **Result**: Replace, or a copy to compare, listed but not ticked. The hair records
the DNA it was refit to, which From offers next time; without one, the DNA the
character was assembled from. Roots more than 5 mm from the skin move with the whole head, and the status
bar says how many.

## Grow Hair
In the Groom Exporter, **Grow Hair** starts a groom on a character's head from a ready-made region: scalp,
hairline, sideburns, brows, beard, moustache, stubble or peach fuzz. The regions are drawn once on the UV layout
every MetaHuman head shares, so they fit every character. Pick a **Style**, change **Density** (strands per cm²),
**Length** and **Width** (mm), then click **Grow Hair**: a hair Curves object on the head's LOD 0, set up for
Blender's hair tools (the head as surface, with its UV map), listed in the Groom Exporter with the region's group ID
(a free one when another group has it) and name. The region goes into a vertex group on the head (`MFB Hair <Region>`): **Paint Region** paints it, Grow
Hair grows from it, **Reset Region** draws it again. Growing the same style again replaces that hair. Dense hair
shows a **Viewport Share** of its strands; Export Groom writes them all.

**Groom Check** (Check, above Export Groom) lists one line per check for the ticked hair: groups
(guides alone, names), strand and point counts (Unreal keeps 255 points of a strand), strand
shape, roots farther from the skin than 4 mm (Epic's MetaHuman verification), strands under the
skin, width, root UVs and size. Short hair such as peach fuzz gets tighter limits; every limit can
be changed. Select selects a line's hair, and its strands in Curves Sculpt Mode. Export Groom runs
the check too and reports what it found, but never stops for it.

## Hair Cards
Turns a hair Curves object into game hair cards. **Make Cards** groups the strands into clumps
(by shape and place, or by an integer **Clump Attribute** on the curves), lays one card along the
middle of each clump, flat to the scalp and as wide as the clump, and draws the clump's strands into
one texture atlas per LOD: Depth, Coverage, Tangent, Attributes (root UV, root-to-tip, seed) and the
strands' colour. Each lower LOD has half the cards, wider. The textures are packed into the .blend
file; making cards again replaces them. **Export Cards** writes per LOD an FBX static mesh in cm,
the PNGs in the slot order of Unreal's **Card Default** layout, and a JSON file, for the groom
asset's **Cards** panel (Guide Type **Generated**). The cards carry a `hair` vertex group, so
**Bind to Body** can hand them to the head joint instead.

**Physics Guides** (under the Groom Exporter) makes the guide strands Unreal simulates: for each selected hair object
it groups the strands into clumps (k-means on each strand's shape, its curls smoothed out), one per guide (a
**Total**, or **Per cm²** of the area the roots cover), and puts one smooth guide through the middle of each in
`<hair>_guides`, parented to the hair and listed as guides in its group. Brows, lashes and fuzz are left out unless
asked. **Write Guide Weights** stores each strand's three nearest guides and their weights on the hair; Export Groom
writes them as `groom_closest_guides` (the guides' `groom_id` in the file) and `groom_guide_weights`, and refuses a
file where the guides aren't exported in the hair's group or only some hair has weights, as Unreal would then read
the rest wrong. A copy from Hat Hair or Refit Groom follows the copy of its guides when both were selected, and has
no weights otherwise. Unreal uses them with the group's Guide Type on Imported Guides.

## Eyelash Maker
In the Groom Exporter. **Make Eyelashes** grows strand lashes along the upper and lower lid edges of the
selected character's LOD 0 head (found by their UVs, as the wrap finds them), outward from the eyeballs and
curled away from them, with a Count, Length and Curl per lid and a curve from the inner corner to the outer one
(Inner Corner, Peak, Outer Corner) for length, curl and density. Styles: Natural, Long, Sparse Lower. The lashes
are one Curves object, `<rig>_Eyelashes`, parented to the head and attached to it (root UVs, the head's Rest
Position and a Deform Curves on Surface modifier), so they close with the blink. They are listed in the Groom
Exporter as group `Eyelashes`; the head's lash mesh is hidden while they are there. Made again, they replace the
last ones; **Remove Eyelashes** gives back what Make changed. In Unreal, a groom follows blend shapes only with
**Support Compute Skin Cache** on.

**Hat Hair** (under the Groom Exporter): select the hair and a hat, hood or helmet and click it to
make `<hair>_hat`, a copy that fits under it. Strands under the hat (where a ray out from the skin
meets it) are pressed under its inner side less the **Gap**, keeping their layers; the rest of each
strand bends in under the brim and then falls as before. The length the hat takes comes back below
the brim, unless **Shorten Up To** lets strands keep it off. Roots stay; strands wholly under the
hat can be removed. The original is hidden and the copy listed unticked: export it on its own.

## Hairstyle Library
Inside the Groom Exporter. **Save Style** keeps the selected hair (one or more Curves objects) as a `.mfbhair`
file in the styles folder (Preferences, or the add-on's user folder), with a rendered thumbnail: each strand by its
root's UV on the MetaHuman head, which every MetaHuman head shares, its points in the skin's frame there, in metres,
and its attributes (but not guide weights) and material names. **Add** puts the chosen style on the selected character's head (or the
scene's only one), in its units: the strands grow from the same places, turned with the skin, and hair within
**Fit Within** of the skin keeps its height above it. The new hair is a child of the head, with the head as its
surface.

## Export to Unreal
**Import Animation** (Animation Round Trip) brings animation from Unreal onto the character: a face
curves file (`mfb_export_face_curves.py` writes one from an Animation Sequence in Unreal; **Save Unreal
Scripts** saves it) becomes keys on the face root's raw attributes, in Raw Attributes mode, resampled to
the scene's frame rate; a body FBX exported from Unreal (with Export Preview Mesh) is fitted onto the rig
by the joints' rest positions (units and axes) and each bone of the same name is keyed with its turn
from rest, every frame; joints the rigs drive aren't keyed. On two skeletons (Combine Skeletons off), the
face goes on the head's and the body on the body's. Refused, with nothing changed: a file it
can't use, a skeleton not at the character's rest. **Body Animation** in Export to Unreal writes the
rig's own bone animation as `<name>_body_anim.fbx` (the skeleton, in cm, Start to End); movement keyed on the
armature object goes on the root bone. It refuses while Body Animation Controls or Finger Controls are on, and
**Face Animation Curves** while a head pose is being edited in the Pose Editor.
Writes the head and body DNA, the character FBX, the face animation curves as JSON, and
`mfb_import_face_curves.py`. In Unreal, select the Animation Sequence (only that one: the script changes and
saves every selected one) and, in the Output Log set to Cmd, run `py "<folder>/mfb_import_face_curves.py" "<folder>/<name>_face_curves.json"`
(set to Python: the same without `py`) to add the `CTRL_expressions_*` curves. The script checks the whole
file first and changes nothing if it can't use it. With the head's DNA on its skeletal mesh and
the MetaHuman face post-process anim blueprint, Unreal's RigLogic turns them into the same pose as in
Blender. This works for the character FBX too: its morph targets are named `<mesh>__<channel>`
(e.g. `head_lod0_mesh__jaw_open`), the names Unreal's RigLogic looks for, at full length even where
that is longer than Blender allows for shape key names. Unreal leaves out morph targets that move no
vertex by more than a fraction of a millimetre. RigLogic follows the mesh's display LOD: the template head has blend shapes only at LOD 0 and
wrinkle maps at LOD 0-1.

**Character** picks the character to export, one of this scene's (empty: the scene's first assembled rig by
name; with Selected Meshes Only the selection's rig comes first). **Check** (Ready for
Unreal Check) lists, per check, an error, a warning or fine: several characters, separate skeletons, clothes not
skinned or vertices without weights, meshes whose vertices no longer match the DNA, DNA files missing, invalid for
RigLogic or with other joints or meshes than the original, a head and a body DNA that put the joints they share at
different places (MetaHuman Creator can then show gaps between them), the face keys outside the frame range or a baked
character, and shapes you changed that the Game LOD doesn't show. **Select** shows the meshes or vertices; **Fix**,
where safe, picks the active object's character, turns on Combine Skeletons, or sets the frame range. Errors: a
character Unreal can't use as written, or a part left out; warnings: written, but maybe not what you meant. The
export runs the check with its own settings and reports it, but never stops for it.

The character FBX holds every mesh the rig deforms: its children and the meshes with an Armature
modifier on it, hidden ones included. **Selected Meshes Only** writes just the selected ones; without a
head mesh among them, the head DNA and face curves are left out. **Skeleton: Body Only** writes the body
DNA's joints and hierarchy, without the face joints, for clothes that follow the body in Unreal
(`metahuman_base_skel`); vertices left without weights are reported. With skin marked by Find Covered
Skin, the mask `<name>_body_hidden_faces.png` is written too, when every garment it was made with is exported
with its skinning: in Unreal, turn the texture's sRGB off and set it as the clothing item's Body Hidden Face Map
Texture (MetaHuman clothing items only, not a garment added by hand to a Blueprint). When the body shows a
texture painted by Nails and Palms, `<name>_body_basecolor.png` and `<name>_body_nail_mask.png` are written too.
The export works on
copies: the scene is left unchanged. Every DNA file it reads, the one that names each mesh's morph
targets included, is read before the first file is written: one that can't be read stops the export with
nothing written. With Face Animation Curves on, a character without a head gets the warning *No face curves
written*. Scripts can call
`export_ue.export_character_fbx(path, rig, meshes, joints=None, *, strict=False, keep_names=False)`, with
`export_ue.export_meshes(rig, scene)` and `export_ue.body_joints(rig)`. **LOD Files** writes each lower level
(garment LODs and the character's LOD meshes) to `<name>_LOD<n>.fbx` and LOD 0 alone to `<name>.fbx`, for **LOD
Import** in Unreal's skeletal mesh editor (Blender's FBX exporter writes no LOD groups); off, garment LODs are left
out. A selection brings the selected garments' LODs along.

**Groom Binding Kit:** the Groom Exporter's **Binding** sub-panel (tick its header) makes Export Groom also write
what Unreal's Groom Binding needs: `<name>_binding.json` and `mfb_make_groom_binding.py`. Select the groom and the face (or body) Skeletal Mesh in
Unreal and run `py "<folder>/mfb_make_groom_binding.py" "<folder>/<name>_binding.json"` in the Output Log (Cmd): it
makes or updates `<groom>_<mesh>_Binding` and reports when it is built. **Made on Another Head** (or Body), for a
character whose shape differs from the mesh the hair was made on, writes that mesh (**Made On**; empty: the hair's
surface mesh, else the character's head or body) as `<name>_binding_source.fbx`, in centimetres and skinned to one
bone; the script imports it and sets it as the binding's source mesh, which Unreal matches to the target through UV
channel 0 of the first material section. Leave it off for hair made on this character: a source only helps when the
shapes differ. The export warns when strand roots are more than 5 mm from Made On. **Binding Attribute** sets the
binding's Target Binding Attribute: a vertex attribute (Enabled for Render) of the skeletal mesh in Unreal, above 0
where the groom may bind. A kit that can't be written is reported; the groom is still exported.

**Batch Export** (under Export to Unreal) runs the export on a list of .blend files, with the same
settings, each file's character into a folder of its own in the Output Folder. Add files with **+**, or a
folder's .blend files with the folder button; rename a file's folder in the list (`Ada_v12.blend` can keep
writing to `Ada`); two files can't share one. Each file's face curves cover its own frame range, unless
**Same Frames for All** is on. **Export All** exports the files one after the other, each in a Blender
started in the background with factory settings, so the open file is left as it is; if it is in the list
with unsaved changes, Blender asks to save it first. The list shows each file as waiting, exporting, done,
done with warnings or failed, with the reason; one failure doesn't stop the others. A file's export goes
into its folder only once it has worked, so a failed or cancelled one leaves the earlier files as they
were, and files of the folder it didn't write are named. **Cancel** stops the file being exported and those
waiting. A file still exporting after **Time Limit per File** (30 minutes; 0 for none) is stopped and fails.
Each file needs one character assembled with Combine Skeletons on; two rigs, several characters,
none, a linked rig or a rig outside the scene the file opens on fail with what to do, and so does a character
with nothing to write. The list and the settings are kept with Blender's preferences; an Output Folder given
relative to the open file is kept as the full path it names. The exporting Blender runs at a lower priority,
ends with Blender if it crashes, and what a batch leaves behind then is removed by the next one, except a
backup of a character's earlier files. In a script, `bpy.ops.mfb.batch_export()` raises a `RuntimeError` when no
file could be exported.

**Send to Unreal** (under Export to Unreal; off until **Allow Send to Unreal** is on in the add-on's preferences)
exports the character into the open Unreal project's `Saved/MetaHumanForBlender/<name>/` and has the editor import
it, through Unreal's Python remote execution (Enable Remote Execution in the project's Python settings), only with
an editor on this computer. Into `<Folder>/<name>/` the character FBX becomes the skeletal mesh `<name>`, the head
DNA goes on it (the body DNA without a head), and the face curves go on the Animation Sequence `<name>_FaceAnim`;
sending again updates the same assets, sets the animation's length to the new curves and removes face curves it
no longer has. **Unreal Project** picks the editor by its project (empty: the only one open; the search button
fills it in). Unreal checks first that no asset in the folder has unsaved changes, and changes nothing if one
has; it closes asset editors open on what it updates, and saves what it changed. Blender waits on a thread, so
it stays usable; Esc stops waiting. `ue/mfb_unreal_sync.py` is the script the editor runs.

## Export for Other Apps
**Make ARKit Shapes** gives a copy of the character's head the 52 ARKit shape keys (Basis, then Apple's
ARFaceAnchor.BlendShapeLocation names: `eyeBlinkLeft` … `tongueOut`), for engines and apps that don't run
RigLogic. Each shape poses the face controls our own mapping gives it (the Live Link Face table) through the
add-on's RigLogic at the chosen **LOD**, from the head's working DNA, and keeps the blend shapes and the face
joints' moves together (skinned linearly, as the Armature modifier does). Left and Right are the face's own sides.
`mouthClose` is what the lips-together controls add to `jawOpen`, as ARKit uses it. One mesh per part of that LOD
(head, teeth, eyes, eyelashes; **Helper Meshes** adds saliva, eye shell, eye edge and cartilage) goes into the
collection `<rig> ARKit`, parented and skinned to the rig, the face joints' weights given to the head: the copy
follows the neck and the head, its face only its shape keys. The face rig and Export to Unreal leave it alone. A
character that has copies is refused (delete them first, so sculpted fixes aren't lost). **Export ARKit FBX** writes
the copies (with **With Body**, the visible body and clothes too) in centimetres, Y up, the skeleton at rest without
face joints, the meshes under their Blender names; the scene is left unchanged. Shapes bake turns into straight
lines (the jaw and eyes at half way), and wrinkle maps and the neck correctives of a head turn don't come along. Use
it under the MetaHuman licence terms that apply to you.

## Clean Up DNA Copies
Lists the DNA files of a folder (empty: the open file's) with the .blend files that use them. **Scan**
reads every .blend file and backup (`.blend1`, ...) in the folder, and in its sub-folders with **Read
Sub-folders Too**, compressed ones included, without opening them in Blender; Blender stays usable and
**Cancel** stops it. A DNA file counts as used where a file holds its name (in any folder: a file moved
since, or one naming a copy of that name elsewhere, keeps it), and so does what the open file names now,
saved or not, and every copy this Blender session made or saw, as undo can go back to it (free after a
restart). Each row says *in use* (by which files), *only by backups* (kept, so the backups still open),
*not used* by the files read, or *not a working copy* (any DNA file not named `<name>_edit.dna` or
`<name>_edit_<n>.dna`, left alone). **Move Unused** moves the working copies not used to `Unused DNA`
in that folder, after a confirm, and says how much space that frees: nothing is deleted, and a name
already there gets a number. It moves nothing when a .blend file couldn't be read (named in the list),
when the folder has no .blend file, or when a .blend file was saved, added or removed since the scan.
Close any other Blender with a file of the folder open first: its unsaved changes and undo steps aren't
on disk. A .blend file in another folder can still use a copy by its full path; the scan can't see it.

## Not included
- Machine-learning joint matching (needs Epic's model, which cannot be redistributed).
- Upgrading an MH.4 rig to the MH.6 rig definition: it rebuilds the rig from Epic's MH.6 template
  and rig definition files, which cannot be redistributed. The file-format upgrade to DNA 2.5 is included.
