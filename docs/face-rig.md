# Face Rig

*Part of the [MetaHuman for Blender guide](HOW_TO_USE.md). Previous: [Character Assembler](character-assembler.md). Next: [Neutral Pose](neutral-pose.md).*

The **Face Rig** panel controls how you drive the face of an [assembled character](character-assembler.md).

**Open it:** in the 3D Viewport press <kbd>N</kbd>, open the **MetaHuman** tab and expand
**Face Rig**. It is in the sidebar only, not in the top-bar menu.

![The Face Rig panel floating beside the character's head, with the face board and the TWEAKERS head to the right of it](images/howto/face_rig.jpg)

## Face Board or Raw Attributes

Each rig in the file has a row with two buttons:

- **Face Board:** you animate the knobs on the board beside the head. This is the normal choice.
- **Raw Attributes:** you animate the control attributes on `FACIAL_C_FacialRoot` directly.
  These are the same curves Unreal reads. A value you set without a key stays until you change
  it, through frame changes and renders; once an attribute is keyed, its keys play over it, as for
  any property in Blender. Characters assembled before 1.1.1 had every attribute keyed at frame 0:
  when such a character goes to Raw Attributes, or a file opens with it there, the add-on removes
  those keys, once. It keeps the keys of any attribute you keyed yourself (see
  [below](#if-something-doesnt-work) if a value still goes back).

Only one of them drives the face at a time. If you move a knob and the face doesn't follow, check
that **Face Board** is chosen here (see [below](#if-something-doesnt-work)).

## Move the face with the board, step by step

The face board is its own object, an armature named after the rig with `_faceboard` at the end,
such as `Melanie_rig_faceboard`. Each yellow knob is one of its bones, so you move the knobs in
**Pose Mode**.

![Step 1 and 2: the Outliner with Melanie_rig_faceboard highlighted, and the Object Mode menu at the top left of the 3D Viewport](images/howto/steps/face_board_select.jpg)

1. **Select the board.** In the **Outliner** (top right of the window), click the object whose
   name ends in `_faceboard`. You can also click one of its knobs in the viewport while you are in
   Object Mode.
2. **Switch to Pose Mode.** Open the **Object Mode** menu at the top left of the 3D Viewport and
   pick **Pose Mode**, or press <kbd>Ctrl</kbd>+<kbd>Tab</kbd> with the mouse over the viewport.
   If Pose Mode isn't in the menu, the active object is a mesh, not the board: go back to step 1.

![Step 2 to 4: Pose Mode on, the Tweak tool picked in the toolbar, and the left mouth-corner knob pulled up so the character smiles on one side, with a close-up of the knob in its frame](images/howto/steps/face_board_move.jpg)

3. **Pick the Tweak tool,** the top button of the toolbar on the left of the viewport (press
   <kbd>T</kbd> if the toolbar is hidden). With the default *Select Box* tool, dragging draws a
   selection box instead of moving a knob.
4. **Drag a yellow knob.** Or click a knob, press <kbd>G</kbd>, move the mouse and click to
   confirm. Each knob moves only inside its frame, and most of them only up and down; the square
   ones (eyes, jaw, mouth) also move sideways.
5. **Key it.** Click **Key Face** in the Face Rig panel to key every knob and the eye aim at the
   current frame, or select knobs and press <kbd>I</kbd>. Scrub the timeline to play it back.

| Eyes | Surprise | Frown |
|:---:|:---:|:---:|
| ![The eyes looking to one side, then the other, and blinking, as the eye and blink knobs on the board move](images/anim/look.gif) | ![The brows rising, the eyes widening and the jaw dropping as the brow, blink and jaw knobs move](images/anim/surprise.gif) | ![The brows pulling down, the nose wrinkling and the mouth corners dropping as their knobs move](images/anim/frown.gif) |
| The eye and blink knobs | Brows, eyes and jaw | Brows, nose and mouth corners |

The wrinkle maps switch on by themselves as the expression changes (in Material Preview or
Rendered view).

## Import a Live Link Face recording

Epic's **Live Link Face** app for iPhone records your face with the phone's front camera. With each
take it saves a `.csv` file of the 52 ARKit face values, plus the head and eye angles, for every
sample. **Import Live Link Face** keys that take on your character's face: the expressions, where
the eyes look and the head turn.

1. **Copy the take to your computer.** On the iPhone, open **Files > Browse > Live Link Face >
   takes**, open the take's folder and share its `.csv` file (AirDrop, a cloud drive or a cable).
2. **Click Import Live Link Face** on the character's row in the Face Rig panel, and choose the
   `.csv` file.
3. **Choose the options** on the right of the file browser, then click **Import Live Link Face**:
   - **Start Frame:** the frame the take begins on (the scene's start, at first).
   - **Head Turn:** keys the head turn on the `neck_01`, `neck_02` and `head` bones, a share on each.
   - **Eyes:** keys where the eyes look. Off, the eyes look ahead, or play the keys their look
     controls have. (The eye aim only works on the Face Board, not in Raw Attributes.)
   - **Neutral:** a frame of the take where the face is at rest. Its values are taken off the
     whole take, so a face that rests slightly open doesn't stay open. Import once, find that frame
     on the timeline, then import again with **Neutral** on.
   - **Smooth:** averages each frame with this many frames on each side, to take out jitter. 0 is off.
   - **Strength:** tones down (below 1) or boosts (above 1) the brows, the eyes (the lids and
     cheeks, not where the eyes look), the mouth (lips, cheeks, nose and tongue) and the jaw.
   - **Mirror:** swaps left and right, for a take that comes out mirrored.
   - **Set Frame Range:** sets the scene's Start and End to the take's frames.
   - **Timecode Rate:** **Auto** reads it from the file. Set it if the take plays too fast or too slow.
   - **Mapping File:** a table of your own (see below). Empty uses the built-in one.
4. **Play the timeline.** The face is set to **Raw Attributes**, and the take plays from keys on
   `FACIAL_C_FacialRoot`, one per frame at the scene's frame rate (a take recorded at 30 or 60
   samples a second fits any scene rate). Samples the phone dropped are filled in straight. The
   status bar says how many there were.

A control the take doesn't have, and that has no keys, goes to neutral: a pose left on the Face Board
doesn't mix into the take.

Importing again replaces the keys within the take's frames and keeps your keys outside them.
<kbd>Ctrl</kbd>+<kbd>Z</kbd> takes the whole import back. Clean it up like any Raw Attributes
animation, in the Graph Editor or the Dope Sheet. [Export to Unreal](export-to-unreal.md) sends it
as face curves, and **Bake Rig Animation** bakes it for rendering.

**The mapping.** Each ARKit value moves one or more MetaHuman controls: `EyeBlinkLeft` moves
`eyeBlinkL`, and a smile (`MouthSmileLeft`) is a corner pull and a little cheek raise. Epic's
own table lives in an Unreal asset the add-on can't ship, so the add-on has its own, a first
version that will be tuned. To change it, click the button next to **Import Live Link Face**
(**Save Mapping File**), edit the JSON file it writes (each ARKit name lists its controls and a
weight; the weights add up and stay between 0 and 1), and choose it as the **Mapping File**.

## Import lip sync

Free lip sync tools listen to a line of dialogue and write down which mouth shape goes where.
**Import Lip Sync** reads that file and keys the mouth shapes on your character's face, with a short
blend from one to the next. The add-on doesn't run the tools: run one yourself and save its file.

| Tool | Where to get it | Save as |
|:---|:---|:---|
| **Rhubarb Lip Sync** | its GitHub page, DanielSWolf/rhubarb-lip-sync (Releases) | TSV (the default), JSON, XML, or a Moho `.dat` |
| **Papagayo-NG** | its GitHub page, morevnaproject-org/papagayo-ng (Releases) | **Export** > MOHO (`.dat`) |

For Rhubarb, a command such as `rhubarb -f json -o line.json line.wav` writes the file. The
original Papagayo and other tools that write a Moho switch file (`.dat`, first line `MohoSwitch1`)
work too.

1. **Save the lip sync file** next to its sound file, with the same name (`line.wav` and
   `line.json`), so the add-on finds the sound.
2. **Click Import Lip Sync** on the character's row in the Face Rig panel, and choose the file.
3. **Choose the options** on the right of the file browser, then click **Import Lip Sync**:
   - **Start Frame:** the frame the recording starts on (the scene's start, at first).
   - **Strength:** below 1 tones the mouth down, above 1 opens it further.
   - **Smooth:** how many frames each mouth shape takes to blend into the next. 1 changes on the
     frame. A shape shorter than this doesn't open all the way, as a quick sound doesn't.
   - **Shape Names:** **Auto** reads them from the file. Choose the set if Auto picks the wrong one.
   - **Switch File Rate:** the frames per second of a `.dat` file, which the file doesn't say.
     Rhubarb's `--datFrameRate` or Papagayo's FPS, 24 unless you changed it.
   - **Add Sound:** puts the recording in the Video Sequencer at the Start Frame, so you hear it as
     the timeline plays.
   - **Extend Frame Range:** makes the scene's Start and End take in every keyed frame.
4. **Play the timeline.** In the Timeline's **Playback** menu, set **Sync** to **Sync to Audio**,
   so the sound and the mouth stay together.

The keys go where the face takes them now: on the board's mouth knobs in **Face Board** mode, on
the raw attributes of `FACIAL_C_FacialRoot` in **Raw Attributes** mode. Only the mouth, jaw and
tongue controls the mouth shapes use are keyed: the brows, eyes and the rest keep their own keys.
Importing again replaces the mouth keys within the take's frames and keeps the ones outside them.
<kbd>Ctrl</kbd>+<kbd>Z</kbd> takes the whole import back. To make the mouth lead the sound a
little, as animators often do, set the Start Frame a frame or two early.

**The mouth shapes.** Each mouth shape is a face board pose: closed (M, B, P), slightly open with
the teeth together, open, wide open, rounded, puckered, tightly puckered, F and V, L, and rest.
Each tool's names are matched to them: Rhubarb's letters A to H and X, Preston Blair's (AI, E, O,
U, etc, L, WQ, MBP, FV, rest), Fleming-Dobbs' and the CMU phonemes of Papagayo-NG. To change a
shape, open **Lip Sync Shapes** under the Face Rig panel:

1. **Click Save Shapes File** and choose where to save it. It becomes the **Shapes File**, used by
   every import from now on.
2. **Choose a shape** in the list and click **Show Shape**: the board takes that shape.
3. **Move the mouth, jaw and tongue knobs** until you like it, then click **Store Shape**. It is
   saved in the Shapes File.
4. **Import the lip sync again** to see the change.

The Shapes File is a JSON file you can also edit by hand: each shape lists its face board controls
and their values, and each set lists its names and the shape each one gets. Empty the Shapes File
field to go back to the built-in shapes.

## Bake the animation for playback and rendering

The face rig runs while you work: it reads the board (and the body pose) and moves the face. **Bake
Rig Animation** keys what it gives on every frame, so the animation plays and renders from those
keys. Bake when the animation is ready to review or render.

**A baked character plays its bake, and its rigs stop running:** moving a knob, a raw attribute or
the body no longer moves the face or the correctives, until you click **Un-bake**. What you play is
then exactly what renders, on any computer, even without the add-on. To change the animation,
click **Un-bake**, edit, and bake again.

1. **Set the scene's frame range** (Start and End in the Timeline) to the frames you want baked.
2. **Click Bake Rig Animation** on the character's row in the Face Rig panel. A progress bar runs
   along the bottom of the window. Press <kbd>Esc</kbd> to stop: nothing changes and the frame
   goes back to where it was.
3. When it ends, the frame shows the bake at once, and the row says *Playing baked animation:
   Un-bake to edit* and *Baked frames …*. Scrub or play the timeline, or render. Before the first
   baked frame and after the last, the face holds the first or last baked pose; the row says so when
   the playhead is outside the range.

What it keys, in actions of their own named `MFB_bake_<rig>…`, each played by an NLA track named
**MFB Bake**:

- the location, rotation and scale of every bone the face and body rigs drive;
- the shape-key values of the head meshes;
- the wrinkle-map values the skin material reads.

Your own keys (the face board, the body, the raw attributes) stay as they are. **Un-bake** removes
only the **MFB Bake** actions, and the rigs run again at once, from the controls as they are then.
Baking again also replaces only the **MFB Bake** actions, from the rigs run afresh. Each character
bakes on its own, from the scene it is in: the button is greyed out in other scenes.

While a character is baked, what needs its rigs running refuses it with *…: Playing baked
animation: Un-bake to edit (Face Rig panel)*: the Pose Editor and the Expression Editor (but what
only reads, such as Validate, browsing the expressions, saving or exporting the DNA), the game LOD
preview, the face rig's **LOD** and **Face Board** / **Raw Attributes** buttons (greyed out), and
**Export to Unreal** with **Face Animation Curves** on. **Reset Face** and **Key Face** leave a baked
character as it is.

## Add blinks and eye life

**Blink and Eye Life** keys natural blinks and small eye movements over a frame range, so a still
or talking face looks alive. The keys go on a track of their own, on top of your animation: your
own keys stay as they are, and you can mute or remove the blinks in one click.

1. **Open Blink and Eye Life** at the bottom of the Face Rig panel.
2. **Set the frame range.** With **Scene Range** on it uses the scene's Start and End. Turn it off
   to type a **Start** and **End** of your own.
3. **Set how the face moves:**
   - **Blinks per Minute:** how often it blinks on average (15 to start; people blink some 10 to 20
     times a minute). 0 gives no blinks.
   - **Eye Movement:** **None**, **Subtle** (small jumps every second or so) or **Lively** (bigger,
     more frequent jumps, as a face looking around).
   - **Seed:** another number gives another take, with other blink times and eye jumps. The same
     number always gives the same take.
   - **Double Blinks:** now and then a second blink straight after the first.
   - **Blink on Head Turns:** a blink as the head starts a fast turn, the way people do. It reads
     the keys of the `neck_01`, `neck_02` and `head` bones.
4. **Click Add** on the character's row. Scrub the timeline: the eyes blink and move.

Each blink closes fast, can stay shut for a frame, then opens more slowly. The gaps between blinks
vary, and now and then a blink only closes part way. Between blinks the eyes hold a point,
drift a little, then jump to the next one, close to where you have them looking.

What it changes, and what it leaves:

- The keys go in an action named `MFB_life_<rig>`, played by an NLA track named **MFB Blink and
  Eye Life** on the rig. Your face board keys, raw attribute keys and eye aim stay as they are.
- The blinks and eye jumps go **on top** of your animation: a blink closes the eyes wherever you
  have the lids, and an eye jump turns the eyes from wherever they look, the eye aim included. The
  knobs themselves don't move.
- In **Raw Attributes** mode they go on the raw blink, widen and look controls in the same way. The
  attributes on `FACIAL_C_FacialRoot` keep your values.
- Where you already keyed a blink yourself, it leaves a gap around it.
- **Add** again replaces the blinks inside the frame range and keeps the ones outside it. So you
  can try another **Seed** on one shot, or add range after range.
- **Export to Unreal** carries them in the face curves, with no extra step. **Bake Rig Animation**
  bakes them with the rest.

To switch them off, click the eye icon on the character's row (it mutes the track). To take them
away, click the **X**. **Ctrl+Z** undoes **Add** and the **X**.

## The board's layout

![The head smiling, posed from the face board: the main board laid out like a face, with panels for lips, tongue and cheeks, and the TWEAKERS head](images/face_board.jpg)

- **Main board:** shaped like a face. Each knob sits over the part of the face it moves: brows,
  eyes, nose, mouth, jaw and neck.
- **Left panels:** sticky lips, lip shapes (towards, purse, funnel) and lip tension (bite, press,
  tighten).
- **Right panels:** the tongue, lips together and press, and cheeks blow.
- **TWEAKERS head:** the fine controls, such as face scrunch, eyelids, nasolabial folds, lip
  thickness and roll, teeth and the mouth corners.
- **Limits:** each knob's frame shows how far it can move.

## The other controls

- **Eyes Look at Aim:** points the eyes at the aim control (0 = off, 1 = fully on). This is the
  lower switch in the **SWITCHES** frame on the main board: slide the knob to the right end to
  switch it on, to the left end to switch it off. It starts off. While it's on, the eye aim shows
  in front of the face. It is part of the board, so you move it in **Pose Mode** like the knobs:
  drag the red frame to move both eyes' target, or a yellow ring to move one eye's. The rings stay
  inside the frame: to look further, move the frame. A thin line
  runs from each eye to the middle of its ring.
- **Convergence:** the slider under the eye aim frame. Slide it right and both rings move to the
  middle of the frame, so the eyes turn in to look at one point.
- **Board Follows Head / Aim Follows Head:** keeps the board and the aim with the head as it turns.
  These are the two switches at the bottom right of the board, **face GUI follow head** and
  **eyes aim follow head**: slide a knob to the right end to switch it on, to the left end to
  switch it off. Both start on.
- The sliders in the panel move the same switch knobs, and **Key Face** keys the switches with the
  other knobs.
- **Reset Face:** returns every board knob to neutral, except the switches. It doesn't change the
  raw attributes.
- **Key Face:** sets a keyframe on every face control at the current frame: the board knobs and
  the eye aim, or the raw attributes in Raw Attributes mode. In Raw Attributes mode it first ends
  a game LOD preview of the Expression Editor, so the wrinkle values it keys are your character's.
  It is refused while the character plays its [Hand Range of Motion](hand-range-of-motion.md) in Raw
  Attributes mode, or an action that something else plays too or that comes from a linked file.
- **LOD:** the level of detail the face rig runs at, next to the rig's name. A lower LOD drives
  fewer face joints: when you switch to it, the joints it doesn't drive go to rest, as in the game.

## If something doesn't work

- **"… not Rhubarb Lip Sync's JSON output", "… doesn't start with MohoSwitch1" and the like.**
  The file isn't a lip sync tool's output, or was saved in another format. Save it again from the
  tool as TSV, JSON, XML or Moho (`.dat`).
- **The imported mouth runs ahead of or behind the sound.** For a `.dat` file, set **Switch File
  Rate** to the frame rate the file was made at. Otherwise check **Start Frame**: it is where the
  recording's first moment goes, and **Add Sound** puts the sound there too.
- **The status bar says some names were keyed as rest.** The file uses names the shape set doesn't
  have. Choose the tool's set in **Shape Names**, or add the names to your Shapes File.
- **The mouth barely moves, or flutters.** Raise **Strength**, or lower **Smooth** so short shapes
  open fully. If it flutters, raise **Smooth**.
- **"Choose a Shapes File to store into".** Click **Save Shapes File** first: Store Shape saves into
  that file, not into the add-on.
- **"… is in Raw Attributes mode" on Store Shape.** Store Shape reads the face board. Click **Face
  Board** in the Face Rig panel, pose the mouth, then store it.
- **Dragging a knob draws a box instead.** The *Select Box* tool is active: pick the **Tweak**
  tool (step 3) or use <kbd>G</kbd>.
- **Clicking a knob selects the whole board, and it moves as one piece.** You are in Object Mode:
  switch to Pose Mode (step 2). Press <kbd>Ctrl</kbd>+<kbd>Z</kbd> if you moved the board.
- **The knob moves, but the face doesn't.**
  - The face is set to **Raw Attributes.** Click **Face Board** in the Face Rig panel. The
    [Expression Editor](expression-poses.md) switches the face to Raw Attributes when you use
    **Preview Selected**, **Neutral**, **Sculpt Expression** or **Apply Sculpt**, or make a
    range-of-motion animation, and it doesn't switch back by itself.
  - The **[Pose Editor](pose-editor.md) is editing a face (neck) pose.** The face rig pauses
    while it edits: click **Finish Editing** there.
  - The board was renamed or deleted. Assemble the character again to get a new one.
  - **The character is baked.** Its row in the Face Rig panel says *Playing baked animation:
    Un-bake to edit*: the bake plays and the controls don't move the face. Click **Un-bake**, edit,
    then bake again.
- **In Raw Attributes mode, a value you set goes back on the next frame or in the render.** That
  attribute has keys, and keys play over a value set without one. Key the value (right-click it,
  **Insert Keyframe**), or delete the attribute's keys. A character assembled before 1.1.1 can
  still have the frame-0 keys assembly gave every attribute: the add-on leaves them when its action
  also plays in an NLA strip or on another object, comes from a linked file, or had some of them
  deleted. Delete the frame-0 keys of the attributes you don't animate (the `FACIAL_C_FacialRoot`
  channels in the Dope Sheet or the Graph Editor).
- **The knob won't move one way.** It is at the edge of its frame, or that knob only moves up and
  down.
- **You see two rigs in the panel.** With **Combine Skeletons** off, the body rig is listed too;
  use the buttons on the head rig's row, and bake both rows.
- **The render doesn't show your latest change.** You changed your keys (or the rig's DNA) after
  baking, and the bake still holds the old animation: click **Bake Rig Animation** again.
- **"…: Playing baked animation: Un-bake to edit (Face Rig panel)".** The tool needs the rig
  running, and a baked character plays its bake instead: click **Un-bake**, then bake again when
  you are done.
- **"Nothing baked: …'s own action … keys N channels the rig writes".** Your own action keys bones
  the rig drives (a motion capture that keys every bone, for example). An action plays over NLA
  tracks, so the bake couldn't show the rig there, and nothing is baked. Delete those channels from
  your action (in the Graph Editor or the Dope Sheet), then bake again.
- **"Nothing baked: … has its NLA turned off"** or **"… plays only its soloed NLA track".** The bake
  plays from an NLA track. In the NLA editor, turn the datablock's NLA back on, or un-solo the
  track, then bake again.
- **"Baked …, but the old bake couldn't all be removed"** or **"…: baked, but the frame and the
  controls couldn't all be put back".** The new bake is in place and plays. In the first case, what
  is left of the old one is muted and plays nothing: you can leave it (a track named
  *MFB Bake (old)* may also hold strips of yours). In the second, check the frame and the controls,
  or press <kbd>Ctrl</kbd>+<kbd>Z</kbd> to undo the bake.
- **A character baked with a test build of this version shows an old pose after Game LOD Preview
  ends.** Change the frame once: the bake plays again.
- **"…: un-baked, but the bake couldn't all be removed".** The rigs run again; what is left of the
  bake is muted and plays nothing.
- **"Nothing baked: The Face Rig LOD of … changes at frame …".** The rig's **LOD** is animated, and
  at another LOD the rig drives other bones. Bake a range where it doesn't change, or delete its keys
  (right-click the LOD field).
- **"Nothing baked: … has a driver on …".** A driver of yours sets a channel the rig writes, and a
  driver wins over keys. Remove or mute the driver (right-click the value), then bake again.
- **"Nothing baked: The shape keys of … are shared with …".** Two characters use the same head
  mesh, so they share one set of shape keys, which can't play two faces. Select the head and use
  **Object > Relations > Make Single User > Object & Data**, then bake again.
- **"… no strip is the one the bake made".** You renamed the bake's track or strip, or deleted it
  and play its action from a strip of your own. Un-bake and Bake leave strips they can't tell are
  theirs. Give the bake's track and strip back their names (**MFB Bake**), or delete the strips you
  don't want, then try again.
- **"Finish editing the pose in the Pose Editor first"** or **"End the Game LOD preview first".**
  The bake keys the rig as it runs for your character: click **Finish Editing** in the Pose Editor,
  or **Preview** again in the Expression Editor to end the game LOD preview.
- **"Not a Live Link Face recording …".** The file isn't the `.csv` of a take, or was changed by
  a spreadsheet program. Copy the take's `.csv` from the phone again.
- **The imported take plays too fast or too slow.** The file doesn't say its timecode rate, and
  **Auto** takes it from the highest frame number in the file. A take that stays within one second
  doesn't show its rate: Auto then assumes 60, and the status bar says so. Import again with the
  **Timecode Rate** set (60 in the takes we have seen, or 30).
- **The head turns, or the eyes look, the wrong way after an import.** Turn on **Mirror** and import
  again. If only the head is wrong, import with **Head Turn** off and tell us, with the take if you
  can: the head turn's directions are read from the eye angles of recorded takes, and the roll is
  our best guess so far.
- **"Neutral Frame … is outside the take".** The Neutral frame is a scene frame inside the take:
  between its first frame (Start Frame) and its last.
- **An imported expression looks too strong or too weak.** Lower or raise that region's
  **Strength**, or change the control's weight in a mapping file of your own.
- **Blink and Eye Life: the eyes don't blink.** Check that the track isn't muted (the eye icon on
  the character's row), and that no other NLA track of the rig is soloed. A baked character plays
  its bake: Un-bake, Add, then bake again. The Expression Editor holds the blinks off while it shows
  an expression, until you change the face.
- **"… has its NLA turned off"** or **"… plays only its soloed NLA track"** when you click **Add**.
  The blinks play from an NLA track of the rig. In the NLA editor, turn its NLA back on, or un-solo
  the track, then click **Add** again.
- **"… is in NLA tweak mode"** when you click **Add**. Leave tweak mode (<kbd>Tab</kbd> in the NLA
  editor), then click **Add** again.
- **Fewer blinks than you asked for.** Blinks near the ones you keyed yourself are left out, and
  a short range has room for few. The report after **Add** says how many it made and left out.
- **Dark marks along the eyelid crease when the eyes close, or in the corners of the mouth.** The
  character was assembled with version 1.0.7 or earlier, which kept every normal of the DNA, some of
  which point into the skin when the face folds. Assemble the character again: the head now keeps
  the DNA's normals only where they lie close to the surface.

To bring the animation into Unreal, see [Export to Unreal](export-to-unreal.md).
