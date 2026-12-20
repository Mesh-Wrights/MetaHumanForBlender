# MetaHuman for Blender (Unofficial)

**Your MetaHumans, alive in Blender.**

> This is an independent project. It has no affiliation with Epic Games, the maker of Unreal Engine
> and MetaHuman, or with the Blender Foundation, and is not endorsed or sponsored by either.

![A MetaHuman woman with long dark blonde hair in Blender, smiling, posed from the face board beside it: the main board laid out like a face, with panels for lips, tongue and cheeks, and a second head of fine tweaker controls](docs/images/face_board.jpg)

Bring your MetaHumans into Blender and make them your own: animate the face, sculpt new expressions, perfect how the body bends, style hair, then send it all back to
Unreal Engine 5. The face and body rigs run live while you animate, so what you see in Blender is
exactly what you get in Unreal. Bake the animation to play and render it from keys; Un-bake to edit
it again.

**[Download the latest release](https://github.com/Mesh-Wrights/MetaHumanForBlender/releases)** ·
**[Website](https://mesh-wrights.github.io/MetaHumanForBlender/)** ·
**[How to use it](docs/HOW_TO_USE.md)** · Free and open source

## Why you'll love it

- 🎭 **A living face, right in Blender.** The full MetaHuman face rig runs live as you work. Every
  smile, blink and frown moves the face just as it does in Unreal, wrinkles included.
- 🔁 **A true round trip.** Take a character from Unreal to Blender and back without losing a
  thing. Your edits land in Unreal exactly as you made them.
- 🛠️ **The whole MetaHuman toolset, in one add-on.** Assemble characters, edit expressions, tune
  body poses and export hair, all from one MetaHuman menu.
- 🎨 **Work the Blender way.** Sculpt, paint weights, keyframe and render with the tools you
  already know.
- ⚡ **Install and go.** One installer for Windows or macOS. Nothing else to download, no extra
  plugins, no setup.

| A head built from its DNA | Wrinkles that come alive | A body that bends naturally |
|:---:|:---:|:---:|
| ![A MetaHuman woman with long dark blonde hair and her own skin and eye textures, assembled from her DNA files](docs/images/head.jpg) | ![The MetaHuman smiling with raised brows: forehead lines, crow's feet and deeper smile folds from its wrinkle maps](docs/images/wrinkle_maps.jpg) | ![The body with one arm raised forward and one leg bent back, posed through the body rig's corrective poses](docs/images/body_rig.jpg) |
| Meshes, skin and eyes, ready in seconds | Forehead lines and crow's feet appear as the face moves | Shoulders, elbows and knees keep their shape in any pose |

## What you can do

### Bring any MetaHuman into Blender

Pick a character from a gallery of your MetaHumans and click **Assemble**. In moments you have the
complete character: head and body, skin and eye textures, every level of detail, and a rig that's
ready to animate. Then dress it in your own clothes and hair: **Bind to Body** skins them to the rig
with the body's weights, the **Penetration Report** finds where the skin shows through them, in a
pose or over a range of frames, **Push Out** moves them back above the skin (with **Crossing Faces**
on, the faces that cut through it too), and **Find Covered Skin** marks the skin they hide, so that
Unreal removes it.

**Bind to Garment** keeps buttons, pockets and belts on the cloth they sit on, and **Refit to
Character** fits clothes made for one MetaHuman onto another's body, at the same distance from its skin.

Changed the character in MetaHuman Creator after editing it in Blender? **Keep My Edits** puts your
sculpted expressions, neutral changes, joints and skin weights back on the new export, [without doing
the work again](docs/character-assembler.md#keep-your-edits-on-a-new-export-keep-my-edits).

![The Character Assembler: a gallery of MetaHumans by picture, and the assembled character standing in the viewport](docs/images/howto/assembler.jpg)

[Character Assembler →](docs/character-assembler.md)

### Animate the face like a pro

Drive the face from the familiar MetaHuman face board, or reach for the individual controls when
you need fine detail. Make the eyes follow a target, key a performance and play it back, with
wrinkles deepening and fading as the face moves.

![The MetaHuman breaking into a smile as the mouth-corner, cheek and jaw knobs on the face board beside her move, then easing back to neutral](docs/images/anim/smile.gif)

![The face rig in action: the MetaHuman smiling, driven from the face board beside it](docs/images/howto/face_rig.jpg)

[Face Rig →](docs/face-rig.md)

### Shape faces and sculpt expressions

The Expression Editor gives you full creative control over the face:

- **[Neutral Pose](docs/neutral-pose.md):** reshape the face at rest, and the rig and every level of
  detail follow along. Or give it
  [the shape of any head](docs/neutral-pose.md#from-a-head-of-any-topology), a sculpt, a scan or a
  generated model: click a few landmarks on it, or set them from a script, and the MetaHuman head
  wraps onto it.
  The Fit Report measures, in mm, how close the face is to a reference mesh.
  Transfer Texture bakes the paint of a conformed head onto the face's own texture.
- **[Expression Poses](docs/expression-poses.md):** sculpt any expression with Blender's brushes.
  Lock the ones you love, and let your changes flow through to the expressions built on them.
  Or take the shapes from scans and other meshes with the head's topology, a whole collection at
  once, to [calibrate a face to a real person](docs/expression-poses.md#calibrate-a-face-from-scans).
  Sculpt one side of the face and [mirror it](docs/expression-poses.md#mirror-an-expression) to the other.
- **[Skin Weights](docs/skin-weights.md):** paint exactly how each part of the face moves.
- **[Joints Matching](docs/joints-matching.md):** fit the face joints to a reshaped face in one
  click, and copy joint motion from one expression to another.
- **[Game LOD](docs/expression-poses.md#see-the-face-as-the-game-shows-it):** see which shapes,
  joints and wrinkle maps of each expression still work at the level of detail your game shows,
  and preview the face at that level while you sculpt.

Bookmark your favourite poses, play a range-of-motion animation to see every expression in turn,
and save the result as a new DNA file.

![The Expression Editor's Expression Poses tab: a list of expressions with sculpt, preview and lock tools beside the MetaHuman's face](docs/images/howto/expression.jpg)

### Reshape the body

Sculpt the body too: stronger arms, a rounder belly, longer legs. Apply Body gives the new shape to
the character's DNA, moves the knees, elbows, hands and feet with it, and updates every level of
detail. The neck stays joined to the head. Body From Mesh takes the shape from another mesh with
the body's topology, such as a sculpt from another application.

[Body Shape →](docs/body-shape.md)

### Perfect how the body bends

No more shoulders that collapse or elbows that pinch. The Pose Editor lets you fix any joint
with corrective poses: pose the helper joints until it looks right, mirror it to the other side, add
in-between steps for smooth motion, and check your work before you export.

![The Pose Editor: corrective poses and their settings for the upper arm, beside the full-body MetaHuman](docs/images/howto/pose.jpg)

[Pose Editor →](docs/pose-editor.md)

### Style hair for Unreal

Groom hair with Blender's hair tools, then export it as an Unreal-ready groom with one click.
Save your settings as presets to reuse on every character.

![The Groom Exporter listing the hair and eyebrows of the MetaHuman woman beside it](docs/images/howto/groom.jpg)

[Groom Exporter →](docs/groom-exporter.md)

### Send it home to Unreal

When you're done, export everything Unreal needs: the character's DNA, a character FBX and your
face animation. A ready-made script loads the animation into Unreal for you, and the face moves
there exactly as it did in Blender. Or export only the clothes you made, on the body skeleton, for a
MetaHuman you built in Unreal. Batch Export does it for a whole cast in one go: one .blend file per
character, each into its own folder, with a list that says which ones worked and why the others didn't.

![The Export to Unreal panel and its one button, beside the full-body MetaHuman](docs/images/howto/export.jpg)

[Export to Unreal →](docs/export-to-unreal.md)

## Get started

1. **Download** the installer for your system from the
   [Releases page](https://github.com/Mesh-Wrights/MetaHumanForBlender/releases).
   - **Windows:** run `MetaHuman-for-Blender-<version>-Setup.exe` and tick the Blender versions to
     install into.
   - **macOS:** unzip `MetaHuman-for-Blender-<version>-macOS.zip` and double-click
     **Install MetaHuman for Blender.command**.
   - **Any platform:** drag `MetaHuman-for-Blender-<version>.zip` into Blender.
2. **Export your MetaHumans** from MetaHuman Creator with *Export to DCC* (Unreal Engine 5.6 or
   newer).
3. **Open Blender**, press **N** and pick the **MetaHuman** tab, or use the **MetaHuman** menu in
   the top bar.

You need Blender 4.2 or newer. The [how-to guide](docs/HOW_TO_USE.md) walks you through every tool,
step by step.

With Blender's *Allow Online Access* on, the add-on looks for a new version once a day and offers
to install it ([Updates](docs/HOW_TO_USE.md#updates)).

## Free and open source

MetaHuman for Blender is free, under the [GPL-3.0-or-later](LICENSE), the same licence as Blender.
Use it, change it and share it. Anything you distribute that is built on it must be GPL too.

The add-on doesn't include any characters, DNA files or textures: you bring your own MetaHumans,
covered by their own licence from Epic Games.

Found a bug or have an idea? Open an
[issue](https://github.com/Mesh-Wrights/MetaHumanForBlender/issues). Want to help with the code or the docs? See
[Contributing](CONTRIBUTING.md).
