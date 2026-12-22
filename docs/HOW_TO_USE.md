# How to use MetaHuman for Blender

This guide walks through the tools in the order you would normally use them: bring a MetaHuman into
Blender, animate and edit it, then send it back to Unreal Engine 5. Each tool has its own page:

1. [**Character Assembler**](character-assembler.md): bring a MetaHuman into Blender, with a live
   face and body rig; dress it, and add bones of your own (ears, horns, a tail) with
   [**Extra Bones**](character-assembler.md#add-ears-horns-or-a-tail-extra-bones);
   [**Make Garment LODs**](character-assembler.md#lower-levels-of-detail-for-clothes-make-garment-lods)
   gives the clothes the body's levels of detail, and
   [**Garment Atlas**](character-assembler.md#one-material-for-the-outfit-garment-atlas)
   packs the outfit into one material.
   - [**Unreal Look**](unreal-look.md): see the skin, eyes and hair close to how Unreal shows them.
   - [**Nails and Palms**](nails-and-palms.md): paint nail polish, and tint the palms and soles, on
     the body's texture.
   - [**Ring Fit**](ring-fit.md): slide rings onto a finger, sized and weighted to it.
   - [**Hand Contact Check**](hand-contact-check.md): find where the fingers go into the face, the
     body, the other hand or a prop.
   - [**Nail Maker**](nail-maker.md): shaped and long nails that follow the fingers and toes, and go
     to Unreal.
2. [**Face Rig**](face-rig.md): animate the face with the face board or the raw control curves,
   [import an iPhone Live Link Face recording](face-rig.md#import-a-live-link-face-recording) or
   [lip sync](face-rig.md#import-lip-sync) from a free lip sync tool, and
   [add natural blinks and eye movement](face-rig.md#add-blinks-and-eye-life).
3. **Expression Editor**, one page per tab:
   - [**Neutral Pose**](neutral-pose.md): reshape the face at rest; joints and lower LODs follow.
     [**Neck Seam Match**](neutral-pose.md#match-the-head-and-body-textures-at-the-neck) makes the
     head's and the body's textures meet at the neck without a line.
     [Check the eyes and the mouth](neutral-pose.md#check-the-eyes-and-the-mouth): lids on the eyeballs, lips over
     the teeth.
   - [**Expression Poses**](expression-poses.md): change how each expression moves the face.
   - [**Skin Weights**](skin-weights.md): paint how much each face joint moves the skin.
   - [**Joints Matching**](joints-matching.md): fit the joints to the face, and copy joint motion
     between expressions.
   - [**Character Blend**](character-blend.md): mix two or more MetaHumans' faces, region by
     region.
   - [**Contact Sheet**](contact-sheet.md): render chosen expressions into one labelled image, the
     original next to the edited.
4. [**Photo Match**](photo-match.md): line up a camera with each photo of a person, to sculpt
   their likeness on the head.
5. [**Body Shape**](body-shape.md): reshape the body, or take it from another mesh; the limbs' joints and the lower LODs follow.
   - [**Finger Controls**](finger-controls.md): sliders that curl and spread each finger, and make a
     fist.
   - [**Hand Detail**](hand-detail.md): sculpt knuckle creases, veins and palm lines into the
     body's textures.
   - [**Hand Shape**](hand-shape.md): longer fingers, bigger knuckles, a wider palm, with sliders, on
     both hands at once.
   - [**Grip a Prop**](grip-a-prop.md): close a hand around an object, each finger stopping where it
     touches.
   - [**Hand Range of Motion**](hand-range-of-motion.md): an animation that bends every finger and
     the wrist, to check a hand edit, a glove or a ring.
   - [**Body Game LOD**](body-game-lod.md): see the hands and body at the level of detail the game shows.
6. [**Body Motion Retarget**](motion-retarget.md): play a Mixamo, BVH or mocap clip on the body.
7. [**Hand Poses**](hand-poses.md): put a hand in a fist, point, relax or grip in one click, and
   save your own hand poses.
8. [**Pose Editor**](pose-editor.md): fix body and neck deformation with RBF corrective poses.
9. [**Body Animation Controls**](body-animation-controls.md): animate the body by hand, with IK feet
   and hands and a few easy controls.
10. [**DNA History**](dna-history.md): save versions of a character's DNA and put one back in the scene.
11. [**Groom Exporter**](groom-exporter.md): attach hair to the character so it follows the face
    and body, export hair as Alembic grooms for Unreal, with
    [physics guides](groom-exporter.md#physics-guides) made from your hair, and
    [refit hair](groom-exporter.md#refit-hair-to-a-changed-head-or-another-character) when the head changes
    or to put it on another character.
    - [**Grow Hair**](grow-hair.md): start a scalp, brow, beard or peach fuzz groom from ready-made regions.
    - [**Groom Check**](groom-exporter.md#groom-check): find what will go wrong with a groom before
      you export it.
    - [**Eyelash Maker**](eyelash-maker.md): grow strand eyelashes along the lids that close with the blink.
    - [**Hat Hair**](hat-hair.md): make a copy of a groom that fits under a hat, hood or helmet.
    - [**Hairstyle Library**](hairstyle-library.md): save hair as a style and put it on any MetaHuman.
12. [**Hair Cards**](hair-cards.md): make game hair cards, with their textures, from Blender hair.
13. [**Export to Unreal**](export-to-unreal.md): send the DNA, the character FBX and the face
    animation back to Unreal, or [straight into the project you have open](export-to-unreal.md#send-to-unreal-straight-into-your-open-project).
14. [**Export for Other Apps**](export-for-other-apps.md): give a copy of the head the 52 ARKit face
    shapes, and export it as FBX for engines and apps that don't run RigLogic.
15. [**Clean Up DNA Copies**](clean-up-dna-copies.md): find the DNA working copies no .blend file
    uses any more, and move them out of the way.

Each page starts with where to open the tool, then numbered steps that match the numbers on its
picture, and ends with what to do if something doesn't work. On the [website](https://mesh-wrights.github.io/MetaHumanForBlenderSite/docs/), click a picture or an
animation to see it bigger.

## Before you start

You need:

- **Blender 4.2 or newer.** It is tested on Blender 5.3.
- **MetaHumans exported from MetaHuman Creator** with *Export to DCC* (UE 5.6 or newer). Each
  character is a folder holding `head.dna`, `body.dna`, a `Maps` folder with textures, and a
  picture. Put all the character folders in one folder, your *MetaHumans directory*.
- **For the round trip to Unreal:** Unreal Engine 5.6 or newer with Epic's MetaHuman plugins. The
  face is driven by the MetaHuman face post-process anim blueprint.

The add-on comes without any characters, DNA files or textures. You use your own, under Epic's
MetaHuman licence.

**Save your .blend file before you edit a character.** The Expression Editor, Body Shape and the Pose
Editor write each change to a new working copy of the DNA next to the .blend file: `<name>_edit.dna`,
then `<name>_edit_2.dna` and so on. With an unsaved file it goes to Blender's temporary folder, where it
can get lost. A working copy is never written again, so <kbd>Ctrl</kbd>+<kbd>Z</kbd> gives back the DNA
with the scene, and a .blend file saved with **Save Copy**, or its backup (`.blend1`), keeps the DNA it
was saved with.

The copies add up: each takes 50 to 65 MB for a MetaHuman Creator head with its blend shapes, 4 MB for
a body, and the add-on doesn't delete any. [**Clean Up DNA Copies**](clean-up-dna-copies.md) lists the
copies in a folder with the .blend files and backups that still use them, and moves the unused ones to
an `Unused DNA` folder, ready to delete. An armature names the DNA files it uses in its custom
properties (Object Properties → Custom Properties): `mfb_head_dna` and `mfb_body_dna` for the DNA in
use, `mfb_dna_path` and those ending in `_original` for the DNA it was assembled from, and
`mfb_wrap_from` for the one the next **Neutral From Mesh** with **Any Topology** starts from.

## Install

1. Download `MetaHuman-for-Blender-<version>.zip` from the
   [Releases page](https://github.com/Mesh-Wrights/MetaHumanForBlender/releases), or the installer
   for Windows or macOS from the same page.
2. With the zip: in Blender, go to **Edit → Preferences → Get Extensions**, open the **⌄** menu at
   the top right, choose **Install from Disk** and pick the zip. You can also drag the zip into
   the Blender window.
3. With an installer: run it, tick the Blender versions to install into, and restart Blender if it
   was open.

### Updates

Once a day, when Blender's **Allow Online Access** is on (**Edit → Preferences → System →
Network**), the add-on looks for a newer release on GitHub. When there is one, a notice opens:

- **Install Now** downloads the new version, checks it against the release's size and hash, then
  shows **Install**, which installs it with Blender's own **Install from Disk** into the same
  extension repository and enables it again. Save your work first. Install is greyed out while
  the Pose Editor holds a rig, a Game LOD preview is on, Blender is baking or rendering, or
  Blender is busy with the extension repository or can't write to it (then use the release
  page).
- **Cancel** leaves it: **MetaHuman → Update Available** opens the notice again.

A version that needs a newer Blender is reported but not offered. A copy installed some other way
than as an extension, or in Blender's system extensions, is sent to the release page. The installers update several Blender versions
at once: download the new one from the release page. **MetaHuman → Check for Updates** checks at
any time. Turn the daily check off with **Check for Updates Daily** in the add-on preferences.
Nothing is sent but the request for the release index. No request is made while online access is
off.

Versions 1.0.6 and 1.0.7 have no update check: install the next version by hand once, as above,
and it tells you about the ones after it.

## Where the tools are

- **Sidebar:** in the 3D Viewport press <kbd>N</kbd> and open the **MetaHuman** tab. It has a
  panel for each tool: Character Assembler, Face Rig, Expression Editor, Body Shape, Retarget, Hand
  Poses, Pose Editor, Body Animation Controls, DNA History, Photo Match, Export to Unreal, Export for
  Other Apps, Groom Exporter, Hair Cards and Clean Up DNA Copies. Click a panel's title to expand it.
- **Top-bar menu:** the **MetaHuman** menu opens the Character Assembler, Expression Editor, Body
  Shape, Retarget, Hand Poses, Body Animation Controls, Pose Editor, DNA History, Photo Match, Groom Exporter, Hair Cards and Clean Up DNA Copies as floating panels. **Face Rig**, **Export to Unreal** and
  **Export for Other Apps** are in the sidebar only. The menu also has the built-in guide (**Documentation**), the add-on's licence,
  **Check for Updates** and **About**.
- **Preferences:** **Edit → Preferences → Add-ons → MetaHuman for Blender** holds the
  MetaHumans directory, **Check for Updates Daily** and **Check for Updates**, the version and
  environment checks that show whether Blender and numpy are suitable, **Copy Details**, the
  built-in guide (**Documentation**) and the add-on's licence.

![The MetaHuman menu open in the 3D Viewport: Character Assembler, Expression Editor, Pose Editor, Groom Exporter, Documentation, View Licence, Check for Updates and About](images/howto/menu.jpg)

## Not included

- **Machine-learning joint matching:** it needs Epic's model, which cannot be redistributed.
- **Upgrading an MH.4 rig to the MH.6 rig definition:** it needs Epic's MH.6 template and rig
  definition files. Upgrading the DNA *file format* to version 2.5 is included (**Upgrade DNA
  File** in the [Pose Editor](pose-editor.md)).

## Getting help

**MetaHuman → About**, or the add-on preferences, shows your version and environment checks.
**Copy Details** copies them to
the clipboard, ready to paste into a bug report on the
[issues page](https://github.com/Mesh-Wrights/MetaHumanForBlender/issues).
