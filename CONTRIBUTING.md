# Contributing to MetaHuman for Blender

Thanks for helping. Bug reports, ideas, fixes to the docs and code are all welcome.

By taking part you agree to follow the [Code of Conduct](CODE_OF_CONDUCT.md).

## Report a bug

[Open a bug report](https://github.com/Mesh-Wrights/MetaHumanForBlender/issues/new?template=bug_report.yml).
The most useful report says:

- the versions of the add-on, Blender and your system;
- the steps that make it happen, from a new scene if you can;
- what you expected, and what happened instead;
- the error from Blender's **Info** editor or system console, if there is one.

**Don't attach files exported from MetaHuman Creator**: DNA files, textures or FBX files of your
characters come under Epic's licence, and an issue is public. Say which preset or which kind of
character it happens with instead. If a maintainer needs a file, they will ask for a private way to
send it.

A security problem doesn't go in an issue: see the [security policy](SECURITY.md).

## Suggest a feature

[Open a feature request](https://github.com/Mesh-Wrights/MetaHumanForBlender/issues/new?template=feature_request.yml).
Say what you want to do and why it is hard today: the problem matters more than a solution.

For a question, or an idea you want to talk through first, use
[Discussions](https://github.com/Mesh-Wrights/MetaHumanForBlender/discussions).

## Change the code or the docs

For anything bigger than a small fix, open an issue first, or comment on the one that exists, so we
can agree on the approach before you put time in.

### Layout

- `addon/mfb/` is the add-on, a Blender extension (Blender 4.2 or newer).
  - `core/` and `dna/` run in plain Python: they must never import `bpy` or the add-on's Blender
    layer (`mfb.blender`, `mfb.groom`). The checks refuse a pull request that does.
  - `blender/`, `groom/` and `ue/` are the Blender and Unreal side.
- `docs/` holds the user guides the README links to.
- `tests/` holds the test suites.

### Never commit Epic's files

DNA files, `.uasset`, `.ma` and `.mb` files from Epic, MetaHuman Creator or Unreal Engine must
never be committed, in a test or anywhere else. The checks refuse them.

### Build and try it

Build the extension from the repository with Blender:

```
blender --factory-startup --command extension build --source-dir addon/mfb --output-dir dist
```

Then drag `dist/mfb-<version>.zip` into Blender to install it.

### Tests

Every pull request runs the [Checks](.github/workflows/checks.yml) workflow: the static checks, the
plain-Python suites, the extension build and the Blender suites that need no Epic data. A suite
passes when it exits with code 0, prints at least one `[PASS]`, and prints no `[FAIL]` and no
traceback.

#### Without Epic's files

You can run the same checks as the workflow on your own machine, with Python 3.11 or newer and
NumPy (`pip install numpy`), and a Blender for the Blender suites. The commands are in
[checks.yml](.github/workflows/checks.yml), for example:

```
python tests/ci_run_suite.py -- python tests/ci_static_checks.py
python tests/ci_run_suite.py -- python tests/bind_core_test.py
python tests/ci_run_suite.py -- blender -b --factory-startup --python-exit-code 1 --python tests/blender_prefs_test.py
```

#### The full suite

`tests/run_all_tests.ps1` runs every suite, and prints one line per suite with its passes and
failures, then the suites that failed; it exits with 1 if there are any. Most suites read Epic's
files, which can't be in the repository, so it runs on your own machine only. It needs:

- **Blender** and **Python** with **NumPy** and **Pillow** (`pip install numpy pillow`).
- **Unreal Engine** with the MetaHuman plugin (the script points to 5.7), for the archetype DNA files in
  `Engine/Plugins/MetaHuman/MetaHumanCoreTechLib/Content/ArchetypeDNA` (`SKM_Face.dna`,
  `SKM_Body.dna`).
- **MetaHuman for Maya**, unpacked into `_reference/` at the top of the repository (the folder is
  ignored by git). The suite looks there for the expression editor's `MH.6/template.dna` and the
  character assembler's `assets/shared/masks` folder, so keep Epic's folder layout as it is.

Set the paths to Blender, Python and Unreal Engine at the top of the script, then run:

```
powershell -File tests\run_all_tests.ps1
```

These are optional, and the suites that use them run without them, with fewer checks:

- Left-handed DNA files in `_reference/left_handed/`: the archetype exported from Unreal with the
  MetaHuman-compatible axes (`SKM_Face_left.dna`, `SKM_Body_left.dna`) and with the default axes
  (`SKM_Face_default.dna`, `SKM_Body_default.dna`).
- Unreal's per-region wrinkle masks, from a UE 5.7 *Export to DCC* of any MetaHuman, in
  `tests/out/doc_metahuman`.

Run the full suite when your change touches DNA reading or writing, the rigs or the export. If you
can't set it up, say so in the pull request, and a maintainer will run it.

When you fix a bug, add a test that fails without the fix.

### Pull requests

1. Make a branch from `main`, with one change per branch.
2. Keep the pull request to that change, and say which issue it closes (`Closes #123`).
3. If it changes what a user sees or does, update the guide in `docs/` too. The docs use plain
   words and name the buttons as the add-on shows them.
4. Make sure the checks pass.

`main` is protected: every change goes in through a pull request, and a maintainer reviews every
pull request from a contributor. Releases are made by the maintainers.

## Licence

MetaHuman for Blender is under the [GPL-3.0-or-later](LICENSE). By contributing, you agree that
your contribution is released under the same licence.
