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
passes when it prints `[PASS]` and no `[FAIL]` or traceback.

The full suite also needs Epic's archetype DNA files from a local Unreal Engine install, so it runs
on your own machine: `tests/run_all_tests.ps1` (set the Blender, Python and Unreal paths at the top
first). Run it when your change touches DNA reading or writing, the rigs, or the export.

When you fix a bug, add a test that fails without the fix.

### Pull requests

1. Make a branch from `main`, with one change per branch.
2. Keep the pull request to that change, and say which issue it closes (`Closes #123`).
3. If it changes what a user sees or does, update the guide in `docs/` too. The docs use plain
   words and name the buttons as the add-on shows them.
4. Make sure the checks pass.

`main` is protected: every change goes in through a pull request and a review. Releases are made by
the maintainers.

## Licence

MetaHuman for Blender is under the [GPL-3.0-or-later](LICENSE). By contributing, you agree that
your contribution is released under the same licence.
