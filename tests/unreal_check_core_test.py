"""Ready for Unreal Check rules (core/unreal_check.py, core/expression.lod_channels), in plain Python: no Blender, no
Epic data. Each check fires on its problem, at its level, and is fine without it.

python tests/unreal_check_core_test.py
"""
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "addon"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _plainpath  # noqa: E402,F401  (mfb.core without Blender)
from mfb.core import expression as X  # noqa: E402
from mfb.core import unreal_check as U  # noqa: E402
from mfb.dna.reader import BlendShapeTarget, LODMapping  # noqa: E402

results = []


def check(label, cond, detail=""):
    results.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{' - ' + detail if detail else ''}")


def show(line):
    return f"{line.level}: {line.text}"


# --- the rule: every check id has a title, in the panel's order; fixes are the known ones
check("seven checks, one per item of the issue", [c for c, _ in U.CHECKS] == [
    "CHARACTERS", "SKELETONS", "CLOTHES", "MESHES", "DNA", "ANIMATION", "LOD"])
check("names: up to the limit, then how many more", U.names(["a"]) == "a" and U.names(["a", "b"]) == "a and b"
      and U.names("abcde", 3) == "a, b, c and 2 more" and U.names([]) == "")
check("worst: an error beats a warning beats fine", U.worst([U.OK, U.WARNING, U.ERROR]) == U.ERROR
      and U.worst([U.OK, U.WARNING]) == U.WARNING and U.worst([]) == U.OK)

# --- Characters
ln = U.characters(1, "Ada_rig", False)
check("one character: fine, Select shows it", ln.level == U.OK and ln.objects == ["Ada_rig"], show(ln))
ln = U.characters(2, "Ada_rig", False, pick="Bo_rig")
check("several, the first by name: a warning, with a Fix that picks the active object's", ln.level == U.WARNING
      and "first by name" in ln.text and ln.fix == "PICK" and ln.fix_arg == "Bo_rig", show(ln))
ln = U.characters(2, "Ada_rig", False)
check("several, no active character: a warning without a Fix", ln.level == U.WARNING and not ln.fix, show(ln))
ln = U.characters(3, "Bo_rig", True)
check("several, one picked: fine", ln.level == U.OK and "3 characters" in ln.text, show(ln))
check("no character: an error", U.no_character().level == U.ERROR)

# --- Skeletons
ln = U.skeletons("Ada_body_rig", "body", "Ada_head_rig")
check("separate skeletons, the body's taken: an error naming what is left out, Fix turns on Combine Skeletons",
      ln.level == U.ERROR and "no head DNA" in ln.text and ln.fix == "COMBINE"
      and ln.objects == ["Ada_body_rig", "Ada_head_rig"], show(ln))
ln = U.skeletons("Ada_head_rig", "head", "Ada_body_rig")
check("separate skeletons, the head's taken: an error, the body left out", ln.level == U.ERROR
      and "body" in ln.text and ln.fix == "COMBINE", show(ln))
check("one combined skeleton: fine", U.skeletons("Ada_rig", "combined", "").level == U.OK)
ln = U.skeletons("Ada_head_rig", "head", "")
check("a head assembled alone: fine, and said", ln.level == U.OK and "head only" in ln.text, show(ln))

# --- Clothes
ln = U.clothes("Ada_rig", [], {}, [])
check("everything skinned and weighted: fine", ln.level == U.OK and not ln.objects, show(ln))
ln = U.clothes("Ada_rig", ["Hat"], {}, [])
check("a mesh not skinned: a warning, Select shows its vertices", ln.level == U.WARNING and "Hat" in ln.text
      and ln.objects == ["Hat"] and ln.vertices, show(ln))
ln = U.clothes("Ada_rig", [], {"Shirt": 12}, [])
check("vertices without weights: a warning with the count", ln.level == U.WARNING and "Shirt (12)" in ln.text
      and ln.vertices, show(ln))
ln = U.clothes("Ada_rig", [], {}, ["Scarf"])
check("bound once, deformed by no rig now: a warning, Select shows the mesh", ln.level == U.WARNING
      and "left out" in ln.text and ln.objects == ["Scarf"] and not ln.vertices, show(ln))
check("no FBX written: fine", U.clothes("Ada_rig", ["Hat"], {}, [], written=False).level == U.OK)
ln = U.clothes("Ada_rig", [], {}, [], omitted=["Prop"])
check("Selected Meshes Only, a selected mesh the rig doesn't deform: a warning, Select shows the mesh",
      ln.level == U.WARNING and "Prop" in ln.text and "leaves them out" in ln.text and ln.objects == ["Prop"]
      and not ln.vertices, show(ln))
ln = U.clothes("Ada_rig", [], {"Shirt": 3}, [], body=True)
check("Body Only: the weights that count are the body skeleton's, and the line says so",
      ln.level == U.WARNING and "on the body skeleton" in ln.text and "Shirt (3)" in ln.text, show(ln))
check("Body Only, every vertex weighted on it: fine, and said", "body skeleton" in U.clothes(
    "Ada_rig", [], {}, [], body=True).text and U.clothes("Ada_rig", [], {}, [], body=True).level == U.OK)
check("no Fix for clothes", not any(ln.fix for ln in (U.clothes("r", ["a"], {"b": 1}, ["c"]),)))

# --- Meshes
ln = U.meshes({"head_lod0_mesh": (24050, 24049)}, [])
check("vertices added: an error naming both counts, Select shows the mesh", ln.level == U.ERROR
      and "24050" in ln.text and "24049" in ln.text and ln.objects == ["head_lod0_mesh"] and not ln.fix, show(ln))
ln = U.meshes({}, ["teeth_lod0_mesh"])
check("a mesh number its DNA doesn't have: an error", ln.level == U.ERROR and "teeth" in ln.text, show(ln))
check("every mesh matches: fine", U.meshes({}, []).level == U.OK)

# --- DNA
check("files there, valid, as the original: fine", U.dna([], [], [], []).level == U.OK)
ln = U.dna(["the head DNA (head_edit.dna)"], [], [], [])
check("a missing file: an error", ln.level == U.ERROR and "Missing" in ln.text, show(ln))
ln = U.dna([], ["the body DNA (body.dna)"], [], [])
check("a file that can't be read: an error", ln.level == U.ERROR and "Can't read" in ln.text, show(ln))
ln = U.dna([], [], [("ERROR", "head DNA: Joint names are not unique")], [])
check("a RigLogic error: an error", ln.level == U.ERROR and "unique" in ln.text, show(ln))
ln = U.dna([], [], [("WARNING", "body DNA: Solver x: radius is zero and automatic radius is off")], [])
check("a RigLogic warning: a warning", ln.level == U.WARNING, show(ln))
ln = U.dna([], [], [], ["head: Joint hierarchy differs from the original"])
check("joints or meshes differ from the original: a warning", ln.level == U.WARNING and "original" in ln.text,
      show(ln))
ln = U.dna([], [], [], [], uncompared=["the head DNA's original (head.dna) is missing"])
check("an original that can't be read: a warning that the comparison wasn't made, not the original's joints",
      ln.level == U.WARNING and "Not compared" in ln.text and "head.dna" in ln.text
      and "original's joints" not in ln.text, show(ln))
ln = U.dna([], [], [], [], needed=False)
check("an export that reads no DNA file: fine, and said", ln.level == U.OK and "no DNA" in ln.text, show(ln))
ln = U.dna(["the DNA that names the morph targets of head_lod0_mesh (head.dna)"], [], [], [], ["head_lod0_mesh"])
check("the mesh whose morph target DNA is missing is what Select shows", ln.objects == ["head_lod0_mesh"], show(ln))
neck = {"root": (0.0, 0.0, 0.0), "clavicle_out_l": (12.0, 140.0, -3.0), "spine_05": (0.0, 130.0, -4.0)}
head = {**neck, "FACIAL_C_Jaw": (0.0, 160.0, 8.0)}
apart = U.joints_apart(head, {**neck, "clavicle_out_l": (12.0, 141.0, -3.0), "spine_05": (0.0, 133.5, -4.0),
                              "calf_l": (10.0, 45.0, 0.0)})
check("a head and a body that put shared joints at different places: how many, how far, and which (#122)",
      "2 of the 3 joints" in apart and "up to 3.5 cm (spine_05)" in apart and "gaps" in apart, apart)
ln = U.dna([], [], [], [], apart=apart)
check("... a warning, on the DNA line", ln.level == U.WARNING and ln.text == apart, show(ln))
ln = U.dna(["the head DNA's morph targets (x.dna)"], [], [], [], apart=apart)
check("... beside an error: the line stays an error, and says both", ln.level == U.ERROR and "Missing" in ln.text
      and apart in ln.text, show(ln))
ln = U.dna([], [], [("WARNING", f"body DNA: Solver {i}: radius is zero") for i in range(7)], [], apart=apart)
check("... after more warnings than the line lists: still said in full", "3 more" in ln.text and apart in ln.text,
      show(ln))
near, over = ({**neck, "spine_05": (0.0, 130.0 + U.APART_CM * f, -4.0)} for f in (0.9, 1.1))
check("less than APART_CM isn't said, more is", not U.joints_apart(head, near)
      and "1 of the 3 joints" in U.joints_apart(head, over), U.joints_apart(head, over))
check("the same places, or no joint in common: nothing to say", not U.joints_apart(head, neck)
      and not U.joints_apart(head, {"calf_l": (0.0, 0.0, 0.0)}) and not U.joints_apart(head, {}))

# --- Animation
ln = U.animation("", 1, 100, (10, 50))
check("keys in the range: fine", ln.level == U.OK, show(ln))
ln = U.animation("", 1, 100, (120, 200))
check("keys after the range: a warning, Fix sets the range to them", ln.level == U.WARNING
      and ln.fix == "RANGE" and ln.fix_arg == "120,200", show(ln))
ln = U.animation("", 50, 100, (0, 20), scene_range=False)
check("keys before the range, the export's own frames: a warning, no Fix", ln.level == U.WARNING and not ln.fix,
      show(ln))
check("keys around the range, none in it: fine (the face moves through it)",
      U.animation("", 40, 60, (0, 100)).level == U.OK)
ln = U.animation("", 1, 250, (300, 300))
check("one key outside the range (a held pose): fine, and said as it is, not 'face keys in frames'",
      ln.level == U.OK and "One face key, at frame 300" in ln.text and "1-250" in ln.text
      and not ln.text.startswith("Face keys"), show(ln))
check("one key in the range: fine", U.animation("", 1, 100, (50, 50)).level == U.OK)
check("no keys: fine, and said", "No face keys" in U.animation("", 1, 100, None).text
      and U.animation("", 1, 100, None).level == U.OK)
ln = U.animation("", 10, 5, (0, 20))
check("End before Start: an error, the export stops", ln.level == U.ERROR and "stops" in ln.text, show(ln))
ln = U.animation("", 1, 10, (1, 10), baked="Ada_rig: Playing baked animation: Un-bake to edit (Face Rig panel)")
check("baked: an error, the export stops", ln.level == U.ERROR and "Un-bake" in ln.text, show(ln))
fine, off = U.animation("", 1, 100, (10, 50)), U.animation("", 50, 100, (0, 20))
check("Body Animation under controls: an error when asked for, a warning while it may be, nothing when it's off",
      [U.body_animation(fine, "Bake first", asked).level for asked in (True, None, False)]
      == [U.ERROR, U.WARNING, U.OK] and U.body_animation(fine, "", True) is fine)
ln = U.body_animation(off, "Bake first", True)
check("... kept beside what the line already says, with its Fix", off.text in ln.text and "Bake first" in ln.text
      and ln.fix == off.fix == "RANGE", ln.text)
check("no face curves written: fine, with why", U.animation("Face Animation Curves is off", 10, 5, None).level
      == U.OK)

# --- Level of detail
check("game LOD 0: fine", U.level_of_detail(0, 5, []).level == U.OK)
check("no head: fine", U.level_of_detail(None, 0, []).level == U.OK)
check("nothing changed: fine", U.level_of_detail(1, 0, []).level == U.OK)
ln = U.level_of_detail(1, 3, ["jaw_open", "brow_raise_L"])
check("changed shapes the game LOD hides: a warning naming them", ln.level == U.WARNING and "2 of the 3" in ln.text
      and "jaw_open" in ln.text and not ln.fix, show(ln))
check("every changed shape shows: fine", U.level_of_detail(2, 3, []).level == U.OK)
check("can't compare: fine, and said", "not checked" in U.level_of_detail(1, 0, [], unknown="x").text)
ln = U.level_of_detail(1, 3, ["jaw_open"], written=False)
check("no head written (clothes only): fine, nothing to compare", ln.level == U.OK and "No head written" in ln.text,
      show(ln))

# --- a check that can't run
ln = U.not_checked("DNA", "TypeError: 'NoneType' object is not subscriptable")
check("a check that can't run: a warning on its own line, saying why", ln.check == "DNA" and ln.level == U.WARNING
      and "Not checked" in ln.text and "TypeError" in ln.text, show(ln))

# --- summary
lines = [U.characters(1, "r", False), U.skeletons("r", "body", "h"), U.clothes("r", ["a"], {}, [])]
check("summary: counts and the lines' titles", U.summary(lines) == "1 error and 1 warning (Skeletons, Clothes)",
      U.summary(lines))
check("summary: empty when all is fine", U.summary([U.characters(1, "r", False)]) == "")
check("summary: plurals", U.summary([U.clothes("r", ["a"], {}, []), U.meshes({"m": (1, 2)}, []),
                                      U.dna(["x"], [], [], [])]).startswith("2 errors and 1 warning"))


# --- shapes changed, and what a LOD shows
def target(ch, idx, deltas):
    return BlendShapeTarget(ch, np.array(idx, np.uint32), np.array(deltas, np.float32).reshape(-1, 3))


def mesh(targets, complete=True):
    return NS(blend_shapes=targets, complete=complete)


a = NS(meshes=[mesh([target(0, [0, 1], [[1, 0, 0], [0, 1, 0]]), target(1, [2], [[0, 0, 1]]),
                     target(2, [3], [[1, 1, 1]]), target(4, [0, 5], [[0, 0, 0], [2, 0, 0]])])])
b = NS(meshes=[mesh([target(0, [1, 0], [[0, 1, 0], [1, 0, 0]]),          # the same, in another order
                     target(1, [2], [[0, 0, 1.5]]),                       # moved
                     target(3, [3], [[1, 0, 0]]),                         # 2 removed, 3 added
                     target(4, [5], [[2, 0, 0]])])])                      # the same, without its zero delta
check("edited channels: moved, added and removed count; order and zero deltas don't",
      U.edited_channels(a, b, [0]) == {1, 2, 3}, str(sorted(U.edited_channels(a, b, [0]))))
check("edited channels: within the tolerance is unchanged", U.edited_channels(
    NS(meshes=[mesh([target(0, [0], [[1, 0, 0]])])]), NS(meshes=[mesh([target(0, [0], [[1.00001, 0, 0]])])]), [0])
      == set())
check("edited channels: a mesh read without its blend shapes is left out",
      U.edited_channels(a, NS(meshes=[mesh([], complete=False)]), [0]) == set())
check("edited channels: a mesh not read is left out", U.edited_channels(a, NS(meshes=[None]), [0]) == set())


def lod_dna(rows_per_lod, inputs, outputs, lod_meshes, meshes):
    return NS(definition=NS(lod_meshes=LODMapping(np.arange(len(lod_meshes)), [np.array(m) for m in lod_meshes])),
              behavior=NS(blend_shape_lods=np.array(rows_per_lod, np.uint16),
                          blend_shape_inputs=np.array(inputs, np.uint16),
                          blend_shape_outputs=np.array(outputs, np.uint16)), meshes=meshes)


# rows: control -> channel. LOD 0 reads 4 rows, LOD 1 reads 2; LOD 0's mesh has targets for 0, 1, 2; LOD 1's for 0
d = lod_dna([4, 2], [0, 1, 2, 3], [0, 1, 2, 5], [[0], [1]],
            [mesh([target(0, [0], [[1, 0, 0]]), target(1, [0], [[1, 0, 0]]), target(2, [0], [[1, 0, 0]])]),
             mesh([target(0, [0], [[1, 0, 0]])])])
check("LOD channels: rows the LOD reads, onto targets its meshes have", X.lod_channels(d, 0).tolist() == [0, 1, 2]
      and X.lod_channels(d, 1).tolist() == [0], f"{X.lod_channels(d, 0).tolist()} {X.lod_channels(d, 1).tolist()}")
check("LOD channels: a LOD the DNA doesn't have shows none", X.lod_channels(d, 5).tolist() == [])
d.meshes[1] = mesh([], complete=False)
check("LOD channels: without the LOD's targets, the rows are all we know", X.lod_channels(d, 1).tolist() == [0, 1])
changed = {1, 2} & set(X.lod_channels(d, 0).tolist())
check("a changed shape LOD 1 can't show is what the LOD line names", sorted(changed - {0}) == [1, 2])

print(f"{sum(results)} passed, {len(results) - sum(results)} failed")
sys.exit(0 if all(results) else 1)
