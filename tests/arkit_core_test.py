"""ARKit Face Shapes maths (core/arkit.py), in plain Python: no Blender, no Epic data. The 52 names, the mapping to
MetaHuman controls, the raw values of a shape, the joints' moves and the skinning, and the shapes made from a stand-in
rig.

python tests/arkit_core_test.py
"""
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "addon"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _plainpath  # noqa: E402,F401  (mfb.core without Blender)
from mfb.core import arkit as A  # noqa: E402
from mfb.dna.reader import BlendShapeTarget, LODMapping  # noqa: E402

results = []


def check(label, cond, detail=""):
    results.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{' - ' + detail if detail else ''}")


def close(a, b, tol=1e-6):
    return np.allclose(np.asarray(a, np.float64), np.asarray(b, np.float64), atol=tol)


# --------------------------------------------------------------------------- the names and the table

# Apple's ARFaceAnchor.BlendShapeLocation, as its documentation groups them (left eye 7, right eye 7, mouth and jaw
# 27, eyebrows cheeks and nose 10, tongue 1)
GROUPS = {"eye": 14, "jaw": 4, "mouth": 23, "brow": 5, "cheek": 3, "nose": 2, "tongue": 1}
names = A.NAMES
check("52 ARKit shapes, each named once", len(names) == 52 and len(set(names)) == 52, str(len(names)))
check("named as Apple's API writes them: lower camel case, letters only",
      all(n[0].islower() and n.isalpha() for n in names), ", ".join(n for n in names if not n[0].islower()))
counted = {g: sum(n.startswith(g) for n in names) for g in GROUPS}
check("Apple's groups: 14 eye, 4 jaw, 23 mouth, 5 brow, 3 cheek, 2 nose, 1 tongue", counted == GROUPS, str(counted))
sided = [n for n in names if n.endswith("Left")]
check("each of the 20 Left shapes has its Right twin", len(sided) == 20 and all(n[:-4] + "Right" in names for n in sided),
      str(len(sided)))
for n in ("eyeBlinkLeft", "jawOpen", "mouthClose", "browInnerUp", "cheekPuff", "noseSneerRight", "tongueOut",
          "mouthRollUpper", "mouthShrugLower", "eyeLookInLeft", "mouthPressRight"):
    check(f"{n} is one of them, with its meaning", n in names and A.MEANING.get(n))
check("the mapping names every shape and nothing else", set(A.MAPPING) == set(names),
      str(sorted(set(A.MAPPING) ^ set(names))))
check("each shape poses at least one control, at weights within 0..1",
      all(t and all(0 < w <= 1 for w in t.values()) for t in A.MAPPING.values()))
check("the right side is the left's mirror: eyeLookInRight turns the right eye toward the nose (eyeLookLeftR)",
      A.MAPPING["eyeLookInRight"] == {"eyeLookLeftR": 1.0} and A.MAPPING["eyeLookInLeft"] == {"eyeLookRightL": 1.0})
check("mouthSmileRight: the right corner pull and a little cheek raise",
      A.MAPPING["mouthSmileRight"] == {"mouthCornerPullR": 1.0, "eyeCheekRaiseR": 0.25})
check("a shape without a side keeps its controls: jawOpen", A.MAPPING["jawOpen"] == {"jawOpen": 1.0})
check("mouthClose is made on top of jawOpen", A.ON_TOP_OF == {"mouthClose": "jawOpen"})

# --------------------------------------------------------------------------- raw values

raw_names = ["CTRL_expressions.jawOpen", "CTRL_expressions.eyeCheekRaiseL", "CTRL_expressions.mouthCornerPullL",
             "neck_01.qx", "CTRL_expressions.eyeBlinkL"]
table = {"mouthSmileLeft": {"mouthCornerPullL": 1.0, "eyeCheekRaiseL": 0.25},
         "cheekSquintLeft": {"eyeCheekRaiseL": 1.0}, "jawOpen": {"jawOpen": 1.0}, "eyeBlinkLeft": {"eyeBlinkL": 0.5},
         "browInnerUp": {"browRaiseInL": 1.0}}
v = A.raw_values("mouthSmileLeft", raw_names, table)
check("a shape's controls at their weights, the others at 0", close(v, [0, 0.25, 1, 0, 0]), str(v))
v = A.raw_values(("mouthSmileLeft", "cheekSquintLeft"), raw_names, table)
check("shapes together add up, kept within 0..1", close(v, [0, 1, 1, 0, 0]), str(v))
check("a control the DNA lacks is left out", close(A.raw_values("browInnerUp", raw_names, table), np.zeros(5)))
check("missing_controls names it", A.missing_controls(raw_names, table) == ["browRaiseInL"],
      str(A.missing_controls(raw_names, table)))
check("an unknown shape poses nothing", close(A.raw_values("noSuchShape", raw_names, table), np.zeros(5)))

# --------------------------------------------------------------------------- joints and skinning


def skeleton(rotations=None):
    """root (0) -> jaw (1) 10 up -> tip (2) 5 forward along the jaw's z; rotations in degrees."""
    return NS(descriptor=NS(rotation_unit="degrees", lod_count=2),
              definition=NS(joint_names=["head", "FACIAL_C_Jaw", "FACIAL_C_JawTip"], joint_parents=np.array([0, 0, 1]),
                            neutral_translations=np.array([[0, 0, 0], [0, 10, 0], [0, 0, 5]], np.float64),
                            neutral_rotations=np.zeros((3, 3)) if rotations is None else np.asarray(rotations, float)))


dna = skeleton()
moves = A.joint_moves(dna, np.zeros((3, 9)))
check("no deltas: no joint moves", close(moves, np.tile(np.eye(4), (3, 1, 1))))
deltas = np.zeros((3, 9))
deltas[1, 3] = 90.0                       # the jaw turns 90 degrees about x
moves = A.joint_moves(dna, deltas)
tip = moves[2] @ [0, 10, 5, 1]            # the tip's rest place, moved
check("a turn of a joint carries its children round it", close(tip[:3], [0, 10 - 5, 0], 1e-9), str(tip[:3]))
check("the turned joint stays where it is", close((moves[1] @ [0, 10, 0, 1])[:3], [0, 10, 0], 1e-9))
deltas = np.zeros((3, 9))
deltas[1, 0:3] = [1, 2, 3]                # moved in its parent's frame
check("a translation moves the joint and its children by it", close(A.joint_moves(dna, deltas)[2, :3, 3], [1, 2, 3]))
turned = skeleton([[0, 0, 0], [0, 0, 90], [0, 0, 0]])     # the jaw at rest is turned 90 degrees about z
deltas = np.zeros((3, 9))
deltas[1, 0:3] = [1, 0, 0]
m = A.joint_moves(turned, deltas)
check("a translation is in the parent's frame, not the joint's own", close(m[1, :3, 3], [1, 0, 0]), str(m[1, :3, 3]))
deltas = np.zeros((3, 9))
deltas[1, 3] = 90.0                       # about the jaw's own x, which is the root's y once turned about z
m = A.joint_moves(turned, deltas)
check("a rotation turns the joint after its rest rotation (about its own axes)",
      close((m[2] @ [0, 10, 5, 1])[:3], [5, 10, 0], 1e-9), str((m[2] @ [0, 10, 5, 1])[:3]))
deltas = np.zeros((3, 9))
deltas[1, 6:9] = [1, 1, 1]                # twice the size
m = A.joint_moves(dna, deltas)
check("a scale scales about the joint", close((m[1] @ [0, 11, 0, 1])[:3], [0, 12, 0]), str((m[1] @ [0, 11, 0, 1])[:3]))

points = np.array([[0, 10, 5], [0, 10, 5], [9, 9, 9]], np.float64)
weights = np.array([[1.0, 0.0], [0.5, 0.5], [0.0, 0.0]])
joints = np.array([[2, 0], [2, 0], [0, 0]])
deltas = np.zeros((3, 9))
deltas[1, 3] = 90.0
moved = A.skin(points, weights, joints, A.joint_moves(dna, deltas))
check("skinning: a vertex on one joint moves with it", close(moved[0], [0, 5, 0], 1e-9), str(moved[0]))
check("skinning: half on a joint that stays moves half way (linear)", close(moved[1], [0, 7.5, 2.5], 1e-9),
      str(moved[1]))
check("skinning: a vertex without weight stays", close(moved[2], [9, 9, 9]))
check("skinning: weights are divided by their sum, as Blender's Armature modifier does",
      close(A.skin(points[:1], weights[:1] * 4, joints[:1], A.joint_moves(dna, deltas)), moved[:1]))

# --------------------------------------------------------------------------- a mesh posed, and the shapes


def mesh(n=3, targets=()):
    return NS(positions=np.array([[0, 10, 5], [1, 10, 5], [5, 0, 0]], np.float64)[:n],
              skin_weights=[np.array([1.0]), np.array([1.0]), np.array([1.0])][:n],
              skin_joints=[np.array([2]), np.array([2]), np.array([0])][:n], blend_shapes=list(targets))


target = BlendShapeTarget(channel=1, vertex_indices=np.array([2], np.uint32), deltas=np.array([[0, 0, 2]], np.float32))
dna.meshes = [mesh(targets=[target]), mesh(), None, mesh(0)]
dna.definition.mesh_names = ["head_lod0_mesh", "saliva_lod0_mesh", "teeth_lod0_mesh", "eyeLeft_lod0_mesh"]
dna.definition.lod_meshes = LODMapping(lods=np.array([0, 0], np.uint16), indices=[np.array([0, 1, 2, 3], np.uint16)])
dna.definition.raw_control_names = ["CTRL_expressions.jawOpen", "CTRL_expressions.mouthLipsTogetherUL"]
co = A.posed_points(dna, 0, np.array([0.0, 0.5]), np.tile(np.eye(4), (3, 1, 1)))
check("a mesh posed: its blend shape added at its channel's weight", close(co[2], [5, 0, 1]), str(co[2]))
check("lod_meshes: the meshes of the LOD with geometry, without the helpers", A.lod_meshes(dna, 0) == [0],
      str(A.lod_meshes(dna, 0)))
check("lod_meshes: the helpers too when asked", A.lod_meshes(dna, 0, helpers=True) == [0, 1])


class StandInRig:
    """jawOpen turns the jaw 90 degrees about x and drives blend shape channel 1; mouthLipsTogetherUL moves the
    jaw 1 along x, but only with the jaw open (as the MetaHuman lips-together controls do nothing on a closed jaw)."""

    def __init__(self, dna, lod):
        self.raw_count = 2
        self.lod = lod

    def evaluate_raw(self, raw):
        deltas = np.zeros((3, 9))
        deltas[1, 3] = 90.0 * raw[0]
        deltas[1, 0] = raw[0] * raw[1]
        weights = np.array([0.0, raw[0]])
        return NS(joint_deltas=deltas, blend_shapes=weights)


real = A.RigLogic
A.RigLogic = StandInRig
try:
    seen = []
    shapes = A.make_shapes(dna, 0, [0], mapping={"jawOpen": {"jawOpen": 1.0},
                                                 "mouthClose": {"mouthLipsTogetherUL": 1.0}},
                           names=("jawOpen", "mouthClose"), progress=lambda d, t: seen.append((d, t)))
finally:
    A.RigLogic = real
s = shapes[0]
check("make_shapes: the neutral is the mesh at rest", close(s["neutral"], dna.meshes[0].positions))
check("make_shapes: a shape is the face posed less the neutral, joints and blend shapes in it",
      close(s["jawOpen"][0], [0, -5, -5], 1e-9) and close(s["jawOpen"][2], [0, 0, 2]),
      f"{s['jawOpen'][0]} {s['jawOpen'][2]}")
check("make_shapes: mouthClose is the face posed with jawOpen too, less jawOpen alone",
      close(s["mouthClose"][0], [1, 0, 0], 1e-9) and close(s["mouthClose"][2], [0, 0, 0]), str(s["mouthClose"][0]))
check("make_shapes: progress after each shape", seen == [(1, 2), (2, 2)], str(seen))
for bad, args in (("a LOD the DNA hasn't", (dna, 5, [0])), ("no mesh", (dna, 0, [])),
                  ("a DNA without the face controls", (NS(**{**vars(dna), "definition": NS(
                      **{**vars(dna.definition), "raw_control_names": ["neck_01.qx"]})}), 0, [0]))):
    try:
        A.make_shapes(*args)
        check(f"make_shapes refuses {bad}", False)
    except A.ARKitError as exc:
        check(f"make_shapes refuses {bad}", True, str(exc))

# --------------------------------------------------------------------------- the copy's skin

names_j = ["root", "head", "FACIAL_C_FacialRoot", "FACIAL_C_Jaw", "FACIAL_L_Eye", "FACIAL_orphan"]
parents = np.array([0, 0, 1, 2, 2, 5])
owner = A.face_joint_owner(names_j, parents)
check("face joints give their weights to the nearest parent that isn't one (the head)",
      [names_j[o] for o in owner] == ["root", "head", "head", "head", "head", "FACIAL_orphan"],
      str([names_j[o] for o in owner]))
m = NS(skin_weights=[np.array([0.6, 0.4]), np.array([0.5, 0.5]), np.array([0.0, 1.0])],
       skin_joints=[np.array([3, 4]), np.array([0, 3]), np.array([3, 0])])
merged = A.merged_weights(m, owner)
check("weights on the same owner add up; other joints keep theirs; zero weights are left out",
      merged == [{1: 1.0}, {0: 0.5, 1: 0.5}, {0: 1.0}], str(merged))

print(f"\n{sum(results)}/{len(results)} passed")
sys.exit(0 if all(results) else 1)
