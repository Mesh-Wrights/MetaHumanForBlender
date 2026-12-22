"""Body Game LOD's report (core/body_lod.py), in plain Python: no Blender, no Epic data.

A made-up body with three LODs: what each keeps of LOD 0's joints, helper joints and correctives, by body part, and
the sentence that says what is lost. Body parts by name, by a parent's name, and Other.

python tests/body_lod_core_test.py
"""
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "addon"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _plainpath  # noqa: E402,F401  (mfb.core without Blender)
from mfb.core import body_lod as BL  # noqa: E402
from mfb.dna.reader import LODMapping  # noqa: E402

results = []


def check(label, cond, detail=""):
    results.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{' - ' + str(detail) if str(detail) else ''}")


def mapping(rows):
    return LODMapping(np.arange(len(rows)), [np.array(r, np.int64) for r in rows])


# joint: (name, parent)
JOINTS = [("root", 0), ("pelvis", 0), ("spine_01", 1), ("clavicle_l", 2), ("upperarm_l", 3), ("lowerarm_l", 4),
          ("hand_l", 5), ("index_01_l", 6), ("index_01_bulge_l", 7), ("index_01_half_l", 7),
          ("upperarm_twist_01_l", 4), ("thigh_l", 1), ("calf_l", 11), ("foot_l", 12), ("ball_l", 13),
          ("odd_helper_l", 7), ("mystery", 16), ("neck_01", 2)]
NAMES = [n for n, _ in JOINTS]
ALL = list(range(len(JOINTS)))
DRIVEN = {0: {8, 9, 10, 15}, 1: {9, 10}, 2: {10}}       # joints the made-up RigLogic writes at each LOD


def driven(lod):
    out = np.zeros(len(JOINTS), bool)
    out[list(DRIVEN[lod])] = True
    return out


def body(geometry=True, rbf=True):
    raw = ["index_01_l.qx", "index_01_l.qy", "index_01_l.qz", "index_01_l.qw", "upperarm_l.qx", "nowhere_l.qx"]
    solvers = [NS(name="index_l_01_UERBFSolver", raw_control_indices=np.array([0, 1, 2, 3])),
               NS(name="upperarm_l_UERBFSolver", raw_control_indices=np.array([4])),
               NS(name="thigh_l_UERBFSolver", raw_control_indices=np.array([], np.int64)),     # by its name
               NS(name="something", raw_control_indices=np.array([5]))]                         # Other
    return NS(descriptor=NS(lod_count=3),
              definition=NS(joint_names=NAMES, joint_parents=np.array([p for _, p in JOINTS]),
                            lod_joints=mapping([ALL, [j for j in ALL if j != 8],
                                                [*range(8), 11, 12, 13, 14, 16, 17]]),
                            lod_meshes=mapping([[0], [1], [2]]),
                            mesh_names=["body_lod0_mesh", "body_lod1_mesh", "body_lod2_mesh"],
                            raw_control_names=raw),
              rbf=NS(solvers=solvers, lod_solvers=mapping([[0, 1, 2, 3], [1, 2], []])) if rbf else None,
              meshes=[NS(positions=np.zeros((n, 3))) for n in (100, 40, 10)] if geometry else [None, None, None])


def row(reach, part):
    p = reach.part(part)
    return None if p is None else (p.joints.text, p.helpers.text, p.correctives.text)


# --- body parts
parts = BL.joint_parts(NAMES, [p for _, p in JOINTS])
check("a finger joint is a finger joint by its name", parts[NAMES.index("index_01_bulge_l")] == "Fingers")
check("a joint whose name tells nothing takes its parent's part", parts[NAMES.index("odd_helper_l")] == "Fingers")
check("one with no parent to tell it is Other", parts[NAMES.index("mystery")] == "Other")
check("the neck, the torso, the legs and the feet",
      [parts[NAMES.index(n)] for n in ("neck_01", "pelvis", "thigh_l", "ball_l")] == ["Neck", "Torso", "Legs", "Feet"])
names = ["indextoe_01_l", "ring_02_r", "wrist_inner_r", "spine_04_latissimus_l", "clavicle_pec_r", "lowerarm_in_l",
         "calf_kneeBack_l", "thumb_03_half_r", "ankle_bck_l"]
check("toes are feet, fingers by their name, wrists are hands, the latissimus is the torso, the pec the arm",
      BL.joint_parts(names, list(range(len(names)))) ==
      ["Feet", "Fingers", "Hands", "Torso", "Arms", "Arms", "Legs", "Fingers", "Feet"],
      BL.joint_parts(names, list(range(len(names)))))
check("parents in a loop end as Other", BL.joint_parts(["a", "b"], [1, 0]) == ["Other", "Other"])

# --- LOD 0 keeps everything
dna = body()
r0 = BL.body_lod_reach(dna, 0, driven)
check("LOD 0: the whole rig", r0.total.joints.text == "18 of 18" and r0.total.helpers.text == "4 of 4"
      and r0.total.correctives.text == "4 of 4", r0.total)
check("LOD 0 sentence", BL.lost(r0) == "LOD 0: the whole body rig", BL.lost(r0))

# --- LOD 1: a finger helper and the finger corrective go
r1 = BL.body_lod_reach(dna, 1, driven)
check("LOD 1 fingers: 3 of 4 joints, 1 of 3 helpers, no corrective", row(r1, "Fingers") == ("3 of 4", "1 of 3", "0 of 1"),
      row(r1, "Fingers"))
check("LOD 1 arms keep their twist joint and corrective", row(r1, "Arms") == ("4 of 4", "1 of 1", "1 of 1"),
      row(r1, "Arms"))
check("a solver with no input counts by its name (thigh: legs)", row(r1, "Legs") == ("2 of 2", "0 of 0", "1 of 1"),
      row(r1, "Legs"))
check("a solver reading a joint the body hasn't is Other", row(r1, "Other") == ("1 of 1", "0 of 0", "0 of 1"),
      row(r1, "Other"))
check("parts with nothing at LOD 0 aren't listed, the others in order",
      [p.part for p in r1.parts] == ["Fingers", "Hands", "Arms", "Torso", "Neck", "Legs", "Feet", "Other"],
      [p.part for p in r1.parts])
check("LOD 1 sentence: what goes whole first, then what goes in part",
      BL.lost(r1) == "LOD 1: no finger correctives, no other correctives, 1 of 3 finger helper joints", BL.lost(r1))
check("LOD 1 mesh and vertices", (r1.meshes, r1.vertices, r1.vertices_lod0) == (["body_lod1_mesh"], 40, 100))

# --- LOD 2: no helpers, no correctives
r2 = BL.body_lod_reach(dna, 2, driven)
check("LOD 2 fingers: the main joint only", row(r2, "Fingers") == ("1 of 4", "0 of 3", "0 of 1"), row(r2, "Fingers"))
check("a helper RigLogic drives but the LOD doesn't list doesn't count", row(r2, "Arms") == ("3 of 4", "0 of 1", "0 of 1"),
      row(r2, "Arms"))
check("LOD 2 sentence names the finger helpers first, and says how many more",
      BL.lost(r2) == "LOD 2: no finger helper joints, no finger correctives, no arm helper joints, no arm correctives "
                     "and 2 more", BL.lost(r2))
check("a LOD past the last is the last", BL.body_lod_reach(dna, 9, driven).lod == 2)
check("without geometry, no vertex count", BL.body_lod_reach(body(geometry=False), 2, driven).vertices is None)

# --- odd files
bare = body(rbf=False)
rb = BL.body_lod_reach(bare, 1, driven)
check("no RBF solvers: no correctives anywhere", rb.total.correctives.text == "0 of 0")
short = body()
short.definition.lod_joints = mapping([ALL])            # lists LOD 0 only: every joint at every LOD
rs = BL.body_lod_reach(short, 2, driven)
check("a joint list for LOD 0 only counts every joint at every LOD", rs.total.joints.text == "18 of 18", rs.total)
whole = body()
whole.definition.lod_joints = mapping([ALL, ALL, ALL])
whole.rbf.lod_solvers = mapping([[0, 1, 2, 3]] * 3)
check("LOD 1 of a body that loses nothing", BL.lost(BL.body_lod_reach(whole, 1, lambda k: driven(0)))
      == "LOD 1: keeps every helper joint and corrective")

print(f"\n{sum(results)} passed, {len(results) - sum(results)} failed")
sys.exit(0 if all(results) else 1)
