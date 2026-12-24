"""Headless test of Bind to Body (blender/bind.py) on an assembled character.

blender -b --factory-startup --python tests/blender_bind_test.py -- <ArchetypeDNA folder> <out folder>

A dress (the body pushed out 5 mm along its normals) and a braid (a tube behind the head, down to the shoulders)
are bound to the rig. Checks: the weights copy the body's, at most the DNA's limit of joints per vertex,
normalized; the dress follows the body when upperarm_l, thigh_r and head are posed; the braid's top follows the
head joint and its bottom the body; the hair band follows the joints on a character scaled x1.1; a necklace above
the band that isn't marked as hair keeps the body's weights; the head's face joints are copied only when asked;
the character's own meshes are left alone, the live rig still runs and the character still exports whole.
"""
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Euler, Matrix

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "addon"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _testutil import reset_scene  # noqa: E402
import mfb  # noqa: E402
from mfb.blender import bind, rig  # noqa: E402
from mfb.dna.reader import read_dna  # noqa: E402
from mfb.blender.assemble import AssembleOptions, assemble, scan_folder  # noqa: E402

folder, out = sys.argv[sys.argv.index("--") + 1:][:2]
out = Path(out)
out.mkdir(parents=True, exist_ok=True)


def check(label, cond, detail=""):
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{' - ' + detail if detail else ''}")


reset_scene()
mfb.register()
scan = scan_folder(folder)
res = assemble(AssembleOptions(head_dna=scan.head, body_dna=scan.body, name="B", blend_shapes=False,
                               materials=False))
arm = res["armatures"]["body"]
body = bind.character_mesh(arm, "body")
head = bind.character_mesh(arm, "head")
scene = bpy.context.scene
check("the body and head meshes are found", body is not None and head is not None
      and body.name.startswith("body_lod0") and head.name.startswith("head_lod0"),
      f"{body and body.name}, {head and head.name}")
CAP = bind.dna_influences(body)
mi = int(body["mfb_mesh_index"])
want_cap = read_dna(body["mfb_dna_path"], blend_shapes=False, meshes={mi}).meshes[mi].max_influences
check("the influence limit is the body DNA mesh's", CAP == want_cap and CAP != bind.DEFAULT_INFLUENCES,
      f"{CAP} (DNA {want_cap})")
stray = bpy.data.objects.new("NoDNA", bpy.data.meshes.new("NoDNA"))
check("without a DNA to read, the limit falls back to 8", bind.dna_influences(stray) == bind.DEFAULT_INFLUENCES)
bpy.data.objects.remove(stray)


def weights_of(obj) -> list[dict[str, float]]:
    names = {g.index: g.name for g in obj.vertex_groups}
    return [{names[g.group]: g.weight for g in v.groups if g.weight > 0} for v in obj.data.vertices]


def bone_pos(name: str) -> np.ndarray:
    return np.array(arm.matrix_world @ arm.data.bones[name].head_local)


def new_mesh(name: str, verts, faces) -> bpy.types.Object:
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(map(float, v)) for v in verts], [], [tuple(map(int, f)) for f in faces])
    obj = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def tube(name: str, top: np.ndarray, bottom: np.ndarray, radius: float, rings: int = 24, sides: int = 8):
    verts, faces = [], []
    for r in range(rings):
        c = top + (bottom - top) * r / (rings - 1)
        for s in range(sides):
            a = 2 * math.pi * s / sides
            verts.append(c + radius * np.array([math.cos(a), math.sin(a), 0.0]))
    for r in range(rings - 1):
        for s in range(sides):
            i, j = r * sides + s, r * sides + (s + 1) % sides
            faces.append((i, j, j + sides, i + sides))
    return new_mesh(name, verts, faces)


last_error = [""]


def run_bind(objs, **kw):
    last_error[0] = ""
    name = kw.pop("armature") if "armature" in kw else arm.name
    extra = {"scene": kw.pop("scene")} if "scene" in kw else {}
    with bpy.context.temp_override(selected_objects=list(objs), active_object=objs[0] if objs else None, **extra):
        try:
            return bpy.ops.mfb.bind_to_body(armature=name, **kw)
        except RuntimeError as e:
            last_error[0] = str(e).strip().splitlines()[-1]
            print("   refused:", last_error[0])
            return {"CANCELLED"}


def evaluated(obj) -> np.ndarray:
    dg = bpy.context.evaluated_depsgraph_get()
    ev = obj.evaluated_get(dg)
    me = ev.to_mesh()
    co = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("co", co)
    ev.to_mesh_clear()
    m = np.array(ev.matrix_world)
    return co.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3]


def rest_pose():
    for pb in arm.pose.bones:
        pb.matrix_basis = Matrix()
    bpy.context.view_layer.update()


body_weights_before = weights_of(body)
body_groups_before = [g.name for g in body.vertex_groups]

def top(w: dict, cap: int) -> dict:
    kept = dict(sorted(w.items(), key=lambda kv: -kv[1])[:cap])
    total = sum(kept.values())
    return {k: v / total for k, v in kept.items()}


def pushed_body(name: str, distance: float) -> bpy.types.Object:
    """A copy of the body pushed out along its normals, without weights."""
    me = body.data.copy()
    me.name = name
    obj = bpy.data.objects.new(name, me)
    scene.collection.objects.link(obj)
    obj.vertex_groups.clear()
    co = np.empty(len(me.vertices) * 3)
    nrm = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("co", co)
    me.vertices.foreach_get("normal", nrm)
    me.vertices.foreach_set("co", co + distance * nrm)
    me.update()
    return obj


# --- a second skin 1 mm off the body takes the body's weights, away from the toes: the body's toes touch, so a
# vertex pushed out between two toes is nearer the next one and takes its weights (the docs say so)
skin = pushed_body("Skin", 0.001)
check("bind a skin 1 mm off the body", run_bind([skin]) == {"FINISHED"})
sw = weights_of(skin)
diff = np.array([sum(abs(a.get(k, 0) - b.get(k, 0)) for k in set(a) | set(b))
                 for a, b in zip(sw, (top(w, CAP) for w in body_weights_before))])
toes = np.array(["toe" in max(w, key=w.get) for w in body_weights_before])
check("off the toes it copies the body's weights (99% of vertices within 0.05)",
      np.quantile(diff[~toes], 0.99) < 0.05,
      f"median {np.median(diff[~toes]):.4f}, p99 {np.quantile(diff[~toes], 0.99):.4f}; on the toes p99 "
      f"{np.quantile(diff[toes], 0.99):.4f}")
bpy.data.objects.remove(skin)

# --- the dress: the body pushed out 5 mm
dress = pushed_body("Dress", 0.005)
check("bind the dress", run_bind([dress]) == {"FINISHED"})
check("the dress is parented to the rig", dress.parent == arm)
check("its Armature modifier is first, on the rig",
      len(dress.modifiers) > 0 and dress.modifiers[0].type == "ARMATURE" and dress.modifiers[0].object == arm)
dw = weights_of(dress)
counts = [len(w) for w in dw]
sums = np.array([sum(w.values()) for w in dw])
check(f"at most {CAP} joints per vertex", max(counts) <= CAP and min(counts) >= 1, f"{min(counts)}..{max(counts)}")
check("every vertex's weights sum to 1", np.allclose(sums, 1.0, atol=1e-5), f"{sums.min():.6f}..{sums.max():.6f}")
for limit in (4,):
    check(f"Influences per Vertex {limit}", run_bind([dress], max_influences=limit) == {"FINISHED"}
          and max(len(w) for w in weights_of(dress)) == limit)
check("bind the dress again with the DNA's limit", run_bind([dress]) == {"FINISHED"} and weights_of(dress) == dw)

rest_body, rest_dress = evaluated(body), evaluated(dress)
gap_rest = np.linalg.norm(rest_dress - rest_body, axis=1)
arm.pose.bones["upperarm_l"].rotation_mode = "XYZ"
arm.pose.bones["upperarm_l"].rotation_euler = Euler((0, 0, math.radians(60)))
arm.pose.bones["thigh_r"].rotation_mode = "XYZ"
arm.pose.bones["thigh_r"].rotation_euler = Euler((0, 0, math.radians(-45)))
arm.pose.bones["head"].rotation_mode = "XYZ"
arm.pose.bones["head"].rotation_euler = Euler((math.radians(25), 0, 0))
bpy.context.view_layer.update()
posed_body, posed_dress = evaluated(body), evaluated(dress)
moved = np.linalg.norm(posed_body - rest_body, axis=1)
gap = np.linalg.norm(posed_dress - posed_body, axis=1)
check("the pose moves the body", np.quantile(moved, 0.9) > 0.02, f"p90 {np.quantile(moved, 0.9) * 1000:.1f} mm")
check("posed, the dress stays on the body (p99 gap under 15 mm, rest 5 mm)", np.quantile(gap, 0.99) < 0.015,
      f"rest p99 {np.quantile(gap_rest, 0.99) * 1000:.1f} mm, posed p99 {np.quantile(gap, 0.99) * 1000:.1f} mm, "
      f"max {gap.max() * 1000:.1f} mm")
nonrest = [pb.name for pb in arm.pose.bones if pb.name not in ("upperarm_l", "thigh_r", "head")
           and not pb.name.startswith("FACIAL_")
      and any(abs(a - b) > 1e-6 for ra, rb in zip(pb.matrix_basis, Matrix()) for a, b in zip(ra, rb))]
check("the live rig still runs after binding (body correctives move other joints)", len(nonrest) > 0,
      f"{len(nonrest)} joints, e.g. {nonrest[:3]}")
rest_pose()

# --- the braid: hair, the whole mesh
neck, headj = bone_pos("neck_01"), bone_pos("head")
up = (headj - neck) / np.linalg.norm(headj - neck)
back = np.array([0.0, 0.11, 0.0])                    # behind the head (the character faces -Y)
braid_top, braid_bottom = headj + back + 0.06 * up, neck + back - 0.25 * up
braid = tube("Braid", braid_top, braid_bottom, 0.015)
check("bind the braid as hair", run_bind([braid], hair="MESH") == {"FINISHED"})
bw = weights_of(braid)
pts = np.array([braid.matrix_world @ v.co for v in braid.data.vertices])
t = (pts - neck) @ (headj - neck) / float((headj - neck) @ (headj - neck))
above = t >= 0.0
below = t <= -0.5
check("above neck_01 the braid follows the head joint only",
      all(bw[i] == {"head": 1.0} for i in np.nonzero(above)[0]),
      f"{int(above.sum())} vertices")
check("below the band the braid keeps the body's weights",
      below.any() and all(bw[i].get("head", 0.0) < 0.999 and len(bw[i]) >= 1 for i in np.nonzero(below)[0])
      and any("head" not in bw[i] for i in np.nonzero(below)[0]), f"{int(below.sum())} vertices")
rest_braid = evaluated(braid)
arm.pose.bones["head"].rotation_euler = Euler((math.radians(25), 0, 0))
bpy.context.view_layer.update()
posed_braid = evaluated(braid)
pb = arm.pose.bones["head"]
rigid = np.array(arm.matrix_world @ pb.matrix @ arm.data.bones["head"].matrix_local.inverted()
                 @ arm.matrix_world.inverted())
want = rest_braid[above] @ rigid[:3, :3].T + rigid[:3, 3]
err = np.linalg.norm(posed_braid[above] - want, axis=1).max()
check("the braid's top turns with the head joint", err < 1e-4, f"max {err * 1000:.3f} mm")
rest_pose()

# --- a necklace above neck_01, not marked as hair, bound with the braid marked by a vertex group
necklace = tube("Necklace", neck + 0.03 * up, neck + 0.04 * up, 0.075, rings=2, sides=24)
check("bind the necklace without hair", run_bind([necklace]) == {"FINISHED"})
plain = weights_of(necklace)
braid2 = tube("Braid2", braid_top, braid_bottom, 0.015)
vg = braid2.vertex_groups.new(name="hair")
vg.add(list(range(len(braid2.data.vertices))), 1.0, "REPLACE")
check("bind the necklace and a braid marked by a 'hair' group", run_bind([necklace, braid2], hair="GROUP")
      == {"FINISHED"})
check("the necklace keeps the body's weights", weights_of(necklace) == plain)
b2 = weights_of(braid2)
check("the braid's 'hair' group stays, and its top follows the head joint",
      "hair" in braid2.vertex_groups and all(b2[i].get("head") == 1.0 and len(b2[i]) == 2
                                             for i in np.nonzero(above)[0]),
      str(b2[int(np.nonzero(above)[0][0])]))

# --- the face joints of the head, only when asked
nose = bone_pos("FACIAL_C_NoseTip") if "FACIAL_C_NoseTip" in arm.data.bones else headj + np.array([0, -0.1, 0])
grid = [nose + np.array([x, -0.02, z]) for z in (-0.02, 0.0, 0.02) for x in (-0.03, 0.0, 0.03)]
mask = new_mesh("Mask", grid, [(0, 1, 4, 3), (1, 2, 5, 4), (3, 4, 7, 6), (4, 5, 8, 7)])
check("bind a mask from the body only", run_bind([mask]) == {"FINISHED"})
check("from the body only: no face joint",
      not any(g.name.startswith("FACIAL_") for g in mask.vertex_groups), str([g.name for g in mask.vertex_groups]))
check("bind the mask from the head too", run_bind([mask], from_head=True) == {"FINISHED"})
check("from the head too: face joints", any(g.name.startswith("FACIAL_") for g in mask.vertex_groups),
      str([g.name for g in mask.vertex_groups][:5]))

# --- refusals
check("the character's own meshes are refused", run_bind([body]) == {"CANCELLED"}
      and "is a mesh of a character" in last_error[0])
twin = bpy.data.objects.new("Twin", braid.data)
scene.collection.objects.link(twin)
before = weights_of(braid)
check("two objects sharing a mesh are refused", run_bind([braid, twin]) == {"CANCELLED"}
      and "shares its mesh" in last_error[0])
check("one object sharing its mesh with an unselected one is refused, and the mesh keeps its weights",
      run_bind([braid]) == {"CANCELLED"} and "shares its mesh with Twin" in last_error[0]
      and weights_of(twin) == before)
bpy.data.objects.remove(twin)
half = tube("HalfSleeve", bone_pos("upperarm_l") + np.array([0, 0, 0.02]), bone_pos("lowerarm_l"), 0.06)
half.modifiers.new("Mirror", "MIRROR")
check("a mesh with a live Mirror modifier is refused, unchanged",
      run_bind([half]) == {"CANCELLED"} and "Mirror modifier" in last_error[0]
      and not len(half.vertex_groups) and half.parent is None)
bpy.data.objects.remove(half)

# --- a garment with shape keys of its own: the face rig leaves them alone
scarf = tube("Scarf", neck + back * 0.0 - 0.02 * up, neck - 0.06 * up, 0.08)
scarf.shape_key_add(name="Basis")
scarf.shape_key_add(name="Fit").value = 0.7
check("bind a scarf with a shape key", run_bind([scarf]) == {"FINISHED"})
check("the scarf is marked as bound", scarf.get(rig.PROP_BOUND) is True and scarf not in rig.face_meshes(arm))
rig.update_face(arm, force=True)
check("a face rig update leaves the scarf's shape key alone",
      abs(scarf.data.shape_keys.key_blocks["Fit"].value - 0.7) < 1e-6,
      f"{scarf.data.shape_keys.key_blocks['Fit'].value:.3f}")

# --- an imported garment with a disabled Armature modifier masked by a vertex group
sleeve = tube("Sleeve", bone_pos("upperarm_l") * 0.7 + bone_pos("lowerarm_l") * 0.3,
              bone_pos("upperarm_l") * 0.2 + bone_pos("lowerarm_l") * 0.8, 0.07)
sleeve.vertex_groups.new(name="mask").add([0], 1.0, "REPLACE")
old = sleeve.modifiers.new("Subdivision", "SUBSURF")
mod = sleeve.modifiers.new("Old Armature", "ARMATURE")
mod.show_viewport = mod.show_render = False
mod.vertex_group = "mask"
mod.use_bone_envelopes = True
check("bind a sleeve with a disabled, masked Armature modifier", run_bind([sleeve]) == {"FINISHED"})
check("its modifier is reused where it was, on the rig, enabled, for the whole mesh",
      list(sleeve.modifiers) == [old, mod] and mod.object == arm and mod.show_viewport and mod.show_render
      and mod.vertex_group == "" and not mod.use_bone_envelopes and mod.use_vertex_groups)
old.show_viewport = False
rest_sleeve = evaluated(sleeve)
arm.pose.bones["upperarm_l"].rotation_euler = Euler((0, 0, math.radians(60)))
bpy.context.view_layer.update()
moved = np.linalg.norm(evaluated(sleeve) - rest_sleeve, axis=1)
check("posed, every vertex of the sleeve follows the arm", moved.min() > 0.01, f"min {moved.min() * 1000:.1f} mm")
rest_pose()

# --- two active Armature modifiers would both deform the mesh: refused
twice = tube("Twice", bone_pos("upperarm_l"), bone_pos("lowerarm_l"), 0.07)
for n in ("Armature", "Armature.001"):
    twice.modifiers.new(n, "ARMATURE").object = arm
check("a mesh with two active Armature modifiers is refused, unchanged",
      run_bind([twice]) == {"CANCELLED"} and "2 active Armature modifiers" in last_error[0]
      and not len(twice.vertex_groups) and twice.parent is None)
bpy.data.objects.remove(twice)

# --- a garment put in place by a shape key is bound where the key puts it
pelvis, forearm = bone_pos("pelvis"), (bone_pos("lowerarm_l") + bone_pos("hand_l")) / 2
cuff = tube("Cuff", pelvis + np.array([0.0, 0.0, 0.01]), pelvis - np.array([0.0, 0.0, 0.01]), 0.2, rings=2)
cuff.shape_key_add(name="Basis")
fit = cuff.shape_key_add(name="Fit")
for v, kp in zip(cuff.data.vertices, fit.data):
    kp.co = forearm + (np.array(v.co) - pelvis) * 0.25
fit.value = 1.0
check("bind a cuff fitted to the forearm by a shape key", run_bind([cuff]) == {"FINISHED"})
tops = [max(w, key=w.get) for w in weights_of(cuff)]
check("it takes the forearm's weights, not the pelvis's", all(t.endswith("_l") and ("arm" in t or "hand" in t)
                                                              for t in tops), str(sorted(set(tops))))
fit.value = 0.0
check("with the key at 0 it takes the pelvis's", run_bind([cuff]) == {"FINISHED"}
      and not any("arm" in max(w, key=w.get) for w in weights_of(cuff)))

# --- the only rig is in another scene
other = bpy.data.scenes.new("Other")
lone = tube("Lone", np.array([0, 0, 1.0]), np.array([0, 0, 0.9]), 0.05)
scene.collection.objects.unlink(lone)
other.collection.objects.link(lone)
check("in a scene without a character, no rig is picked",
      run_bind([lone], armature="", scene=other) == {"CANCELLED"} and "Pick the character's rig" in last_error[0])
check("a rig of another scene is refused", run_bind([lone], scene=other) == {"CANCELLED"}
      and "not a rig with an assembled body in this scene" in last_error[0] and lone.parent is None)
bpy.data.objects.remove(lone)
bpy.data.scenes.remove(other)
check("a hair group named after a joint is refused", run_bind([braid], hair="GROUP", hair_group="head")
      == {"CANCELLED"} and "named after a joint" in last_error[0])
check("the character's own meshes are left alone",
      [g.name for g in body.vertex_groups] == body_groups_before and weights_of(body) == body_weights_before)

# --- hide the body: it stays in the rig
check("bind with Hide Body", run_bind([dress], hide_body=True) == {"FINISHED"})
check("the body is hidden in the viewport and renders, and stays in the rig",
      not body.visible_get() and body.hide_render and body.parent == arm)

# --- the character still exports whole, garments included
res_exp = bpy.ops.mfb.export_unreal(directory=str(out), armature=arm.name, character=True, animation=False, dna=False)
fbx = out / f"{arm.name.removesuffix('_rig')}.fbx"
data = fbx.read_bytes() if fbx.exists() else b""
check("Export to Unreal still writes the character, with the dress and the body", res_exp == {"FINISHED"}
      and b"Dress" in data and body.name.encode() in data, f"{fbx.name}, {len(data)} bytes")

# --- a character scaled x1.1: the band follows the joints
weights_unscaled = [w.get("head", 0.0) for w in bw]
arm.scale = (1.1, 1.1, 1.1)
bpy.context.view_layer.update()
o = np.array(arm.matrix_world.translation)
braid3 = tube("Braid3", o + (braid_top - o) * 1.1, o + (braid_bottom - o) * 1.1, 0.015 * 1.1)
check("bind a braid on the scaled character", run_bind([braid3], hair="MESH") == {"FINISHED"})
weights_scaled = [w.get("head", 0.0) for w in weights_of(braid3)]
d = np.abs(np.array(weights_scaled) - np.array(weights_unscaled)).max()
check("scaled x1.1, the same braid vertices follow the head joint", d < 1e-3, f"max difference {d:.5f}")

# --- a character assembled with the head's teeth but not its skin: Copy From Head Too is refused
reset_scene()
res2 = assemble(AssembleOptions(head_dna=scan.head, body_dna=scan.body, name="NoSkin", blend_shapes=False,
                                materials=False, face_board=False,
                                mesh_filter={"body_lod0_mesh", "teeth_lod0_mesh"}))
arm2 = res2["armatures"]["body"]
print("   built:", sorted(o.data.name for o in arm2.children if o.type == "MESH"))
check("the head's skin is not taken for its teeth", bind.character_mesh(arm2, "head") is None
      and any(o.data.name.startswith("teeth") for o in arm2.children))
cube = tube("Hat", np.array([0, 0, 1.0]), np.array([0, 0, 0.9]), 0.05)
check("Copy From Head Too is refused without the head's skin",
      run_bind([cube], armature=arm2.name, from_head=True) == {"CANCELLED"} and "no head skin mesh" in last_error[0])
check("the character binds from its body", run_bind([cube], armature=arm2.name) == {"FINISHED"}
      and cube.parent == arm2)

# --- vertices over a part of the body without weights: refused, nothing changed
body2 = bind.character_mesh(arm2, "body")
spot = np.array(body2.matrix_world @ body2.data.vertices[0].co)
near = [v.index for v in body2.data.vertices if np.linalg.norm(np.array(body2.matrix_world @ v.co) - spot) < 0.05]
for g in body2.vertex_groups:
    g.remove(near)
patch = new_mesh("Patch", [spot + np.array([x, y, 0]) for y in (-0.005, 0.005) for x in (-0.005, 0.005)],
                 [(0, 1, 3, 2)])
patch.vertex_groups.new(name="pelvis").add([0, 1, 2, 3], 1.0, "REPLACE")
chest = np.array(arm2.matrix_world @ arm2.data.bones["spine_03"].head_local)
vest = tube("Vest", chest + np.array([0, 0, 0.05]), chest - np.array([0, 0, 0.05]), 0.25)
check("vertices that would get no weight are refused, with a good mesh selected first",
      run_bind([vest, patch], armature=arm2.name) == {"CANCELLED"} and "of Patch" in last_error[0], last_error[0])
check("and nothing is changed, on any selected mesh", weights_of(patch) == [{"pelvis": 1.0}] * 4
      and patch.parent is None and not len(vest.vertex_groups) and vest.parent is None and not len(vest.modifiers)
      and rig.PROP_BOUND not in vest)

# --- a rotated garment on a rig scaled unevenly keeps its place
arm2.scale = (1.1, 1.0, 1.0)
tilted = tube("Tilted", np.array([0.0, 0.0, 1.2]), np.array([0.0, 0.0, 1.0]), 0.2)
tilted.rotation_euler = Euler((0, 0, math.radians(45)))
bpy.context.view_layer.update()
before_world = [tuple(tilted.matrix_world @ v.co) for v in tilted.data.vertices]
check("bind a rotated garment to a rig scaled (1.1, 1, 1)", run_bind([tilted], armature=arm2.name) == {"FINISHED"})
bpy.context.view_layer.update()
after_world = evaluated(tilted)
err = np.abs(after_world - np.array(before_world)).max()
check("it stays where it was", tilted.parent == arm2 and err < 1e-5, f"max {err * 1000:.4f} mm")

# --- refused before any change: a rig scaled to zero, object constraints, absolute keys, a key masked by a joint
arm2.scale = (1.0, 1.0, 0.0)
bpy.context.view_layer.update()
flat = tube("Flat", np.array([0.0, 0.0, 1.2]), np.array([0.0, 0.0, 1.0]), 0.2)
check("a rig scaled to zero is refused, the mesh unchanged",
      run_bind([flat], armature=arm2.name) == {"CANCELLED"} and "NoSkin_rig has a scale of zero" in last_error[0]
      and not len(flat.vertex_groups) and flat.parent is None)
arm2.scale = (1.0, 1.0, 1.0)
bpy.context.view_layer.update()
tiny = tube("Tiny", np.array([0.0, 0.0, 1.2]) / 5e-5, np.array([0.0, 0.0, 1.0]) / 5e-5, 0.2 / 5e-5)
tiny.scale = (5e-5, 5e-5, 5e-5)
bpy.context.view_layer.update()
check("a mesh scaled down to 0.00005 binds", run_bind([tiny], armature=arm2.name) == {"FINISHED"}
      and tiny.parent == arm2)
holder = bpy.data.objects.new("Holder", None)
bpy.context.scene.collection.objects.link(holder)
holder.location = (1.0, 0.0, 0.0)
held = tube("Held", np.array([-1.0, 0.0, 1.2]), np.array([-1.0, 0.0, 1.0]), 0.2)
held.constraints.new("CHILD_OF").target = holder
check("a mesh moved by a Child Of constraint is refused, unchanged",
      run_bind([held], armature=arm2.name) == {"CANCELLED"}
      and "object constraints (Child Of)" in last_error[0] and held.parent is None and not len(held.vertex_groups))
absolute = tube("Absolute", np.array([0.0, 0.0, 1.2]), np.array([0.0, 0.0, 1.0]), 0.2)
absolute.shape_key_add(name="Basis")
absolute.shape_key_add(name="Key 1")
absolute.data.shape_keys.use_relative = False
check("a mesh with absolute shape keys is refused", run_bind([absolute], armature=arm2.name) == {"CANCELLED"}
      and "absolute shape keys" in last_error[0]
      and absolute.parent is None)
masked = tube("Masked", np.array([0.0, 0.0, 1.2]), np.array([0.0, 0.0, 1.0]), 0.2)
masked.vertex_groups.new(name="spine_03").add([0, 1, 2], 1.0, "REPLACE")
masked.shape_key_add(name="Basis")
mk = masked.shape_key_add(name="Fit")
mk.vertex_group = "spine_03"
mk.value = 1.0
check("a mesh whose shape key is masked by a group named after a joint is refused, unchanged",
      run_bind([masked], armature=arm2.name) == {"CANCELLED"}
      and "shape keys Fit are masked" in last_error[0] and masked.parent is None
      and [g.name for g in masked.vertex_groups] == ["spine_03"] and mk.vertex_group == "spine_03")

# --- a mesh left in Edit Mode while another object is the active one: refused before its old weights are removed
edited = tube("Edited", np.array([0.0, 0.0, 1.2]), np.array([0.0, 0.0, 1.0]), 0.2)
plain = tube("Plain", np.array([0.0, 0.0, 1.2]), np.array([0.0, 0.0, 1.0]), 0.2)
run_bind([edited], armature=arm2.name)
had = weights_of(edited)
bpy.context.view_layer.objects.active = edited
bpy.ops.object.mode_set(mode="EDIT")
bpy.context.view_layer.objects.active = plain
r = run_bind([plain, edited], armature=arm2.name)
bpy.context.view_layer.objects.active = edited
bpy.ops.object.mode_set(mode="OBJECT")
check("a mesh in Edit Mode is refused, saying so, with its weights as they were and the mesh before it unchanged",
      r == {"CANCELLED"} and "Edited is in Edit Mode" in last_error[0] and len(had) and weights_of(edited) == had
      and not len(plain.vertex_groups) and plain.parent is None,
      f"{last_error[0]}; {sum(map(len, weights_of(edited)))} of {sum(map(len, had))} weights left")
