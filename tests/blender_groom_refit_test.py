"""Headless test of Refit Groom (blender/groom_refit.py).

blender -b --factory-startup --python tests/blender_groom_refit_test.py [-- <ArchetypeDNA folder>]

Without arguments, on characters made here, so it needs no Epic data: a head (a sphere with UVs) on a rig, hair on it
with root UVs, and other characters: the same head turned and moved (on a rig that stands elsewhere), the same again
in centimetres, the head widened with a bump, and a head with other vertices. Checks: the operator is in the Groom
Exporter's panel; a copy onto the turned head moves as one piece with it (0.001 mm), its parent and Surface become
the other character's, and the hair itself doesn't change; in centimetres, its points and widths are 100 times
larger; onto the widened head, each root keeps its place on the skin (by its UV) and its height, each segment its
length, and no point is left under the skin (the Penetration Report's measure) where some were lifted out; a strand
far from the skin moves with the whole head and gets a note; Replace moves the hair itself onto To and records To's
DNA, which From then offers by default; the refusals (no hair, From and To the same character, heads of other
vertices, no head on To, a DNA file that isn't there, hair outside the view layer, two hair objects that share their
data, to replace) change nothing. With the argument, on Epic's archetype head: refit from its own DNA onto itself moves nothing; after its
neutral is widened with a bump, refit from the DNA it was assembled from puts every root back on the skin at its
height, keeps the lengths and leaves nothing under the skin; the body DNA is refused; and 20,000 strands are timed.
"""
import math
import sys
import time
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "addon"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _testutil import reset_scene  # noqa: E402
import mfb  # noqa: E402
from mfb.blender import groom_refit as GR, meshio as MIO, penetration  # noqa: E402

args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
fails = 0


def check(label, cond, detail=""):
    global fails
    fails += not cond
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{' - ' + detail if detail else ''}")


# ---------------------------------------------------------------- helpers

CENTRE = np.array([0.0, 0.0, 1.6])


def sphere(radius=0.1, rings=24, sides=32, top=1.3):
    """Points, quads and the UV of each quad's corners of a sphere without its caps, around CENTRE."""
    pts, faces, uvs = [], [], []
    for r in range(rings):
        la = -top + 2 * top * r / (rings - 1)
        for s in range(sides):
            lo = 2 * math.pi * s / sides
            pts.append(CENTRE + radius * np.array([math.cos(la) * math.cos(lo), math.cos(la) * math.sin(lo),
                                                   math.sin(la)]))
    for r in range(rings - 1):
        for s in range(sides):
            a, b = r * sides + s, r * sides + (s + 1) % sides
            faces.append((a, b, b + sides, a + sides))
            u0, u1, v0, v1 = s / sides, (s + 1) / sides, r / (rings - 1), (r + 1) / (rings - 1)
            uvs.append(((u0, v0), (u1, v0), (u1, v1), (u0, v1)))
    return np.array(pts), faces, uvs


HEAD = sphere()


def character(name, points=None, faces=None, uvs=None, metres=True, world=Matrix()):
    """A rig and its LOD 0 head (a sphere with UVs unless given)."""
    points = HEAD[0] if points is None else points
    faces, uvs = faces or HEAD[1], uvs or HEAD[2]
    arm = bpy.data.objects.new(name, bpy.data.armatures.new(name))
    bpy.context.scene.collection.objects.link(arm)
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="EDIT")
    eb = arm.data.edit_bones.new("head")
    eb.head, eb.tail = (0, 0, 1.5), (0, 0, 1.7)
    bpy.ops.object.mode_set(mode="OBJECT")
    arm["mfb_metres"], arm["mfb_units_version"] = metres, 2
    me = bpy.data.meshes.new("head_lod0_mesh")
    me.from_pydata([tuple(map(float, p)) for p in points], [], faces)
    uv = me.uv_layers.new(name="UVMap")
    for poly, corner_uvs in zip(me.polygons, uvs):
        for li, u in zip(poly.loop_indices, corner_uvs):
            uv.data[li].uv = u
    head = bpy.data.objects.new(f"{name}_head", me)
    bpy.context.scene.collection.objects.link(head)
    head["mfb_role"], head["mfb_mesh_index"], head["mfb_dna_path"] = "head", 0, f"//{name}.dna"
    head.parent = arm
    arm.matrix_world = world
    bpy.context.view_layer.update()
    return arm, head


def rig_points(obj, arm, co):
    m = np.array(arm.matrix_world.inverted() @ obj.matrix_world)
    return co @ m[:3, :3].T + m[:3, 3]


def world(obj, co):
    m = np.array(obj.matrix_world)
    return co @ m[:3, :3].T + m[:3, 3]


def hair_points(hair):
    sizes, co = GR._hair_points(hair.data)
    return sizes, co


def surface_places(head, n, seed, up=-2.0):
    """n random places on a head mesh, where its normal's Z is above `up`: (points in its space, normals, UVs)."""
    rng = np.random.default_rng(seed)
    me = head.data
    me.calc_loop_triangles()
    tris = MIO.triangles(me)
    loops = MIO.read(me.loop_triangles, "loops", 3, np.int64)
    co = MIO.positions(me, np.float64)
    uv = MIO.read(me.uv_layers.active.data, "uv", 2, np.float64)
    nz = np.cross(co[tris[:, 1]] - co[tris[:, 0]], co[tris[:, 2]] - co[tris[:, 0]])
    nz = nz[:, 2] / np.maximum(np.linalg.norm(nz, axis=1), 1e-30)
    t = rng.choice(np.flatnonzero(nz > up), n)
    b = rng.dirichlet((2, 2, 2), n)
    p = np.einsum("nk,nki->ni", b, co[tris[t]])
    nr = np.cross(co[tris[t, 1]] - co[tris[t, 0]], co[tris[t, 2]] - co[tris[t, 0]])
    nr /= np.linalg.norm(nr, axis=1, keepdims=True)
    return p, nr, np.einsum("nk,nki->ni", b, uv[loops[t]])


def make_hair(name, head, n=40, points=10, step=0.003, seed=1, lying=False, fall=1.0, up=-2.0):
    """Hair on `head`: strands rising from the skin and falling (by `fall`; or with `lying`, along the skin), with
    root UVs, where the skin's normal's Z is above `up`."""
    p, nr, uv = surface_places(head, n, seed, up)
    out = []
    down = np.array([0.0, 0.0, -1.0])
    for root, normal in zip(p, nr):
        side = np.cross(normal, [0.0, 0.0, 1.0])
        side = side / np.linalg.norm(side) if np.linalg.norm(side) > 1e-6 else np.array([1.0, 0.0, 0.0])
        q = root + 0.0002 * normal
        for k in range(points):
            out.append(q.copy())
            d = (side + 0.02 * normal) if lying else normal * (1 - fall * k / points) + down * (fall * k / points)
            q = q + step * d / np.linalg.norm(d)
    cd = bpy.data.hair_curves.new(name)
    cd.add_curves([points] * n)
    cd.position_data.foreach_set("vector", np.array(out, np.float32).ravel())
    ra = cd.attributes.get("radius") or cd.attributes.new("radius", "FLOAT", "POINT")
    ra.data.foreach_set("value", np.full(n * points, 0.00005, np.float32))
    sa = cd.attributes.get("surface_uv_coordinate") or cd.attributes.new("surface_uv_coordinate", "FLOAT2", "CURVE")
    sa.data.foreach_set("vector", uv.astype(np.float32).ravel())
    ob = bpy.data.objects.new(name, cd)
    bpy.context.scene.collection.objects.link(ob)
    cd.surface, cd.surface_uv_map = head, "UVMap"
    ob.parent = head
    ob.matrix_world = head.matrix_world
    bpy.context.view_layer.update()
    return ob


report = [""]


def run(selected, **kw):
    report[0] = ""
    out = StringIO()
    active = selected[-1] if selected else None
    with bpy.context.temp_override(selected_objects=list(selected), active_object=active, object=active):
        try:
            with redirect_stdout(out):
                result = bpy.ops.mfb.refit_groom(**kw)
        except RuntimeError as e:
            report[0] = str(e).strip()
            return {"CANCELLED"}
    report[0] = out.getvalue().strip()
    return result


def made(selected, **kw):
    """The objects a refit made, or None when it was refused."""
    before = set(bpy.data.objects)
    if run(selected, **kw) != {"FINISHED"}:
        return None
    return sorted((o for o in bpy.data.objects if o not in before), key=lambda o: o.name)


def state(obj):
    sizes, co = hair_points(obj)
    return (co.tobytes(), [tuple(r) for r in obj.matrix_world], obj.parent, obj.data.surface, sorted(obj.keys()))


def refused(label, why, selected, **kw):
    blocks = (len(bpy.data.objects), len(bpy.data.hair_curves))
    states = [state(o) for o in selected if o.type == "CURVES"]
    result = run(selected, **kw)
    check(f"refused, nothing changed: {label}", result == {"CANCELLED"} and why in report[0]
          and (len(bpy.data.objects), len(bpy.data.hair_curves)) == blocks
          and [state(o) for o in selected if o.type == "CURVES"] == states, report[0])


def signed_mm(head, points_world):
    surface = penetration.SkinSurface(bpy.context, [head])
    return surface.signed(points_world)


def segs(co, sizes):
    s = np.linalg.norm(co[1:] - co[:-1], axis=1)
    keep = np.ones(len(co) - 1, bool)
    keep[np.cumsum(sizes)[:-1] - 1] = False
    return s[keep]


# ---------------------------------------------------------------- characters made here
reset_scene()
mfb.register()
scene = bpy.context.scene
check("the operator is in the Groom Exporter's panel", hasattr(bpy.ops.mfb, "refit_groom")
      and "mfb.refit_groom" in Path(ROOT / "addon/mfb/groom/ui.py").read_text(encoding="utf-8"))

A, headA = character("Ada_rig")
hair = make_hair("Brows", headA)
before = state(hair)
sizes, co = hair_points(hair)
in_A = rig_points(hair, A, co)

R0 = Matrix.Rotation(0.3, 3, Vector((0.2, 0.3, 1.0)).normalized())
r0, t0 = np.array(R0), np.array([0.01, -0.02, 0.03])
turned = (HEAD[0] - CENTRE) @ r0.T + CENTRE + t0
placeB = Matrix.Translation((2.0, 1.0, 0.0)) @ Matrix.Rotation(0.5, 4, "Z")
B, headB = character("Bea_rig", turned, world=placeB)
check("characters made here count as characters", GR.character_rigs(scene) == [A, B])

copies = made([hair], source_kind="CHARACTER", source=A.name, target=B.name, result="COPY")
ok = copies is not None and len(copies) == 1
check("a copy is made, named for To", ok and copies[0].name == "Brows_Bea", report[0])
if ok:
    c = copies[0]
    _, cco = hair_points(c)
    want = (in_A - CENTRE) @ r0.T + CENTRE + t0
    err = np.abs(rig_points(c, B, cco) - want).max()
    check("onto the turned head: the copy moves as one piece with it (0.001 mm)", err < 1e-6, f"{err * 1000:.2e} mm")
    check("... its parent and Surface are To's head", c.parent == headB and c.data.surface == headB
          and c.data.surface_uv_map == "UVMap")
    check("... and it records To's DNA", c.get(GR.PROP_FIT_DNA) == headB["mfb_dna_path"])
    check("the hair itself doesn't change", state(hair) == before)
    check("the report says what was done", "Refit 1 hair object (40 strands) from Ada_rig to Bea_rig as copies"
          in report[0], report[0])

# hair and its guides, with guide weights
from mfb.groom import guides as GG, ui as gui  # noqa: E402

curls = make_hair("Curls", headA, seed=6)
settings = scene.mfb_groom_guides
settings.mode, settings.total, settings.write_weights = "TOTAL", 8, True
with bpy.context.temp_override(selected_objects=[curls], active_object=curls, object=curls):
    bpy.ops.mfb.groom_make_guides()
leads = GG.linked_guides(curls)
copies = made([leads, curls], source_kind="CHARACTER", source=A.name, target=B.name, result="COPY")
ok = copies is not None and len(copies) == 2
check("hair and its guides: a copy of each", ok and GG.has_weights(curls), report[0])
if ok:
    c, g = copies if copies[0].name == "Curls_Bea" else copies[::-1]
    check("... the hair's copy points to the guides' copy, its parent now", GG.linked_guides(c) == g
          and g[GG.GUIDES_FOR] == c and g.parent == c and GG.has_weights(c) and GG.linked_guides(curls) == leads)
    bpy.context.view_layer.update()
    _, gco = hair_points(g)
    _, was = hair_points(leads)
    want = (rig_points(leads, A, was) - CENTRE) @ r0.T + CENTRE + t0
    check("... which is where the refit put it", np.abs(rig_points(g, B, gco) - want).max() < 1e-4)
    rows = {it.obj: it for it in scene.mfb_groom.items}
    check("... both are listed, not ticked, with the hair's group", c in rows and g in rows and rows[g].guides
          and not rows[c].include and (rows[g].group_id, rows[g].group_name) == (rows[curls].group_id,
                                                                                 rows[curls].group_name))
copies = made([curls], source_kind="CHARACTER", source=A.name, target=B.name, result="COPY")
check("the hair alone: its copy has no guide weights, and the report says why", copies is not None
      and not GG.has_weights(copies[0]) and GG.linked_guides(copies[0]) is None and "guide weights" in report[0],
      report[0])

B.location.x += 0.5                             # so that the hair object moves, and takes along what hangs on it
bpy.context.view_layer.update()
_, was = hair_points(leads)
want = (rig_points(leads, A, was) - CENTRE) @ r0.T + CENTRE + t0
made([leads, curls], source_kind="CHARACTER", source=A.name, target=B.name, result="REPLACE")
bpy.context.view_layer.update()
_, gco = hair_points(leads)
off = np.abs(rig_points(leads, B, gco) - want).max()
check("Replace, the guides selected before the hair they hang on: they stay where they were put", leads.parent == curls
      and off < 1e-4, f"{off:.3f}")
B.location.x -= 0.5
bpy.context.view_layer.update()

# in centimetres
Bc, headBc = character("Cal_rig", turned * 100.0, metres=False)
copies = made([hair], source_kind="CHARACTER", source=A.name, target=Bc.name, result="COPY")
if copies:
    c = copies[0]
    _, cco = hair_points(c)
    want = ((in_A - CENTRE) @ r0.T + CENTRE + t0) * 100.0
    err = np.abs(rig_points(c, Bc, cco) - want).max()
    r = np.zeros(len(cco), np.float32)
    c.data.attributes["radius"].data.foreach_get("value", r)
    check("to a rig in centimetres: the points are 100 times larger", err < 1e-4, f"{err * 10:.2e} mm")
    check("... and the widths", np.allclose(r, 0.005))
else:
    check("to a rig in centimetres", False, report[0])

# widened, with a bump
wide = (HEAD[0] - CENTRE) * [1.15, 1.0, 1.0] + CENTRE
bump_at = HEAD[0][12 * 32 + 3]
w = np.exp(-(np.linalg.norm(HEAD[0] - bump_at, axis=1) / 0.03) ** 2)
wide += 0.008 * w[:, None] * (HEAD[0] - CENTRE) / 0.1
W, headW = character("Wil_rig", wide)
copies = made([hair], source_kind="CHARACTER", source=A.name, target=W.name, result="COPY")
if copies:
    c = copies[0]
    cs, cco = hair_points(c)
    first = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    s_old, _ = signed_mm(headA, world(hair, co)[first])
    s_new, _ = signed_mm(headW, world(c, cco)[first])
    check("onto the widened head: each root at its height above the skin", np.abs(s_new - s_old).max() < 1e-3,
          f"{np.abs(s_new - s_old).max():.2e} mm")
    lengths = np.abs(segs(cco, cs) - segs(co, sizes))
    check("... every segment keeps its length", lengths.max() < 1e-6, f"{lengths.max() * 1000:.2e} mm; {report[0]}")
    sw, amb = signed_mm(headW, world(c, cco))
    check("... no point under the skin", (sw[~amb] > -0.01).all(), f"min {sw[~amb].min():.3f} mm")
else:
    check("onto the widened head", False, report[0])

# a strand lying on the skin, and a bump under its far part
lie = make_hair("Lying", headA, n=1, points=12, step=0.003, seed=4, lying=True)
ls, lco = hair_points(lie)
centre = lco[6] - CENTRE
centre = CENTRE + 0.1 * centre / np.linalg.norm(centre)
w = np.exp(-(np.linalg.norm(HEAD[0] - centre, axis=1) / 0.015) ** 2)
L, headL = character("Lyn_rig", HEAD[0] + 0.008 * w[:, None] * (HEAD[0] - CENTRE) / 0.1)
s_before, _ = signed_mm(headL, world(lie, lco))
copies = made([lie], source_kind="CHARACTER", source=A.name, target=L.name, result="COPY", gap_mm=0.5)
if copies:
    _, cco = hair_points(copies[0])
    sl, amb = signed_mm(headL, world(copies[0], cco))
    check("a bump under a strand lying on the skin: it would be under", (s_before < -1.0).any(),
          f"min {s_before.min():.2f} mm")
    check("... its points are lifted out of the skin, and the report says so", (sl[1:][~amb[1:]] > 0.0).all()
          and "points lifted out of the skin" in report[0], f"min {sl[1:].min():.3f} mm; {report[0]}")
    step = np.linalg.norm(cco[1:] - cco[:-1], axis=1)
    check("... without a kink: its segments stay near their length", np.abs(step - 0.003).max() < 0.002,
          f"{step.min() * 1000:.2f}..{step.max() * 1000:.2f} mm")
else:
    check("a bump under a strand lying on the skin", False, report[0])

# a strand far from the skin
far = make_hair("Far", headA, n=5, seed=9)
fs, fco = hair_points(far)
up = fco[0] - CENTRE
fco[:10] += 0.04 * up / np.linalg.norm(up)                  # the first strand, 40 mm off the skin
far.data.position_data.foreach_set("vector", fco.astype(np.float32).ravel())
copies = made([far], source_kind="CHARACTER", source=A.name, target=B.name, result="COPY")
check("a strand far from the skin moves with the whole head, and gets a note", copies is not None
      and "1 strand has its root over 5 mm from the skin" in report[0], report[0])
if copies:
    _, cco = hair_points(copies[0])
    want = (rig_points(far, A, fco) - CENTRE) @ r0.T + CENTRE + t0
    check("... with this head, as one piece too", np.abs(rig_points(copies[0], B, cco) - want).max() < 1e-6)

# refusals
refused("no hair", "Select the hair", [A], source_kind="CHARACTER", source=A.name, target=B.name)
refused("From and To the same character", "From and To are both Ada_rig", [hair], source_kind="CHARACTER",
        source=A.name, target=A.name)
other = sphere(rings=20)
O, headO = character("Oto_rig", other[0], other[1], other[2])
refused("heads of other vertices", "don't have the same faces on the same vertices: hair can be refit", [hair],
        source_kind="CHARACTER", source=A.name, target=O.name)
N = bpy.data.objects.new("Nil_rig", bpy.data.armatures.new("Nil_rig"))
scene.collection.objects.link(N)
body = bpy.data.objects.new("Nil_body", bpy.data.meshes.new("body_lod0_mesh"))
scene.collection.objects.link(body)
body.data.from_pydata([(0, 0, 0), (1, 0, 0), (0, 1, 0)], [], [(0, 1, 2)])
body["mfb_role"], body["mfb_mesh_index"], body.parent = "body", 0, N
refused("no head on To", "holds no LOD 0 head mesh", [hair], source_kind="CHARACTER", source=A.name, target=N.name)
refused("a DNA file that isn't there", "isn't there", [hair], source_kind="DNA", source_dna=str(ROOT / "nowhere.dna"),
        target=A.name)
refused("no DNA file", "Pick the DNA file", [hair], source_kind="DNA", source_dna="", target=A.name)
dup = hair.copy()
scene.collection.objects.link(dup)
refused("two selected hair objects that share their data, to replace", "share their hair data", [hair, dup],
        source_kind="CHARACTER", source=A.name, target=B.name)
bpy.data.objects.remove(dup)
hair.hide_viewport = True
refused("hair outside the view layer", "isn't evaluated", [hair], source_kind="CHARACTER", source=A.name,
        target=B.name)
hair.hide_viewport = False

# Replace: the hair itself goes onto To
check("From offers the DNA the character was assembled from, by default",
      GR.default_dna(hair, headA) == "//Ada_rig.dna")
n_objects = len(bpy.data.objects)
result = run([hair], source_kind="CHARACTER", source=A.name, target=B.name, result="REPLACE")
_, rco = hair_points(hair)
want = (in_A - CENTRE) @ r0.T + CENTRE + t0
check("Replace: the hair itself moves onto To, nothing is made", result == {"FINISHED"}
      and len(bpy.data.objects) == n_objects and np.abs(rig_points(hair, B, rco) - want).max() < 1e-6
      and hair.parent == headB and hair.data.surface == headB, report[0])
check("... and records To's DNA", hair[GR.PROP_FIT_DNA] == "//Bea_rig.dna")
hair[GR.PROP_FIT_DNA] = __file__
check("From then offers the DNA the hair was last refit to, when it is there", GR.default_dna(hair, headB) == __file__)
hair[GR.PROP_FIT_DNA] = "//gone.dna"
check("... and the one the character was assembled from when it isn't", GR.default_dna(hair, headB) == "//Bea_rig.dna")


# ---------------------------------------------------------------- Epic's archetype
if args:
    from mfb.blender.assemble import AssembleOptions, assemble, scan_folder

    mfb.unregister()
    reset_scene()
    mfb.register()
    scan = scan_folder(args[0])
    res = assemble(AssembleOptions(head_dna=scan.head, name="Ada", blend_shapes=False, materials=False,
                                   face_board=False))
    arm = res["armatures"]["head"]
    head = GR.skin_mesh(bpy.context, arm, "head")
    hair = make_hair("Scalp", head, n=400, points=12, step=0.003, seed=7, fall=0.6, up=0.3)
    big = make_hair("Dense", head, n=20000, points=16, step=0.003, seed=3, fall=0.6, up=0.3)
    hs, hco = hair_points(hair)
    first = np.concatenate([[0], np.cumsum(hs)[:-1]])
    check("From offers the DNA the head was assembled from", Path(GR.default_dna(hair, head)) == Path(scan.head))
    t0 = time.perf_counter()
    result = run([hair], source_kind="DNA", source_dna=scan.head, target=arm.name)
    _, same = hair_points(hair)
    check("from its own DNA onto itself: nothing moves", result == {"FINISHED"} and np.abs(same - hco).max() < 1e-7,
          f"{np.abs(same - hco).max() * 1000:.2e} mm in {time.perf_counter() - t0:.1f} s; {report[0]}")
    s_all, amb_old = signed_mm(head, world(hair, hco))
    s_old = s_all[first]
    out_before = (s_all > -0.01) & ~amb_old

    co = MIO.positions(head.data, np.float64)
    mid = co.mean(axis=0)
    w = np.exp(-(np.linalg.norm(co - co[np.argmax(co[:, 2])], axis=1) / 0.04) ** 2)
    new = (co - mid) * [1.1, 1.0, 1.0] + mid + 0.005 * w[:, None] * (co - mid) / np.linalg.norm(co - mid, axis=1,
                                                                                                 keepdims=True)
    MIO.set_positions(head.data, new)
    head.data.update()
    bpy.context.view_layer.update()
    refused("the body DNA for the head", "SKM_Body.dna", [hair], source_kind="DNA", source_dna=scan.body,
            target=arm.name)
    t0 = time.perf_counter()
    result = run([hair], source_kind="DNA", source_dna=scan.head, target=arm.name)
    took = time.perf_counter() - t0
    _, rco = hair_points(hair)
    s_new, _ = signed_mm(head, world(hair, rco)[first])
    check("after a widened neutral with a bump: every root back on the skin at its height",
          result == {"FINISHED"} and np.abs(s_new - s_old).max() < 0.01,
          f"{np.abs(s_new - s_old).max():.3f} mm, {took:.1f} s; {report[0]}")
    sw, amb = signed_mm(head, world(hair, rco))
    check("... nothing under the skin that wasn't before", (sw[out_before & ~amb] > -0.01).all(),
          f"min {sw[out_before & ~amb].min():.3f} mm; {(~out_before).sum()} points were under it or by its open edge")
    moved = np.abs(segs(rco, hs) - segs(hco, hs))
    check("... the strands keep their lengths, but where lifted", np.median(moved) < 1e-7
          and ("lifted" in report[0] or moved.max() < 1e-6), f"{moved.max() * 1000:.3f} mm")
    check("... and record the DNA the head uses now", Path(hair[GR.PROP_FIT_DNA]) == Path(scan.head))

    t0 = time.perf_counter()
    result = run([big], source_kind="DNA", source_dna=scan.head, target=arm.name)
    took = time.perf_counter() - t0
    check("20,000 strands of 16 points", result == {"FINISHED"} and took < 120.0, f"{took:.1f} s; {report[0]}")

print(f"\n{'ALL PASS' if not fails else f'{fails} FAILED'}")
sys.exit(1 if fails else 0)
