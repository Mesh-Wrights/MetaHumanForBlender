"""Headless test of Hair Cards from Strands (blender/hair_cards.py).

"C:\\Program Files\\Blender Foundation\\Blender 5.3\\blender.exe" -b --factory-startup --python-exit-code 1 \
    --python tests/blender_hair_cards_test.py -- <out folder> [<ArchetypeDNA folder>]

A scalp (a sphere with UVs) gets a hair Curves object with radius and colour; Make Cards builds LOD objects with UVs,
the hair vertex group, packed textures and a preview material; making them again replaces them; undo gives the
earlier cards back; refusals change nothing; a clump attribute sets the cards; Export Cards writes an FBX in
centimetres (read back into Blender at the hair's place), PNGs equal to the core's textures, and a JSON file; the
textures survive saving and opening the .blend file. With the archetype folder, cards made on an assembled head are
bound with Bind to Body and follow the head joint (needs Epic data: not in CI).
"""
import json
import struct
import sys
from pathlib import Path

import bpy
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "addon"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _testutil import reset_scene  # noqa: E402
import mfb  # noqa: E402
from mfb.blender import hair_cards as HB  # noqa: E402
from mfb.blender.ctx import window_override  # noqa: E402
from mfb.core import hair_cards as HC  # noqa: E402

args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
OUT = Path(args[0] if args else ROOT / "tests/out/hair_cards").resolve()
ARCH = args[1] if len(args) > 1 else None
OUT.mkdir(parents=True, exist_ok=True)
results = []


def check(label, cond, detail=""):
    results.append(bool(cond))
    detail = str(detail)
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{' - ' + detail if detail else ''}", flush=True)


class Recorder:
    """Stands in for a UILayout: records the operators and labels a draw function adds."""

    def __init__(self, ops, labels):
        object.__setattr__(self, "ops", ops)
        object.__setattr__(self, "labels", labels)

    def __getattr__(self, name):
        def call(*a, **kw):
            if name == "operator":
                self.ops.append(a[0])
            elif name == "label":
                self.labels.append(kw.get("text", ""))
            return self
        return call

    def __setattr__(self, name, value):
        pass


def op(name, **kw):
    """Run an add-on operator with an undo step, as a click in the interface does."""
    try:
        return getattr(bpy.ops.mfb, name)("EXEC_DEFAULT", True, **kw)
    except RuntimeError as e:                  # a script sees an operator's error report as an exception
        print("   refused:", str(e).strip().splitlines()[-1])
        return {"CANCELLED"}


def activate(obj):
    for o in bpy.context.view_layer.objects:
        o.select_set(False)
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj


def make_hair(name, roots, normals, surface=None, n=10, length=0.12, colour=(0.25, 0.12, 0.05), seed=0):
    """Strands from each root: down along the scalp, lifting off it a little, then falling."""
    rng = np.random.default_rng(seed)
    S = len(roots)
    t = np.linspace(0.0, 1.0, n)[None, :, None]
    jitter = rng.uniform(0.85, 1.0, (S, 1, 1))
    down = np.array([0.0, 0.0, -1.0]) - normals * (-normals[:, 2:3])       # down, along the scalp
    flat = np.linalg.norm(down, axis=1) < 0.2
    down[flat] = np.array([1.0, 0.0, 0.0]) - normals[flat] * normals[flat, 0:1]
    down /= np.linalg.norm(down, axis=1, keepdims=True)
    pts = (roots[:, None] + normals[:, None] * 0.01 * t * jitter + down[:, None] * 0.4 * length * t * jitter
           + np.array([0.0, 0.0, -1.0]) * (0.6 * length * t ** 2) * jitter)
    cd = bpy.data.hair_curves.new(name)
    cd.add_curves([n] * S)
    cd.position_data.foreach_set("vector", pts.astype(np.float32).ravel())
    r = cd.attributes.get("radius") or cd.attributes.new("radius", "FLOAT", "POINT")
    r.data.foreach_set("value", np.full(S * n, 0.00004, np.float32))
    col = cd.attributes.new("color", "FLOAT_COLOR", "POINT")
    col.data.foreach_set("color", np.tile((*colour, 1.0), S * n).astype(np.float32))
    if surface is not None:
        cd.surface = surface
        cd.surface_uv_map = surface.data.uv_layers.active.name
    obj = bpy.data.objects.new(name, cd)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def cap_roots(count, radius, centre, max_polar=1.1, seed=1):
    rng = np.random.default_rng(seed)
    th = np.arccos(rng.uniform(np.cos(max_polar), 1.0, count))
    ph = rng.uniform(0.0, 2.0 * np.pi, count)
    nrm = np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], 1)
    return np.asarray(centre) + nrm * radius, nrm


def info(card):
    return json.loads(card[HB.PROP_INFO])


reset_scene()
mfb.register()
scene = bpy.context.scene
with bpy.context.temp_override(**window_override()):
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.1, location=(0.0, 0.0, 1.6), segments=48, ring_count=24)
scalp = bpy.context.active_object
scalp.name = "Scalp"
roots, nrm = cap_roots(1500, 0.1, (0.0, 0.0, 1.6))
hair = make_hair("Hair", roots, nrm, surface=scalp)
s = scene.mfb_hair_cards
s.cards, s.lods, s.segments, s.texture_size = 60, 2, 6, "1024"

# --- the panel and the operators' availability
activate(scalp)
check("Make Cards needs a hair object: not offered on a mesh", not bpy.ops.mfb.hair_cards_make.poll())
activate(hair)
check("Make Cards is offered on hair; Export Cards only once it has cards",
      bpy.ops.mfb.hair_cards_make.poll() and not bpy.ops.mfb.hair_cards_export.poll())
ops, labels = [], []
HB.MFB_PT_hair_cards.draw(type("P", (), {"layout": Recorder(ops, labels)})(), bpy.context)
check("the panel names the hair and offers the presets and Make Cards, no export yet",
      labels[:1] == ["Hair"] and ops == ["mfb.hair_cards_preset"] * 3 + ["mfb.hair_cards_make"], (labels, ops))

# --- Make Cards
ran = op("hair_cards_make")
cards = HB.cards_of(hair)
check("Make Cards runs and makes one object per LOD", ran == {"FINISHED"} and [c.name for c in cards]
      == ["Hair_Cards_LOD0", "Hair_Cards_LOD1"], [c.name for c in cards])
check("60 cards at LOD 0, 30 at LOD 1", [info(c)["cards"] for c in cards] == [60, 30])
lod0 = cards[0]
me = lod0.data
m1 = s.segments + 1
check("two vertices per row, quads, one UV map", len(me.vertices) == 60 * 2 * m1 and len(me.polygons) == 60 * 6
      and all(len(p.vertices) == 4 for p in me.polygons) and len(me.uv_layers) == 1)
grp = lod0.vertex_groups.get("hair")
check("every vertex is in the hair group at full weight (Bind to Body: Whole Meshes or Vertex Group 'hair')",
      grp is not None and all(len(v.groups) == 1 and v.groups[0].weight == 1.0 for v in me.vertices))
check("LOD 1 is hidden, LOD 0 shown", not lod0.hide_get() and cards[1].hide_get())
imgs = HB.images_of(lod0)
check("textures: the four Unreal slots plus colour, packed into the .blend file", sorted(imgs) == sorted(
    ["Depth", "Coverage", "Tangent", "Attributes", "Material"]) and all(i.packed_file is not None
                                                                         for i in imgs.values()), sorted(imgs))
check("data textures are Non-Color, the colour sRGB", all(
    imgs[k].colorspace_settings.name == "Non-Color" for k in ("Depth", "Coverage", "Tangent", "Attributes"))
      and imgs["Material"].colorspace_settings.name == "sRGB")
mat = lod0.data.materials[0]
tex_nodes = {n.image.name for n in mat.node_tree.nodes if n.type == "TEX_IMAGE"}
check("the preview material shows the coverage as alpha and the colour", tex_nodes == {
    imgs["Coverage"].name, imgs["Material"].name}, tex_nodes)

co = np.zeros(len(me.vertices) * 3)
me.vertices.foreach_get("co", co)
co = co.reshape(-1, 3)
first_rows = co.reshape(60, m1, 2, 3)[:, 0].mean(axis=1)
dist = np.linalg.norm(first_rows - (0.0, 0.0, 1.6), axis=1)
check("each card starts at the scalp", np.abs(dist - 0.1).max() < 0.01, f"{dist.min():.4f}..{dist.max():.4f}")
fn = np.zeros(len(me.polygons) * 3)
me.polygons.foreach_get("normal", fn)
fn = fn.reshape(60, 6, 3)[:, 0]
radial = first_rows - (0.0, 0.0, 1.6)
radial /= np.linalg.norm(radial, axis=1, keepdims=True)
facing = (fn * radial).sum(1)
check("at the root, cards lie flat to the scalp, facing away from it", (facing > 0.7).mean() > 0.9,
      f"{(facing > 0.7).mean():.2f}")

ops, labels = [], []
HB.MFB_PT_hair_cards.draw(type("P", (), {"layout": Recorder(ops, labels)})(), bpy.context)
check("with cards, the panel lists them and offers Export Cards", "Hair_Cards_LOD0: 60 cards" in labels
      and ops[-1] == "mfb.hair_cards_export", (labels, ops))
activate(lod0)
check("Export Cards works from a card object too", bpy.ops.mfb.hair_cards_export.poll()
      and bpy.ops.mfb.hair_cards_make.poll())
activate(hair)

# --- again: replaced, not added; undo gives the earlier cards back
n_img = len(bpy.data.images)
bpy.ops.ed.undo_push(message="before")
s.cards = 40
op("hair_cards_make")
cards = HB.cards_of(hair)
check("making cards again replaces them: still two objects, as many images",
      [info(c)["cards"] for c in cards] == [40, 20] and len(bpy.data.images) == n_img
      and len([o for o in bpy.data.objects if o.name.startswith("Hair_Cards")]) == 2)
with bpy.context.temp_override(**window_override()):
    bpy.ops.ed.undo()
hair = bpy.data.objects["Hair"]
cards = HB.cards_of(hair)
check("one undo gives the earlier cards back", [info(c)["cards"] for c in cards] == [60, 30],
      [info(c)["cards"] for c in cards])
s = bpy.context.scene.mfb_hair_cards
s.cards = 60

# --- refusals change nothing
activate(hair)
before = [(c.name, c[HB.PROP_INFO]) for c in HB.cards_of(hair)]
s.clump_attribute = "nope"
ran = op("hair_cards_make")
check("a missing clump attribute: refused, the cards kept", ran == {"CANCELLED"}
      and [(c.name, c[HB.PROP_INFO]) for c in HB.cards_of(hair)] == before)
cl = hair.data.attributes.new("clump", "INT", "CURVE")
cl.data.foreach_set("value", (np.arange(len(hair.data.curves)) // 50).astype(np.int32))
s.clump_attribute = "clump"
op("hair_cards_make")
check("a clump attribute: one card per value (30), half at LOD 1",
      [info(c)["cards"] for c in HB.cards_of(hair)] == [30, 15], [info(c)["cards"] for c in HB.cards_of(hair)])
s.clump_attribute = ""
op("hair_cards_make")

# --- export
cards = HB.cards_of(hair)
activate(hair)
out = OUT / "export"
ran = op("hair_cards_export", directory=str(out))
names = sorted(p.name for p in out.iterdir())
want = sorted(f"Hair_Cards_LOD{i}{suf}" for i in (0, 1) for suf in (
    ".fbx", ".json", "_Depth.png", "_Coverage.png", "_Tangent.png", "_Attributes.png", "_Material.png"))
check("Export Cards writes, per LOD, the FBX, the five PNGs and the JSON", ran == {"FINISHED"} and names == want,
      names)
meta = json.loads((out / "Hair_Cards_LOD0.json").read_text(encoding="utf-8"))
check("the JSON names Unreal's Card Default layout, the slot order and the files", meta["texture_layout"]
      == "Card Default" and meta["slots"][:4] == ["Depth", "Coverage", "Tangent", "Attributes"]
      and meta["fbx"] == "Hair_Cards_LOD0.fbx" and meta["cards"] == 60 and meta["depth_range_cm"] > 0, meta)
depsgraph = bpy.context.evaluated_depsgraph_get()
strands, _ = HB.read_strands(hair, depsgraph)
core, _ = HC.make_cards(strands, HB.options_from(s))
same = all(np.array_equal(HC.read_png((out / f"Hair_Cards_LOD{L.lod}_{k}.png").read_bytes()),
                          L.textures[k]) for L in core for k in L.textures)
check("the PNGs are the core's textures exactly (grey, RGB, RGBA; the packed images lose nothing)", same)
png = (out / "Hair_Cards_LOD0_Coverage.png").read_bytes()
check("Coverage and Depth are single-channel grey PNGs", png[25] == 0
      and (out / "Hair_Cards_LOD0_Depth.png").read_bytes()[25] == 0)

fbx = (out / "Hair_Cards_LOD0.fbx").read_bytes()
k = fbx.find(b"UnitScaleFactor")
j = fbx.find(b"S\x00\x00\x00\x00D", k)
unit = struct.unpack("<d", fbx[j + 6:j + 14])[0] if k >= 0 and j >= 0 else None
check("the FBX is in centimetres (UnitScaleFactor 1), as the character FBX", unit == 1.0, unit)
keep = set(bpy.data.objects)
with bpy.context.temp_override(**window_override()):
    bpy.ops.import_scene.fbx(filepath=str(out / "Hair_Cards_LOD0.fbx"))
imported = [o for o in bpy.data.objects if o not in keep and o.type == "MESH"]
ok_fbx = len(imported) == 1
if ok_fbx:
    im = imported[0]
    ico = np.array([im.matrix_world @ v.co for v in im.data.vertices])
    ok_fbx = len(ico) == len(co) and np.abs(np.sort(ico, axis=0) - np.sort(co, axis=0)).max() < 1e-4
    ok_fbx = ok_fbx and len(im.data.uv_layers) == 1
check("the FBX reads back into Blender with the cards where they were, one UV map", ok_fbx)
for o in imported:
    bpy.data.objects.remove(o)

# --- save and open: the packed textures come back
blend = OUT / "hair_cards.blend"
bpy.ops.wm.save_as_mainfile(filepath=str(blend))
bpy.ops.wm.open_mainfile(filepath=str(blend))
hair = bpy.data.objects["Hair"]
activate(hair)
out2 = OUT / "export_reopened"
op("hair_cards_export", directory=str(out2))
same = all((out2 / f"Hair_Cards_LOD{L.lod}_{k}.png").read_bytes() == (out / f"Hair_Cards_LOD{L.lod}_{k}.png")
           .read_bytes() for L in core for k in L.textures)
check("after saving and opening the .blend file, the export writes the same textures", same)
img = HB.images_of(HB.cards_of(hair)[0])["Depth"]
bpy.data.images.remove(img)
ran = op("hair_cards_export", directory=str(OUT / "export_lost"))
check("a card whose textures were deleted: export refused, saying to make the cards again",
      ran == {"CANCELLED"} and not (OUT / "export_lost").exists())

# --- the same hair in a scene in metres and in one in centimetres
rr, nn = cap_roots(200, 0.1, (0.0, 0.0, 1.6))[:2]
sizes_mm = {}
for metres in (1.0, 0.01):
    bpy.context.scene.unit_settings.scale_length = metres
    unit_hair = make_hair(f"Units {metres}", rr, nn)
    pts = np.zeros(len(unit_hair.data.points) * 3, np.float32)
    unit_hair.data.position_data.foreach_get("vector", pts)
    unit_hair.data.position_data.foreach_set("vector", pts / metres)
    unit_hair.data.attributes["radius"].data.foreach_set("value", np.full(len(pts) // 3, 0.00004 / metres, np.float32))
    activate(unit_hair)
    su = bpy.context.scene.mfb_hair_cards
    su.cards, su.lods, su.texture_size, su.width_mm = 20, 1, "1024", 5.0
    op("hair_cards_make")
    card = HB.cards_of(unit_hair)[0]
    across = card.data.polygons[0]
    edges = [(card.data.vertices[a].co - card.data.vertices[b].co).length for a, b in across.edge_keys]
    where = OUT / f"units_{metres}"
    op("hair_cards_export", directory=str(where))
    had = set(bpy.data.objects)
    bpy.ops.import_scene.fbx(filepath=str(next(where.glob("*.fbx"))))
    back = next(o for o in bpy.data.objects if o not in had and o.type == "MESH")
    co = np.array([v.co[:] for v in back.data.vertices])
    sizes_mm[metres] = (min(edges, key=lambda e: abs(e * metres * 1000 - 5.0)) * metres * 1000, np.ptp(co, axis=0))
    bpy.data.objects.remove(back)
bpy.context.scene.unit_settings.scale_length = 1.0
check("5 mm cards are 5 mm wide in metres and in centimetres", all(abs(v[0] - 5.0) < 0.05 for v in sizes_mm.values()),
      {k: round(v[0], 3) for k, v in sizes_mm.items()})
check("... and as large in the FBX", np.allclose(sizes_mm[1.0][1], sizes_mm[0.01][1], rtol=1e-3),
      (sizes_mm[1.0][1], sizes_mm[0.01][1]))

# --- on an assembled character: Bind to Body hands the cards to the head joint
if ARCH:
    from mfb.blender import bind
    from mfb.blender.assemble import AssembleOptions, assemble, scan_folder
    reset_scene()                              # the add-on stays registered through file loads
    scan = scan_folder(ARCH)
    res = assemble(AssembleOptions(head_dna=scan.head, body_dna=scan.body, name="C", blend_shapes=False,
                                   materials=False))
    arm = res["armatures"]["body"]
    head = bind.character_mesh(arm, "head")
    hv = np.array([head.matrix_world @ v.co for v in head.data.vertices])
    top = hv[:, 2].max()
    centre = np.array([hv[:, 0].mean(), hv[:, 1].mean(), top - 0.1])
    cap = hv[hv[:, 2] > top - 0.03]
    rr = cap[np.random.default_rng(2).choice(len(cap), min(600, len(cap)), replace=False)]
    nn = (rr - centre) / np.linalg.norm(rr - centre, axis=1, keepdims=True)
    hair2 = make_hair("HeadHair", rr, nn, surface=head, length=0.04)
    activate(hair2)
    s2 = bpy.context.scene.mfb_hair_cards
    s2.cards, s2.lods, s2.texture_size = 40, 1, "1024"
    ran = op("hair_cards_make")
    card = HB.cards_of(hair2)[0]
    check("cards made on an assembled head", ran == {"FINISHED"} and info(card)["cards"] == 40)
    count, _cap, notes = bind.bind_meshes(arm, [card], hair="MESH")
    head_group = card.vertex_groups.get("head")
    hi = head_group.index if head_group else -1
    on_head = [sum(g.weight for g in v.groups if g.group == hi) for v in card.data.vertices]
    frac = float(np.mean(np.array(on_head) > 0.99))
    check("Bind to Body (Hair: Whole Meshes) hands the cards on top of the head to the head joint", frac > 0.9,
          f"{frac:.2f} of the vertices; {notes}")
else:
    print("(no archetype folder: Bind to Body on an assembled head not run)")

print(f"\n{sum(results)}/{len(results)} checks passed")
sys.exit(0 if all(results) else 1)
