"""Headless test of Grow Hair (Groom Exporter):

    blender -b --factory-startup --python tests/blender_grow_hair_test.py -- <ArchetypeDNA folder> <out>

Assembles the archetype head (metres), then:
- Grow Hair with Short Brows: a hair Curves object on the head's LOD 0, parented to it in its own space, with the
  head as surface and its UV map, a root UV per strand, a width, at the style's density over the region's area;
  roots on the skin, strands leaving it outward; listed in the Groom Exporter as group 1 "Brows"; the region's
  vertex group on the head; the head's own vertices untouched;
- growing again replaces the same object; painting the group (here: emptying its right half) grows only where
  painted; an empty group is refused and changes nothing; Reset Region draws the outline again;
- Peach Fuzz shows a share of its strands in the viewport, and Export Groom writes them all;
- the same head assembled in centimetres grows the same strands in mm.
"""
import sys
import traceback
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "addon"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _testutil import reset_scene  # noqa: E402
import mfb  # noqa: E402
from mfb.blender.assemble import AssembleOptions, assemble, scan_folder  # noqa: E402
from mfb.blender.bind import character_mesh  # noqa: E402
from mfb.groom import export as gexport, grow as G, ui as gui  # noqa: E402

folder, out = sys.argv[sys.argv.index("--") + 1:][:2]
out = Path(out)
out.mkdir(parents=True, exist_ok=True)
results = []


def check(label, cond, detail=""):
    results.append(bool(cond))
    detail = str(detail)
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{' - ' + detail if detail else ''}")


def build(metres=True):
    reset_scene()
    scan = scan_folder(folder)
    res = assemble(AssembleOptions(head_dna=scan.head, name="GH", materials=False, blend_shapes=False,
                                   metres=metres, mesh_filter={"head_lod0_mesh"}))
    arm = res["armatures"]["head"]
    return arm, character_mesh(arm, "head")


def strands(obj, evaluated=False):
    c = obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).data if evaluated else obj.data
    n = len(c.curves)
    off = np.zeros(n + 1, np.int32)
    c.curve_offset_data.foreach_get("value", off)
    pos = np.zeros(len(c.points) * 3, np.float32)
    c.position_data.foreach_get("vector", pos)
    return n, off, pos.reshape(-1, 3)


def head_tree(head):
    me = head.data
    me.calc_loop_triangles()
    co = [v.co.copy() for v in me.vertices]
    return BVHTree.FromPolygons(co, [tuple(t.vertices) for t in me.loop_triangles], all_triangles=True)


def grow(style, **kw):
    st = bpy.context.scene.mfb_grow
    st.style = style
    for k, v in kw.items():
        setattr(st, k, v)
    try:
        return bpy.ops.mfb.groom_grow()
    except RuntimeError as exc:             # a refusal reports an error, which a script call raises
        print(f"refused: {exc}")
        return {"CANCELLED"}


try:
    unhandled = False
    mfb.register()
    arm, head = build()
    sc = bpy.context.scene
    head_co = np.array([v.co[:] for v in head.data.vertices])
    st = sc.mfb_grow
    st.armature = arm
    st.style = "BROWS_SHORT"
    s = G.data().styles["BROWS_SHORT"]
    check("choosing a style sets its density, length, width and viewport share",
          np.isclose(st.density, s.density) and np.isclose(st.length_mm, s.length_mm)
          and np.isclose(st.width_mm, s.width_mm, atol=1e-6) and np.isclose(st.viewport_share, s.viewport_share))
    r = bpy.ops.mfb.groom_grow()
    brows = next((o for o in sc.objects if o.type == "CURVES"), None)
    check("Grow Hair makes a hair Curves object", r == {"FINISHED"} and brows is not None)
    check("on the head: parented in the head's own space", brows.parent == head
          and np.allclose(np.array(brows.matrix_world), np.array(head.matrix_world), atol=1e-6))
    check("surface: the head, with its UV map (as Blender's hair tools expect)",
          brows.data.surface == head and brows.data.surface_uv_map == "UVMap")
    n, off, pos = strands(brows)
    roots = pos[off[:-1]]
    region = G.data().regions["brows"]
    w = G.region_weights(head, region)
    # expected count: density x weighted area in cm² (metres: 1 unit = 100 cm)
    me = head.data
    me.calc_loop_triangles()
    tri = np.array([t.vertices[:] for t in me.loop_triangles])
    co = head_co[tri]
    area = 0.5 * np.linalg.norm(np.cross(co[:, 1] - co[:, 0], co[:, 2] - co[:, 0]), axis=1)
    expect = s.density * float((area * w[tri].mean(1)).sum()) * 1e4
    check("strands at the style's density over the region", abs(n - expect) < 0.1 * expect + 30,
          f"{n} strands, about {expect:.0f} expected")
    tree = head_tree(head)
    d_root = max(tree.find_nearest(Vector(p))[3] for p in roots)
    check("roots on the skin", d_root < 1e-5, f"{d_root * 1000:.4f} mm")
    tips = pos[off[1:] - 1]
    outward = []
    for rt, tp in zip(roots, tips):
        _loc, nrm, _i, _d = tree.find_nearest(Vector(rt))
        outward.append((Vector(tp) - Vector(rt)).dot(nrm) > 0)
    check("strands grow out of the skin", np.mean(outward) > 0.99, f"{np.mean(outward):.3f}")
    lengths = np.array([np.linalg.norm(np.diff(pos[a:b], axis=0), axis=1).sum() for a, b in zip(off[:-1], off[1:])])
    check("strand lengths in mm as asked (metres here)", abs(lengths.mean() * 1000 - s.length_mm) < 0.5,
          f"{lengths.mean() * 1000:.2f} mm")
    uv_attr = brows.data.attributes.get("surface_uv_coordinate")
    root_uv = np.zeros(n * 2, np.float32)
    uv_attr.data.foreach_get("vector", root_uv)
    root_uv = root_uv.reshape(-1, 2)
    proj = gexport.surface_root_uvs(brows, np.array([brows.matrix_world @ Vector(p) for p in roots]),
                                    bpy.context.evaluated_depsgraph_get())
    check("each strand's root UV is the head's UV there", np.abs(root_uv - proj).max() < 2e-3,
          f"{np.abs(root_uv - proj).max():.5f}")
    rw = G.data().regions["brows"]
    inside = (G.H.uv_weights(rw, root_uv) > 0).mean()
    check("root UVs lie in the brows region (bar a few at its soft edge)", inside > 0.9, f"{inside:.3f}")
    radius = brows.data.attributes.get("radius")
    rad = np.zeros(len(radius.data), np.float32)
    radius.data.foreach_get("value", rad)
    check("strand width: the style's at the root", np.isclose(rad[0] * 2000, s.width_mm, rtol=1e-3), rad[0] * 2000)
    group = head.vertex_groups.get("MFB Hair Brows")
    check("the region's weights are in a vertex group on the head", group is not None
          and np.allclose(G.read_group(head, group), np.round(w * 100) / 100, atol=1e-6))
    item = next((it for it in sc.mfb_groom.items if it.obj == brows), None)
    check("listed in the Groom Exporter as group 1, Brows", item is not None and item.group_id == 1
          and item.group_name == "Brows" and item.include and not item.guides)
    check("the head's vertices are untouched", np.array_equal(np.array([v.co[:] for v in head.data.vertices]),
                                                             head_co))
    check("the hair records what grew it", brows[G.PROP_GROW]["style"] == "BROWS_SHORT"
          and brows[G.PROP_GROW]["head"] == head.name)

    # again, another seed: the same object, new strands; the Groom Exporter settings stay
    item.group_id = 7
    curves_before = len([o for o in sc.objects if o.type == "CURVES"])
    r = grow("BROWS_SHORT", seed=5)
    n2, off2, pos2 = strands(brows)
    item = next((it for it in sc.mfb_groom.items if it.obj == brows), None)
    check("growing the same style again replaces that hair in place", r == {"FINISHED"}
          and len([o for o in sc.objects if o.type == "CURVES"]) == curves_before
          and (n2 != n or not np.allclose(pos2, pos)) and item is not None and item.group_id == 7)
    item.group_id = 1

    # paint: only the character's left half (head local x > 0)
    vx = head_co[:, 0]
    group.remove(np.flatnonzero(vx < 0).tolist())
    r = grow("BROWS_SHORT", seed=0)
    n3, off3, pos3 = strands(brows)
    rx = pos3[off3[:-1]][:, 0]
    check("a painted vertex group shapes the hair: no roots where it was emptied", r == {"FINISHED"}
          and np.all(rx > -0.002) and 0.3 * n < n3 < 0.7 * n, f"{n3} of {n} strands, min x {rx.min():.4f}")
    # empty group: refused, nothing changed
    group.remove(list(range(len(head.data.vertices))))
    data_before = brows.data
    r = grow("BROWS_SHORT")
    check("an empty vertex group is refused and changes nothing", r == {"CANCELLED"} and brows.data == data_before
          and len(brows.data.curves) == n3)
    r = bpy.ops.mfb.groom_region_reset()
    group = head.vertex_groups.get("MFB Hair Brows")
    check("Reset Region draws the outline into the group again", r == {"FINISHED"}
          and np.allclose(G.read_group(head, group), np.round(w * 100) / 100, atol=1e-6))
    grow("BROWS_SHORT", seed=0)
    check("and Grow Hair grows on both sides again", abs(len(brows.data.curves) - n) < 0.05 * n,
          f"{len(brows.data.curves)} vs {n}")

    # peach fuzz: a share in the viewport, every strand in the export
    r = grow("PEACH_FUZZ")
    fuzz = next(o for o in sc.objects if o.type == "CURVES" and o.get(G.PROP_GROW, {}).get("style") == "PEACH_FUZZ")
    nf = len(fuzz.data.curves)
    ne, _, _ = strands(fuzz, evaluated=True)
    share = G.data().styles["PEACH_FUZZ"].viewport_share
    check("peach fuzz: tens of thousands of strands", r == {"FINISHED"} and nf > 20000, nf)
    check("the hair's modifier holds the share", np.isclose(G.viewport_share(fuzz), share), G.viewport_share(fuzz))
    check("the viewport shows about its share", abs(ne - share * nf) < 0.1 * share * nf + 50,
          f"{ne} of {nf} shown, share {share}")
    item = next(it for it in sc.mfb_groom.items if it.obj == fuzz)
    check("peach fuzz: group 3, Peach Fuzz", item.group_id == 3 and item.group_name == "Peach Fuzz")
    for it in sc.mfb_groom.items:
        it.include = it.obj in (fuzz, brows)
    abc = out / "grown.abc"
    rep = gexport.export_grooms(bpy.context, gui.entries_from_settings(sc.mfb_groom), str(abc),
                                gui.options_from_settings(sc.mfb_groom))
    by = {g["object"]: g["strands"] for g in rep.grooms}
    check("Export Groom writes every strand, not the viewport's share",
          by.get(fuzz.name) == nf and by.get(brows.name) == len(brows.data.curves) and abc.exists(), by)
    mod = next(m for m in fuzz.modifiers if m.type == "NODES")
    check("and the viewport share is on again after the export", mod.show_viewport
          and strands(fuzz, evaluated=True)[0] == ne)
    check("the export names the groups", {g["group_name"] for g in rep.grooms} == {"Brows", "Peach Fuzz"},
          [g["group_name"] for g in rep.grooms])
    grow("PEACH_FUZZ", viewport_share=1.0)
    check("viewport share 1: the modifier goes, all strands show",
          not any(m.type == "NODES" for m in fuzz.modifiers)
          and strands(fuzz, evaluated=True)[0] == len(fuzz.data.curves))

    # every style grows on the archetype
    for name, stl in G.data().styles.items():
        if name in ("PEACH_FUZZ", "BROWS_SHORT"):
            continue
        st.style = name
        r = bpy.ops.mfb.groom_grow()
        o = next((o for o in sc.objects if o.type == "CURVES" and o.get(G.PROP_GROW, {}).get("style") == name), None)
        check(f"{stl.label}: grows", r == {"FINISHED"} and o is not None and len(o.data.curves) > 100,
              len(o.data.curves) if o else 0)

    # group IDs: the eyelashes have a region's own
    for taken, other in ((0, {1: "Brows", 2: "Beard"}), (1, {0: "Scalp", 2: "Beard"})):
        for o in [o for o in sc.objects if o.type == "CURVES"]:
            bpy.data.objects.remove(o)
        lashes = bpy.data.objects.new("Lashes", bpy.data.hair_curves.new("Lashes"))
        sc.collection.objects.link(lashes)
        gui.refresh(bpy.context)
        sc.mfb_groom.items[0].group_id, sc.mfb_groom.items[0].group_name = taken, "Eyelashes"
        for name in ("SCALP_SHORT", "HAIRLINE", "BROWS_SHORT", "BEARD_SHORT", "MOUSTACHE"):
            grow(name, density=5.0)
        groups = {}
        for it in sc.mfb_groom.items:
            groups.setdefault(it.group_id, set()).add(it.group_name)
        check(f"eyelashes on group {taken}: no other group gets it, and each group keeps to one ID",
              len(groups) == 4 and all(len(v) == 1 for v in groups.values()) and groups[taken] == {"Eyelashes"}
              and all(groups.get(k) == {v} for k, v in other.items()), groups)

    # the same head in centimetres: the same strands, in mm
    metre_n, metre_len = n, lengths.mean() * 1000
    arm_cm, head_cm = build(metres=False)
    st = bpy.context.scene.mfb_grow
    st.armature = arm_cm
    st.style = "BROWS_SHORT"
    r = bpy.ops.mfb.groom_grow()
    cm = next(o for o in bpy.context.scene.objects if o.type == "CURVES")
    n_cm, off_cm, pos_cm = strands(cm)
    len_cm = np.mean([np.linalg.norm(np.diff(pos_cm[a:b], axis=0), axis=1).sum()
                      for a, b in zip(off_cm[:-1], off_cm[1:])]) * 10       # 1 unit = 1 cm = 10 mm
    check("centimetres: the same number of strands, the same length in mm",
          r == {"FINISHED"} and abs(n_cm - metre_n) <= max(3, 0.01 * metre_n) and abs(len_cm - metre_len) < 0.1,
          f"{n_cm} vs {metre_n} strands, {len_cm:.2f} vs {metre_len:.2f} mm")
except Exception:
    unhandled = True
    traceback.print_exc()
    check("no unhandled error", False)

print(f"{sum(results)} passed, {len(results) - sum(results)} failed")
sys.exit(0 if all(results) and not unhandled else 1)
