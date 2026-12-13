"""Headless test of the head's normals (#34): no dark marks when the face moves, DNA normals that follow a neutral edit.

blender -b --factory-startup --python tests/blender_normals_test.py -- <head_with_blendshapes.dna> <out_dir> [<body.dna>]

Checks, on a head with the eye-blink shapes (a MetaHuman Creator head or template.dna):
- assembly keeps the DNA normals that lie close to the surface, and on the open edges (the neck), and gives the
  others Blender's own; meshes other than the head's skin keep every DNA normal;
- in eight expressions (blink, squint, jaw open, smile...), no normal of the head points more than 45 degrees from
  the surface's, where the DNA's normals everywhere (the head before this fix) do;
- with a body, the neck's normals along the seam are the DNA's, as before (a head and the body made for it match there);
- Export DNA with Include Geometry on an unedited character gives back the DNA's positions and normals bit for bit;
- Apply Neutral turns the stored normals with the reshaped surface, leaves those far from the edit as they were,
  writes them into the working DNA (LOD 0 and the lower LODs it updates), and gives the head the normals assembling
  the new DNA would; an edit next to the neck leaves the seam's normals as they were.
"""
import copy
import sys
import traceback
from pathlib import Path

import bpy
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "addon"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _testutil import reset_scene  # noqa: E402
import mfb  # noqa: E402
from mfb.blender import build, expression_ui as XU, pose_ui, rig  # noqa: E402
from mfb.blender.assemble import AssembleOptions, assemble  # noqa: E402
from mfb.core import normals as N  # noqa: E402
from mfb.core.space import Space  # noqa: E402
from mfb.dna.reader import read_dna  # noqa: E402

args = sys.argv[sys.argv.index("--") + 1:]
head_path, out = args[0], Path(args[1])
body_path = args[2] if len(args) > 2 else None
out.mkdir(parents=True, exist_ok=True)
reset_scene()
bpy.ops.wm.save_as_mainfile(filepath=str(out / "normals_test.blend"))
mfb.register()
results = []


def check(label, cond, detail=""):
    results.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{' - ' + str(detail) if detail != '' else ''}")


def corner_normals(me):
    n = np.empty(len(me.loops) * 3, np.float32)
    me.corner_normals.foreach_get("vector", n)
    return n.reshape(-1, 3)


def clear_custom(me):
    """Remove a mesh's custom normals the way the add-on does on every Blender version (through a bare object)."""
    if not me.has_custom_normals:
        return
    holder = bpy.data.objects.new("mfb_test_clear", me)
    try:
        build._clear_custom_normals(holder)              # raises if they're still there
    finally:
        bpy.data.objects.remove(holder)
    assert not me.has_custom_normals


def own_normals(me):
    """The corner normals Blender computes itself for this mesh at its Basis (a copy without custom normals)."""
    p = me.copy()
    clear_custom(p)
    if me.shape_keys:
        co = np.zeros(len(me.vertices) * 3, np.float32)
        me.shape_keys.key_blocks[0].data.foreach_get("co", co)
        p.vertices.foreach_set("co", co)
        p.update()
    n = corner_normals(p)
    bpy.data.meshes.remove(p)
    return n


def dna_corner_normals(dna, mi, space):
    m = dna.meshes[mi]
    corners = np.concatenate(m.faces)
    return space.directions(m.normals[m.layout_normals[corners]]), corners


def set_custom(me, normals):
    clear_custom(me)
    me.normals_split_custom_set(np.asarray(normals, np.float32).tolist())
    me.update()


def posed(obj):
    """(per corner, degrees between the evaluated mesh's normal and the one Blender computes for that shape;
    the evaluated vertex positions)."""
    dg = bpy.context.evaluated_depsgraph_get()
    m = bpy.data.meshes.new_from_object(obj.evaluated_get(dg), preserve_all_data_layers=True, depsgraph=dg)
    try:
        co = np.zeros(len(m.vertices) * 3, np.float32)
        m.vertices.foreach_get("co", co)
        return N.angles(corner_normals(m), own_normals(m)), co.reshape(-1, 3)
    finally:
        bpy.data.meshes.remove(m)


try:
    res = assemble(AssembleOptions(head_dna=head_path, body_dna=body_path, name="N", materials=False))
    arm = res["armatures"]["head"]
    head = XU._head_mesh(arm)
    source = read_dna(head_path, blend_shapes=False)
    space = Space.for_dna(source)
    mi = head["mfb_mesh_index"]

    # --- assembly: which DNA normals the head keeps
    dna_n, corners = dna_corner_normals(source, mi, space)
    own = own_normals(head.data)
    have = corner_normals(head.data)
    src = source.meshes[mi]
    open_v = N.open_vertices(len(src.positions), src.layout_positions, src.faces)
    on_open = open_v[src.layout_positions[corners]]
    split = N.split_vertices(len(src.positions), src.layout_positions, src.layout_normals, src.faces, src.normals)
    keep = N.keep_stored(dna_n, own, on_open | split[src.layout_positions[corners]])
    dropped = ~keep
    check(f"assembly gives Blender's own normal where the DNA's is over {N.KEEP_DEGREES:g} degrees from it "
          f"({dropped.sum()} of {len(keep)} corners)",
          dropped.sum() > 0 and N.angles(have[dropped], own[dropped]).max() < 0.01,
          f"largest offset {N.angles(have[dropped], own[dropped]).max():.4f} degree")
    check("and keeps the DNA's everywhere else, the neck's open edge included",
          N.angles(have[keep], dna_n[keep]).max() < 0.5 and on_open.any(),
          f"largest difference {N.angles(have[keep], dna_n[keep]).max():.4f} degree, {on_open.sum()} open-edge corners")
    others = [o for o in res["meshes"] if o.type == "MESH" and o.data.has_custom_normals
              and not o.data.name.startswith("head_lod") and o.data.name.endswith("lod0_mesh")]
    worst = {}
    for o in others:
        dn, _ = dna_corner_normals(source if o.get("mfb_role") != "body" else read_dna(body_path, blend_shapes=False),
                                   o["mfb_mesh_index"], space)
        worst[o.data.name] = N.angles(corner_normals(o.data), dn).max()
    check("meshes other than the head's skin keep every DNA normal (to Blender's 16-bit storage)",
          others and max(worst.values()) < 0.5,
          {k: round(float(v), 4) for k, v in worst.items()})

    # --- expressions: nothing points into the skin
    rt = rig.runtime(arm, "head")
    names = [a for a in rt.raw_attrs if "_q" not in a]

    def pick(*subs):
        return {a: 1.0 for a in names if any(s in a for s in subs)}

    poses = {"blink": pick("eyeBlink"), "squint": pick("eyeSquintInner", "eyeCheekRaise"), "jawOpen": pick("jawOpen"),
             "smile": pick("mouthCornerPull"), "funnel": pick("mouthFunnel"), "browDown": pick("browDown"),
             "noseWrinkle": pick("noseWrinkle"), "lookUpBlink": {**pick("eyeBlink"), **pick("eyeLookUp")}}
    check("the head has the blink controls", poses["blink"], sorted(poses["blink"]))

    corner_vertex = src.layout_positions[corners]
    XU._set_raw(arm, {})
    _, rest_co = posed(head)

    def far(normals):
        """{pose: corners over 45 degrees from the surface}, and the moves, in the blink, of the vertices of the
        corners the blink takes over 45 degrees (not those already there at rest)."""
        set_custom(head.data, normals)
        XU._set_raw(arm, {})
        at_rest = posed(head)[0] > 45
        row, lid_moves = {"rest": int(at_rest.sum())}, np.zeros(0)
        for pname, vals in poses.items():
            XU._set_raw(arm, vals)
            off, co = posed(head)
            row[pname] = int((off > 45).sum())
            if pname == "blink":
                lid_moves = np.linalg.norm(co - rest_co, axis=1)[corner_vertex[(off > 45) & ~at_rest]]
        XU._set_raw(arm, {})
        return row, lid_moves

    fixed, _ = far(have)
    before, lid_moves = far(dna_n)            # the DNA's normals everywhere: the head as assembled before #34
    set_custom(head.data, have)
    check("before the fix, closing the eyes turned DNA normals over 45 degrees away from the surface",
          len(lid_moves) > 0, before)
    check("those the blink adds are on the closing eyelids: each of their vertices moves by over 2 mm",
          len(lid_moves) and lid_moves.min() > 0.002,
          f"{len(lid_moves)} corners, their vertices move {lid_moves.min() * 1000 if len(lid_moves) else 0:.1f}"
          f" to {lid_moves.max() * 1000 if len(lid_moves) else 0:.1f} mm")
    check("now no normal of the head is over 45 degrees from the surface in any of the eight expressions",
          not any(v for k, v in fixed.items() if k != "rest"), fixed)

    # --- the neck seam: the fix changes nothing there
    if body_path:
        body = next(o for o in res["meshes"] if o.get("mfb_role") == "body" and o.data.name.startswith("body_lod0"))
        hv = np.array([v.co for v in head.data.vertices]) @ np.array(head.matrix_world.to_3x3()).T
        bv = np.array([v.co for v in body.data.vertices]) @ np.array(body.matrix_world.to_3x3()).T
        hl = np.empty(len(head.data.loops), np.int32)
        head.data.loops.foreach_get("vertex_index", hl)
        bl = np.empty(len(body.data.loops), np.int32)
        body.data.loops.foreach_get("vertex_index", bl)
        from mathutils import kdtree
        tree = kdtree.KDTree(len(bv))
        for i, co in enumerate(bv):
            tree.insert(co, i)
        tree.balance()
        pairs = []
        for v in np.flatnonzero(N.open_vertices(len(src.positions), src.layout_positions, src.faces)):
            _, j, dist = tree.find(hv[v])
            if dist < 1e-4:
                pairs.append((v, j))
        bn = corner_normals(body.data)

        def seam(head_normals):
            return np.array([N.angles([head_normals[hl == v].mean(0)], [bn[bl == j].mean(0)])[0] for v, j in pairs])

        if not pairs:
            print("(no neck seam: this body wasn't made for this head)")
    if body_path and pairs:
        now, dna_only = seam(have), seam(dna_n)
        check(f"along the neck seam ({len(pairs)} vertices) the head's normals are the DNA's, as before the fix",
              pairs and np.abs(now - dna_only).max() < 0.5,
              f"largest angle to the body's {now.max():.3f} degree, with the DNA's everywhere {dna_only.max():.3f}")

    # --- Export DNA with Include Geometry, nothing edited: the DNA's geometry comes back as it was
    original = pose_ui.working_dna(arm, "head")
    exported = copy.deepcopy(original)
    n_meshes = pose_ui.export_geometry(bpy.context, arm, exported)
    same_geo = all(a is None or (a.positions.tobytes() == b.positions.tobytes()
                                 and a.normals.tobytes() == b.normals.tobytes())
                   for a, b in zip(original.meshes, exported.meshes))
    check(f"Export DNA with Include Geometry on an unedited character keeps positions and normals bit for bit "
          f"({n_meshes} meshes)", n_meshes > 0 and same_geo)

    # --- Apply Neutral: the stored normals follow the reshaped surface
    st = bpy.context.scene.mfb_expr
    st.armature = arm
    bpy.ops.mfb.expr_refresh()
    bpy.ops.mfb.expr_neutral()
    st.mode = "NEUTRAL"
    st.neck = "FREE"   # these checks are about the normals; tests/blender_neck_seam_test.py holds the seam
    dna = pose_ui.working_dna(arm, "head")
    old = dna.meshes[mi]
    old_pos, old_n = old.positions.astype(np.float64).copy(), old.normals.copy()
    lod1 = dna.definition.mesh_names.index("head_lod1_mesh") if "head_lod1_mesh" in dna.definition.mesh_names else None
    old_lod1 = dna.meshes[lod1].normals.copy() if lod1 is not None else None
    old_lod1_pos = dna.meshes[lod1].positions.copy() if lod1 is not None else None
    basis = head.data.shape_keys.key_blocks[0]
    b = np.zeros(len(basis.data) * 3, np.float32)
    basis.data.foreach_get("co", b)
    b = b.reshape(-1, 3)
    tip = b[corner_vertex[dropped][0]]                             # a vertex whose DNA normal the head doesn't show
    bump = np.exp(-((b - tip) ** 2).sum(1) / (2 * 0.012 ** 2))     # a smooth 12 mm bump around it
    b[:, 1] -= 0.004 * bump                                        # pulled 4 mm forward at its centre
    basis.data.foreach_set("co", b.ravel())
    # Basis only, as tests/blender_expression_test.py edits it: Apply Neutral puts the vertices there itself
    head.data.update()
    bpy.ops.mfb.expr_apply_neutral()
    dna = pose_ui.working_dna(arm, "head")
    new = dna.meshes[mi]
    g0 = N.vertex_normals(old_pos, new.layout_positions, new.faces)
    g1 = N.vertex_normals(new.positions, new.layout_positions, new.faces)
    flat = np.concatenate(new.faces)
    vertex_of = np.full(len(new.normals), -1)
    vertex_of[new.layout_normals[flat]] = new.layout_positions[flat]
    used = vertex_of >= 0
    lifted = np.linalg.norm(new.positions - old_pos, axis=1) > 1e-3        # moved over 0.01 mm (DNA in cm)
    turned = used & lifted[np.maximum(vertex_of, 0)]
    far_ = used & (bump[np.maximum(vertex_of, 0)] < 1e-12)                  # over 9 cm from the edit
    check(f"Apply Neutral turns the stored normals around the reshaped place ({turned.sum()} normals)",
          turned.sum() > 50 and N.angles(new.normals[turned], old_n[turned]).max() > 1.0,
          f"largest turn {N.angles(new.normals[turned], old_n[turned]).max():.2f} degrees")
    a0 = N.angles(old_n[turned], g0[vertex_of[turned]])
    a1 = N.angles(new.normals[turned], g1[vertex_of[turned]])
    shown = a0 <= N.KEEP_DEGREES
    check(f"each the head shows keeps its angle to the surface ({shown.sum()})", np.abs(a0 - a1)[shown].max() < 0.5,
          f"largest change {np.abs(a0 - a1)[shown].max():.3f}")
    check(f"each it doesn't (over {N.KEEP_DEGREES:g} degrees) now holds the new surface's normal ({(~shown).sum()})",
          (~shown).sum() > 0 and a1[~shown].max() < 0.5, f"largest {a1[~shown].max() if (~shown).any() else 0:.3f}")
    same = (new.normals[far_] == old_n[far_]).all(1)
    check("the normals far from the edit stay as they were (to float rounding)",
          N.angles(new.normals[far_], old_n[far_]).max() < 1e-3,
          f"{far_.sum()} normals, {same.sum()} identical bit for bit, largest turn "
          f"{N.angles(new.normals[far_], old_n[far_]).max():.6f} degree")
    if lod1 is not None and st.transfer_lods:
        check("Update Lower LODs turns LOD 1's normals too",
              N.angles(dna.meshes[lod1].normals, old_lod1).max() > 1.0)
        l1 = dna.meshes[lod1]
        l1_moved = np.any(l1.positions != old_lod1_pos, axis=1)
        near = np.zeros(len(l1.positions), bool)              # vertices with a face that has a moved vertex
        for f in l1.faces:
            v = l1.layout_positions[f]
            if l1_moved[v].any():
                near[v] = True
        l1_flat = np.concatenate(l1.faces)
        still_n = np.unique(l1.layout_normals[l1_flat][~near[l1.layout_positions[l1_flat]]])
        check(f"and leaves those of LOD 1's untouched surface bit for bit ({len(still_n)} normals, "
              f"{l1_moved.sum()} vertices moved)",
              l1.normals[still_n].tobytes() == old_lod1[still_n].tobytes())
    written = read_dna(rig.dna_path(arm, "head"), meshes={mi})
    check("the working DNA file holds the turned normals",
          np.array_equal(written.meshes[mi].normals, new.normals))

    def evaluated_at_rest():
        """(the head's corner normals as Blender shows it at rest, Blender's own normals for that shape)."""
        XU._set_raw(arm, {})
        dg = bpy.context.evaluated_depsgraph_get()
        m = bpy.data.meshes.new_from_object(head.evaluated_get(dg), preserve_all_data_layers=True, depsgraph=dg)
        try:
            return corner_normals(m), own_normals(m)
        finally:
            bpy.data.meshes.remove(m)

    def against_dna(dna, have_now, own_now):
        """Per corner, degrees between Blender's normal and what assembling `dna` would give it."""
        dn, _ = dna_corner_normals(dna, mi, space)
        m = dna.meshes[mi]
        anyway = N.open_vertices(len(m.positions), m.layout_positions, m.faces)[m.layout_positions[corners]]
        k = N.keep_stored(dn, own_now, anyway)
        return np.where(k, N.angles(have_now, dn), N.angles(have_now, own_now)), k

    # the mesh's own data, at the Basis: what the FBX export reads
    err, k = against_dna(dna, corner_normals(head.data), own_normals(head.data))
    check("after Apply Neutral (Basis edited alone), the head's mesh has the normals assembling the new DNA would give",
          err[k].max() < 0.1 and err[~k].max() < 0.01,
          f"kept {err[k].max():.4f}, Blender's own {err[~k].max():.4f} degree")
    edited = turned[new.layout_normals[corners]]
    dn, _ = dna_corner_normals(dna, mi, space)
    gap = N.angles(corner_normals(head.data)[edited], dn[edited])
    check(f"at the edited corners ({edited.sum()}), the DNA's normals are the ones Blender has (and exports)",
          gap.max() < 0.1, f"largest {gap.max():.4f} degree")
    # as shown at rest: skinning puts vertices within a fraction of a micrometre of the Basis, which in the slivers the
    # 4 mm pull made turns Blender's own normal by up to about half a degree
    err, _ = against_dna(dna, *evaluated_at_rest())
    check("and as Blender shows it at rest, to the rounding of skinning",
          np.percentile(err, 99.9) < 0.1 and err.max() < 1.0,
          f"99.9% within {np.percentile(err, 99.9):.4f}, largest {err.max():.4f} degree")

    # --- Apply Neutral again, nothing changed: nothing happens
    again = bpy.ops.mfb.expr_apply_neutral()
    check("Apply Neutral again with the same Basis changes nothing", again == {"CANCELLED"}
          and pose_ui.working_dna(arm, "head") is dna, again)

    # --- Apply Neutral next to the neck: the seam's normals stay the DNA's, and still match the body
    ring = np.zeros(len(src.positions), bool)
    for f in new.faces:
        v = new.layout_positions[f]
        if open_v[v].any():
            ring[v[~open_v[v]]] = True
    before_seam = new.normals[np.unique(new.layout_normals[flat][open_v[new.layout_positions[flat]]])].copy()
    seam_ids = np.unique(new.layout_normals[flat][open_v[new.layout_positions[flat]]])
    b = np.zeros(len(basis.data) * 3, np.float32)
    basis.data.foreach_get("co", b)
    b = b.reshape(-1, 3)
    vn = np.zeros(len(head.data.vertices) * 3, np.float32)
    head.data.vertices.foreach_get("normal", vn)
    b[ring] += 0.002 * vn.reshape(-1, 3)[ring]                     # the first ring above the neck: 2 mm out
    basis.data.foreach_set("co", b.ravel())
    head.data.vertices.foreach_set("co", b.ravel())                # as leaving Edit Mode would
    head.data.update()
    bpy.ops.mfb.expr_apply_neutral()
    dna = pose_ui.working_dna(arm, "head")
    moved_ring = np.linalg.norm(dna.meshes[mi].positions - new.positions, axis=1)
    check(f"the neck edit moved the ring above the seam ({ring.sum()} vertices) and not the seam",
          moved_ring[ring].min() > 0.1 and moved_ring[open_v].max() == 0.0,
          f"ring {moved_ring[ring].min():.3f} to {moved_ring[ring].max():.3f} cm")
    check("the seam's stored normals are unchanged bit for bit",
          dna.meshes[mi].normals[seam_ids].tobytes() == before_seam.tobytes(), f"{len(seam_ids)} normals")
    if body_path and pairs:
        after = seam(corner_normals(head.data))
        check("and in Blender the neck still matches the body", after.max() < now.max() + 0.5,
              f"largest angle to the body's {after.max():.3f} degree (was {now.max():.3f})")
    # --- Export DNA with Include Geometry writes a Basis edit to its file and leaves it pending for Apply Neutral
    ps = bpy.context.scene.mfb_pose
    ps.armature, ps.kind, ps.selected_only = arm, "head", False
    ps.export_path = str(out / "exported_with_geometry.dna")
    working = pose_ui.working_dna(arm, "head").meshes[mi]
    before_export = working.positions.copy()
    normals_before = working.normals.copy()
    layout_before = working.layout_normals.copy()
    b = np.zeros(len(basis.data) * 3, np.float32)
    basis.data.foreach_get("co", b)
    b = b.reshape(-1, 3)
    top = np.argmax(b[:, 2])
    b[top, 2] += 0.003                                          # the top of the head, 3 mm up (0.3 cm in the DNA)
    basis.data.foreach_set("co", b.ravel())
    head.data.update()
    bpy.ops.mfb.pose_export(geometry=True)
    exported = read_dna(ps.export_path, meshes={mi}).meshes[mi]
    in_memory = pose_ui.working_dna(arm, "head").meshes[mi]
    exported_turned = ~np.all(exported.normals[:len(normals_before)] == normals_before, axis=1)
    check(f"the exported file holds the edit, its normals turned with it ({exported_turned.sum()}); "
          f"the working DNA doesn't yet, positions, normals and their layout bit for bit",
          np.linalg.norm(exported.positions[top] - before_export[top]) > 0.29 and exported_turned.any()
          and in_memory.positions.tobytes() == before_export.tobytes()
          and in_memory.normals.tobytes() == normals_before.tobytes()
          and in_memory.layout_normals.tobytes() == layout_before.tobytes())
    applied = bpy.ops.mfb.expr_apply_neutral()
    after_apply = pose_ui.working_dna(arm, "head").meshes[mi]
    check("and Apply Neutral after the export still applies it, giving the normals the export wrote",
          applied == {"FINISHED"} and np.linalg.norm(after_apply.positions[top] - before_export[top]) > 0.29
          and np.array_equal(after_apply.layout_normals, exported.layout_normals)
          and N.angles(after_apply.normals, exported.normals).max() < 1e-4,
          f"{applied}, largest difference {N.angles(after_apply.normals, exported.normals).max():.6f} degree")

    # --- the clearing Blender 4.2 needs (custom normals outside the attributes): the operator
    probe = head.copy()
    probe.data = head.data.copy()
    bpy.context.scene.collection.objects.link(probe)
    with bpy.context.temp_override(object=probe, active_object=probe):
        cleared = bpy.ops.mesh.customdata_custom_splitnormals_clear()
    check("the operator that clears custom normals on Blender 4.2 clears the head's", cleared == {"FINISHED"}
          and not probe.data.has_custom_normals, cleared)
    probe_data = probe.data
    bpy.data.objects.remove(probe)
    bpy.data.meshes.remove(probe_data)

    # --- custom normals cleared on purpose stay cleared
    clear_custom(head.data)
    b = np.zeros(len(basis.data) * 3, np.float32)
    basis.data.foreach_get("co", b)
    b = b.reshape(-1, 3)
    b[np.argmin(b[:, 1]), 1] -= 0.001
    basis.data.foreach_set("co", b.ravel())
    head.data.update()
    bpy.ops.mfb.expr_apply_neutral()
    check("a head whose custom normals were cleared keeps none after Apply Neutral", not head.data.has_custom_normals)

    orphans = [k.name for k in bpy.data.shape_keys if k.users == 0]
    check("refreshing the normals leaves no orphan set of shape keys behind", not orphans, orphans)
except Exception:
    traceback.print_exc()
    check("no exception", False)

print(f"\n{sum(results)}/{len(results)} checks passed")
sys.stdout.flush()
import os  # noqa: E402
os._exit(0 if all(results) else 1)
