"""Headless test of Transfer Texture (Expression Editor, Neutral Pose tab).

blender -b --factory-startup --python tests/blender_texture_transfer_test.py -- <head.dna> <out_dir>

The source is the head itself, moved 1 cm out along its normals, painted in the head's own UV space with a gradient
(red = u, green = v), so where each texel's colour came from is known: a misplaced texel shows the wrong u, v. It has a
black square in the face (dark paint, which must stay), a green patch outside the face region, and two holes where no
ray can hit, a wide one and a narrow one. The head material is built as materials.build_skin builds it: a base colour
texture, two wrinkle layers blended over it, a cavity multiply; its colour is checked by evaluating the node graph.
"""
import hashlib
import sys
import traceback
from pathlib import Path

import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector
from mathutils.bvhtree import BVHTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "addon"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _testutil import reset_scene  # noqa: E402
import mfb  # noqa: E402
from mfb.blender import expression_ui as XU, texture_transfer as TT  # noqa: E402
from mfb.core import fit as F, texture as T  # noqa: E402
from mfb.blender.assemble import AssembleOptions, assemble  # noqa: E402

head_path, out = sys.argv[sys.argv.index("--") + 1:][:2]
out = Path(out)
out.mkdir(parents=True, exist_ok=True)
reset_scene()
bpy.ops.wm.save_as_mainfile(filepath=str(out / "texture_test.blend"))
mfb.register()
res = assemble(AssembleOptions(head_dna=head_path, name="F", materials=False, face_board=False,
                               blend_shapes=False))
arm = res["armatures"]["head"]
st = bpy.context.scene.mfb_expr
results = []
S = 1024                                            # the transfer's resolution here
GREEN, BASE, BLUE, MOUTH = (0.1, 0.8, 0.1), 0.5, 0.25, 0.9  # a patch's paint (linear), the base texture (sRGB grey), the gradient's blue


def check(label, cond, detail=""):
    results.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{' - ' + str(detail) if not (isinstance(detail, str) and detail == '') else ''}")


def run(op, **kw):
    try:
        return op(**kw)
    except RuntimeError as exc:                     # an operator's ERROR report raises in background mode
        return str(exc)


def linear_px(img) -> np.ndarray:
    w, h = img.size
    px = np.empty(w * h * 4, np.float32)
    img.pixels.foreach_get(px)
    px = px.reshape(h, w, 4)[..., :3]
    return px if img.is_float else T.srgb_to_linear(px)


def at(px, uv):
    h, w = px.shape[:2]
    return px[min(int(uv[1] * h), h - 1), min(int(uv[0] * w), w - 1)]


def near(a, b, tol=0.06):
    return bool(np.all(np.abs(np.asarray(a, np.float64) - np.asarray(b, np.float64)) < tol))


def evaluate(inp, uv, attrs):
    """The value a material input gets at a UV, for the nodes build_skin uses (image, object attribute, vector
    Add / Subtract / Scale, Multiply mix)."""
    if not inp.is_linked:
        v = inp.default_value
        return np.array(v[:3], np.float64) if hasattr(v, "__len__") else float(v)
    n = inp.links[0].from_socket.node
    if n.type == "TEX_IMAGE":
        return at(linear_px(n.image), uv).astype(np.float64)
    if n.type == "ATTRIBUTE":
        return attrs[n.attribute_name]
    if n.type == "VECT_MATH":
        a = evaluate(n.inputs[0], uv, attrs)
        if n.operation == "SCALE":
            return a * evaluate(n.inputs["Scale"], uv, attrs)
        b = evaluate(n.inputs[1], uv, attrs)
        return a + b if n.operation == "ADD" else a - b
    if n.type == "MIX":
        a, b = evaluate(n.inputs["A"], uv, attrs), evaluate(n.inputs["B"], uv, attrs)
        f = evaluate(n.inputs["Factor"], uv, attrs)
        return a * (1 - f) + a * b * f
    raise ValueError(n.type)


def links_of(nt):
    return sorted((lk.from_node.name, lk.from_socket.identifier, lk.to_node.name, lk.to_socket.identifier,
                   lk.is_muted) for lk in nt.links)


def owned(mat):
    tok = mat[TT.PROP].get("token") if TT.PROP in mat else None
    return [n for n in mat.node_tree.nodes if tok and str(n.get(TT.PROP, "")).startswith(tok + ":")]


def transferred(mat):
    return next(n for n in owned(mat) if n.type == "TEX_IMAGE").image


def marked(nt):
    return [n.name for n in nt.nodes if any(k.startswith(TT.PROP) for k in n.keys())]


def file_sum(path):
    return hashlib.sha1(Path(path).read_bytes()).hexdigest()


def select_only(*objs):
    for o in bpy.context.view_layer.objects:
        o.select_set(o in objs)
    bpy.context.view_layer.objects.active = objs[0] if objs else None


try:
    st.armature = arm
    st.mode = "NEUTRAL"
    st.transfer_size = str(S)
    head = XU._head_mesh(arm)
    me = head.data
    dna_mesh = XU._dna(arm).meshes[int(head["mfb_mesh_index"])]
    region = F.face_region(len(dna_mesh.positions), dna_mesh.uvs, dna_mesh.layout_positions, dna_mesh.layout_uvs,
                           dna_mesh.faces)
    nl = len(me.loops)
    lv = np.zeros(nl, np.int64)
    me.loops.foreach_get("vertex_index", lv)
    luv = np.zeros(nl * 2, np.float32)
    me.uv_layers.active.data.foreach_get("uv", luv)
    luv = luv.reshape(-1, 2)
    (cu, cv), (ru, rv) = F.FACE_UV_CENTRE, F.FACE_UV_RADII
    ell = ((luv[:, 0] - cu) / ru) ** 2 + ((luv[:, 1] - cv) / rv) ** 2

    world = XU._world(head, XU._basis_coords(head))
    plain = bpy.data.meshes.new("plain")
    plain.from_pydata(world.tolist(), [], [list(p.vertices) for p in me.polygons])
    plain.update()
    normals = np.zeros(len(world) * 3, np.float32)
    plain.vertices.foreach_get("normal", normals)
    normals = normals.reshape(-1, 3)
    bpy.data.meshes.remove(plain)
    cm = 0.01 / bpy.context.scene.unit_settings.scale_length

    def flat(v):
        """Whether a ray along the vertex normal, 3 cm each way, meets only the surface around the vertex: no other
        part of the head (lips, nostrils, eyelids, the inside of the mouth) whose 1 cm offset it could hit first."""
        d = world - world[v]
        along = d @ normals[v]
        across = np.linalg.norm(d - along[:, None] * normals[v], axis=1)
        tube = (np.abs(along) < 3 * cm) & (across < 1 * cm)
        return float(np.abs(along[tube]).max()) < 0.5 * cm

    def offset_field():
        """How far each vertex of the source lies out from the head: 1 cm, less where another part of the head lies
        nearer along the normal (between the lips, inside the mouth: at most 0.45 of the gap) or where the head
        folds tighter than that (eyelid creases, the corners of the lips), so the source is a head about 1 cm off
        with no fold of its own. A 1 cm offset there would turn faces inside out or cross the other lip, and no
        projection could land them anywhere sensible."""
        tris = []
        for p in me.polygons:
            vs = list(p.vertices)
            tris += [(vs[0], vs[k], vs[k + 1]) for k in range(1, len(vs) - 1)]
        tris = np.array(tris)
        e = np.zeros(len(me.edges) * 2, np.int64)
        me.edges.foreach_get("vertices", e)
        e = e.reshape(-1, 2)
        deg = np.bincount(e.ravel(), minlength=len(world)).astype(float)
        bvh = BVHTree.FromPolygons(world.tolist(), [tuple(p.vertices) for p in me.polygons], epsilon=0.0)
        d = np.full(len(world), cm)
        for i in range(len(world)):
            hit = bvh.ray_cast(Vector(world[i] + normals[i] * 1e-5), Vector(normals[i].tolist()), 3 * cm)
            if hit[0] is not None:
                d[i] = min(cm, 0.45 * hit[3])

        def face_normals(pos):
            a, b, c = pos[tris[:, 0]], pos[tris[:, 1]], pos[tris[:, 2]]
            n = np.cross(b - a, c - a)
            return n / np.maximum(np.linalg.norm(n, axis=1), 1e-12)[:, None]

        n0 = face_normals(world)
        for _ in range(40):
            bad = (face_normals(world + d[:, None] * normals) * n0).sum(axis=1) < 0.3
            if not bad.any():
                break
            d[np.unique(tris[bad])] *= 0.7
            acc = d.copy()                          # smooth one ring, never raising a vertex
            np.add.at(acc, e[:, 0], d[e[:, 1]])
            np.add.at(acc, e[:, 1], d[e[:, 0]])
            d = np.minimum(d, acc / (1 + deg) + 0.0)
        return d

    def loop_near(target, ok):
        """The UV of the loop nearest `target` among `ok`, on a flat part of the head."""
        d = np.linalg.norm(luv - np.asarray(target), axis=1)
        d[~ok] = np.inf
        for li in np.argsort(d)[:int(np.isfinite(d).sum())]:
            if flat(lv[li]):
                return luv[li].copy()
        return np.array([np.nan, np.nan])

    P1 = loop_near((0.45, 0.57), ell < 0.5)         # a black square
    P3 = loop_near((0.55, 0.56), ell < 0.5)         # the wide hole in the source
    P0 = loop_near((0.5, 0.45), (ell < 0.5) & (np.linalg.norm(luv - P1, axis=1) > 0.05)
                   & (np.linalg.norm(luv - P3, axis=1) > 0.08))   # painted face
    P4 = loop_near((0.42, 0.42), (ell < 0.5) & (np.linalg.norm(luv - P0, axis=1) > 0.05)
                   & (np.linalg.norm(luv - P1, axis=1) > 0.05) & (np.linalg.norm(luv - P3, axis=1) > 0.08))
    P2 = loop_near((0.5, 0.1), ell > 3.0)           # green, outside the face region
    check("test points found on flat parts of the head", all(np.isfinite(p).all() for p in (P0, P1, P2, P3, P4))
          and np.linalg.norm(P1 - P3) > 0.08, (P0, P1, P2, P3, P4))

    # --- the head material, as materials.build_skin makes it
    def image(name, size, value, save=False):
        img = bpy.data.images.new(name, size, size)
        img.generated_color = (*value, 1.0) if len(value) == 3 else value
        if save:
            img.filepath_raw = str(out / f"{name}.png")
            img.file_format = "PNG"
            img.save()
            img.filepath = str(out / f"{name}.png")
        return img

    base_img = image("Head_Basecolor_16bit", 256, (BASE, BASE, BASE), save=True)   # a name the assembler takes
    base_file = out / "Head_Basecolor_16bit.png"
    base_sum = file_sum(base_file)
    decoy_img = image("Head_Color", 16, (1.0, 0.0, 1.0))
    mat = bpy.data.materials.new("F_head")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    o_ = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs["BSDF"], o_.inputs["Surface"])
    base_node = nt.nodes.new("ShaderNodeTexImage"); base_node.image = base_img
    decoy = nt.nodes.new("ShaderNodeTexImage"); decoy.image = decoy_img          # not connected: ignored
    mine = nt.nodes.new("ShaderNodeVectorMath"); mine.name = "MFB Wrinkle Difference"   # the user's own node
    color = base_node.outputs["Color"]
    for name, value, wm in (("head_cm1_color", (0.1, 0.1, 0.9), "wm_a"), ("head_cm2_color", (0.9, 0.9, 0.1), "wm_b")):
        wc = nt.nodes.new("ShaderNodeTexImage"); wc.image = image(name, 16, value)
        sub = nt.nodes.new("ShaderNodeVectorMath"); sub.operation = "SUBTRACT"
        scl = nt.nodes.new("ShaderNodeVectorMath"); scl.operation = "SCALE"
        add = nt.nodes.new("ShaderNodeVectorMath"); add.operation = "ADD"
        attr = nt.nodes.new("ShaderNodeAttribute"); attr.attribute_type = "OBJECT"; attr.attribute_name = wm
        nt.links.new(wc.outputs["Color"], sub.inputs[0]); nt.links.new(color, sub.inputs[1])
        nt.links.new(sub.outputs[0], scl.inputs[0]); nt.links.new(attr.outputs["Fac"], scl.inputs["Scale"])
        nt.links.new(color, add.inputs[0]); nt.links.new(scl.outputs[0], add.inputs[1])
        color = add.outputs[0]
    cav = nt.nodes.new("ShaderNodeMix"); cav.data_type = "RGBA"; cav.blend_type = "MULTIPLY"
    cav.inputs["Factor"].default_value = 0.6
    cav_tex = nt.nodes.new("ShaderNodeTexImage"); cav_tex.image = image("head_cavity", 16, (0.8, 0.8, 0.8))
    nt.links.new(color, cav.inputs["A"]); nt.links.new(cav_tex.outputs["Color"], cav.inputs["B"])
    nt.links.new(cav.outputs["Result"], bsdf.inputs["Base Color"])
    nt.links.new(color, bsdf.inputs["Emission Color"])    # the chain's end feeds something else too
    me.materials.clear()
    me.materials.append(mat)
    links_before = links_of(nt)
    W = {"none": {"wm_a": 0.0, "wm_b": 0.0}, "both": {"wm_a": 1.0, "wm_b": 1.0}, "a": {"wm_a": 1.0, "wm_b": 0.0}}
    looks = {(k, tuple(p)): evaluate(bsdf.inputs["Base Color"], p, w) for k, w in W.items() for p in (P0, P2)}
    wrinkled_before = {k: evaluate(cav.inputs["A"], P0, w) for k, w in W.items()}   # before the cavity multiply

    def footprint(polys, size):
        """Texels whose centre lies in one of these UV polygons."""
        mask = np.zeros((size, size), bool)
        for poly in polys:
            for k in range(1, len(poly) - 1):
                a, b, c = poly[0] * size, poly[k] * size, poly[k + 1] * size
                x0, y0 = np.floor(np.minimum(np.minimum(a, b), c)).astype(int)
                x1, y1 = np.ceil(np.maximum(np.maximum(a, b), c)).astype(int)
                yy, xx = np.mgrid[y0:y1 + 1, x0:x1 + 1]
                px_, py_ = xx + 0.5, yy + 0.5
                d = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
                l1 = ((b[1] - c[1]) * (px_ - c[0]) + (c[0] - b[0]) * (py_ - c[1])) / d
                l2 = ((c[1] - a[1]) * (px_ - c[0]) + (a[0] - c[0]) * (py_ - c[1])) / d
                ins = (l1 >= 0) & (l2 >= 0) & (1 - l1 - l2 >= 0)
                mask[yy[ins].clip(0, size - 1), xx[ins].clip(0, size - 1)] = True
        return mask

    def grow(mask, n):
        m = mask.copy()
        for _ in range(n):
            m[1:] |= m[:-1]; m[:-1] |= m[1:]; m[:, 1:] |= m[:, :-1]; m[:, :-1] |= m[:, 1:]
        return m

    # --- the source: the head 1 cm out, painted in its UV space, with a wide hole at P3 and a narrow one at P4
    g = np.linspace(0, 1, 512, dtype=np.float32)
    paint = np.ones((512, 512, 4), np.float32)
    paint[..., 0] = g[None, :]                       # red = u
    paint[..., 1] = g[:, None]                       # green = v
    paint[..., 2] = BLUE

    def square(uv, half, colour):
        u0, u1 = int((uv[0] - half) * 512), int((uv[0] + half) * 512) + 1
        v0, v1 = int((uv[1] - half) * 512), int((uv[1] + half) * 512) + 1
        paint[max(v0, 0):v1, max(u0, 0):u1, :3] = colour

    square(P1, 0.015, (0.0, 0.0, 0.0))
    square(P2, 0.03, GREEN)
    # the source's mouth (lips, and the skin between them and the nose) carries a blue of its own: a landmark
    tip = world[np.argmin(world[:, 1])]             # the nose tip; the archetype's brows and mouth, from it
    mouth_v = (np.abs(world[:, 0]) < 1.5 * cm) & (world[:, 2] > tip[2] - 4 * cm) & (world[:, 2] < tip[2] - 1.5 * cm)
    pstart = np.zeros(len(me.polygons), np.int64)
    me.polygons.foreach_get("loop_start", pstart)
    mouth_polys = [luv[s0:s0 + p.loop_total] for p, s0 in zip(me.polygons, pstart) if mouth_v[list(p.vertices)].all()]
    paint[footprint(mouth_polys, 512), 2] = MOUTH
    paint_img = bpy.data.images.new("paint", 512, 512, float_buffer=True)
    paint_img.pixels.foreach_set(paint.ravel())
    offsets = offset_field()
    pts = world + offsets[:, None] * normals
    starts = np.zeros(len(me.polygons), np.int64)
    me.polygons.foreach_get("loop_start", starts)
    keep, uvs, narrow, keep_p4, under_p4 = [], [], [], [], []
    for p, s in zip(me.polygons, starts):
        corners = luv[s:s + p.loop_total]
        d4 = np.min(np.linalg.norm(corners - P4, axis=1))
        if 0.012 <= d4 < 0.06:
            keep_p4.append(list(p.vertices))        # a patch around P4, with the narrow hole
        if d4 < 0.05:
            under_p4.append(list(p.vertices))       # a patch under it
        if np.min(np.linalg.norm(corners - P3, axis=1)) < 0.04:
            continue                                # the wide hole
        if np.min(np.linalg.norm(corners - P4, axis=1)) < 0.012:
            narrow.append(corners)                  # the narrow hole
            continue
        keep.append(list(p.vertices))
        uvs.append(corners)
    sm = bpy.data.meshes.new("source")
    sm.from_pydata(pts.tolist(), [], keep)
    uvl = sm.uv_layers.new(name="UVMap")
    uvl.data.foreach_set("uv", np.concatenate(uvs).ravel())
    smat = bpy.data.materials.new("painted")
    smat.use_nodes = True
    sn = smat.node_tree
    tex = sn.nodes.new("ShaderNodeTexImage"); tex.image = paint_img
    sb = next(n for n in sn.nodes if n.type == "BSDF_PRINCIPLED")
    sn.links.new(tex.outputs["Color"], sb.inputs["Base Color"])
    general = next(n for n in sn.nodes if n.type == "OUTPUT_MATERIAL")     # the output for all engines shows black;
    black = sn.nodes.new("ShaderNodeBsdfPrincipled")                      # Cycles has its own, with the paint
    black.inputs["Base Color"].default_value = (0, 0, 0, 1)
    sn.links.new(black.outputs[0], general.inputs["Surface"])
    for_cycles = sn.nodes.new("ShaderNodeOutputMaterial")
    for_cycles.target = "CYCLES"
    sn.links.new(sb.outputs[0], for_cycles.inputs["Surface"])
    slot_mat = bpy.data.materials.new("slot")                             # the slot's material: plain black ...
    slot_mat.use_nodes = True
    next(n for n in slot_mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED").inputs["Base Color"].default_value = \
        (0, 0, 0, 1)
    sm.materials.append(slot_mat)
    source = bpy.data.objects.new("Painted", sm)
    bpy.context.scene.collection.objects.link(source)
    ng = bpy.data.node_groups.new("Paint It", "GeometryNodeTree")         # ... Geometry Nodes give the paint
    ng.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    gi, go = ng.nodes.new("NodeGroupInput"), ng.nodes.new("NodeGroupOutput")
    setm = ng.nodes.new("GeometryNodeSetMaterial")
    setm.inputs["Material"].default_value = smat
    ng.links.new(gi.outputs[0], setm.inputs["Geometry"])
    ng.links.new(setm.outputs["Geometry"], go.inputs[0])
    source.modifiers.new("Paint It", "NODES").node_group = ng
    lift = source.modifiers.new("Render Only", "DISPLACE")                 # moves it 3 cm, but only in renders
    lift.strength, lift.mid_level = 0.03 / bpy.context.scene.unit_settings.scale_length, 0.0
    lift.show_viewport, lift.show_render = False, True

    src_tree = BVHTree.FromPolygons(pts.tolist(), keep, epsilon=0.0)
    src_uv = uvs

    def nearest_source_uv(v):
        """The source's UV at its surface nearest to head vertex v along the vertex normal, either way, within the
        transfer's 20 mm; NaN for none. Found here with a ray cast of our own, not with Cycles."""
        p, d = Vector(world[v].tolist()), Vector(normals[v].tolist())
        hits = [h for h in (src_tree.ray_cast(p, d, 2 * cm), src_tree.ray_cast(p, -d, 2 * cm)) if h[0] is not None]
        if not hits:
            return np.array([np.nan, np.nan])
        loc, _, fi, _ = min(hits, key=lambda h: h[3])
        corners, cuv = pts[keep[fi]], src_uv[fi]
        x = np.array(loc)
        best = None
        for k in range(1, len(corners) - 1):        # the fan triangle holding the hit
            a, b, c = corners[0], corners[k], corners[k + 1]
            m = np.array([b - a, c - a]).T
            l1, l2 = np.linalg.lstsq(m, x - a, rcond=None)[0]
            bad = max(0.0, -l1) + max(0.0, -l2) + max(0.0, l1 + l2 - 1)
            if best is None or bad < best[0]:
                best = (bad, cuv[0] + l1 * (cuv[k] - cuv[0]) + l2 * (cuv[k + 1] - cuv[0]))
        return best[1]

    # --- refusals: nothing changed
    images_before = set(bpy.data.images)
    select_only()
    r = run(bpy.ops.mfb.expr_texture_transfer)
    check("no source selected: refused", r != {"FINISHED"} and "Select the source" in str(r), r)
    bare = bpy.data.objects.new("Bare", bpy.data.meshes.new("bare"))
    bpy.context.scene.collection.objects.link(bare)
    bare.data.from_pydata([(0, 0, 0), (1, 0, 0), (0, 1, 0)], [], [(0, 1, 2)])
    select_only(bare)
    r = run(bpy.ops.mfb.expr_texture_transfer)
    check("a source without a material: refused", r != {"FINISHED"} and "no material" in str(r), r)
    mixed = bpy.data.materials.new("mixed")
    mixed.use_nodes = True
    mn = mixed.node_tree
    p1 = next(n for n in mn.nodes if n.type == "BSDF_PRINCIPLED")
    p2 = mn.nodes.new("ShaderNodeBsdfPrincipled")
    mix = mn.nodes.new("ShaderNodeMixShader"); mix.inputs["Fac"].default_value = 1.0
    mn.links.new(p1.outputs[0], mix.inputs[1]); mn.links.new(p2.outputs[0], mix.inputs[2])
    mn.links.new(mix.outputs[0], next(n for n in mn.nodes if n.type == "OUTPUT_MATERIAL").inputs["Surface"])
    bare.data.materials.append(mixed)
    r = run(bpy.ops.mfb.expr_texture_transfer)
    check("a source whose surface is a Mix Shader: refused", r != {"FINISHED"} and "not one shader" in str(r), r)
    check("... and nothing was made", set(bpy.data.images) == images_before and TT.PROP not in mat
          and links_of(nt) == links_before)
    bpy.data.objects.remove(bare)
    select_only(source)
    mapping = nt.nodes.new("ShaderNodeMapping")
    nt.links.new(mapping.outputs[0], base_node.inputs["Vector"])
    r = run(bpy.ops.mfb.expr_texture_transfer)
    check("a base colour texture reading mapped coordinates: refused", r != {"FINISHED"}
          and "mapped coordinates" in str(r), r)
    nt.nodes.remove(mapping)
    n_nodes = len(nt.nodes)
    mat[TT.PROP] = {"original": base_img, "node": base_node.name}         # a record without a token
    r = run(bpy.ops.mfb.expr_texture_restore)
    check("Restore with a record lacking a token only drops it: no node removed, no link changed",
          r == {"FINISHED"} and len(nt.nodes) == n_nodes and links_of(nt) == links_before and TT.PROP not in mat, r)
    mat[TT.PROP] = {"original": base_img, "node": base_node.name}

    # --- the transfer, with a custom cage in the scene's bake settings and a head attribute named like the region's
    cage = bpy.data.objects.new("UnrelatedCage", bpy.data.meshes.new("cage"))
    bpy.context.scene.collection.objects.link(cage)
    cage.data.from_pydata([(0, 0, 0), (1, 0, 0), (0, 1, 0)], [], [(0, 1, 2)])
    bake = bpy.context.scene.render.bake
    bake.use_cage, bake.cage_object, bake.margin = True, cage, 7
    clash = me.color_attributes.new(TT.REGION_ATTR, "FLOAT_COLOR", "POINT")
    clash.data.foreach_set("color", np.zeros(len(clash.data) * 4, np.float32))   # all zero: would hide the region
    engine = bpy.context.scene.render.engine
    select_only(source)
    n_objects, n_materials = len(bpy.data.objects), len(bpy.data.materials)
    r = run(bpy.ops.mfb.expr_texture_transfer)
    check("Transfer Texture finishes (custom cage set, attribute named like the region's, a record without a token "
          "left from before)", r == {"FINISHED"} and len(owned(mat)) == 3, r)
    check("only the link on the way to Base Color moved: the chain's end still feeds Emission Color",
          bsdf.inputs["Emission Color"].links[0].from_socket == color)
    new = transferred(mat)
    check("the new image is in a node of the transfer's own; the base node keeps Head_Basecolor, the stray image "
          "node stays as it was", new.size[:] == (S, S) and base_node.image == base_img and decoy.image == decoy_img
          and new in [n.image for n in owned(mat) if n.type == "TEX_IMAGE"], new.name)
    px = linear_px(new)
    grey = float(T.srgb_to_linear(np.float32(BASE)))
    check("the paint lands where it was painted: the Cycles output's shader, the material Geometry Nodes give, the "
          "source as the viewport shows it", near(at(px, P0), (P0[0], P0[1], BLUE), 0.02), (at(px, P0), P0))
    check("black paint stays black (not filled from the base)", near(at(px, P1), 0.0, 0.03), at(px, P1))
    check("the wide hole shows the base colour", near(at(px, P3), grey, 0.01), at(px, P3))
    check("outside the face region, the base colour shows, not the green paint", near(at(px, P2), grey, 0.01),
          at(px, P2))
    hole = footprint(narrow, S)
    island = np.zeros((S, S), bool)
    island_polys = []
    for p, s0 in zip(me.polygons, starts):
        island_polys.append(luv[s0:s0 + p.loop_total])
    island = footprint(island_polys, S)
    core_hole = hole & ~grow(~hole, 2)
    ring = grow(hole, 3) & ~grow(hole, 1) & island
    is_grey = np.all(np.abs(px - grey) < 0.01, axis=2)
    check("the narrow hole shows the base colour up to its edge (coverage has no margin)",
          core_hole.sum() > 20 and bool(is_grey[core_hole].all()),
          (int(core_hole.sum()), int((~is_grey[core_hole]).sum())))
    check("... and the paint right around it", ring.sum() > 20 and not is_grey[ring].any(),
          (int(ring.sum()), int(is_grey[ring].sum())))
    vv, uu = np.mgrid[0:S, 0:S]
    far = np.hypot(uu / S - P1[0], vv / S - P1[1]) > 0.04
    dark = (px.max(axis=2) < 0.02) & far
    check("no black texel anywhere but the black square", int(dark.sum()) == 0, int(dark.sum()))
    line = [at(px, (cu, v))[0] for v in np.linspace(cv, cv + rv * 1.4, 200)]
    steps = np.abs(np.diff(line))
    check("the region's border fades (no hard edge)", steps.max() < 0.15, round(float(steps.max()), 3))
    # Where did each face loop's colour come from? Transfer Texture promises the source surface nearest to the head
    # along its normal (outside or inside, within the ray distance), found here with ray casts of our own. Only skin
    # open to the front is judged: inside the mouth and the nostrils, between the lips, at the eyelid rims, another
    # part of the head faces the loop within 2 cm, and two sources may be as near.
    inner = np.flatnonzero(ell < 0.6)
    got = np.array([at(px, q) for q in luv[inner]])
    want = np.array([nearest_source_uv(v) for v in lv[inner]])
    head_tree = BVHTree.FromPolygons(world.tolist(), [tuple(p.vertices) for p in me.polygons], epsilon=0.0)
    closed = np.array([head_tree.ray_cast(Vector((world[v] + normals[v] * 1e-5).tolist()),
                                          Vector(normals[v].tolist()), 2 * cm)[0] is not None for v in lv[inner]])
    pos, nor = world[lv[inner]], normals[lv[inner]]
    front = np.isfinite(want[:, 0]) & (got.max(axis=1) > 0.02) & ~closed & (nor[:, 1] < -0.5)   # -Y is the front
    err = np.linalg.norm(got[:, :2] - np.nan_to_num(want), axis=1)
    own = np.linalg.norm(got[:, :2] - luv[inner], axis=1)
    brow = front & (np.abs(pos[:, 0]) > 2 * cm) & (np.abs(pos[:, 0]) < 5 * cm) & (pos[:, 2] > tip[2] + 5.5 * cm) \
        & (pos[:, 2] < tip[2] + 8.5 * cm)
    lips = front & (np.abs(pos[:, 0]) < 1.5 * cm) & (pos[:, 2] > tip[2] - 4 * cm) & (pos[:, 2] < tip[2] - 1.5 * cm)
    print(f"[INFO] face loops judged: {int(front.sum())} of {len(inner)} (brows {int(brow.sum())}, lips "
          f"{int(lips.sum())}); off the nearest source point: median {np.median(err[front]):.4f} UV, 95% "
          f"{np.percentile(err[front], 95):.4f}, 99% {np.percentile(err[front], 99):.4f}; off their own UV: brows "
          f"95% {np.percentile(own[brow], 95):.4f}, lips 95% {np.percentile(own[lips], 95):.4f} (the 1 cm source's "
          f"lips aren't over the head's own)")
    check("the face's front takes the colour of the source nearest to it along its normal (95% within 0.01 UV)",
          front.sum() > 20000 and np.percentile(err[front], 95) < 0.01, round(float(np.percentile(err[front], 95)), 4))
    check("the eyebrows land in place: their own UV (95% within 0.01 UV)", brow.sum() > 100
          and np.percentile(own[brow], 95) < 0.01, round(float(np.percentile(own[brow], 95)), 4))
    check("the lips take the source's lips nearest to them (95% within 0.01 UV)", lips.sum() > 500
          and np.percentile(err[lips], 95) < 0.01, round(float(np.percentile(err[lips], 95)), 4))
    deep = front & (np.abs(pos[:, 0]) < 1.2 * cm) & (pos[:, 2] > tip[2] - 3.7 * cm) & (pos[:, 2] < tip[2] - 1.8 * cm)
    away = front & ((np.abs(pos[:, 0]) > 2.5 * cm) | (pos[:, 2] < tip[2] - 5 * cm) | (pos[:, 2] > tip[2] - 0.5 * cm))
    on_mouth = got[:, 2] > 0.5 * (MOUTH + BLUE)
    check("the source's mouth lands on the head's mouth (95% of it) and nowhere away from it (under 1%)",
          deep.sum() > 300 and on_mouth[deep].mean() > 0.95 and on_mouth[away].mean() < 0.01,
          (int(deep.sum()), round(float(on_mouth[deep].mean()), 3), round(float(on_mouth[away].mean()), 4)))
    check("the status gives the coverage in % of the UV area", "% of the head's UV area" in st.status, st.status)
    check("Head_Basecolor's file is untouched, and its image still points at it", file_sum(base_file) == base_sum
          and Path(bpy.path.abspath(base_img.filepath)) == base_file)
    saved = Path(bpy.path.abspath(new.filepath))
    check("the new texture is saved next to the .blend, in textures/", saved.is_file()
          and saved.parent == out / "textures", new.filepath)
    after = {(k, tuple(p)): evaluate(bsdf.inputs["Base Color"], p, w) for k, w in W.items() for p in (P0, P2)}
    check("outside the region the head looks as before, wrinkles included (two layers at once)",
          all(near(after[(k, tuple(P2))], looks[(k, tuple(P2))], 0.01) for k in W),
          {k: (after[(k, tuple(P2))].round(3).tolist(), looks[(k, tuple(P2))].round(3).tolist()) for k in W})
    base_p0 = at(linear_px(base_img), P0)
    wrinkled = {k: evaluate(cav.inputs["A"], P0, w) for k, w in W.items()}
    check("in the region, the wrinkles add onto the paint what they add onto the base colour",
          all(near(wrinkled[k], at(px, P0) + (wrinkled_before[k] - base_p0), 0.01) for k in W),
          {k: (wrinkled[k].round(3).tolist(), wrinkled_before[k].round(3).tolist()) for k in W})
    check("the scene is given back: engine, bake settings, selection, no temporary object, material or image",
          bpy.context.scene.render.engine == engine and bake.use_cage and bake.cage_object == cage
          and bake.margin == 7 and [o for o in bpy.context.selected_objects] == [source]
          and len(bpy.data.objects) == n_objects and len(bpy.data.materials) == n_materials
          and not [i for i in bpy.data.images if "temporary" in i.name], bpy.context.scene.render.engine)
    kept = me.color_attributes.get(TT.REGION_ATTR)
    check("the head's own attribute named like the region's is untouched", kept is not None
          and not any(c.color[0] for c in kept.data), [a.name for a in me.color_attributes])
    me.color_attributes.remove(me.color_attributes[TT.REGION_ATTR])
    bake.use_cage, bake.cage_object = False, None
    bpy.data.objects.remove(cage)

    # --- the region as a vertex group, widened to P2: the green patch comes through, the base still from the original
    r = run(bpy.ops.mfb.expr_texture_region)
    grp = head.vertex_groups.get(TT.REGION_GROUP)
    check("Region to Vertex Group makes MFB Texture Region", r == {"FINISHED"} and grp is not None, r)
    near_p2 = np.unique(lv[np.linalg.norm(luv - P2, axis=1) < 0.08])
    grp.add(near_p2.tolist(), 1.0, "REPLACE")
    first, token, nodes_first = new, mat[TT.PROP]["token"], sorted(n.name for n in owned(mat))
    r = run(bpy.ops.mfb.expr_texture_transfer)
    px2 = linear_px(transferred(mat))
    check("with P2 in the vertex group, its green paint comes through", r == {"FINISHED"}
          and near(at(px2, P2), GREEN, 0.02), at(px2, P2))
    check("a second transfer only changes the transfer node's image, and fills from Head_Basecolor",
          transferred(mat) != first and mat[TT.PROP]["token"] == token
          and sorted(n.name for n in owned(mat)) == nodes_first and near(at(px2, P3), grey, 0.01), at(px2, P3))
    owned_image = next(n for n in owned(mat) if n.type == "TEX_IMAGE")
    owned_image.name = "renamed by the user"
    grp.remove(list(range(len(me.vertices))))
    shown = transferred(mat)
    r = run(bpy.ops.mfb.expr_texture_transfer)
    check("a refused transfer (empty region) after renaming the transfer's node leaves the last transfer showing",
          r != {"FINISHED"} and "holds no vertex" in str(r) and mat[TT.PROP]["token"] == token
          and transferred(mat) == shown and len(owned(mat)) == 3, r)
    head.vertex_groups.remove(grp)
    mapping = nt.nodes.new("ShaderNodeMapping")                         # mapped after the transfer
    nt.links.new(mapping.outputs[0], base_node.inputs["Vector"])
    r = run(bpy.ops.mfb.expr_texture_transfer)
    check("a transfer again, once the base colour texture reads mapped coordinates: refused", r != {"FINISHED"}
          and "mapped coordinates" in str(r) and transferred(mat) == shown, r)
    nt.nodes.remove(mapping)
    copy = nt.nodes.new("ShaderNodeTexImage")                           # what Duplicate makes: the mark comes along
    copy[TT.PROP] = owned_image[TT.PROP]
    copy.image = image("someone else's", 16, (0.1, 0.2, 0.3))
    before_copy = links_of(nt)
    r1 = run(bpy.ops.mfb.expr_texture_transfer)
    r2 = run(bpy.ops.mfb.expr_texture_restore)
    check("a copy of the transfer's image node: transfer and Restore refuse, saying so, and change nothing",
          r1 != {"FINISHED"} and r2 != {"FINISHED"} and "copy" in str(r1) and links_of(nt) == before_copy
          and TT.PROP in mat and mat[TT.PROP]["token"] == token and owned_image.image == shown
          and copy.image.name == "someone else's", (r1, r2))
    nt.nodes.remove(copy)
    add_node = next(n for n in owned(mat) if n.type == "VECT_MATH" and n[TT.PROP].endswith(":add"))
    nt.links.new(color, cav.inputs["A"])                                # the user wires the wrinkle blend back
    before_rewire = links_of(nt)
    r = run(bpy.ops.mfb.expr_texture_transfer)
    check("Base Color rewired past the transfer's node: a transfer again is refused, the wiring and image kept",
          r != {"FINISHED"} and "no longer comes from" in str(r) and links_of(nt) == before_rewire
          and transferred(mat) == shown, r)
    nt.links.new(add_node.outputs[0], cav.inputs["A"])
    other = nt.nodes.new("ShaderNodeTexImage"); other.image = image("replacement", 16, (0.7, 0.1, 0.1))
    kept_links = []

    def refused_as_is():
        before = links_of(nt)
        r_ = run(bpy.ops.mfb.expr_texture_transfer)
        kept_links.append(links_of(nt) == before)
        return r_

    nt.links.new(other.outputs["Color"], add_node.inputs[0])            # another image into the transfer's Add
    r1 = refused_as_is()
    nt.links.new(owned_image.outputs["Alpha"], add_node.inputs[0])      # or the transfer image's Alpha
    r2 = refused_as_is()
    nt.links.new(owned_image.outputs["Color"], add_node.inputs[0])
    cav.inputs["A"].links[0].is_muted = True                            # or the transfer's link muted
    r3 = refused_as_is()
    cav.inputs["A"].links[0].is_muted = False
    check("... and so is one where another image, or the transfer image's Alpha, feeds the transfer's Add, or where "
          "the transfer's link is muted; each leaves the links as they were",
          all(x != {"FINISHED"} and "as they were wired" in str(x) for x in (r1, r2, r3)) and all(kept_links)
          and transferred(mat) == shown, (r1, r2, r3, kept_links))
    nt.nodes.remove(other)

    # --- restore, with the material's own nodes renamed meanwhile
    names = {n: n.name for n in (base_node, bsdf, cav)}
    for n in names:
        n.name = "renamed " + n.name
    r = run(bpy.ops.mfb.expr_texture_restore)
    for n, name in names.items():
        n.name = name
    check("Restore Base Colour gives the material back as it was (its nodes renamed meanwhile), the user's node of "
          "the same name included", r == {"FINISHED"} and links_of(nt) == links_before and TT.PROP not in mat
          and nt.nodes.get("MFB Wrinkle Difference") == mine and not marked(nt), r)
    r = run(bpy.ops.mfb.expr_texture_restore)
    check("Restore with nothing recorded: refused", r != {"FINISHED"}, r)

    # --- the Ray Distance holds inside too: patches of the head around P4, one 15 mm inside with the narrow hole, and
    # under it one 27 mm inside (beyond the 20 mm, within the rays' 40 mm): the hole must show the base colour
    def flat_mat(name, rgb):
        m_ = bpy.data.materials.new(name)
        m_.use_nodes = True
        next(n for n in m_.node_tree.nodes if n.type == "BSDF_PRINCIPLED").inputs["Base Color"].default_value = \
            (*rgb, 1.0)
        return m_

    by_object = bpy.data.materials.new("object colour")       # Base Color = the object's colour (Object Info)
    by_object.use_nodes = True
    bn = by_object.node_tree
    info = bn.nodes.new("ShaderNodeObjectInfo")
    is7 = bn.nodes.new("ShaderNodeMath")                     # ... where its pass index is 7; black elsewhere
    is7.operation = "COMPARE"
    is7.inputs[1].default_value, is7.inputs[2].default_value = 7.0, 0.5
    bn.links.new(info.outputs["Object Index"], is7.inputs[0])
    pick = bn.nodes.new("ShaderNodeMix")
    pick.data_type = "RGBA"
    pick.inputs["A"].default_value = (0, 0, 0, 1)
    bn.links.new(is7.outputs[0], pick.inputs["Factor"])
    bn.links.new(info.outputs["Color"], pick.inputs["B"])
    bn.links.new(pick.outputs["Result"], next(n for n in bn.nodes if n.type == "BSDF_PRINCIPLED").inputs["Base Color"])
    squash = bpy.data.objects.new("Squash", None)            # a parent scaled unevenly: its rotated child is sheared
    bpy.context.scene.collection.objects.link(squash)
    squash.scale = (1.0, 2.0, 1.0)
    shift = np.array([0.0, 0.0, 3 * cm])

    def shell(name, depth, polys, colour, parent=None):
        """Head polygons `depth` in, in an object moved 3 cm up and turned (its mesh placed back), with pass index 7,
        whose mesh's material is black and whose own (object-linked) material shows its object colour; a second
        slot, unused, holds a Mix Shader. With `parent`, a child of it."""
        here_ = Matrix.LocRotScale(Vector(shift.tolist()), Euler((0.0, 0.0, 0.5)), None)
        whole = (Matrix.Diagonal((*parent.scale, 1.0)) @ here_) if parent else here_
        inv = np.array(whole.inverted())
        pts_ = world - depth * normals
        m_ = bpy.data.meshes.new(name)
        m_.from_pydata((pts_ @ inv[:3, :3].T + inv[:3, 3]).tolist(), [], polys)
        m_.materials.append(flat_mat(name + " mesh", (0.0, 0.0, 0.0)))
        m_.materials.append(mixed)
        o_ = bpy.data.objects.new(name, m_)
        bpy.context.scene.collection.objects.link(o_)
        o_.parent = parent
        o_.location, o_.rotation_euler = shift.tolist(), (0.0, 0.0, 0.5)
        o_.material_slots[0].link = "OBJECT"
        o_.material_slots[0].material = by_object
        o_.color = (*colour, 1.0)
        o_.pass_index = 7
        return o_

    # studs: tiny triangles 2 mm out at the vertices around P4, far smaller than a face of the head: the nearest source
    # where they lie, the patch 15 mm inside elsewhere
    stud_v = np.unique([v for poly in under_p4 for v in poly])
    tang = np.cross(normals[stud_v], [0.0, 0.0, 1.0])
    tang /= np.linalg.norm(tang, axis=1)[:, None]
    bit = np.cross(normals[stud_v], tang)
    centre = world[stud_v] + 0.2 * cm * normals[stud_v]
    r_ = 0.02 * cm
    corners = np.stack([centre + r_ * tang, centre - r_ * 0.5 * tang + r_ * 0.87 * bit,
                        centre - r_ * 0.5 * tang - r_ * 0.87 * bit], axis=1).reshape(-1, 3)
    studs_me = bpy.data.meshes.new("Studs")
    studs_me.from_pydata(corners.tolist(), [], [(3 * k, 3 * k + 1, 3 * k + 2) for k in range(len(stud_v))])
    CYAN = (0.05, 0.8, 0.9)
    studs_me.materials.append(flat_mat("Studs", CYAN))
    studs = bpy.data.objects.new("Studs", studs_me)
    bpy.context.scene.collection.objects.link(studs)
    raw = {}
    covered = TT._covered

    def spy(here, hit, island_, size, reach):
        raw["far"] = np.where(hit.max(axis=2) > 0, np.linalg.norm(hit - here, axis=2) * size, 0.0)
        raw["reach"] = reach
        return covered(here, hit, island_, size, reach)

    ORANGE, MAGENTA = (0.9, 0.4, 0.05), (0.9, 0.05, 0.9)
    sheared = shell("Sheared", 1.5 * cm, keep_p4, ORANGE, parent=squash)
    select_only(sheared)
    n_now = len(bpy.data.objects)
    r = run(bpy.ops.mfb.expr_texture_transfer)
    squash.scale = (1.0, 1.01, 1.0)                           # slightly sheared, 10 km from the origin
    squash.location = (1000000 * cm, 0.0, 0.0)
    bpy.context.view_layer.update()
    r_far = run(bpy.ops.mfb.expr_texture_transfer)
    check("a sheared source (a turned child of an unevenly scaled parent): refused, near the origin, or slightly "
          "sheared 10 km from it; nothing left behind", all(x != {"FINISHED"} and "sheared" in str(x) for x in (r, r_far))
          and TT.PROP not in mat and len(bpy.data.objects) == n_now, (r, r_far))
    bpy.data.objects.remove(sheared)
    inside = shell("Inside", 1.5 * cm, keep_p4, ORANGE)
    deeper = shell("Deeper", 2.7 * cm, under_p4, MAGENTA)
    select_only(inside, deeper, studs)
    TT._covered = spy
    try:
        r = run(bpy.ops.mfb.expr_texture_transfer)
    finally:
        TT._covered = covered
    px5 = linear_px(transferred(mat)) if TT.PROP in mat else np.zeros((S, S, 3))
    magenta = (px5[..., 0] > 0.5) & (px5[..., 1] < 0.2) & (px5[..., 2] > 0.5)
    around = grow(hole, 12) & island
    # 15 mm in, the head's normals have drawn closer: the hole there looks a few texels smaller from the head
    core5, ring5 = hole & ~grow(~hole, 4), grow(hole, 6) & ~grow(hole, 4) & island
    far = raw.get("far", np.zeros((S, S)))[core5] / cm
    deep_hits = (far > 2.4) & (far < 3.0)
    print(f"[INFO] in the hole's core ({int(core5.sum())} texels), rays that reached the deep patch: "
          f"{int(deep_hits.sum())}; nearer hits: {int(((far > 0) & (far <= 2.4)).sum())}")
    check("under the hole, the rays going in did reach the deep patch (27 mm in) ...",
          r == {"FINISHED"} and deep_hits.mean() > 0.5, round(float(deep_hits.mean()), 3))
    is_cyan = np.all(np.abs(px5 - CYAN) < 0.03, axis=2)
    check("... and the hit was dropped: no magenta around the hole, its core shows the base colour (or a stud)",
          around.sum() > 100 and not magenta[around].any()
          and bool(np.all((np.abs(px5[core5] - grey) < 0.01).all(axis=1) | is_cyan[core5])),
          (int(magenta[around].sum()), int((~(np.abs(px5[core5] - grey) < 0.01).all(axis=1) & ~is_cyan[core5]).sum())))
    check("... while the source 15 mm inside around it shows its object colour, through its object's own material "
          "picked by its pass index, on a moved and turned object, an unused Mix Shader slot notwithstanding (90% of a ring around the hole, the rest "
          "studs or the hole's edge)", ring5.sum() > 50
          and np.all(np.abs(px5[ring5] - ORANGE) < 0.03, axis=1).mean() > 0.9,
          (int(ring5.sum()), int((np.abs(px5[ring5] - ORANGE) >= 0.03).any(axis=1).sum())))
    run(bpy.ops.mfb.expr_texture_restore)
    principled = next(n for n in bn.nodes if n.type == "BSDF_PRINCIPLED")
    principled.inputs["Base Color"].default_value = (*ORANGE, 1.0)
    red = bn.nodes.new("ShaderNodeRGB"); red.outputs[0].default_value = (1.0, 0.0, 0.0, 1.0)
    bn.links.new(red.outputs[0], principled.inputs["Base Color"]).is_muted = True   # red, but muted
    inside.color = (0.0, 0.0, 1.0, 1.0)
    select_only(inside)
    r = run(bpy.ops.mfb.expr_texture_transfer)
    px8 = linear_px(transferred(mat)) if TT.PROP in mat else np.zeros((S, S, 3))
    check("a source whose Base Color link is muted gives its Base Color value, as Cycles shows it",
          r == {"FINISHED"} and np.all(np.abs(px8[ring5] - ORANGE) < 0.03, axis=1).mean() > 0.9,
          (r, np.unique(px8[ring5].round(2), axis=0)[:4].tolist()))
    run(bpy.ops.mfb.expr_texture_restore)
    for o_ in (inside, deeper, studs, squash):
        bpy.data.objects.remove(o_)
    select_only(source)

    # --- a head material without a base colour texture: a node feeds Base Color, Restore removes it
    nt.links.remove(cav.outputs["Result"].links[0])
    bsdf.inputs["Base Color"].default_value = (0.3, 0.2, 0.1, 1.0)
    r = run(bpy.ops.mfb.expr_texture_transfer)
    made = transferred(mat) if TT.PROP in mat else None
    px4 = linear_px(made) if made else None
    check("no base texture: a new node feeds Base Color, the flat colour fills the rest", r == {"FINISHED"}
          and made is not None and bsdf.inputs["Base Color"].links[0].from_node.get(TT.PROP)
          and near(at(px4, P3), (0.3, 0.2, 0.1), 0.01) and near(at(px4, P0), (P0[0], P0[1], BLUE), 0.02), r)
    r = run(bpy.ops.mfb.expr_texture_restore)
    check("... and Restore removes it", r == {"FINISHED"} and not [n for n in nt.nodes if TT.PROP in n]
          and not bsdf.inputs["Base Color"].is_linked, r)
    nt.links.new(cav.outputs["Result"], bsdf.inputs["Base Color"])

    # --- the material assembled again under the same name, with another graph: the record is stale; nothing of the
    # old one is relinked, a transfer starts afresh
    r = run(bpy.ops.mfb.expr_texture_transfer)
    stale = mat[TT.PROP].to_dict()
    old_base_name, old_bsdf_name = base_node.name, bsdf.name
    nt.nodes.clear()
    o2 = nt.nodes.new("ShaderNodeOutputMaterial")
    b2 = nt.nodes.new("ShaderNodeBsdfPrincipled"); b2.name = old_bsdf_name
    t2 = nt.nodes.new("ShaderNodeTexImage"); t2.name = old_base_name
    t2.image = image("Head_Basecolor_new", 256, (0.3, 0.3, 0.3))
    nt.links.new(b2.outputs[0], o2.inputs["Surface"]); nt.links.new(t2.outputs["Color"], b2.inputs["Base Color"])
    rebuilt = links_of(nt)
    m1, m2 = nt.nodes.new("ShaderNodeMix"), nt.nodes.new("ShaderNodeMix")
    for m_ in (m1, m2):
        m_.data_type, m_.blend_type = "RGBA", "MULTIPLY"
    nt.links.new(m1.outputs["Result"], m2.inputs["A"]); nt.links.new(m2.outputs["Result"], m1.inputs["A"])
    nt.links.new(m1.outputs["Result"], b2.inputs["Base Color"])
    r = run(bpy.ops.mfb.expr_texture_transfer)
    check("Base Color fed through a loop of nodes: refused (no hang)", r != {"FINISHED"} and "loop" in str(r), r)
    nt.nodes.remove(m1); nt.nodes.remove(m2)
    nt.links.new(t2.outputs["Color"], b2.inputs["Base Color"])
    b2.inputs["Base Color"].links[0].is_muted = True
    muted = links_of(nt)
    r = run(bpy.ops.mfb.expr_texture_transfer)
    check("a first transfer onto a muted link into Base Color: refused, the link kept muted", r != {"FINISHED"}
          and "muted" in str(r) and links_of(nt) == muted and mat[TT.PROP]["token"] == stale["token"], r)
    b2.inputs["Base Color"].links[0].is_muted = False
    nt.links.new(t2.outputs["Alpha"], b2.inputs["Base Color"])
    r = run(bpy.ops.mfb.expr_texture_transfer)
    check("Base Color from the base texture's Alpha: refused", r != {"FINISHED"} and "Alpha" in str(r), r)
    nt.links.new(t2.outputs["Color"], b2.inputs["Base Color"])
    r = run(bpy.ops.mfb.expr_texture_transfer)
    px3 = linear_px(transferred(mat)) if TT.PROP in mat else np.zeros((S, S, 3))
    check("after reassembly with another graph, a transfer fills from the new base colour, with a new record (and "
          "no wrinkle nodes: this graph has no wrinkle blend)",
          r == {"FINISHED"} and mat[TT.PROP]["token"] != stale["token"] and t2.image.name == "Head_Basecolor_new"
          and b2.inputs["Base Color"].links[0].from_node.get(TT.PROP) and len(owned(mat)) == 1
          and near(at(px3, P3), float(T.srgb_to_linear(np.float32(0.3))), 0.01), at(px3, P3))
    nt.nodes.remove(next(n for n in owned(mat) if n.type == "TEX_IMAGE"))   # the user deletes the transfer's node
    r = run(bpy.ops.mfb.expr_texture_transfer)
    px6 = linear_px(transferred(mat)) if TT.PROP in mat else np.zeros((S, S, 3))
    check("the transfer's only node deleted: the next transfer fills from the base colour texture, not the flat "
          "Base Color", r == {"FINISHED"} and near(at(px6, P3), float(T.srgb_to_linear(np.float32(0.3))), 0.01),
          at(px6, P3))
    r = run(bpy.ops.mfb.expr_texture_restore)
    check("... and Restore gives that graph back", r == {"FINISHED"} and links_of(nt) == rebuilt and not marked(nt), r)
    r = run(bpy.ops.mfb.expr_texture_transfer)
    nt.nodes.remove(next(n for n in owned(mat) if n.type == "TEX_IMAGE"))   # deleted again, and a new shader shown
    b3 = nt.nodes.new("ShaderNodeBsdfPrincipled")
    t3 = nt.nodes.new("ShaderNodeTexImage"); t3.image = image("Another base", 256, (0.6, 0.6, 0.6))
    nt.links.new(t3.outputs["Color"], b3.inputs["Base Color"]); nt.links.new(b3.outputs[0], o2.inputs["Surface"])
    r = run(bpy.ops.mfb.expr_texture_transfer)
    px7 = linear_px(transferred(mat)) if TT.PROP in mat else np.zeros((S, S, 3))
    check("... deleted again, with another shader now shown: the transfer fills from what that shader shows",
          r == {"FINISHED"} and near(at(px7, P3), float(T.srgb_to_linear(np.float32(0.6))), 0.01)
          and b3.inputs["Base Color"].links[0].from_node.get(TT.PROP), at(px7, P3))
    run(bpy.ops.mfb.expr_texture_restore)

    # --- two sources, one in front of the other, from #104: each texel takes the nearer along the head's normal, also
    # along the lids and the lips, where a cage set out per vertex started rays beyond the nearer one. Judged per texel
    # against ray casts of our own (mathutils, along the head's normal interpolated across Blender's triangles), on
    # texels wholly inside the face region. Offset along the vertex normals, the farther source folds back over the
    # nearer one in the tightest creases, or (a lining) comes out through the lids: there it is the nearest, and
    # should show. At 1024 on the archetype, the texels that took the other colour were, before (main / the first
    # fix): outer 0.56% / 0.31%, lips 0.78% / 0.062%, lips at 4 mm 0.61% / 0.052%, crossing 0.53% / 0.27%, close strip
    # 0.78% / 0.74%; texels showing neither colour 0.014 to 0.12% / 0.13 to 0.18%. Now at most 0.008% and 0.003%
    from mfb.core import wrap as W
    near_lips = np.zeros(len(world), bool)
    shape = W.Head(dna_mesh)
    for k in ("line", "lip"):
        near_lips[shape.loops[k]] = True
    near_lips = np.linalg.norm(world[:, None, :] - world[near_lips][None, :, :], axis=2).min(1) < 0.4 * cm

    def layer(name, mm, rgb, keep=None):
        polys = [list(p.vertices) for p in me.polygons]
        if keep is not None:
            polys = [p for p in polys if keep[p].all()]
        m_ = bpy.data.meshes.new(name)
        m_.from_pydata((world + 0.1 * cm * np.broadcast_to(mm, len(world))[:, None] * normals).tolist(), [], polys)
        m_.materials.append(flat_mat(name, rgb))
        o_ = bpy.data.objects.new(name, m_)
        bpy.context.scene.collection.objects.link(o_)
        m_.calc_loop_triangles()
        return o_

    me.calc_loop_triangles()                        # the texels the bake fills: centres in one of Blender's triangles
    tl = np.array([t.loops[:] for t in me.loop_triangles])
    tv, tuv = lv[tl], luv[tl].astype(np.float64) * S
    owner_tri = np.full((S, S), -1, np.int64)
    bary = np.zeros((S, S, 3))
    for t, (a, b, c) in enumerate(tuv):
        x0, y0 = np.floor(np.minimum(np.minimum(a, b), c)).astype(int).clip(0, S - 1)
        x1, y1 = np.ceil(np.maximum(np.maximum(a, b), c)).astype(int).clip(0, S - 1)
        yy, xx = np.mgrid[y0:y1 + 1, x0:x1 + 1]
        d = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
        if abs(d) < 1e-12:
            continue
        l1 = ((b[1] - c[1]) * (xx + 0.5 - c[0]) + (c[0] - b[0]) * (yy + 0.5 - c[1])) / d
        l2 = ((c[1] - a[1]) * (xx + 0.5 - c[0]) + (a[0] - c[0]) * (yy + 0.5 - c[1])) / d
        ins = (l1 > 1e-6) & (l2 > 1e-6) & (1 - l1 - l2 > 1e-6)
        owner_tri[yy[ins], xx[ins]] = np.where(owner_tri[yy[ins], xx[ins]] < 0, t, -2)   # -2: in two triangles
        bary[yy[ins], xx[ins]] = np.stack([l1[ins], l2[ins], 1 - l1[ins] - l2[ins]], 1)
    one = owner_tri >= 0
    inner_px = one & ~grow(~one, 1)                 # not on an island's edge
    feathered = T.feather(region.astype(np.float64), np.array([e.vertices[:] for e in me.edges]), st.transfer_feather)
    jy, jx = np.nonzero(inner_px)
    jt = owner_tri[jy, jx]
    whole = (feathered[tv[jt]] > 0.999).all(axis=1)
    jy, jx, jt = jy[whole], jx[whole], jt[whole]
    jb = bary[jy, jx]
    jp = np.einsum("nk,nkd->nd", jb, world[tv[jt]])
    jn = np.einsum("nk,nkd->nd", jb, normals[tv[jt]].astype(np.float64))
    jn /= np.linalg.norm(jn, axis=1)[:, None]

    def nearest_colour(objs, reach):
        """Per judged texel: 0 or 1, the object whose surface is nearest along the normal, either way, within reach;
        -1 for none."""
        co, tris, whose = [], [], []
        for k, o_ in enumerate(objs):
            base = len(co)
            co.extend(v.co[:] for v in o_.data.vertices)
            tris.extend(tuple(base + v for v in t_.vertices) for t_ in o_.data.loop_triangles)
            whose.extend([k] * len(o_.data.loop_triangles))
        tree = BVHTree.FromPolygons(co, tris, epsilon=0.0)
        whose = np.array(whose)
        got_ = np.full(len(jp), -1)
        for i in range(len(jp)):
            p, n = Vector(jp[i]), Vector(jn[i])
            hits = [h for h in (tree.ray_cast(p, n, reach), tree.ray_cast(p, -n, reach)) if h[0] is not None]
            if hits:
                got_[i] = whose[min(hits, key=lambda h: h[3])[2]]
        return got_

    print(f"[INFO] two sources: {len(jp)} texels judged, wholly inside the face region")
    for case, red_mm, blue_mm, blue_keep, ray_mm in (
            ("outer: 0.3 mm out, 1.2 mm out", 0.3, 1.2, None, 20.0),
            ("lips: 0.3 mm out, a strip 0.6 mm out", 0.3, 0.6, near_lips, 20.0),
            ("lips at a 4 mm Ray Distance", 0.3, 0.6, near_lips, 4.0),
            ("crossing: 1.5 mm x sin(x / 20 mm), a lining 3 mm in", 1.5 * np.sin((world[:, 0] - world[:, 0].mean())
                                                                            / (2 * cm)), -3.0, None, 20.0),
            ("close: 0.30 mm out, a strip 0.35 mm out", 0.30, 0.35, near_lips, 20.0)):
        red = layer("Red layer", red_mm, (1.0, 0.0, 0.0))
        blue = layer("Blue layer", blue_mm, (0.0, 0.0, 1.0), blue_keep)
        select_only(head, red, blue)
        bpy.context.view_layer.objects.active = head
        st.transfer_distance_mm = ray_mm
        r = run(bpy.ops.mfb.expr_texture_transfer)
        st.transfer_distance_mm = 20.0
        px8 = linear_px(transferred(mat)) if TT.PROP in mat else np.zeros((S, S, 3))
        want = nearest_colour((red, blue), ray_mm * cm / 10)
        g = px8[jy, jx]
        is_red = (g[:, 0] > 0.9) & (g[:, 1] < 0.1) & (g[:, 2] < 0.1)
        is_blue = (g[:, 2] > 0.9) & (g[:, 0] < 0.1) & (g[:, 1] < 0.1)
        has = want >= 0
        other = int((has & (((want == 0) & is_blue) | ((want == 1) & is_red))).sum())
        neither = int((has & ~is_red & ~is_blue).sum())
        n = max(1, int(has.sum()))
        print(f"[INFO] two sources, {case}: {int(has.sum())} texels with a source within reach, the farther one "
              f"nearest at {int((want == 1).sum())}; took the other colour {other}, neither {neither}")
        check(f"two sources, {case}: each texel takes the nearer (the other colour under 0.03%, neither under 0.01%)",
              r == {"FINISHED"} and has.sum() > 100000 and 100.0 * other / n < 0.03 and 100.0 * neither / n < 0.01,
              f"{r}: other {other} ({100.0 * other / n:.4f}%), neither {neither} ({100.0 * neither / n:.4f}%)")
        run(bpy.ops.mfb.expr_texture_restore)
        for o_ in (red, blue):
            bpy.data.meshes.remove(o_.data)

    # --- an unsaved .blend: the image is packed, and kept by a fake user (Restore leaves it without another)
    packed = bpy.data.images.new("MFB packed check", 8, 8, float_buffer=True)   # as the transfer makes it
    packed.pixels.foreach_set(np.full(8 * 8 * 4, 0.5, np.float32))
    TT._save(packed, blend="")
    check("in an unsaved .blend, the new image is packed and has a fake user, so saving keeps it after Restore",
          packed.packed_file is not None and packed.use_fake_user and packed.users >= 1)
except Exception:
    traceback.print_exc()
    results.append(False)

print(f"\n{sum(results)}/{len(results)} checks passed")
sys.exit(0 if all(results) else 1)
