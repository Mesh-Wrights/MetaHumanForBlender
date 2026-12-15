"""Face board: one knob bone per GUI control, moved within its range to drive RigLogic.

The board is Epic's MetaHuman face board: its drawing, knob shapes, slider angles and positions,
bundled as data (data/faceboard.npz, made by _internal/tools/make_faceboard_data.py). Each knob is a
bone of the board armature at Epic's knob position; the bone's X and Y axes follow the slider's
axes, so a knob slides the way its slider is drawn. A Limit Location constraint keeps it in range.
Sliders differ in length, so each GUI control has its own unit (Blender distance per control unit).
GUI controls the board doesn't have get a plain knob in a column to its right.
"""
from __future__ import annotations

from collections import OrderedDict
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

from . import meshio as MIO
from .ctx import set_mode

PROP_BOARD = "mfb_faceboard"
PROP_GUI_MAP = "mfb_gui_map"     # list of [bone index, axis] per GUI control
PROP_UNIT = "mfb_board_unit"     # a typical knob's Blender distance per control unit (see PROP_GUI_UNITS)
PROP_GUI_UNITS = "mfb_gui_units" # Blender distance per control unit, per GUI control
PROP_SWITCHES = "mfb_switches"   # the board's switch knobs (not GUI controls): their bone names
PROP_SWITCH_UNIT = "mfb_switch_unit"   # a switch knob's Blender distance from off (0) to on (1)
# Epic's switches: knobs of the board that aren't RigLogic controls. The rig drives the board's and
# the eye aim's Follow Head from the first two (rig._follow_head), and Eyes Look at Aim from the
# third (rig._eye_aim_gui)
SWITCHES = ("CTRL_faceGUIfollowHead", "CTRL_eyesAimFollowHead", "CTRL_lookAtSwitch")
# a hidden bone every knob and the drawing hang from: the board follows the head through it, so its
# own switch knob can drive that without a loop (the board object's transform comes before its pose)
ROOT = "MFB_board_root"
# the eye aim, as bones of the board so they are picked in Pose Mode with the knobs: Epic's red frame
# (both eyes' target), a yellow ring per eye, and the convergence switch under the frame
AIM = "CTRL_C_eyesAim"
AIM_EYES = {"L": "CTRL_L_eyeAim", "R": "CTRL_R_eyeAim"}
AIM_OFFSET = {"L": "MFB_L_eyeAim_offset", "R": "MFB_R_eyeAim_offset"}     # hidden: convergence moves these
CONVERGENCE = "CTRL_convergenceSwitch"
SCALE = 0.01                     # Blender metres per board centimetre: the board at its own size
DATA = Path(__file__).resolve().parents[1] / "data" / "faceboard.npz"

def _split(gui_name: str) -> tuple[str, int]:
    """'CTRL_L_brow_down.ty' -> ('CTRL_L_brow_down', 1); tx -> 0, ty -> 1."""
    obj, _, attr = gui_name.rpartition(".")
    if not obj:
        return gui_name, 1
    return obj, 0 if attr.lower().endswith("x") else 1


def _circle_widget(name: str, radius: float = 1.0) -> bpy.types.Object:
    existing = bpy.data.objects.get(name)
    if existing:
        return existing
    angles = np.linspace(0, 2 * np.pi, 17)[:-1]
    verts = [(radius * np.cos(a), radius * np.sin(a), 0.0) for a in angles]
    edges = [(i, (i + 1) % len(verts)) for i in range(len(verts))]
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, edges, [])
    return bpy.data.objects.new(name, me)


def _knob_mesh(name: str, parts, to_bone) -> bpy.types.Object:
    """One mesh from a knob's Maya meshes, in the bone's rest space (a custom shape)."""
    verts, faces, edges = [], [], []
    for md in parts:
        base = len(verts)
        verts.extend(tuple(to_bone(v)) for v in md.verts)
        faces.extend([base + i for i in f] for f in md.faces if len(f) >= 3)
        if not md.faces:
            edges.extend((base + a, base + b) for a, b in md.edges)
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, edges, faces)
    return bpy.data.objects.new(name, me)


# Epic's frames drawn without their outer line: the TWEAKERS head's frame (its small tab stays)
NO_OUTLINE = {"FRM_faceAndEyesAimFollowHeadGUI"}
LINE_WIDTH = 0.03               # cm, as Epic's frame lines
# a small frame round the face GUI / eye aim follow head switches instead, with the grey tab inside it
# resting on its bottom line, as on the main board: (parts, margin left, bottom, right, top in cm)
BOXED = [({"TEXT_faceGUIfollowHead", "TEXT_eyesAimFollowHead", "FRM_faceGUIfollowHead", "FRM_eyesAimFollowHead",
           "CTRL_faceAndEyesAimFollowHeadGUI"}, (0.35, LINE_WIDTH, 0.35, 0.35))]


def _long_strip(points: np.ndarray, length: float = 3.0) -> bool:
    """A face of a frame's outline: a thin strip longer than `length` cm."""
    ext = points.max(axis=0)[:2] - points.min(axis=0)[:2]
    return ext.max() > length and ext.min() < 0.1


def _material(name: str, colour) -> bpy.types.Material:
    """A flat colour in every viewport mode: Solid's Material colour reads diffuse_color, its Texture
    colour reads the active image (a one-pixel image here), and Material Preview the node tree."""
    mat = bpy.data.materials.get(name)
    if mat is not None:
        return mat
    mat = bpy.data.materials.new(name)
    mat.diffuse_color = colour
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    bsdf = next((n for n in nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf is not None:
        bsdf.inputs["Base Color"].default_value = colour
        bsdf.inputs["Roughness"].default_value = 1.0
    img = bpy.data.images.new(f"{name}_colour", 1, 1)
    img.pixels.foreach_set([c ** (1 / 2.2) for c in colour[:3]] + [1.0])     # an sRGB image
    img.pack()
    tex = nodes.new("ShaderNodeTexImage")
    tex.image = img
    nodes.active = tex
    return mat


def build_faceboard(name: str, gui_names: list[str], gui_min: np.ndarray, gui_max: np.ndarray,
                    collection: bpy.types.Collection, origin: Vector, size: float = 1.0) -> bpy.types.Object:
    """The face board: its drawing, and a bone per knob at the knob's place on the board.

    The board stands in the XZ plane facing -Y like the character, top left corner at `origin`. It is built in
    metres (SCALE) and its object scaled by `size`, the scene units per metre (100 for a character assembled in
    centimetres): knob positions, limits and units stay the same in the board's own space.
    """
    from ..core.maya_board import load_board
    epic = load_board(DATA)
    s = SCALE
    # the board's top left corner (its origin) as drawn: without the outlines left out (NO_OUTLINE)
    kept = [m.verts if m.name not in NO_OUTLINE else
            m.verts[[i for f in m.faces if not _long_strip(m.verts[f]) for i in f]] for m in epic.drawing]
    pts = np.concatenate([k for k in kept if len(k)] or [np.zeros((1, 3))])
    x0, y1, z0 = pts[:, 0].min(), pts[:, 1].max(), pts[:, 2].min()

    def to_board(p) -> Vector:          # Maya (x right, y up, z toward the viewer) -> board space
        return Vector(((p[0] - x0) * s, -(p[2] - z0) * s, (p[1] - y1) * s))

    def direction(d) -> Vector:
        return Vector((d[0] * s, -d[2] * s, d[1] * s))

    controls: "OrderedDict[str, dict]" = OrderedDict()
    for i, g in enumerate(gui_names):
        obj, axis = _split(g)
        controls.setdefault(obj, {"axes": {}})["axes"][axis] = (i, float(gui_min[i]), float(gui_max[i]))
    switches = [n for n in SWITCHES if n in epic.controls and n not in controls]
    for n in switches:                  # slide along their Y axis from 0 (off) to 1 (on), as in Epic's file
        controls[n] = {"axes": {1: (-1, 0.0, 1.0)}}

    arm_data = bpy.data.armatures.new(name)
    arm_data.display_type = "WIRE"
    arm_data.show_bone_colors = True
    board = bpy.data.objects.new(name, arm_data)
    board.location = origin
    board.scale = (size, size, size)
    collection.objects.link(board)
    board.show_in_front = True

    # each knob: its rest position, and its slider's axes (the knob's parent in Maya) as bone X and Y
    width = (pts[:, 0].max() - x0) * s
    spare = 0
    frames = {}
    for obj in controls:
        c = epic.controls.get(obj)
        if c is not None:
            xa, ya = direction(c.frame[:3, 0]), direction(c.frame[:3, 1])
            head = to_board(c.rest[:3, 3])
        else:
            xa, ya = Vector((0.006, 0.0, 0.0)), Vector((0.0, 0.0, 0.006))
            head = Vector((width + 0.03, 0.0, -0.02 - 0.03 * spare))
            spare += 1
        frames[obj] = (head, xa, ya, c)

    vl = bpy.context.view_layer
    prev = vl.objects.active
    vl.objects.active = board
    set_mode(board, "EDIT")
    order = []
    try:
        for obj, (head, xa, ya, _) in frames.items():
            yn = ya.normalized()
            xn = (xa - xa.dot(yn) * yn).normalized()
            eb = arm_data.edit_bones.new(obj)
            eb.head = head
            eb.tail = head + yn * 0.01
            eb.align_roll(xn.cross(yn))               # bone Z = X x Y, so bone X follows the slider's X
            order.append(obj)
        root = arm_data.edit_bones.new(ROOT)
        root.head, root.tail = Vector((0.0, 0.0, 0.0)), Vector((0.0, 0.0, 0.02))
        for obj in order:
            arm_data.edit_bones[obj].parent = root
    finally:
        set_mode(board, "OBJECT")
        vl.objects.active = prev

    widget = _circle_widget("WGT_mfb_knob", 0.45)
    gui_map = [[-1, 1] for _ in gui_names]
    gui_units = [0.006] * len(gui_names)
    index = {pb.name: i for i, pb in enumerate(board.pose.bones)}     # Blender puts the root bone first
    for obj in order:
        head, xa, ya, c = frames[obj]
        pb = board.pose.bones[obj]
        if c is not None and c.shape:
            inv = arm_data.bones[obj].matrix_local.inverted()
            pb.custom_shape = _knob_mesh(f"WGT_{name}_{obj}", c.shape, lambda v: inv @ to_board(v))
            pb.use_custom_shape_bone_size = False
        else:
            pb.custom_shape = widget
            pb.custom_shape_scale_xyz = (0.6, 0.6, 0.6)        # the plain knob, at bone length 0.01
        pb.color.palette = "THEME09"
        pb.bone.color.palette = "THEME09"
        pb.lock_location = (0 not in controls[obj]["axes"], 1 not in controls[obj]["axes"], True)
        pb.lock_rotation = (True, True, True); pb.lock_rotation_w = True
        pb.lock_scale = (True, True, True)
        lim = pb.constraints.new("LIMIT_LOCATION")
        lim.owner_space = "LOCAL"
        lim.use_transform_limit = True
        lo = [0.0, 0.0]; hi = [0.0, 0.0]
        units = (xa.length, ya.length)
        for axis, (gi, gmin, gmax) in controls[obj]["axes"].items():
            if gi >= 0:
                gui_map[gi] = [index[obj], axis]
                gui_units[gi] = units[axis]
            lo[axis], hi[axis] = gmin * units[axis], gmax * units[axis]
        lim.use_min_x = lim.use_max_x = lim.use_min_y = lim.use_max_y = lim.use_min_z = lim.use_max_z = True
        lim.min_x, lim.max_x = lo[0], hi[0]
        lim.min_y, lim.max_y = lo[1], hi[1]
        lim.min_z = lim.max_z = 0.0

    # the drawing: frames, outlines and labels as one mesh, Epic's yellow labels in yellow; knobs of
    # controls this rig doesn't have are drawn greyed, as they don't move anything here
    verts, faces, edges, mat_index = [], [], [], []
    # unused knobs (Epic's switches) are drawn where the file stores them
    unused = [(md, c.stored) for cname, c in epic.controls.items() if cname not in controls for md in c.shape]
    for md, kind, m in [(m, 0, None) for m in epic.drawing] + [(m, 2, st) for m, st in unused]:
        base = len(verts)
        pts3 = md.verts if m is None else (m @ np.c_[md.verts, np.ones(len(md.verts))].T).T[:, :3]
        verts.extend(tuple(to_board(v)) for v in pts3)
        k = 1 if (kind == 0 and md.colour == 17) else kind
        for f in md.faces:
            if md.name in NO_OUTLINE and _long_strip(md.verts[f]):
                continue
            if len(f) >= 3:
                faces.append([base + i for i in f])
                mat_index.append(k)
        if not md.faces:
            edges.extend((base + a, base + b) for a, b in md.edges)
    # a frame of our own round the parts listed in BOXED (Epic's line width, with margins)
    for parts, (ml, mb, mr, mt) in BOXED:
        found = [m.verts for m in epic.drawing if m.name in parts]
        if not found:
            continue
        p = np.concatenate(found)
        (bx0, by0, z), (bx1, by1) = p.min(axis=0), p.max(axis=0)[:2]
        bx0, by0, bx1, by1 = bx0 - ml, by0 - mb, bx1 + mr, by1 + mt
        w = LINE_WIDTH
        for x0_, y0_, x1_, y1_ in ((bx0, by0, bx1, by0 + w), (bx0, by1 - w, bx1, by1),
                                   (bx0, by0, bx0 + w, by1), (bx1 - w, by0, bx1, by1)):
            base = len(verts)
            verts.extend(tuple(to_board((x, y, z))) for x, y in ((x0_, y0_), (x1_, y0_), (x1_, y1_), (x0_, y1_)))
            faces.append([base, base + 1, base + 2, base + 3])
            mat_index.append(0)
    me = bpy.data.meshes.new(f"{name}_drawing")
    me.from_pydata(verts, edges, faces)
    me.materials.append(_material("MFB_board_lines", (0.02, 0.02, 0.02, 1.0)))
    me.materials.append(_material("MFB_board_yellow", (0.9, 0.7, 0.05, 1.0)))
    me.materials.append(_material("MFB_board_unused", (0.3, 0.3, 0.3, 1.0)))
    if mat_index:
        MIO.write(me.polygons, "material_index", mat_index, np.int32)
    me.update()
    drawing = bpy.data.objects.new(f"{name}_drawing", me)
    drawing.parent = board
    drawing.parent_type = "BONE"
    drawing.parent_bone = ROOT
    rb = arm_data.bones[ROOT]                  # a bone child sits at the bone's tail: undo that at rest
    drawing.matrix_parent_inverse = (rb.matrix_local @ Matrix.Translation((0.0, rb.length, 0.0))).inverted()
    drawing.hide_select = True
    drawing.show_wire = True               # crisp black outlines: Epic's lines are thin strips
    collection.objects.link(drawing)

    rpb = board.pose.bones[ROOT]
    rb.hide = True
    if hasattr(rpb, "hide"):                   # Blender 5 hides pose bones on their own
        rpb.hide = True
    rpb.lock_location = rpb.lock_rotation = rpb.lock_scale = (True, True, True)
    rpb.lock_rotation_w = True
    board[PROP_GUI_MAP] = [v for pair in gui_map for v in pair]
    board[PROP_GUI_UNITS] = gui_units
    board[PROP_SWITCHES] = switches
    if switches:
        board[PROP_SWITCH_UNIT] = frames[switches[0]][2].length
    # the most common knob unit (the jaw's, the mouth corners', the brows'), for scripts moving a knob by one
    values, counts = np.unique(np.round(gui_units, 6), return_counts=True)
    board[PROP_UNIT] = float(values[np.argmax(counts)])
    return board


def _units(board: bpy.types.Object, count: int) -> np.ndarray:
    if PROP_GUI_UNITS in board:
        return np.asarray(board[PROP_GUI_UNITS], np.float32)
    return np.full(count, float(board[PROP_UNIT]), np.float32)


def read_gui(board: bpy.types.Object) -> np.ndarray:
    flat = np.asarray(board[PROP_GUI_MAP], dtype=np.int64).reshape(-1, 2)
    unit = _units(board, len(flat))
    locs = np.zeros(len(board.pose.bones) * 3, np.float32)
    board.pose.bones.foreach_get("location", locs)
    locs = locs.reshape(-1, 3)
    gui = np.zeros(len(flat), np.float32)
    ok = flat[:, 0] >= 0
    gui[ok] = locs[flat[ok, 0], flat[ok, 1]] / unit[ok]
    return gui


def write_gui(board: bpy.types.Object, gui: np.ndarray) -> None:
    flat = np.asarray(board[PROP_GUI_MAP], dtype=np.int64).reshape(-1, 2)
    unit = _units(board, len(flat))
    locs = np.zeros(len(board.pose.bones) * 3, np.float32)
    board.pose.bones.foreach_get("location", locs)
    locs = locs.reshape(-1, 3)
    ok = flat[:, 0] >= 0
    locs[flat[ok, 0], flat[ok, 1]] = np.asarray(gui, np.float32)[ok] * unit[ok]
    board.pose.bones.foreach_set("location", locs.ravel())


# --------------------------------------------------------------------------- eye aim


def _ribbon(name: str, outline, inset: float) -> bpy.types.Object:
    """A flat band along a closed outline (points in the XY plane, counter-clockwise), `inset` wide."""
    n = len(outline)
    pts = [Vector((x, y, 0.0)) for x, y in outline]
    inner = []
    for i, p in enumerate(pts):
        a, b = (p - pts[i - 1]).normalized(), (pts[(i + 1) % n] - p).normalized()
        na, nb = Vector((-a.y, a.x, 0.0)), Vector((-b.y, b.x, 0.0))     # inward normals
        m = (na + nb).normalized()
        inner.append(p + m * (inset / max(m.dot(na), 0.2)))
    me = bpy.data.meshes.new(name)
    me.from_pydata(pts + inner, [], [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)])
    return bpy.data.objects.new(name, me)


def _rounded_rect(w: float, h: float, r: float, steps: int = 6):
    out = []
    for cx, cy, a0 in ((w / 2 - r, h / 2 - r, 0), (-w / 2 + r, h / 2 - r, 90),
                       (-w / 2 + r, -h / 2 + r, 180), (w / 2 - r, -h / 2 + r, 270)):
        for k in range(steps + 1):
            t = np.radians(a0 + 90 * k / steps)
            out.append((cx + r * np.cos(t), cy + r * np.sin(t)))
    return out


def _circle(r: float, steps: int = 48):
    return [(r * np.cos(2 * np.pi * k / steps), r * np.sin(2 * np.pi * k / steps)) for k in range(steps)]


def has_eye_aim(board) -> bool:
    return board is not None and AIM in board.pose.bones


def build_eye_aim(board: bpy.types.Object, centre: Vector, left: Vector, right: Vector,
                  collection: bpy.types.Collection) -> dict:
    """Add the eye aim to the board: bones facing the viewer at `centre` (world), a ring bone in front
    of each eye (`left`, `right`: the eyes, world), and the convergence switch with its drawing under
    the frame. Returns the drawing object and, per side, the ring's offset from the centre (bone X)."""
    from ..core.maya_board import load_board
    epic = load_board(DATA)
    to_board = board.matrix_world.inverted()
    c = to_board @ centre
    d = max((to_board @ left - to_board @ right).length, 0.01)     # the distance between the eyes sets the size
    offsets = {"L": (to_board @ left).x - c.x, "R": (to_board @ right).x - c.x}
    # Epic's convergence switch, scaled to the frame and hung under it
    conv = epic.convergence.get(CONVERGENCE)
    parts = epic.convergence_drawing
    box = next((m.verts for m in parts if m.name == "FRM_convergenceGUI"), None)
    if conv is None or box is None:
        conv, parts = None, []
    else:
        allp = np.concatenate([m.verts for m in parts])
        cx, top = (box[:, 0].min() + box[:, 0].max()) / 2, allp[:, 1].max()
        k = 1.15 * d / (box[:, 0].max() - box[:, 0].min())

        def on_aim(p) -> Vector:                         # Maya (x right, y up) -> board space, under the frame
            return c + Vector(((p[0] - cx) * k, -0.001, (p[1] - top) * k - 0.65 * d))

    # the gui map holds pose bone indices: keep it by name while bones are added
    flat = list(board[PROP_GUI_MAP])
    names = [pb.name for pb in board.pose.bones]
    arm_data = board.data
    vl = bpy.context.view_layer
    prev = vl.objects.active
    vl.objects.active = board
    set_mode(board, "EDIT")
    up, toward_viewer = Vector((0.0, 0.0, 1.0)), Vector((0.0, -1.0, 0.0))

    def bone(name, head, parent=None, y=up, z=toward_viewer):
        eb = arm_data.edit_bones.new(name)
        eb.head, eb.tail = head, head + y.normalized() * 0.01
        eb.align_roll(z)                                 # bone X: world X; bone Y: up the frame
        eb.parent = parent
        eb.use_deform = False
        return eb
    try:
        centre_bone = bone(AIM, c)
        for side, dx in offsets.items():
            off = bone(AIM_OFFSET[side], c + Vector((dx, 0.0, 0.0)), centre_bone)
            bone(AIM_EYES[side], off.head.copy(), off)
        conv_frame = None
        if conv is not None:
            head = on_aim(conv.rest[:3, 3])
            ya = Vector((conv.frame[0, 1] * k, 0.0, conv.frame[1, 1] * k))
            xa = Vector((conv.frame[0, 0] * k, 0.0, conv.frame[1, 0] * k))
            yn = ya.normalized()
            xn = (xa - xa.dot(yn) * yn).normalized()
            bone(CONVERGENCE, head, centre_bone, y=yn, z=xn.cross(yn))
            conv_frame = ya.length
    finally:
        set_mode(board, "OBJECT")
        vl.objects.active = prev
    index = {pb.name: i for i, pb in enumerate(board.pose.bones)}
    for i in range(0, len(flat), 2):
        if flat[i] >= 0:
            flat[i] = index[names[flat[i]]]
    board[PROP_GUI_MAP] = flat

    pbs = board.pose.bones
    fw, fh, band, radius = 2.3 * d, 1.05 * d, 0.05 * d, 0.38 * d    # frame width, height, line; ring radius
    frame = _ribbon(f"WGT_{board.name}_eyesAim", _rounded_rect(fw, fh, 0.12 * d), band)
    ring = _ribbon(f"WGT_{board.name}_eyeAim", _circle(radius), 0.025 * d)
    for name, shape in ((AIM, frame), *((AIM_EYES[s], ring) for s in "LR")):
        pb = pbs[name]
        pb.custom_shape = shape
        pb.use_custom_shape_bone_size = False
        pb.lock_rotation = (True, True, True); pb.lock_rotation_w = True
        pb.lock_scale = (True, True, True)
        pb.lock_location = (False, False, name != AIM)  # the rings stay in the frame's plane
    pb = pbs[AIM]
    for col in (pb.color, pb.bone.color):
        col.palette = "CUSTOM"
        col.custom.normal = (0.8, 0.1, 0.08)
        col.custom.select = (1.0, 0.45, 0.35)
        col.custom.active = (1.0, 0.65, 0.55)
    for s_ in "LR":
        for pb in (pbs[AIM_EYES[s_]],):
            pb.color.palette = pb.bone.color.palette = "THEME09"
            # the whole ring stays inside the red frame: limits in the frame bone's space, so they hold
            # wherever the frame is and wherever convergence has put the ring
            lim = pb.constraints.new("LIMIT_LOCATION")
            lim.name = "mfb_inside_frame"
            lim.owner_space = "CUSTOM"
            lim.space_object, lim.space_subtarget = board, AIM
            lim.use_transform_limit = True
            lim.use_min_x = lim.use_max_x = lim.use_min_y = lim.use_max_y = True
            lim.max_x = fw / 2 - band - radius
            lim.min_x = -lim.max_x
            lim.max_y = fh / 2 - band - radius
            lim.min_y = -lim.max_y
        off = pbs[AIM_OFFSET[s_]]
        off.bone.hide = True
        if hasattr(off, "hide"):
            off.hide = True
        off.lock_location = off.lock_rotation = off.lock_scale = (True, True, True)
        off.lock_rotation_w = True
    drawing = None
    if conv is not None:
        pb = pbs[CONVERGENCE]
        inv = arm_data.bones[CONVERGENCE].matrix_local.inverted()
        pb.custom_shape = _knob_mesh(f"WGT_{board.name}_{CONVERGENCE}", conv.shape, lambda v: inv @ on_aim(v))
        pb.use_custom_shape_bone_size = False
        pb.color.palette = pb.bone.color.palette = "THEME09"
        pb.lock_location = (True, False, True)
        pb.lock_rotation = (True, True, True); pb.lock_rotation_w = True
        pb.lock_scale = (True, True, True)
        lim = pb.constraints.new("LIMIT_LOCATION")
        lim.owner_space = "LOCAL"
        lim.use_transform_limit = True
        lim.use_min_x = lim.use_max_x = lim.use_min_y = lim.use_max_y = lim.use_min_z = lim.use_max_z = True
        lim.max_y = conv_frame
        pb[PROP_SWITCH_UNIT] = conv_frame
        board[PROP_SWITCHES] = list(board.get(PROP_SWITCHES, [])) + [CONVERGENCE]
        # its frame and label, hung from the frame bone
        verts, faces, mats = [], [], []
        for md in parts:
            base = len(verts)
            verts.extend(tuple(on_aim(v)) for v in md.verts)
            for f in md.faces:
                if len(f) >= 3:
                    faces.append([base + i for i in f])
                    mats.append(1 if md.colour == 17 else 0)
        me = bpy.data.meshes.new(f"{board.name}_convergence")
        me.from_pydata(verts, [], faces)
        me.materials.append(_material("MFB_board_lines", (0.02, 0.02, 0.02, 1.0)))
        me.materials.append(_material("MFB_board_yellow", (0.9, 0.7, 0.05, 1.0)))
        MIO.write(me.polygons, "material_index", mats, np.int32)
        me.update()
        drawing = bpy.data.objects.new(f"{board.name}_convergence", me)
        drawing.parent = board
        drawing.parent_type = "BONE"
        drawing.parent_bone = AIM
        ab = arm_data.bones[AIM]
        drawing.matrix_parent_inverse = (ab.matrix_local @ Matrix.Translation((0.0, ab.length, 0.0))).inverted()
        drawing.hide_select = True
        drawing.hide_render = True
        drawing.show_in_front = True
        collection.objects.link(drawing)
    return {"drawing": drawing, "offsets": offsets}
