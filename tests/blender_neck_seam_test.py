"""Headless test: a head neutral edit leaves what the head shares with the body where the body has it.

blender -b --factory-startup --python tests/blender_neck_seam_test.py -- <head.dna> <body.dna> <out_dir>

A MetaHuman head DNA has 27 of the body's joints (spine_04 to head, clavicles, upper arms and their correctives),
and its meshes meet the body's at the neck seam, vertex on vertex. Each character below gets the same edit, every
head vertex 1 cm up and 3 % wider, then Apply Neutral:
- A (one skeleton, Neck on Keep Seam): every head LOD's seam vertices stay on the body's, in the DNA and in
  Blender; the edit is whole away from the seam; the shared joints don't move, the face's do. A failure before the
  working copy is written gives the head, DNA and bones back.
- B (Neck on Free): the seam moves with the edit and a warning says so; the shared joints still don't move, nor with
  Run Joints Matching, which gives the bones and the DNA back when it fails. Apply Neutral again on Keep
  Seam, nothing sculpted, puts the seam back.
- N: with nothing sculpted on the files as assembled, Apply Neutral only closes the gap they have at the neck, if any,
  and says so; it also gives the head's seam the body's normals again where an edit turned them (1.0.9 did), on Keep
  Seam and on Body Follows. What a lower LOD has in Blender only stays. Once more changes nothing.
- C (head alone): its joints not named FACIAL_ don't move; a warning says the neck edge moved with no body to hold it.
- D (split skeletons): as A, with the body DNA found through the head bones that follow the body's.
- E (bodies assembled without their body rig, one skeleton and split): the seam is still kept.
- F: a seam that can't be found refuses Apply Neutral on Keep Seam, and applies with a warning on Free.
- I (Body Follows, one skeleton and split): the head keeps the whole edit, and the body's neck edge goes to the
  head's at every LOD, in both working copies and in Blender, the body away from it unchanged. If either file can't
  be written or put in place, both DNAs, both files and the meshes are given back; a new file that can't be deleted
  afterwards changes nothing. A gap left by an earlier edit closes by applying again (J), a large one without folding
  a mesh over (M). A body LOD no head LOD meets follows too, or is named (O). What can't follow refuses (K): no body,
  no working DNA of it, Update Lower LODs off, a head or body mesh with its vertices reordered, a body mesh in Edit
  Mode, or a baked body. Ctrl+Z gives back the body mesh in Blender and both DNAs (P).
- The settings file keeps the Neck choice, and one from 1.0.9 (Keep Neck Seam on or off) sets it, as a .blend does
  unless Neck was chosen since.
Where the source files give the head and the body one normal at a seam vertex, they still share one after the edit.
The seam the checks expect is worked out here on its own: each head LOD's open boundary (edges of one face), paired
vertex by vertex with the body LOD's boundary loop of the same size. Seam and joints are read back from the working
copy written to disk.

Apply Neutral never moves a joint the head shares with the body, even where the two files don't put it at the same
place: the checks are that those joints don't move. A head and body exported together by MetaHuman Creator line up;
the archetype's SKM_Face.dna and SKM_Body.dna (UE 5.7 to 5.9) don't (17 of the 27 shared joints off by up to
3.54 cm). An [INFO] line says when the files don't line up.
"""
import copy
import json
import sys
import traceback
from pathlib import Path
from types import SimpleNamespace

import bpy
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "addon"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _testutil import reset_scene  # noqa: E402
import mfb  # noqa: E402
from mfb.blender import expression_ui as XU, pose_ui  # noqa: E402
from mfb.blender.assemble import AssembleOptions, assemble  # noqa: E402
from mfb.core import expression as X  # noqa: E402
from mfb.core.skeleton import local_matrices, world_matrices  # noqa: E402
from mfb.core.space import Space  # noqa: E402
from mfb.dna.reader import read_dna  # noqa: E402

head_path, body_path, out = sys.argv[sys.argv.index("--") + 1:][:3]
Path(out).mkdir(parents=True, exist_ok=True)
out = Path(__import__("tempfile").mkdtemp(dir=out, prefix="run_"))
reset_scene()
bpy.ops.wm.save_as_mainfile(filepath=str(out / "neck_seam_test.blend"))
mfb.register()
ctx = bpy.context
st = ctx.scene.mfb_expr
results = []
timed = bpy.app.timers.is_registered(XU._on_load)       # for the file open now
TOL_CM = 1e-4


def check(label, cond, detail=""):
    results.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{' - ' + detail if detail else ''}")


def run(op, **kw):
    try:
        done = op(**kw)
    except RuntimeError as exc:
        return str(exc)
    return None if done == {"FINISHED"} else f"returned {done}"


def failing(execute, module, name, first=lambda *_a: None):
    """What an operator's `execute` raises (its text, or None) when `module.name` does `first` then fails. Not through
    bpy.ops, which would print a traceback."""
    real = getattr(module, name)

    def fail(*args):
        first(*args)
        raise OSError("on purpose")
    setattr(module, name, fail)
    try:
        execute(Op(), ctx)
    except OSError as exc:
        return str(exc)
    finally:
        setattr(module, name, real)


def joint_world(dna):
    """{joint name: world rest position, in metres, Blender axes}"""
    d = dna.definition
    w = world_matrices(local_matrices(d.neutral_translations, d.neutral_rotations,
                                      degrees=dna.descriptor.rotation_unit == "degrees"), d.joint_parents)
    return dict(zip(d.joint_names, Space.for_dna(dna).points(w[:, :3, 3])))


def bone_heads(arm):
    return {b.name: np.array(b.head_local) for b in arm.data.bones}


def edit_head(arm, up_cm=1.0, wider=1.03):
    """Every point of the head's Basis 1 cm up and 3 % wider (about the head's centre), or as given."""
    head = XU._head_mesh(arm)
    co = XU._basis_coords(head).astype(np.float64)
    c = co.mean(0)
    up = up_cm * (0.01 if arm.get("mfb_metres", True) else 1.0)
    new = co.copy()
    new[:, :2] = c[:2] + (co[:, :2] - c[:2]) * wider
    new[:, 2] += up
    XU._set_basis(head, new)
    return co, new


def open_boundary(mesh):
    """Position indexes on the edges only one face of `mesh` (a DNA mesh) uses."""
    count = {}
    for f in mesh.faces:
        p = [int(mesh.layout_positions[i]) for i in f]
        for u, v in zip(p, p[1:] + p[:1]):
            if u != v:
                e = (min(u, v), max(u, v))
                count[e] = count.get(e, 0) + 1
    return sorted({v for e, n in count.items() if n == 1 for v in e})


def expected_seam(src_head, src_body):
    """{head mesh name: (body mesh index, head vertices, their body vertices)}: each head LOD's whole open boundary,
    paired with the body LOD whose open boundary has as many vertices, nearest vertex to nearest vertex."""
    hs, bs = Space.for_dna(src_head), Space.for_dna(src_body)
    rims = {b: open_boundary(m) for b, m in enumerate(src_body.meshes)
            if src_body.definition.mesh_names[b].startswith("body_lod")}
    res = {}
    for k, n in enumerate(src_head.definition.mesh_names):
        if not n.startswith("head_lod"):
            continue
        h = open_boundary(src_head.meshes[k])
        b = next(b for b, r in rims.items() if len(r) == len(h))
        hp, bp = hs.points(src_head.meshes[k].positions[h]), bs.points(src_body.meshes[b].positions[rims[b]])
        near = np.linalg.norm(hp[:, None] - bp[None], axis=2).argmin(1)
        res[n] = (b, np.array(h), np.array(rims[b])[near])
    return res


def saved(arm):
    """The head DNA of `arm` as written to disk."""
    return read_dna(arm["mfb_head_dna"], blend_shapes=False)


class Op:
    """Stands in for an operator, to read what Apply Neutral reports."""
    def __init__(self):
        self.reports = []

    def report(self, kind, text):
        self.reports.append((set(kind), text))


def seam_off_cm(arm, seam, head=None):
    """{head mesh name: largest distance (cm) from a seam vertex of the head DNA (`head`, else the working copy on
    disk) to its body vertex in the body's DNA}"""
    head = head or saved(arm)
    body = XU._body_dna(arm)
    hs, bs = Space.for_dna(head), Space.for_dna(body)
    return {n: float(np.linalg.norm(hs.points(head.meshes[head.definition.mesh_names.index(n)].positions[h])
                                    - bs.points(body.meshes[b].positions[v]), axis=1).max()) * 100
            for n, (b, h, v) in seam.items()}


def saved_body(arm):
    """The body DNA of `arm` (or of the body armature it follows) as written to disk."""
    return read_dna(XU._body_owner(arm)["mfb_body_dna"], blend_shapes=False)


def seam_normals(mesh, verts):
    """The normal a DNA mesh gives each vertex (the first it lists for it)."""
    first = {}
    for p, n in zip(mesh.layout_positions.tolist(), mesh.layout_normals.tolist()):
        first.setdefault(p, n)
    return mesh.normals[[first[int(v)] for v in verts]].astype(np.float64)


def degrees(a, b):
    a, b = (v / np.linalg.norm(v, axis=1, keepdims=True) for v in (a, b))
    return np.degrees(2 * np.arcsin(np.clip(np.linalg.norm(a - b, axis=1) / 2, 0, 1)))


def normals_apart(head, body, seam, shared):
    """The largest angle between the head's and the body's normal at the seam vertices where `shared` (the files
    assembled have one normal there), and how many those are."""
    hs, bs = Space.for_dna(head), Space.for_dna(body)
    worst, count = 0.0, 0
    for n, (b, h, v) in seam.items():
        d = degrees(hs.directions(seam_normals(head.meshes[head.definition.mesh_names.index(n)], h)),
                    bs.directions(seam_normals(body.meshes[b], v)))[shared[n]]
        worst, count = max(worst, d.max() if len(d) else 0.0), count + len(d)
    return worst, count


def face_normals(mesh, positions):
    """Unit normal of each face of a DNA mesh at `positions`."""
    out = []
    for f in mesh.faces:
        p = positions[mesh.layout_positions[f]].astype(np.float64)
        n = np.cross(p, np.roll(p, -1, axis=0)).sum(0)
        out.append(n / max(np.linalg.norm(n), 1e-30))
    return np.array(out)


def folded(old_mesh, new_mesh):
    """How many faces of a DNA mesh an edit turned over."""
    return int(((face_normals(old_mesh, old_mesh.positions) * face_normals(new_mesh, new_mesh.positions)).sum(1)
                < 0).sum())


def world_points(obj):
    co = XU._basis_coords(obj).astype(np.float64)
    m = np.array(obj.matrix_world)
    return co @ m[:3, :3].T + m[:3, 3]


try:
    src_head = read_dna(head_path, blend_shapes=False)
    src_body = read_dna(body_path, blend_shapes=False)
    shared = set(src_head.definition.joint_names) & set(src_body.definition.joint_names)
    seam = expected_seam(src_head, src_body)
    sizes = {n: len(h) for n, (_, h, _) in seam.items()}
    check("the source files: every head LOD has an open neck boundary, with a body LOD's as large",
          len(seam) == sum(n.startswith("head_lod") for n in src_head.definition.mesh_names)
          and all(sizes.values()), str(sizes))
    one = {n: degrees(Space.for_dna(src_head).directions(
               seam_normals(src_head.meshes[src_head.definition.mesh_names.index(n)], h)),
               Space.for_dna(src_body).directions(seam_normals(src_body.meshes[b], v))) <= 1.0
           for n, (b, h, v) in seam.items()}
    if not all(o.all() for o in one.values()):      # the archetype's files; those vertices' normals aren't joined
        print(f"[INFO] the source files give head and body their own normals at "
              f"{sum(int((~o).sum()) for o in one.values())} of the {sum(sizes.values())} seam vertices")
    hj, bj = joint_world(src_head), joint_world(src_body)
    check("the source files: head and body share joints", len(shared) > 0, f"{len(shared)} shared")
    off = {n: float(np.linalg.norm(hj[n] - bj[n])) * 100 for n in shared if not np.allclose(hj[n], bj[n], atol=1e-6)}
    if off:                                         # the archetype's files; Apply Neutral leaves them as they are
        worst = max(off, key=off.get)
        print(f"[INFO] the source files don't line up: {len(off)} of the {len(shared)} joints the head shares with "
              f"the body aren't at the body's place (up to {off[worst]:.2f} cm, {worst}); the checks below only "
              f"check that they don't move")

    def character(name, **kw):
        res = assemble(AssembleOptions(head_dna=head_path, body_dna=body_path if kw.pop("body", True) else "",
                                       name=name, materials=False, lods={0, 1}, **kw))
        return res["armatures"]["head"]

    # ------------------------------------------------------------------ A: one skeleton, Neck on Keep Seam
    a = character("A")
    st.armature = a
    bpy.ops.mfb.expr_refresh()
    st.mode = "NEUTRAL"
    st.match_joints = st.transfer_lods = True
    check("Neck is on Keep Seam by default", st.neck == "KEEP", st.neck)
    found, lost = XU._neck_seam(a, XU._dna(a), XU._space(a, XU._dna(a)),
                                [k for k, n in enumerate(XU._dna(a).definition.mesh_names) if n.startswith("head_lod")])
    names_a = XU._dna(a).definition.mesh_names
    check("A: Keep Seam finds the whole neck boundary of every head LOD",
          lost is None and {names_a[k]: len(s.verts) for k, s in found.items()} == sizes
          and all(set(found[names_a.index(n)].verts) == set(h) for n, (_, h, _) in seam.items()),
          str({names_a[k]: len(s.verts) for k, s in found.items()}) + (f" ({lost})" if lost else ""))
    before = seam_off_cm(a, seam, XU._dna(a))
    check("A: the seam is on the body to start with (within 0.05 cm, the lower LODs' own gap)",
          max(before.values()) < 0.05, str({k: round(v, 5) for k, v in before.items()}))
    bones0, joints0 = bone_heads(a), joint_world(XU._dna(a))
    co0, edited = edit_head(a)
    dna0 = XU._dna(a)
    positions0 = dna0.meshes[0].positions.copy()
    real_commit = XU.ex_commit

    def failing_commit(*_a, **_k):
        raise MemoryError("no room")
    XU.ex_commit = failing_commit
    try:
        err = run(bpy.ops.mfb.expr_apply_neutral)
    finally:
        XU.ex_commit = real_commit
    head_a = XU._head_mesh(a)
    check("A: a failure before the working copy is written gives the edited head, the DNA and the bones back",
          err is not None and "no room" in err and np.allclose(XU._basis_coords(head_a), edited, atol=1e-7)
          and np.array_equal(XU._dna(a).meshes[0].positions, positions0)
          and all(np.allclose(bone_heads(a)[n], bones0[n]) for n in bones0), err or "ran")
    err = run(bpy.ops.mfb.expr_apply_neutral)
    check("A: Apply Neutral runs", err is None, err or "")
    after = seam_off_cm(a, seam)
    check("A: every head LOD's whole seam is on the body (the DNA on disk)",
          set(after) == set(seam) and max(after.values()) < TOL_CM, str({k: round(v, 6) for k, v in after.items()}))
    apart, count = normals_apart(saved(a), XU._body_dna(a), seam, one)
    check("A: the head's seam normals are still the body's, where the source files share them", apart < 0.01,
          f"up to {apart:.4f} degrees at {count} vertices")
    body_objs = {o.data.name.split(".")[0]: o for o in a.children if o.type == "MESH" and o.get("mfb_role") == "body"}
    lod_objs = {o.data.name.split(".")[0]: o for o in a.children if o.type == "MESH"
                and o.data.name.startswith("head_lod")}
    gaps = {}
    # head LOD 0 and 1 are cut to fit body LOD 0 (LOD 2 and 3 to body LOD 1, ...: see expected_seam), whatever LOD
    # collection assembly puts them in
    for name, bname in (("head_lod0_mesh", "body_lod0_mesh"), ("head_lod1_mesh", "body_lod0_mesh")):
        hp, bp = world_points(lod_objs[name]), world_points(body_objs[bname])
        _, idx, vert = seam[name]
        gaps[name] = float(np.linalg.norm(hp[idx] - bp[vert], axis=1).max()) * (100 if a.get("mfb_metres", True) else 1)
    check("A: in Blender too, the LOD 0 and LOD 1 heads meet the body",
          set(gaps) == {"head_lod0_mesh", "head_lod1_mesh"} and max(gaps.values()) < TOL_CM, str(gaps))
    basis = XU._basis_coords(head_a).astype(np.float64)
    far = np.linalg.norm(co0 - co0[np.argmin(co0[:, 2])], axis=1).argmax()     # the point farthest from the neck
    check("A: away from the seam the edit is whole", np.allclose(basis[far], edited[far], atol=1e-6))
    joints1 = joint_world(saved(a))
    moved = {n: float(np.linalg.norm(joints1[n] - joints0[n])) * 100 for n in joints0}
    check("A: the joints the body shares don't move (DNA)", max(moved[n] for n in shared) < 1e-6,
          f"max {max(moved[n] for n in shared):.2e} cm")
    check("A: the face's joints do", max(v for n, v in moved.items() if n not in shared) > 0.1,
          f"max {max(v for n, v in moved.items() if n not in shared):.3f} cm")
    bones1 = bone_heads(a)
    check("A: nor do their bones", all(np.allclose(bones1[n], bones0[n], atol=1e-7) for n in shared if n in bones0))
    check("A: the head DNA's shared joints are still where the source head has them",
          all(np.allclose(joints1[n], hj[n], atol=1e-6) for n in shared),
          f"max {max(float(np.linalg.norm(joints1[n] - hj[n])) for n in shared) * 100:.2e} cm")
    check("A: the status says so", f"neck seam kept ({sizes['head_lod0_mesh']} vertices)" in st.status
          and "shared with the body kept" in st.status, st.status)

    # ------------------------------------------------------------------ B: Free, then Keep Seam again
    b = character("B")
    st.armature = b
    bpy.ops.mfb.expr_refresh()
    st.neck = "FREE"
    joints0 = joint_world(XU._dna(b))
    edit_head(b)
    op = Op()
    done = XU._apply_neutral(op, ctx)
    off = seam_off_cm(b, seam)
    warned = [r for k, r in op.reports if "WARNING" in k]
    check("B: on Free, the seam moves with the edit, and a warning says how far", done == {"FINISHED"}
          and off["head_lod0_mesh"] > 0.5 and warned and f"{max(off.values()):.3f} cm" in warned[0],
          f"{off['head_lod0_mesh']:.3f} cm; {warned}")
    joints1 = joint_world(XU._dna(b))
    check("B: the shared joints still don't move",
          max(float(np.linalg.norm(joints1[n] - joints0[n])) for n in shared) < 1e-8)
    st.mode = "JOINTS"
    file_b, bones1 = Path(b["mfb_head_dna"]), bone_heads(b)
    bytes1, away, move_bones = file_b.read_bytes(), file_b.with_name("away.dna"), XU._move_bones
    for label, gone, where in (("it can't be saved", False, (pose_ui, "write_dna")),
                               ("its file is gone and can't be written", True, (pose_ui, "write_dna")),
                               ("it fails once the bones have moved", False, (XU, "_move_bones", move_bones))):
        if gone:
            file_b.rename(away)
        err = failing(XU.MFB_OT_expr_match_joints.execute, *where)
        if gone:
            away.rename(file_b)
        joints2, bones2 = joint_world(XU._dna(b)), bone_heads(b)
        check(f"B: Run Joints Matching gives the bones and the joints back when {label}",
              err is not None and "on purpose" in err and file_b.read_bytes() == bytes1
              and max(float(np.linalg.norm(joints2[n] - joints1[n])) for n in joints1) < 1e-8
              and max(float(np.abs(bones2[n] - bones1[n]).max()) for n in bones1) < 1e-6, err or "ran")
    err = run(bpy.ops.mfb.expr_match_joints)
    joints2 = joint_world(XU._dna(b))
    check("B: nor with Run Joints Matching", err is None
          and max(float(np.linalg.norm(joints2[n] - joints0[n])) for n in shared) < 1e-8, err or st.status)
    st.mode = "NEUTRAL"
    st.neck = "KEEP"
    err = run(bpy.ops.mfb.expr_apply_neutral)
    back = seam_off_cm(b, seam)
    check("B: Apply Neutral again on Keep Seam, nothing sculpted since, puts the seam back on the body",
          err is None and max(back.values()) < TOL_CM, (err or "") + str({k: round(v, 6) for k, v in back.items()}))
    apart, count = normals_apart(saved(b), XU._body_dna(b), seam, one)
    check("B: with the body's normals, where the source files share them", apart < 0.01,
          f"up to {apart:.4f} degrees at {count} vertices")
    check("B: and its status says that only the seam changed, and by how far",
          f"Nothing changed but the neck seam (closed by up to {max(off.values()):.3f} cm" in st.status, st.status)

    # ------------------------------------------------------------------ N: nothing sculpted, the seam put right
    def turn_normals(arm):
        """Turn the head's seam normals by 20 degrees about X in its working DNA, as an edit made with 1.0.9 did."""
        dna = copy.deepcopy(XU._dna(arm))
        c, s = np.cos(np.radians(20)), np.sin(np.radians(20))
        for name, (_, h, _) in seam.items():
            m = dna.meshes[dna.definition.mesh_names.index(name)]
            rows = np.unique(m.layout_normals[np.isin(m.layout_positions, h)])
            m.normals[rows] = m.normals[rows] @ np.array([[1, 0, 0], [0, c, s], [0, -s, c]], np.float32)
        pose_ui.replace_dna(arm, "head", dna)
        XU.ex_commit(ctx, "turned")

    for neck in ("KEEP", "BODY"):
        n = character("N" + neck[0])
        st.armature = n
        bpy.ops.mfb.expr_refresh()
        st.neck = neck
        lod1 = next(o for o in n.children if o.type == "MESH" and o.data.name.startswith("head_lod1"))
        if not lod1.data.shape_keys:                    # the DNA has none for the lower LODs: one of the user's
            lod1.shape_key_add(name="Basis", from_mix=False)
            own = lod1.shape_key_add(name="Own", from_mix=False)
            own.data[0].co.z += 0.01 if n.get("mfb_metres", True) else 1.0
        co = XU._basis_coords(lod1)
        crown = np.argsort(co[:, 2])[-20:]
        co[crown] += [0, 0, 0.005 if n.get("mfb_metres", True) else 0.5]
        gap0 = max(seam_off_cm(n, seam, XU._dna(n)).values())
        rim1 = seam["head_lod1_mesh"][1]
        if gap0 > XU.NEUTRAL_TOL_CM:
            co[rim1] += [0, 0, 0.003 if n.get("mfb_metres", True) else 0.3]
        XU._set_basis(lod1, co)                         # an edit of a lower LOD, in Blender only
        err = run(bpy.ops.mfb.expr_apply_neutral)
        now, said = saved(n), f"closed by up to {gap0:.{4 if gap0 < 1e-3 else 3}f} cm"
        check(f"N ({neck}): on the files as assembled, Apply Neutral only closes the neck, and says so",
              (err is None and st.status.startswith(f"Nothing changed but the neck seam ({said}")
               and "normals" not in st.status if gap0 > XU.NEUTRAL_TOL_CM else err is not None and "CANCELLED" in err)
              and max(seam_off_cm(n, seam).values()) < TOL_CM
              and np.abs(now.meshes[0].positions - src_head.meshes[0].positions).max() < max(1.5 * gap0, TOL_CM),
              (err or st.status) + f"; the gap was {gap0:.6f} cm")
        check(f"N ({neck}): an edit a lower LOD has in Blender only stays",
              np.abs(XU._basis_coords(lod1)[crown] - co[crown]).max() < 1e-6)
        on_body = XU._to_blender(XU._space(n, now), now.meshes[names_a.index("head_lod1_mesh")].positions[rim1])
        check(f"N ({neck}): but for its neck edge, put on the body in Blender too",
              np.abs(XU._basis_coords(lod1)[rim1] - on_body).max() < 1e-6)
        err = run(bpy.ops.mfb.expr_apply_neutral)
        check(f"N ({neck}): once more, nothing is left to do", err is not None and "CANCELLED" in err, err or st.status)
        turn_normals(n)
        before, positions0 = normals_apart(saved(n), XU._body_dna(n), seam, one), saved(n).meshes[0].positions
        shapes0 = XU._Geometry([lod1]).saved[0][2]
        body0 = Path(XU._body_owner(n)["mfb_body_dna"]).read_bytes()
        err = run(bpy.ops.mfb.expr_apply_neutral)
        apart, count = normals_apart(saved(n), XU._body_dna(n), seam, one)
        check(f"N ({neck}): seam normals an edit turned are the body's again, nothing else moving", err is None
              and before[0] > 15 and apart < 0.01
              and np.abs(saved(n).meshes[0].positions - positions0).max() < TOL_CM       # rounding
              and Path(XU._body_owner(n)["mfb_body_dna"]).read_bytes() == body0
              and st.status == "Nothing changed but the neck seam (its normals match the body's again)",
              (err or st.status) + f"; {before[0]:.1f} then {apart:.4f} degrees at {count} vertices")
        shapes1 = XU._Geometry([lod1]).saved[0][2]
        check(f"N ({neck}): which leaves every shape key of a lower LOD as it was", len(shapes0) > 1
              and shapes0.keys() == shapes1.keys() and all(np.array_equal(shapes0[k], shapes1[k]) for k in shapes0),
              f"{len(shapes0)} shape keys")
        err = run(bpy.ops.mfb.expr_apply_neutral)
        check(f"N ({neck}): and that is done once", err is not None and "CANCELLED" in err, err or st.status)

    # ------------------------------------------------------------------ G: a Basis edit the seam takes back whole
    g = character("G")
    st.armature = g
    bpy.ops.mfb.expr_refresh()
    st.neck = "KEEP"
    head = XU._head_mesh(g)
    _, rim, _ = seam["head_lod0_mesh"]
    src = None

    def seam_only(how):
        """Move the head's seam 1 cm up, fading out as Keep Seam fades its hold (so that it takes the edit back
        whole), by `how`, and apply."""
        global src
        co = XU._basis_coords(head).astype(np.float64)
        space = XU._space(g, XU._dna(g))
        dco = XU._to_dna(space, co)
        up = XU._to_dna(space, co + [0, 0, 0.01 if g.get("mfb_metres", True) else 1.0]) - dco
        co = XU._to_blender(space, XU._hold(dco, dco, rim, dco[rim] + up[rim], XU._cm_per_unit(XU._dna(g))))
        if how == "Apply Neutral":
            XU._set_basis(head, co)
            return run(bpy.ops.mfb.expr_apply_neutral)
        if src is None:
            src = bpy.data.objects.new("G_scan", bpy.data.meshes.new("G_scan"))
            src.data.from_pydata(co.tolist(), [], [])
            ctx.scene.collection.objects.link(src)
            src.matrix_world = head.matrix_world
        src.data.vertices.foreach_set("co", co.astype(np.float32).ravel())
        src.data.update()
        st.source_mesh = src
        return run(bpy.ops.mfb.expr_neutral_from_mesh)
    err = seam_only("Apply Neutral")            # the first puts the seam exactly where the body has it
    on_body = XU._basis_coords(head).astype(np.float64)
    for how in ("Apply Neutral", "Neutral From Mesh"):
        positions0 = XU._dna(g).meshes[0].positions.copy()
        err = err or seam_only(how)
        check(f"G ({how}): an edit only of the seam changes nothing in the DNA, and puts the head's neck back on the "
              f"body", err is None and np.array_equal(XU._dna(g).meshes[0].positions, positions0)
              and np.allclose(XU._basis_coords(head), on_body, atol=1e-6), (err or "") + " " + st.status)

    # ------------------------------------------------------------------ C: a head alone
    c = character("C", body=False)
    st.armature = c
    bpy.ops.mfb.expr_refresh()
    face = XU._shared_joints(c, XU._dna(c))
    names = XU._dna(c).definition.joint_names
    check("C: a head alone keeps its joints not named FACIAL_ (the body's in a MetaHuman)",
          {n for n, f in zip(names, face) if f} == shared, f"{int(face.sum())} kept")
    joints0 = joint_world(XU._dna(c))
    edit_head(c)
    op = Op()
    err = run(lambda: XU._apply_neutral(op, ctx))
    said = op.reports
    warned = [t for k, t in said if k == {"WARNING"}]
    check("C: a warning says that nothing holds the neck edge, and how far it moved", len(warned) == 1
          and "no body" in warned[0] and "neck edge moved" in warned[0], str(said))
    joints1 = joint_world(XU._dna(c))
    check("C: Apply Neutral moves none of them, and says nothing of a seam", err is None
          and max(float(np.linalg.norm(joints1[n] - joints0[n])) for n in shared) < 1e-8
          and "neck seam" not in st.status, st.status)

    # ------------------------------------------------------------------ D: split skeletons
    d = character("D", combine_skeletons=False)
    st.armature = d
    bpy.ops.mfb.expr_refresh()
    check("D: the head armature finds the body DNA through the bones that follow the body's",
          XU._body_dna(d) is not None)
    edit_head(d)
    err = run(bpy.ops.mfb.expr_apply_neutral)
    split = seam_off_cm(d, seam)
    check("D: the seam stays on the body", err is None and max(split.values()) < TOL_CM,
          err or str({k: round(v, 6) for k, v in split.items()}))

    # ------------------------------------------------------------------ E: bodies assembled without their rig
    for label, kw in (("one skeleton", {}), ("split skeletons", {"combine_skeletons": False})):
        e = character("E" + label[0], body_rig=False, **kw)
        st.armature = e
        bpy.ops.mfb.expr_refresh()
        edit_head(e)
        err = run(bpy.ops.mfb.expr_apply_neutral)
        kept = seam_off_cm(e, seam) if XU._body_owner(e) is not None else {}
        check(f"E: with a body assembled without its rig ({label}), the seam is kept", err is None and kept
              and max(kept.values()) < TOL_CM, err or str({k: round(v, 6) for k, v in kept.items()}))

    # ------------------------------------------------------------------ F: a seam that can't be found
    f = character("F")
    st.armature = f
    bpy.ops.mfb.expr_refresh()
    real_seam = XU._neck_seam
    XU._neck_seam = lambda *_a, **_k: ({}, "the body's body_lod0_mesh no longer has the vertex count it was "
                                           "assembled with")
    try:
        edit_head(f)
        st.neck = "KEEP"
        positions0 = XU._dna(f).meshes[0].positions.copy()
        err = run(bpy.ops.mfb.expr_apply_neutral)
        check("F: on Keep Seam, Apply Neutral refuses and says why", err is not None and "Set Neck to Free" in err
              and np.array_equal(XU._dna(f).meshes[0].positions, positions0), err or "ran")
        st.neck = "FREE"
        op = Op()
        done = XU._apply_neutral(op, ctx)
        check("F: on Free, the edit is applied, with a warning that the seam wasn't checked",
              done == {"FINISHED"} and not np.array_equal(XU._dna(f).meshes[0].positions, positions0)
              and any("wasn't checked" in r for _, r in op.reports), str(op.reports))
    finally:
        XU._neck_seam = real_seam
        st.neck = "KEEP"

    # ------------------------------------------------------------------ H: the body's DNA file is gone
    h = character("H")
    st.armature = h
    bpy.ops.mfb.expr_refresh()
    gone = str(out / "gone_body.dna")
    real_body = h[XU.rig.PROP_BODY_DNA]
    h[XU.rig.PROP_BODY_DNA] = gone                       # a body rig's working DNA that isn't there any more
    pose_ui.forget_dna(h, "body")
    try:
        edit_head(h)
        st.neck = "KEEP"
        positions0 = XU._dna(h).meshes[0].positions.copy()
        err = run(bpy.ops.mfb.expr_apply_neutral)
        check("H: with the body's DNA file gone, on Keep Seam, Apply Neutral refuses and names it",
              err is not None and "gone_body.dna" in err
              and np.array_equal(XU._dna(h).meshes[0].positions, positions0), err or "ran")
        st.neck = "FREE"
        op = Op()
        done = XU._apply_neutral(op, ctx)
        joints = XU._shared_joints(h, XU._dna(h))
        check("H: on Free, the head edit applies with a warning, and Match Joints still keeps the 27 joints",
              done == {"FINISHED"} and not np.array_equal(XU._dna(h).meshes[0].positions, positions0)
              and any("wasn't checked" in r and "gone_body.dna" in r for _, r in op.reports)
              and {n for n, f in zip(XU._dna(h).definition.joint_names, joints) if f} == shared, str(op.reports))
    finally:
        h[XU.rig.PROP_BODY_DNA] = real_body
        pose_ui.forget_dna(h, "body")
        st.neck = "KEEP"

    # ------------------------------------------------------------------ I: the body follows the neck
    def geometry_of(arm):
        """Every mesh's Basis, head and body."""
        owner = XU._body_owner(arm) or arm
        return {o.name: XU._basis_coords(o) for o in {*arm.children, *owner.children} if o.type == "MESH"
                and "mfb_mesh_index" in o}

    def same_geometry(a, b):
        return a.keys() == b.keys() and all(np.array_equal(a[k], b[k]) for k in a)

    for label, kw in (("one skeleton", {}), ("split skeletons", {"combine_skeletons": False})):
        i = character("I" + label[0], **kw)
        owner = XU._body_owner(i)
        st.armature = i
        bpy.ops.mfb.expr_refresh()
        st.neck = "BODY"
        source_bytes = Path(body_path).read_bytes()
        joints0, shown0 = joint_world(XU._dna(i)), geometry_of(i)
        _, edited = edit_head(i)
        op = Op()
        done = XU._apply_neutral(op, ctx)
        new_head, new_body = saved(i), saved_body(i)
        gap = seam_off_cm(i, seam, new_head)
        check(f"I ({label}): Apply Neutral runs, with no warning", done == {"FINISHED"}
              and not any("WARNING" in k for k, _ in op.reports) and "the body's neck followed" in st.status,
              f"{st.status}; {op.reports}")
        hs, bs = Space.for_dna(new_head), Space.for_dna(new_body)
        gap = {n: float(np.linalg.norm(hs.points(new_head.meshes[new_head.definition.mesh_names.index(n)].positions[h])
                                       - bs.points(new_body.meshes[b].positions[v]), axis=1).max()) * 100
               for n, (b, h, v) in seam.items()}
        check(f"I ({label}): every head LOD's whole seam meets the body's (both DNAs on disk)",
              max(gap.values()) < TOL_CM, str({k: round(v, 6) for k, v in gap.items()}))
        check(f"I ({label}): the head keeps the whole edit, its neck included",
              np.allclose(XU._basis_coords(XU._head_mesh(i)), edited, atol=1e-6)
              and np.allclose(hs.points(new_head.meshes[0].positions), edited * (1 if i.get("mfb_metres", True)
                                                                                  else 0.01), atol=1e-6))
        far_still, moved_cm, over = True, {}, 0
        for b, (n, old_m, new_m) in enumerate(zip(new_body.definition.mesh_names, src_body.meshes, new_body.meshes)):
            rim = old_m.positions[open_boundary(old_m)]
            dist = np.min([np.linalg.norm(old_m.positions - p, axis=1) for p in rim], axis=0)
            d = np.linalg.norm(new_m.positions.astype(np.float64) - old_m.positions, axis=1)
            moved_cm[n] = round(float(d.max()), 3)
            far_still &= np.array_equal(new_m.positions[dist > 4.0], old_m.positions[dist > 4.0])
            far_still &= np.array_equal(new_m.faces[0], old_m.faces[0]) and len(new_m.faces) == len(old_m.faces)
            over += folded(old_m, new_m)
        check(f"I ({label}): the body more than 4 cm from the neck is unchanged, to the bit", far_still
              and min(moved_cm.values()) > 0.5, f"moved up to {moved_cm} cm")
        check(f"I ({label}): no face of the body is folded over", over == 0, f"{over} faces")
        apart, count = normals_apart(new_head, new_body, seam, one)
        check(f"I ({label}): head and body still share their normals at the seam, where the source files do",
              apart < 0.01, f"up to {apart:.4f} degrees at {count} vertices")
        check(f"I ({label}): the body's joints, weights and behaviour are the source's",
              all(np.allclose(joint_world(new_body)[n], bj[n], atol=1e-8) for n in bj)
              and all(len(m.skin_weights) == len(o.skin_weights) and np.array_equal(m.skin_weights[0], o.skin_weights[0])
                      for m, o in zip(new_body.meshes, src_body.meshes))
              and [s.name for s in new_body.rbf.solvers] == [s.name for s in src_body.rbf.solvers])
        joints1 = joint_world(new_head)
        check(f"I ({label}): the shared joints don't move",
              max(float(np.linalg.norm(joints1[n] - joints0[n])) for n in shared) < 1e-8)
        check(f"I ({label}): both DNAs went to working copies of their own, the source untouched",
              Path(owner["mfb_body_dna"]).parent == out and Path(i["mfb_head_dna"]).parent == out
              and Path(body_path).read_bytes() == source_bytes, Path(owner["mfb_body_dna"]).name)
        objs = {o.data.name.split(".")[0]: o for o in {*i.children, *owner.children} if o.type == "MESH"
                and "mfb_mesh_index" in o}
        meet = {}
        for name, bname in (("head_lod0_mesh", "body_lod0_mesh"), ("head_lod1_mesh", "body_lod0_mesh")):
            _, idx, vert = seam[name]
            meet[name] = float(np.linalg.norm(world_points(objs[name])[idx] - world_points(objs[bname])[vert],
                                              axis=1).max()) * (100 if i.get("mfb_metres", True) else 1)
        check(f"I ({label}): in Blender too, the heads meet the body", max(meet.values()) < TOL_CM, str(meet))
        shown = world_points(objs["body_lod0_mesh"]) * (1 if i.get("mfb_metres", True) else 0.01)
        check(f"I ({label}): the body in Blender has the DNA's shape",
              np.allclose(shown, bs.points(new_body.meshes[0].positions), atol=1e-6))
        me = objs["body_lod0_mesh"].data
        corner = np.concatenate(new_body.meshes[0].faces)
        want = bs.directions(new_body.meshes[0].normals[new_body.meshes[0].layout_normals[corner]])
        got = XU.build._corner_normals(me)                  # Blender stores them to about 0.2 degrees
        check(f"I ({label}): and the DNA's normals", degrees(got, want).max() < 0.5,
              f"up to {degrees(got, want).max():.3f} degrees")

        # ---- either file can't be written, or put in place: everything is given back
        edit_head(i)
        before = geometry_of(i)
        dnas = XU._dna(i), pose_ui.working_dna(owner, "body")
        kept = [m.positions.copy() for d in dnas for m in d.meshes]
        files = Path(i["mfb_head_dna"]), Path(owner["mfb_body_dna"])
        bytes0 = [f.read_bytes() for f in files]
        names0 = sorted(p.name for p in out.iterdir())
        real_write, real_replace, real_unlink = pose_ui.write_dna, pose_ui.os.replace, Path.unlink
        # the body is written, then put in place, first
        for what, fails, stays in (("the body's file can't be written", ("write", 1), False),
                                   ("the head's file can't be written", ("write", 2), False),
                                   ("the body's file can't be put in place", ("replace", 1), False),
                                   ("the head's file can't be put in place", ("replace", 2), False),
                                   ("the head's file can't be put in place, nor the body's new one deleted",
                                    ("replace", 2), True)):
            calls = {"write": [], "replace": []}

            def write(dna, path, *a, **k):
                calls["write"].append(path)
                if fails == ("write", len(calls["write"])):
                    raise OSError("disk full")
                return real_write(dna, path, *a, **k)

            def replace(src_file, dst):
                calls["replace"].append(Path(dst))
                if fails == ("replace", len(calls["replace"])):
                    raise PermissionError("in use")
                return real_replace(src_file, dst)

            def unlink(self, *a, **k):
                if stays and self == calls["replace"][0]:
                    raise PermissionError("a virus scanner has it open")
                return real_unlink(self, *a, **k)
            pose_ui.write_dna, pose_ui.os.replace, Path.unlink = write, replace, unlink
            try:
                err = run(bpy.ops.mfb.expr_apply_neutral)
            finally:
                pose_ui.write_dna, pose_ui.os.replace, Path.unlink = real_write, real_replace, real_unlink
            left = sorted(set(p.name for p in out.iterdir()) - set(names0))
            check(f"I ({label}): when {what}, both DNAs, both files and the meshes are given back"
                  + (", the new body file left, named by nothing" if stays else ", and no new file is left"),
                  err is not None and ("disk full" in err or "in use" in err) and same_geometry(before, geometry_of(i))
                  and dnas == (XU._dna(i), pose_ui.working_dna(owner, "body"))
                  and all(np.array_equal(p, m.positions) for p, m in zip(kept, [m for d in dnas for m in d.meshes]))
                  and files == (Path(i["mfb_head_dna"]), Path(owner["mfb_body_dna"]))
                  and bytes0 == [f.read_bytes() for f in files]
                  and left == ([calls["replace"][0].name] if stays else []), err or f"ran; {left} left")
            for name in left:
                (out / name).unlink()
        err = run(bpy.ops.mfb.expr_apply_neutral)
        again = seam_off_cm(i, seam)
        now = Path(i["mfb_head_dna"]), Path(owner["mfb_body_dna"])
        check(f"I ({label}): the same edit then applies, into two working copies of their own, the ones before as "
              f"they were", err is None and max(again.values()) < TOL_CM and not set(now) & set(files)
              and bytes0 == [f.read_bytes() for f in files]
              and XU._dna(i) is not dnas[0] and pose_ui.working_dna(owner, "body") is not dnas[1]
              and sorted(set(p.name for p in out.iterdir()) - set(names0)) == sorted(p.name for p in now),
              err or str(again))

        # ---- a move between the two tolerances still leaves no gap
        edit_head(i, up_cm=5e-4, wider=1.0)
        err = run(bpy.ops.mfb.expr_apply_neutral)
        tiny = seam_off_cm(i, seam)
        check(f"I ({label}): a neckline moved by 5 micrometres is followed too", err is None
              and max(tiny.values()) < TOL_CM, err or str(tiny))

        # ---- Keep Seam afterwards keeps the new neckline
        body1 = Path(owner["mfb_body_dna"])
        bytes1 = body1.read_bytes()
        st.neck = "KEEP"
        edit_head(i)
        err = run(bpy.ops.mfb.expr_apply_neutral)
        after = seam_off_cm(i, seam)
        check(f"I ({label}): Keep Seam, afterwards, holds the head on the body's new neckline and leaves the body",
              err is None and max(after.values()) < TOL_CM
              and Path(owner["mfb_body_dna"]) == body1 and body1.read_bytes() == bytes1, err or str(after))

    # ---- a gap an earlier edit left; a body reshaped in Blender only
    j = character("J")
    st.armature = j
    bpy.ops.mfb.expr_refresh()
    st.neck = "FREE"
    edit_head(j)
    op = Op()
    XU._apply_neutral(op, ctx)
    check("J: on Free, the warning names both ways to close the gap",
          any("Keep Seam" in r and "Body Follows" in r for k, r in op.reports if "WARNING" in k),
          str(op.reports))
    body_obj = next(o for o in j.children if o.type == "MESH" and o.data.name.startswith("body_lod0"))
    co = XU._basis_coords(body_obj)
    foot = int(co[:, 2].argmin())
    co[foot] += [0, 0, 0.005]
    XU._set_basis(body_obj, co)
    positions0 = XU._dna(j).meshes[0].positions.copy()
    st.neck = "BODY"
    err = run(bpy.ops.mfb.expr_apply_neutral)
    back = seam_off_cm(j, seam)
    check("J: Apply Neutral again on Body Follows, nothing sculpted since, brings the body to the head",
          err is None and max(back.values()) < TOL_CM and np.array_equal(XU._dna(j).meshes[0].positions, positions0),
          (err or "") + str({k: round(v, 6) for k, v in back.items()}))
    check("J: a change made to the body in Blender only stays there, and out of the DNA",
          np.allclose(XU._basis_coords(body_obj)[foot], co[foot], atol=1e-7)
          and np.array_equal(saved_body(j).meshes[0].positions[foot], src_body.meshes[0].positions[foot]))
    err = run(bpy.ops.mfb.expr_apply_neutral)
    check("J: applying once more changes nothing", err is not None and "CANCELLED" in err, err or st.status)

    # ---- M: a 2 cm gap left on LOD 0 only
    m = character("M")
    st.armature = m
    bpy.ops.mfb.expr_refresh()
    st.neck, st.transfer_lods = "FREE", False
    edit_head(m, up_cm=2.0, wider=1.0)
    err = run(bpy.ops.mfb.expr_apply_neutral)
    was_head = saved(m)
    st.neck, st.transfer_lods = "BODY", True
    err = err or run(bpy.ops.mfb.expr_apply_neutral)
    now_head, now_body, closed = saved(m), saved_body(m), seam_off_cm(m, seam)
    over = {n: folded(a, b) for n, a, b in zip(now_head.definition.mesh_names, was_head.meshes, now_head.meshes)
            if n.startswith("head_lod")}
    over["body"] = sum(folded(a, b) for a, b in zip(src_body.meshes, now_body.meshes))
    check("M: a 2 cm gap an edit of LOD 0 alone left is closed at every LOD, no face of head or body folded over",
          err is None and max(closed.values()) < TOL_CM and not any(over.values()), err or f"{over}; {closed}")
    st.neck = "KEEP"
    edit_head(m, up_cm=2.0, wider=1.0)
    err = run(bpy.ops.mfb.expr_apply_neutral)
    held_head, closed = saved(m), seam_off_cm(m, seam)
    over = {n: folded(a, b) for n, a, b in zip(now_head.definition.mesh_names, now_head.meshes, held_head.meshes)
            if n.startswith("head_lod")}
    check("M: nor when Keep Seam takes a 2 cm move back at the neck", err is None
          and max(closed.values()) < TOL_CM and not any(over.values()), err or f"{over}; {closed}")

    # ---- O: a body LOD no head LOD meets
    o = character("O")
    st.armature = o
    bpy.ops.mfb.expr_refresh()
    st.neck = "BODY"
    names_o = XU._dna(o).definition.mesh_names
    last = max(b for b, _, _ in seam.values())                  # the body's last LOD, and the head's that meet it
    dropped = {names_o.index(n) for n, (b, _, _) in seam.items() if b == last}
    real_lods = XU._lod_meshes
    XU._lod_meshes = lambda *a_: {k: obj for k, obj in real_lods(*a_).items() if k not in dropped}
    try:
        edit_head(o, up_cm=1.0, wider=1.1)
        err = run(bpy.ops.mfb.expr_apply_neutral)
    finally:
        XU._lod_meshes = real_lods
    new_body = saved_body(o)
    _, rim0, at0 = seam["head_lod0_mesh"]
    old0, new0 = (d.meshes[0].positions[at0].astype(np.float64) for d in (src_body, new_body))
    rim = np.array(open_boundary(src_body.meshes[last]))
    old3, new3 = (d.meshes[last].positions[rim].astype(np.float64) for d in (src_body, new_body))
    near = np.linalg.norm(old3[:, None] - old0[None], axis=2)
    want = (new0 - old0)[near.argmin(1)]
    off3 = np.linalg.norm(new3 - old3 - want, axis=1)
    check(f"O: the body's LOD {last}, which no head LOD meets here, follows as LOD 0 does", err is None and dropped
          and np.linalg.norm(want, axis=1).min() > 0.5 and off3.max() < 0.1 + near.min(1).max(),
          err or f"{len(rim)} vertices moved by {np.linalg.norm(new3 - old3, axis=1).min():.3f} cm at least, up to "
                 f"{off3.max():.3f} cm from LOD 0's move; the rims {near.min(1).max():.3f} cm apart at most")
    check("O: without folding a face over", folded(src_body.meshes[last], new_body.meshes[last]) == 0)

    # its neck edge can't be told: it is named, and left as it is
    o = character("O")
    st.armature = o
    bpy.ops.mfb.expr_refresh()
    st.neck, owner, name = "BODY", XU._body_owner(o), src_body.definition.mesh_names[last]
    far_off = copy.deepcopy(XU._body_dna(o))
    far_off.meshes[last].positions[rim] += np.float32([0, 3.0 / XU._cm_per_unit(far_off), 0])
    pose_ui.replace_dna(owner, "body", far_off)
    op = Op()
    XU._lod_meshes = lambda *a_: {k: obj for k, obj in real_lods(*a_).items() if k not in dropped}
    try:
        edit_head(o, up_cm=1.0, wider=1.1)
        done = XU._apply_neutral(op, ctx)
    finally:
        XU._lod_meshes = real_lods
    new_body = saved_body(o)
    warned = [r for k, r in op.reports if "WARNING" in k]
    check(f"O: one whose edge isn't next to LOD 0's is named, and left as it is", done == {"FINISHED"}
          and len(warned) == 1 and warned[0].startswith(f"{name} didn't follow the neck")
          and np.array_equal(new_body.meshes[last].positions, far_off.meshes[last].positions)
          and not np.array_equal(new_body.meshes[0].positions, src_body.meshes[0].positions), str(op.reports))
    hole = copy.deepcopy(src_body)                              # a small open loop next to a part of the edge
    m3 = hole.meshes[last]
    at, count3, corners = m3.positions[rim[0]], len(m3.positions), len(m3.layout_positions)
    m3.positions = np.vstack([m3.positions, at + np.float32([[0.1, 0, 0], [0, 0.1, 0], [0, 0, 0.1]])])
    m3.layout_positions = np.concatenate([m3.layout_positions, count3 + np.arange(3, dtype=m3.layout_positions.dtype)])
    m3.faces = [*m3.faces, np.arange(corners, corners + 3)]
    paired, _ = XU._neck_seam(o, XU._dna(o), XU._space(o, XU._dna(o)), [names_o.index("head_lod0_mesh")])
    k0 = names_o.index("head_lod0_mesh")

    def alone(dna):
        others = {b: None for b in range(len(dna.meshes)) if b != last}
        return XU._FollowingBody._alone(SimpleNamespace(dna=dna, lead={**others, 0: k0}), paired)
    found3, left3 = alone(hole)
    check("O: a hole near the neck isn't taken for its edge", [*found3] == [last] and not left3
          and sorted(found3[last]) == sorted(rim), f"{len(found3.get(last, []))} vertices, {len(rim)} on the edge")
    odd = copy.deepcopy(src_body)
    odd.definition.mesh_names[last] = "low_skin"
    found_odd, _ = alone(odd)
    odd.meshes[last].positions[rim] += np.float32([0, 3.0 / XU._cm_per_unit(odd), 0])
    check("O: a LOD's skin is found, or named, under any name", [*found_odd] == [last]
          and alone(odd) == ({}, ["low_skin"]), str(alone(odd)))
    m3.positions[rim] += np.float32([0, 3.0 / XU._cm_per_unit(hole), 0])
    check("O: nor when it is all there is there", alone(hole) == ({}, [name]), str(alone(hole)))

    # ---- what can't follow says why
    def reorder(part):
        """Swap a neck edge vertex of a mesh and the one farthest from it: same count, other order."""
        def swap(arm):
            me = next(o for o in arm.children if o.type == "MESH" and o.data.name.startswith(part)).data
            a = int(seam["head_lod0_mesh"][2][0] if part.startswith("body") else seam[f"{part}_mesh"][1][0])
            co = np.array([v.co for v in me.vertices])
            b = int(np.linalg.norm(co - co[a], axis=1).argmax())
            for data in [me.vertices] + [key.data for key in (me.shape_keys.key_blocks if me.shape_keys else [])]:
                pa, pb = data[a].co.copy(), data[b].co.copy()
                data[a].co, data[b].co = pb, pa
            for loop in me.loops:
                if loop.vertex_index in (a, b):
                    loop.vertex_index = b if loop.vertex_index == a else a
        return swap

    def edit_mode(arm):
        obj = next(o for o in arm.children if o.type == "MESH" and o.data.name.startswith("body_lod0"))
        ctx.view_layer.objects.active = obj
        bpy.ops.object.mode_set(mode="EDIT")

    def bake_body(arm):
        XU._body_owner(arm)[XU.rig.PROP_BAKE] = True

    for label, kw, before_run, why in (
            ("a body assembled without its live rig", {"body_rig": False}, None, "live body rig"),
            ("a head alone", {"body": False}, None, "has no body"),
            ("Update Lower LODs off", {}, lambda _arm: setattr(st, "transfer_lods", False), "Update Lower LODs"),
            ("a body mesh with two vertices swapped", {}, reorder("body_lod0"), "vertex order"),
            ("a head mesh with two vertices swapped", {}, reorder("head_lod0"), "vertex order"),
            ("a lower LOD of the head with two vertices swapped", {}, reorder("head_lod1"), "vertex order"),
            ("a body mesh in Edit Mode", {}, edit_mode, "Edit Mode"),
            ("a body that plays its bake", {"combine_skeletons": False}, bake_body, "Un-bake")):
        k = character("K", **kw)
        st.armature = k
        bpy.ops.mfb.expr_refresh()
        edit_head(k)
        if before_run:
            before_run(k)
        before, positions0 = geometry_of(k), XU._dna(k).meshes[0].positions.copy()
        owner = XU._body_owner(k)
        paths = [k["mfb_head_dna"], owner and owner.get("mfb_body_dna")]
        err = run(bpy.ops.mfb.expr_apply_neutral)
        check(f"K: {label}: refused, nothing changed", err is not None and why in err
              and same_geometry(before, geometry_of(k)) and np.array_equal(XU._dna(k).meshes[0].positions, positions0)
              and paths == [k["mfb_head_dna"], owner and owner.get("mfb_body_dna")]
              # a reordered head would go wrong into its own DNA without the option too: the message doesn't offer that
              and not ("set Neck" in err and label.startswith(("a head mesh", "a lower LOD"))), err or "ran")
        if ctx.object is not None and ctx.object.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        st.transfer_lods = True
    settings = out / "settings.json"
    bpy.ops.mfb.expr_settings_file(save=True, filepath=str(settings))
    st.neck = "KEEP"
    bpy.ops.mfb.expr_settings_file(save=False, filepath=str(settings))
    check("the settings file keeps the Neck choice", st.neck == "BODY", st.neck)
    got = []
    for old in ({"keep_neck_seam": True, "body_follows": True}, {"keep_neck_seam": False, "body_follows": True},
                {"keep_neck_seam": True}, {"keep_neck_seam": False}, {}):
        settings.write_text(json.dumps(old), encoding="utf-8")
        bpy.ops.mfb.expr_settings_file(save=False, filepath=str(settings))
        got.append(st.neck)
    check("one saved before the Neck menu sets it from the two options it had, and one without them leaves it",
          got == ["KEEP", "BODY", "KEEP", "FREE", "FREE"], str(got))

    # ------------------------------------------------------------------ the core pairing on its own
    sq = np.array([[0.0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]])
    big = np.vstack([sq, sq + [3.0, 0, 0]])
    got = X.neck_seam(sq, [np.arange(4)], [(big, [np.arange(8)]), (sq.copy(), [np.arange(4)])], 1e-3)
    check("neck_seam: of two body meshes the head's loop meets, the one whose loop it covers whole",
          got[1] == 1 and list(got[2]) == [0, 1, 2, 3], str(got))
    crowd = np.array([[0.9, 0.9, 0.9], [0.1, 0.1, 0.1]])
    got = X.neck_seam(crowd[::-1].copy(), [np.array([0, 1])], [(crowd, [np.array([0, 1])])], 0.5)
    check("neck_seam: an exact match next to a farther candidate is found", list(got[2]) == [1, 0], str(got))
    try:
        X.neck_seam(sq, [np.arange(4)], [(sq[:3].copy(), [np.arange(3)])], 1e-3)
        check("neck_seam: a loop only partly on the body is refused", False)
    except ValueError as exc:
        check("neck_seam: a loop only partly on the body is refused", "off the body" in str(exc), str(exc))
    try:
        X.neck_seam(sq, [np.arange(4)], [(big, [np.arange(8)])], 1e-3)
        check("neck_seam: a head loop covering only part of the body's loop is refused", False)
    except ValueError as exc:
        check("neck_seam: a head loop covering only part of the body's loop is refused", "only part" in str(exc),
              str(exc))
    try:
        X.neck_seam(sq, [np.arange(4)], [(big, [np.arange(4, 8)])], 1e-3)
        check("neck_seam: a body that covers the head's boundary with its own surface (a combined mesh) is refused",
              False)
    except ValueError as exc:
        check("neck_seam: a body that covers the head's boundary with its own surface (a combined mesh) is refused",
              "no open boundary" in str(exc), str(exc))
    quad = [np.array([0, 1, 2, 3])]
    check("boundary_loops: a lone quad is one loop of 4, two joined quads one of 6",
          [len(v) for v in X.boundary_loops(quad, np.arange(4))] == [4]
          and [len(v) for v in X.boundary_loops([np.array([0, 1, 4, 5]), np.array([1, 2, 3, 4])], np.arange(6))]
          == [6])

    # ------------------------------------------------------------------ hold_seam on its own
    rest = np.array([[0.0, 0, 0], [1.0, 0, 0], [3.0, 0, 0]])
    new = rest + [0, 0, 1.0]
    held = X.hold_seam(rest, new, np.array([0]), np.array([[0.0, 0, 0]]), 2.0)
    check("hold_seam: the seam on its target, half way eased half, nothing from the radius on",
          np.allclose(held[0], [0, 0, 0]) and np.isclose(held[1, 2], 0.5) and np.allclose(held[2], new[2]),
          str(held.tolist()))

    # ------------------------------------------------------------------ P: undo, then another file open (last: they
    # leave every object above behind)
    p = character("P")
    st.armature = p
    bpy.ops.mfb.expr_refresh()
    st.neck = "BODY"
    edit_head(p)
    bpy.ops.mfb.expr_apply_neutral()                        # a first edit: both have a working copy of their own
    files0 = Path(p["mfb_head_dna"]), Path(XU._body_owner(p)["mfb_body_dna"])
    bytes0 = [f.read_bytes() for f in files0]
    edit_head(p)
    bpy.ops.ed.undo_push(message="Edit the head")
    shown0 = geometry_of(p)
    bpy.ops.mfb.expr_apply_neutral()
    bpy.ops.ed.undo_push(message="Apply Neutral")
    p = bpy.data.objects["P_rig"]
    shown1, file1 = geometry_of(p), Path(XU._body_owner(p)["mfb_body_dna"])
    bytes1, body_lod0 = file1.read_bytes(), next(n for n in shown0 if n.startswith("body_lod0"))
    neck_verts = seam["head_lod0_mesh"][2]
    bpy.ops.ed.undo()
    p = bpy.data.objects["P_rig"]
    back = geometry_of(p)
    check("P: Ctrl+Z after Body Follows gives the body mesh back in Blender, the head keeping the edit",
          same_geometry(shown0, back)
          and float(np.linalg.norm((shown1[body_lod0] - shown0[body_lod0])[neck_verts], axis=1).min()) > 1e-4,
          f"{len(back)} meshes")
    owner_p = XU._body_owner(p)
    now = Path(p["mfb_head_dna"]), Path(owner_p["mfb_body_dna"])
    check("P: and both DNAs: the files from before, as they were, in the editors too",
          now == files0 and [f.read_bytes() for f in files0] == bytes0
          and np.array_equal(pose_ui.working_dna(owner_p, "body").meshes[0].positions,
                             read_dna(files0[1], blend_shapes=False).meshes[0].positions),
          f"{now[0].name}, {now[1].name}")
    check("P: the undone edit's body file keeps its new neck, for redo", file1 not in files0
          and file1.read_bytes() == bytes1 and not np.array_equal(read_dna(file1, blend_shapes=False).meshes[0].positions,
                                                                  read_dna(files0[1], blend_shapes=False).meshes[0].positions))

    blend, states = out / "from_1_0_9.blend", []
    for keep, since in ((False, None), (True, None), (False, "BODY"), (False, "KEEP")):
        ex = bpy.context.scene.mfb_expr
        ex.property_unset("neck")
        ex.keep_neck_seam = keep                                # as 1.0.9 saved it
        if since:
            ex.neck = since                                     # chosen before the options were carried over
        bpy.ops.wm.save_as_mainfile(filepath=str(blend))
        bpy.ops.wm.open_mainfile(filepath=str(blend))
        states.append((bpy.context.scene.mfb_expr.neck, bpy.context.scene.mfb_expr.keep_neck_seam))
    check("a .blend saved by 1.0.9 with Keep Neck Seam off opens on Free, with it on on Keep Seam",
          states[:2] == [("FREE", True), ("KEEP", True)], str(states))
    check("but on the Neck choice it has, if one was made since", states[2:] == [("BODY", True), ("KEEP", True)],
          str(states))
    ex = bpy.context.scene.mfb_expr
    ex.property_unset("neck")
    ex.keep_neck_seam = False
    XU._on_load()
    check("enabling the add-on does the same for the file that is open", timed and ex.neck == "FREE", ex.neck)
except Exception as exc:
    traceback.print_exc()
    check("the suite ran to the end", False, f"{type(exc).__name__}: {exc}")
finally:
    __import__("shutil").rmtree(out, ignore_errors=True)

print(f"\n{sum(results)}/{len(results)} checks passed")
