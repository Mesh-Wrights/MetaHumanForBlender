"""Headless test of Neck Seam Match (Expression Editor, Neutral Pose tab, under Transfer Texture).

blender -b --factory-startup --python tests/blender_neck_match_test.py -- <head.dna> <body.dna> <out_dir>

A head and body (the archetype's SKM_Face.dna and SKM_Body.dna) are assembled with textures painted here: flat colours
a known offset apart (the head lighter), with a fine noise over them, and wrinkle colour maps when the head DNA has
animated maps. Check must measure the offset and paint it on both meshes; Match must take it away at the seam (the
body changes, then the head with its wrinkle maps, then both halfway), fading over the band without a step, leaving
every texel further from the seam exactly as it was, and never overwriting a file; Restore and Ctrl+Z give the
originals back. A head without a body is refused, with nothing changed.
"""
import hashlib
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
from mfb.blender import expression_ui as XU, materials as MAT, neck_match as NM  # noqa: E402
from mfb.blender.assemble import AssembleOptions, assemble  # noqa: E402
from mfb.core import neck_match as N, texture as T  # noqa: E402

head_path, body_path, out = sys.argv[sys.argv.index("--") + 1:][:3]
Path(out).mkdir(parents=True, exist_ok=True)
out = Path(__import__("tempfile").mkdtemp(dir=out, prefix="run_"))
reset_scene()
bpy.ops.wm.save_as_mainfile(filepath=str(out / "neck_match_test.blend"))
mfb.register()
ctx = bpy.context
st = ctx.scene.mfb_expr
results = []
S = 1024
HEAD_SRGB, BODY_SRGB = np.array([0.72, 0.53, 0.46]), np.array([0.62, 0.45, 0.41])
WANT = np.abs(HEAD_SRGB - BODY_SRGB) * 255          # the painted offset, in sRGB levels
BAND = 3.0


def check(label, cond, detail=""):
    results.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{' - ' + str(detail) if not (isinstance(detail, str) and detail == '') else ''}")


def run(op, **kw):
    try:
        done = op(**kw)
    except RuntimeError as exc:                     # an operator's ERROR report raises in background mode
        return str(exc)
    return None if done == {"FINISHED"} else f"returned {done}"


def file_sum(path):
    return hashlib.sha1(Path(path).read_bytes()).hexdigest()


def paint(folder, name, size, srgb, seed):
    """A PNG of a flat sRGB colour with a fine noise over it (3 %)."""
    rng = np.random.default_rng(seed)
    img = bpy.data.images.new(name, size, size)
    px = np.ones((size, size, 4), np.float32)
    px[..., :3] = np.clip(np.asarray(srgb) * (1 + 0.03 * rng.standard_normal((size, size, 1))), 0, 1)
    img.pixels.foreach_set(px.ravel())
    path = folder / f"{name}.png"
    img.filepath_raw = str(path)
    img.file_format = "PNG"
    img.save()
    bpy.data.images.remove(img)
    return path


def linear(img):
    px = NM._pixels(img)[..., :3]
    return T.srgb_to_linear(px) if NM._srgb(img) else px


def shown(arm):
    """(levels (V, 3), head colours, body colours, the seam): the seam as the materials show it now."""
    s = NM._Seam(ctx, arm)
    lin = {True: T.srgb_to_linear, False: None}
    hi, bi = s.hnode.image, s.bnode.image
    _, hc, bc = N.samples(s.edges, s.hm.pos[s.hv], NM._pixels(hi), NM._pixels(bi), lin[NM._srgb(hi)],
                          lin[NM._srgb(bi)])
    hm, bm = N.seam_colours(s.points, hc, bc, s.hm.pos[s.hv])
    return N.levels(hm, bm), hm, bm, s


def nearest_texels(img, edges, which):
    """Mean sRGB colour of the texels a little inside each seam edge's face (nearest texel, no filtering): an
    independent look at what each side shows at the seam."""
    px = NM._pixels(img)[..., :3]
    h, w = px.shape[:2]
    uv = edges[f"{which}_uv"].mean(1) * 0.8 + edges[f"{which}_centre"] * 0.2
    x = np.clip((uv[:, 0] * w).astype(int), 0, w - 1)
    y = np.clip((uv[:, 1] * h).astype(int), 0, h - 1)
    return px[y, x].mean(0)


def near_seam(mesh, seam, cm):
    """Vertices within `cm` of a seam vertex (straight line: never less than along the mesh)."""
    p, at = mesh.pos, mesh.pos[seam]
    d = np.full(len(p), np.inf)
    for a in range(0, len(p), 4096):
        d[a:a + 4096] = np.linalg.norm(p[a:a + 4096, None, :] - at[None], axis=2).min(1)
    return d <= cm


def footprint(mesh, verts, h, w, grow):
    """Texels whose centre lies in a triangle touching one of `verts`, grown by `grow` texels."""
    tris = np.any(verts[mesh.tri_vert], axis=1)
    _, _, _, inside = N.raster(h, w, mesh.tri_uv[tris], np.ones((int(tris.sum()), 3, 1)), (0, 0, w, h))
    for _ in range(grow):
        g = inside.copy()
        g[1:] |= inside[:-1]; g[:-1] |= inside[1:]; g[:, 1:] |= inside[:, :-1]; g[:, :-1] |= inside[:, 1:]
        inside = g
    return inside


def far_unchanged(label, mesh, seam, before, after):
    """Every texel outside the band's triangles (and their padding) is bit for bit as it was."""
    h, w = before.shape[:2]
    pad = max(2, max(h, w) // 256) + 1
    allowed = footprint(mesh, near_seam(mesh, seam, BAND + 0.01), h, w, pad)
    changed = np.any(before != after, axis=2)
    check(f"{label}: texels further from the seam than the band are exactly as they were",
          changed.any() and not (changed & ~allowed).any() and (~allowed).sum() > 0.5 * h * w,
          f"{int(changed.sum())} changed, {int((changed & ~allowed).sum())} outside the band, "
          f"{int((~allowed).sum())} texels away from it")
    return changed


def smooth(label, mesh, seam, before, after, gain):
    """Inside the band's triangles, the change (after / before, linear) steps by much less from one texel to the next
    than the whole correction: no new edge."""
    h, w = before.shape[:2]
    inner = footprint(mesh, near_seam(mesh, seam, BAND + 0.01), h, w, 0)
    core = inner.copy()
    core[1:] &= inner[:-1]; core[:-1] &= inner[1:]; core[:, 1:] &= inner[:, :-1]; core[:, :-1] &= inner[:, 1:]
    ratio = (T.srgb_to_linear(after) + 1e-3) / (T.srgb_to_linear(before) + 1e-3)
    sy = np.abs(np.diff(ratio, axis=0)).max(2)[core[1:] & core[:-1]]
    sx = np.abs(np.diff(ratio, axis=1)).max(2)[core[:, 1:] & core[:, :-1]]
    step = float(max(sy.max(), sx.max()))
    whole = float(np.abs(np.asarray(gain) - 1).max())
    check(f"{label}: no new edge: from one texel to the next the change steps by under a fifth of the correction",
          whole > 0.05 and step < 0.2 * whole, f"largest step {step:.4f}, correction {whole:.3f}")


try:
    # ------------------------------------------------------------------ the textures and the character
    tex = out / "maps"
    tex.mkdir()
    paint(tex, "head_color", S, HEAD_SRGB, 1)
    paint(tex, "body_color", S, BODY_SRGB, 2)
    for k in (1, 2, 3):
        paint(tex, f"head_cm{k}_color", 256, HEAD_SRGB * (0.95 - 0.05 * k), 10 + k)
    for m in sorted({v[0] for v in MAT.wrinkle_masks().values()}):
        paint(tex, m, 16, (0.0, 0.0, 0.0), 0)
    sums = {p.name: file_sum(p) for p in tex.iterdir()}
    res = assemble(AssembleOptions(head_dna=head_path, body_dna=body_path, textures=str(tex), name="NM", lods={0},
                                   face_board=False, blend_shapes=False))
    arm = res["armatures"]["head"]
    st.armature = arm

    # ------------------------------------------------------------------ the panel
    class Layout:
        """Stands in for a panel layout: records the operators and properties drawn."""

        def __init__(self, log):
            self.__dict__["log"] = log

        def __getattr__(self, name):
            def call(*args, **kw):
                if name == "operator":
                    self.log.append(("op", args[0]))
                elif name == "prop":
                    self.log.append(("prop", args[1], hasattr(args[0], args[1])))
                return Layout(self.log)
            return call

        def __setattr__(self, name, value):
            self.__dict__[name] = value

    bpy.ops.mfb.expr_refresh()
    st.mode = "NEUTRAL"
    log = []
    XU.MFB_PT_expression.draw(type("P", (), {"layout": Layout(log)})(), ctx)
    ops = [e[1] for e in log if e[0] == "op"]
    props = {e[1]: e[2] for e in log if e[0] == "prop"}
    check("the Neutral Pose tab shows Check, Match and Restore after Transfer Texture, with the side and the band",
          ops.index("mfb.expr_texture_transfer") < ops.index("mfb.expr_neck_check") < ops.index("mfb.expr_neck_match")
          < ops.index("mfb.expr_neck_restore") and props.get("seam_match_side") and props.get("seam_match_band_cm"),
          ops[-6:])

    # ------------------------------------------------------------------ Check
    st.seam_match_band_cm = BAND
    err = run(bpy.ops.mfb.expr_neck_check)
    lv, hm, bm, s = shown(arm)
    head, body = s.head, s.body
    check("Check runs", err is None, err or st.status)
    check("the seam found: the head's whole neck edge, each edge open on both meshes",
          len(s.hv) > 50 and len(s.edges["ends"]) >= len(s.hv) - 1, (len(s.hv), len(s.edges["ends"])))
    check("Check measures the painted offset (within 1.5 of 255 levels per channel)",
          np.abs(lv.mean(0) - WANT).max() < 1.5, (lv.mean(0).round(2).tolist(), WANT.round(2).tolist()))
    check("the status gives the largest difference", f"{lv.max():.0f} of 255" in st.status, st.status)
    for o in (head, body):
        attr = N.owned_colours(o.data)
        c = NM.MIO.colours(attr) if attr is not None else np.zeros((0, 4))
        grey = np.all(np.abs(c[:, :3] - 0.35) < 1e-6, axis=1)
        check(f"Check paints the band on {o.data.name}, the rest grey", attr is not None
              and attr == o.data.color_attributes.active_color and len(s.hv) < (~grey).sum() < 0.5 * len(c)
              and np.all(c[~grey, 0] > 0.9), (int((~grey).sum()), len(c)))
    head_orig, body_orig = s.hnode.image, s.bnode.image
    wrinkles = s.hwrinkles
    if not wrinkles:
        print("[INFO] the head DNA has no animated maps: its material blends no wrinkle maps, the wrinkle checks are "
              "skipped")
    head_px0, body_px0 = NM._pixels(head_orig)[..., :3].copy(), NM._pixels(body_orig)[..., :3].copy()
    wrinkle_px0 = {n.name: NM._pixels(n.image)[..., :3].copy() for n in wrinkles}

    # ------------------------------------------------------------------ Match, the body changes
    check("the body changes by default", st.seam_match_side == "BODY")
    bpy.ops.ed.undo_push(message="Before Match")
    err = run(bpy.ops.mfb.expr_neck_match)
    check("Match (body) runs", err is None, err or st.status)
    lv1, hm1, bm1, s1 = shown(arm)
    check("Match (body): the offset is gone at the seam (under 1.5 of 255 levels)", lv1.max() < 1.5,
          lv1.max(0).round(2).tolist())
    check("Match (body): the head's tone is kept, the body takes it", np.allclose(hm1, hm, rtol=1e-6)
          and np.abs(bm1 / hm - 1).max() < 0.02)
    hn, bn = nearest_texels(s1.hnode.image, s1.edges, "head"), nearest_texels(s1.bnode.image, s1.edges, "body")
    check("Match (body): the texels at the seam, read one by one, agree too (within 2 levels)",
          np.abs(hn - bn).max() * 255 < 2.0, ((hn * 255).round(1).tolist(), (bn * 255).round(1).tolist()))
    check("Match (body): the body material shows a new image, the head's as before",
          s1.bnode.image != body_orig and NM.SUFFIX in s1.bnode.image.name and s1.hnode.image == head_orig
          and s1.bnode[NM.PROP_FROM] == body_orig.name and s1.bnode[NM.PROP_TO] == s1.bnode.image.name,
          (s1.bnode.image.name, s1.hnode.image.name))
    body_px1 = NM._pixels(s1.bnode.image)[..., :3]
    check("Match (body): the head's texture is untouched",
          np.array_equal(NM._pixels(s1.hnode.image)[..., :3], head_px0))
    far_unchanged("Match (body)", s1.bm, s1.bv, body_px0, body_px1)
    smooth("Match (body)", s1.bm, s1.bv, body_px0, body_px1, N.gains(hm, bm, "BODY")[1])
    saved = Path(bpy.path.abspath(s1.bnode.image.filepath))
    check("Match (body): the new texture is saved next to the .blend, in textures/",
          saved.is_file() and saved.parent == out / "textures", str(saved))
    check("Match removes Check's colours (they show the difference before)",
          N.owned_colours(head.data) is None and N.owned_colours(body.data) is None
          and head.data.get(N.PROP_COLOURS) is None)
    matched_body = s1.bnode.image.name

    # ------------------------------------------------------------------ undo, redo
    arm_name, body_orig_name = arm.name, body_orig.name     # undo makes the data anew: keep names, not objects
    bpy.ops.ed.undo_push(message="Match")
    bpy.ops.ed.undo()
    arm = bpy.data.objects[arm_name]
    st = ctx.scene.mfb_expr
    _, _, _, su = shown(arm)
    check("Ctrl+Z: the body shows its original texture again, unmarked",
          su.bnode.image.name == body_orig_name and su.bnode.get(NM.PROP_TO) is None, su.bnode.image.name)
    bpy.ops.ed.redo()
    arm = bpy.data.objects[arm_name]
    st = ctx.scene.mfb_expr
    lvr, _, _, sr = shown(arm)
    check("redo: the matched texture again, its pixels with it", sr.bnode.image.name == matched_body
          and lvr.max() < 1.5, (sr.bnode.image.name, lvr.max().round(2)))
    head, body = sr.head, sr.body
    head_orig, body_orig = sr.hnode.image, bpy.data.images[sr.bnode[NM.PROP_FROM]]     # undo made them anew

    # ------------------------------------------------------------------ Match, the head changes
    st.seam_match_side = "HEAD"
    err = run(bpy.ops.mfb.expr_neck_match)
    lv2, hm2, bm2, s2 = shown(arm)
    check("Match (head) runs", err is None, err or st.status)
    check("Match (head): starts from the originals: the body shows its own texture again, unmarked",
          s2.bnode.image == body_orig and s2.bnode.get(NM.PROP_TO) is None, s2.bnode.image.name)
    check("Match (head): the offset is gone at the seam, the head takes the body's tone",
          lv2.max() < 1.5 and np.allclose(bm2, bm, rtol=1e-6), lv2.max(0).round(2).tolist())
    head_px2 = NM._pixels(s2.hnode.image)[..., :3]
    check("Match (head): the head material shows a new image", s2.hnode.image != head_orig
          and s2.hnode[NM.PROP_FROM] == head_orig.name, s2.hnode.image.name)
    far_unchanged("Match (head)", s2.hm, s2.hv, head_px0, head_px2)
    smooth("Match (head)", s2.hm, s2.hv, head_px0, head_px2, N.gains(hm, bm, "HEAD")[0])
    if wrinkles:
        nodes = s2.hwrinkles
        ok = all(NM.SUFFIX in n.image.name and n.get(NM.PROP_FROM) for n in nodes)
        check(f"Match (head): the {len(nodes)} wrinkle colour maps take the same change", ok and len(nodes) == len(wrinkles),
              [n.image.name for n in nodes])
        n0 = nodes[0]
        far_unchanged(f"Match (head): wrinkle map {n0.name}", s2.hm, s2.hv, wrinkle_px0[n0.name],
                      NM._pixels(n0.image)[..., :3])
        print(f"[INFO] {st.status}")

    # ------------------------------------------------------------------ Match, both
    st.seam_match_side = "BOTH"
    err = run(bpy.ops.mfb.expr_neck_match)
    lv3, hm3, bm3, s3 = shown(arm)
    mid = np.sqrt(hm * bm)
    check("Match (both) runs, both change", err is None and NM.SUFFIX in s3.hnode.image.name
          and NM.SUFFIX in s3.bnode.image.name, err or st.status)
    check("Match (both): they meet halfway (the geometric mean of the two tones)",
          lv3.max() < 1.5 and np.abs(hm3 / mid - 1).max() < 0.02, (lv3.max().round(2), (hm3 / mid).mean(0).round(3)))
    files = sorted(p.name for p in (out / "textures").iterdir())
    check("each Match saves new files, none written twice", len(files) == len(set(files))
          and sum(f.startswith("body_color_neck_matched") for f in files) == 2, files)
    check("the painted textures on disk are never changed", all(file_sum(tex / n) == v for n, v in sums.items()))

    # ------------------------------------------------------------------ Restore
    err = run(bpy.ops.mfb.expr_neck_restore)
    _, _, _, s4 = shown(arm)
    check("Restore: the originals show again, no mark left", err is None and s4.hnode.image == head_orig
          and s4.bnode.image == body_orig and all(n.get(NM.PROP_TO) is None for n in [s4.hnode, s4.bnode, *s4.hwrinkles])
          and all(NM.SUFFIX not in n.image.name for n in s4.hwrinkles), err or st.status)
    check("Restore: the matched textures stay in the file", all(
        bpy.data.images.get(n) for n in (matched_body,)))
    err = run(bpy.ops.mfb.expr_neck_restore)
    check("Restore again: nothing to restore, said", err is not None and "No texture" in err, err)

    # ------------------------------------------------------------------ refused
    s4.bnode.image = bpy.data.images[matched_body]            # a node marked, then given another image by hand
    s4.bnode[NM.PROP_FROM], s4.bnode[NM.PROP_TO] = body_orig.name, "gone image"
    err = run(bpy.ops.mfb.expr_neck_match)
    _, _, _, s5 = shown(arm)
    check("an image the user put in the node since counts as the original", err is None
          and s5.bnode[NM.PROP_FROM] == matched_body, err or s5.bnode.get(NM.PROP_FROM))
    run(bpy.ops.mfb.expr_neck_restore)
    solo = assemble(AssembleOptions(head_dna=head_path, name="Solo", lods={0}, face_board=False, blend_shapes=False,
                                    textures=str(tex)))["armatures"]["head"]
    st.armature = solo
    images = len(bpy.data.images)
    for op in (bpy.ops.mfb.expr_neck_check, bpy.ops.mfb.expr_neck_match):
        err = run(op)
        check(f"{op.idname_py()} on a head without a body: refused, saying why, nothing made",
              err is not None and "has no body" in err and len(bpy.data.images) == images, err)
    bare = assemble(AssembleOptions(head_dna=head_path, body_dna=body_path, name="Bare", lods={0}, face_board=False,
                                    blend_shapes=False, materials=False))["armatures"]["head"]
    st.armature = bare
    err = run(bpy.ops.mfb.expr_neck_match)
    check("Match on a character without materials: refused, saying why", err is not None and "material" in err, err)
except Exception:
    traceback.print_exc()
    results.append(False)

passed = sum(results)
print(f"\n{passed}/{len(results)} passed")
sys.exit(0 if results and all(results) else 1)
