"""Headless test of the tools that repaint a character's skin textures, one over another: Neck Seam Match, Nails and
Palms, Hand Detail, Wrinkle Map Baker, Transfer Texture and the Unreal Look.

blender -b --factory-startup --python tests/blender_texture_order_test.py -- <ArchetypeDNA folder> <out_dir> [case ...]

In whatever order they run, run again and are undone, the textures show what one run of each tool that is on gives;
also after the file was saved and opened, and in a file an older version saved. A second character with the same name
keeps out of the first one's materials; the Unreal Look's preview material is never the one changed or exported; 16-bit
textures bake to the same colours and stay 16-bit.
"""
import sys
from pathlib import Path

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _character import arguments, character, check, fresh, op, run, select, temp  # noqa: E402
from mfb.blender import (expression_ui as XU, export_ue, hand_detail as HD, look, materials, meshio as MIO,  # noqa: E402
                         neck_match as NM, penetration, texture_marks as TM, texture_transfer as TT, wrinkle_baker as WB)
from mfb.core import texture  # noqa: E402

(arch, out), only = arguments(2)
ctx = bpy.context
SIZE = 512
V, U = np.mgrid[0:SIZE, 0:SIZE] / SIZE
WAVE = 0.02 * np.stack([U, V, U], 2)


def png(folder, name, rgb, bits=8) -> None:
    pixels = np.ones((SIZE, SIZE, 4), np.float32)
    pixels[..., :3] = rgb
    img = bpy.data.images.new(name, SIZE, SIZE, float_buffer=bits == 16)
    img.pixels.foreach_set(pixels.ravel())
    img.filepath_raw, img.file_format = str(folder / f"{name}.png"), "PNG"
    if bits == 16:
        s = ctx.scene.render.image_settings
        s.file_format, s.color_mode, s.color_depth = "PNG", "RGBA", "16"
        img.save_render(img.filepath_raw)
    else:
        img.save()
    bpy.data.images.remove(img)


def start(bits=8):
    """(the .blend file's folder, its folder of stand-in skin textures)."""
    fresh()
    folder = temp(out)
    maps = folder / "maps"
    maps.mkdir()
    ctx.scene.view_settings.view_transform = "Standard"
    png(maps, "head_color", np.float32([0.72, 0.53, 0.46]) + WAVE)
    png(maps, "body_color", np.float32([0.62, 0.45, 0.41]) + WAVE, bits)
    png(maps, "body_normal", np.float32([0.5, 0.5, 1.0]))
    png(maps, "body_cavity", np.float32([0.2, 0.3, 0.6]))
    bpy.ops.wm.save_as_mainfile(filepath=str(folder / "t.blend"))
    return folder, maps


def build(maps, name="T"):
    return character(arch, name, materials=True, textures=str(maps), lights=False)


def body_of(arms):
    return penetration._lod0([arms["body"]], "body")[0]


def skins(arms):
    """The materials of the head and the body."""
    return [penetration._lod0([arms[p]], p)[0].active_material for p in ("head", "body")]


def shown(mat):
    """The image the skin's base colour shows."""
    socket = TT._from(TT._surface(mat).inputs["Base Color"])
    while socket is not None and socket.node.type in ("MIX", "VECT_MATH"):
        socket = TT._from(socket.node.inputs["A" if socket.node.type == "MIX" else 0])
    return socket.node.image if socket else None


def pixels(img) -> np.ndarray:
    w, h = img.size
    p = np.empty(w * h * img.channels, np.float32)
    img.pixels.foreach_get(p)
    return p.reshape(h, w, img.channels)[..., :3].copy()


def levels(a, b) -> float:
    """How far two textures are apart at most, of 255."""
    return float(np.abs(a - b).max() * 255)


def reopen() -> None:
    bpy.ops.wm.save_mainfile()
    bpy.ops.wm.open_mainfile(filepath=bpy.data.filepath)


def nails(arms, colour=(0.6, 0.0, 0.02)):
    select(arms["body"])
    st = ctx.scene.mfb_nails
    st.fingernails, st.style, st.colour = True, "PLAIN", colour
    return op("nails_apply")


def neck(arms, side="BODY", band=3.0):
    ctx.scene.mfb_expr.armature = arms["head"]
    return NM.match(ctx, arms["head"], side, band)


def paint_hands(arms, colour=(0.1, 0.3, 0.9), alpha=1.0):
    """Sculpt Hand Detail, paint the whole copy, bake."""
    ctx.scene.mfb_body.armature = arms["body"]
    select(arms["body"])
    st = ctx.scene.mfb_hands
    st.levels, st.hands, st.size = 1, "BOTH", "TEXTURE"
    done, why = op("hands_sculpt")
    if not done:
        return done, why
    layer = ctx.active_object.data.color_attributes[HD.PAINT]
    values = np.ones((len(layer.data), 4), np.float32)
    values[:] = [alpha * c for c in (*colour, 1.0)]
    layer.data.foreach_set("color", values.ravel())
    return op("hands_bake")


def refused(call, *args) -> str:
    try:
        call(*args)
    except Exception as exc:
        if type(exc).__name__ != "Refused":
            raise
        return str(exc)
    return ""


def neck_match_after_reopening():
    _folder, maps = start()
    arms = build(maps)
    mats = skins(arms)
    own = [(shown(m).name, pixels(shown(m)), m.name) for m in mats]
    neck(arms, "BOTH", 5.0)
    wide = [pixels(shown(m)) for m in mats]
    NM.restore(*mats)
    check("Restore takes back the fake user Match gave the originals", not any(shown(m).use_fake_user for m in mats))
    neck(arms, "BOTH")
    check("Neck Seam Match shows textures of its own", all(shown(m).name != n for m, (n, _, _) in zip(mats, own)))

    def opened(label, broken=None):
        reopen()
        mats = [bpy.data.materials[n] for _, _, n in own]
        if broken:
            broken(mats)
            reopen()
            mats = [bpy.data.materials[n] for _, _, n in own]
            check(f"{label}: the originals aren't in the file", not any(n in bpy.data.images for n, _, _ in own))
        return mats

    def restored(label, mats):
        done = NM.restore(*mats)
        check(f"{label}: Restore shows the originals", done == 2 and all(
            levels(pixels(shown(m)), px) < 0.1 and Path(shown(m).filepath).name == n
            for m, (n, px, _) in zip(mats, own)), [shown(m).name for m in mats])

    def head():
        return {"head": next(o for o in bpy.data.objects if o.type == "ARMATURE" and XU._head_mesh(o) is not None)}

    mats = opened("saved and opened again")
    neck(head(), "BOTH", 5.0)
    check("saved and opened again, Match with another band starts from the originals",
          max(levels(pixels(shown(m)), w) for m, w in zip(mats, wide)) < 0.1)
    restored("saved and opened again", mats)

    def drop(mats, paths=True):
        for m in mats:
            for n in m.node_tree.nodes:
                if n.type == "TEX_IMAGE" and n.get(TM.NECK_FROM):
                    bpy.data.images[n[TM.NECK_FROM]].use_fake_user = False
                    if not paths:
                        del n[TM.NECK_PATH]
    neck(head(), "BOTH")
    restored("without their fake user", opened("without their fake user", drop))
    neck(head(), "BOTH")
    mats = opened("saved by an older version", lambda mats: drop(mats, False))
    neck(head(), "BOTH", 5.0)
    check("saved by an older version: Match starts from the originals",
          max(levels(pixels(shown(m)), w) for m, w in zip(mats, wide)) < 0.1)
    neck(head(), "BOTH")
    restored("saved by an older version", opened("saved by an older version", lambda mats: drop(mats, False)))


def neck_match_and_painted_hands():
    _folder, maps = start()
    arms = build(maps)
    mat = body_of(arms).active_material
    own = pixels(shown(mat))
    neck(arms)
    matched = pixels(shown(mat))
    paint_hands(arms)
    both = pixels(shown(mat))
    NM.restore(mat)
    hands = pixels(shown(mat))
    hand, tone = (np.abs(a - matched).max(2) > 0 for a in (both, own))
    where = hand & ~tone                    # a few texels on the edges of the UV islands take both
    check("Neck Restore under the hands takes the match away and keeps the hands", where.sum() > 100
          and levels(hands[where], both[where]) < 0.1 and levels(hands[~hand], own[~hand]) < 0.1,
          f"{int((hand & tone).sum())} texels took both")
    neck(arms)
    check("a match under the hands gives what it gave before them", levels(pixels(shown(mat)), both) < 0.1)
    HD.restore(mat)
    check("the hands restored: the match stays", levels(pixels(shown(mat)), matched) < 0.1)
    NM.restore(mat)
    check("both restored: the body's own texture", shown(mat).name == "body_color.png")


def nails_over_neck_match():
    _folder, maps = start()
    arms = build(maps)
    mat = body_of(arms).active_material
    nails(arms)
    alone = pixels(shown(mat))
    op("nails_restore")
    neck(arms)
    done, why = nails(arms)
    both = pixels(shown(mat))
    check("nails go over a neck match", done and levels(both, alone) > 5, why)
    NM.restore(mat)
    check("Neck Restore under the nails keeps them", levels(pixels(shown(mat)), alone) < 0.1)
    neck(arms)
    check("a match under the nails gives the nails over the match", levels(pixels(shown(mat)), both) < 0.1)
    op("nails_restore")
    check("the nails restored: the match stays", TM.is_matched(TT._chain(mat)[3]))
    NM.restore(mat)
    check("both restored: the body's own texture", shown(mat).name == "body_color.png", shown(mat).name)


def nails_and_painted_hands():
    red, blue = (0.6, 0.0, 0.02), (0.02, 0.0, 0.6)
    _folder, maps = start()
    arms = build(maps)
    mat = body_of(arms).active_material
    own = pixels(shown(mat))
    nails(arms, blue)
    blue_alone = pixels(shown(mat))
    nails(arms, red)
    red_alone = pixels(shown(mat))
    paint_hands(arms, alpha=0.5)
    red_hands = pixels(shown(mat))
    nails(arms, blue)
    blue_hands = pixels(shown(mat))
    done, why = op("nails_restore")
    hands = pixels(shown(mat))
    nail = np.unravel_index(np.abs(red_alone - own).max(2).argmax(), own.shape[:2])
    skin = np.unravel_index((np.abs(hands - own).max(2) - 9 * np.abs(red_alone - own).max(2)).argmax(), own.shape[:2])
    check("Nails, Bake painted hands, Restore the nails: the hands stay painted", done
          and levels(hands[skin], own[skin]) > 20, why)
    check("Nails red, Bake: red nails on painted hands", levels(red_hands[nail], red_alone[nail]) < 3
          and levels(red_hands[skin], hands[skin]) < 0.1, (red_hands[nail], red_alone[nail]))
    check("...Nails blue: blue nails on painted hands", levels(blue_hands[nail], blue_alone[nail]) < 3
          and levels(blue_hands[skin], hands[skin]) < 0.1, (blue_hands[nail], blue_alone[nail]))
    nails(arms, blue)
    check("the same with the hands baked before the nails", levels(pixels(shown(mat)), blue_hands) < 0.1)
    done, why = op("hands_bake")
    check("...and baked again: the paint isn't there twice", done and levels(pixels(shown(mat)), blue_hands) < 0.1, why)
    st = ctx.scene.mfb_nails
    st.style, st.colour = "FRENCH", red                     # the panel has moved on: the nails are painted as they were
    done, why = op("hands_restore")
    check("Restore Body Textures: blue nails on the body's own skin", done
          and levels(pixels(shown(mat)), blue_alone) < 0.1, why)
    rec = {k: v for k, v in mat["mfb_nails"].items() if k != "settings"}
    mat["mfb_nails"], before = rec, shown(mat).name         # as an older version recorded them
    done, why = op("hands_bake")
    check("nails of an older version: Bake asks for Apply first, and changes nothing", not done and "Apply" in why
          and shown(mat).name == before, why)
    nails(arms, blue)
    done, why = op("hands_bake")
    check("...then bakes", done and levels(pixels(shown(mat)), blue_hands) < 0.1, why)


def wrinkle_maps_and_neck_match():
    _folder, maps = start()
    for k in (1, 2, 3):
        png(maps, f"head_cm{k}_color", np.float32([0.6, 0.42, 0.36]) + WAVE)
        png(maps, f"head_wm{k}_normal", np.float32([0.5, 0.5, 1.0]))
    for m in {v[0] for v in materials.wrinkle_masks().values()}:
        png(maps, m, np.float32([1.0, 1.0, 1.0]))
    arms = build(maps)
    head = XU._head_mesh(arms["head"])
    mat = head.active_material
    st, wst = ctx.scene.mfb_expr, ctx.scene.mfb_wrinkles
    st.armature, st.mode = arms["head"], "EXPRESSION"
    op("expr_refresh")
    st.expr_index = [e.name for e in st.expressions].index("jawOpen")
    wst.levels, wst.size, wst.colour, wst.darken = 1, "1024", True, 2.0
    done, why = op("wrinkle_sculpt")
    sculpt = ctx.active_object
    me = sculpt.data
    co, height = MIO.positions(me, np.float64), np.ptp(MIO.positions(me, np.float64)[:, 2])
    MIO.set_positions(me, co + MIO.vertex_normals(me, np.float64) * (
        0.004 * height * np.sin(2 * np.pi * co[:, 2] / (0.03 * height)))[:, None])
    me.update()
    node = WB.layer_nodes(mat)["head_cm1_color"]

    def bake():
        select(sculpt)
        return op("wrinkle_bake")

    own_image, own = node.image, pixels(node.image)
    root = look.characters(ctx.scene)[0]
    look.turn_on(root, ctx.scene)
    done, why = bake()
    look.turn_off(root)
    check("Bake is refused while the Unreal Look is on, and changes nothing", not done and "Unreal Look" in why
          and node.image == own_image, why)
    neck(arms, "HEAD")
    matched = pixels(node.image)
    done, why = bake()
    both = pixels(node.image)
    in_both = (np.abs(matched - own).max(2) > 0.02) & (np.abs(both - matched).max(2) > 0.02)
    check("the match and the bake change some of the same texels", done and in_both.sum() > 100,
          f"{int(in_both.sum())} {why}")
    neck(arms, "HEAD")
    check("Match, Bake, Match: the tone changes once", levels(pixels(node.image), both) < 2.1,
          f"{levels(pixels(node.image), both):.1f}")
    NM.restore(mat)
    baked = pixels(node.image)
    outside = np.abs(both - matched).max(2) == 0
    check("...Neck Restore: the bake alone, nothing of the match left", levels(baked[outside], own[outside]) < 0.1)
    WB.restore(mat)
    check("...Restore Wrinkle Maps: the map as it was", node.image == own_image)
    bake()
    alone = pixels(node.image)
    check("a bake alone gives the same", levels(alone, baked) < 2.1, f"{levels(alone, baked):.1f}")
    neck(arms, "HEAD")
    check("Bake, Match: the same as Match, Bake", levels(pixels(node.image), both) < 2.1,
          f"{levels(pixels(node.image), both):.1f}")
    done, why = bake()
    check("Bake, Match, Bake again: the creases aren't there twice", done and levels(pixels(node.image), both) < 2.1,
          f"{levels(pixels(node.image), both):.1f} {why}")
    WB.restore(mat)
    check("...Restore Wrinkle Maps: the match stays", levels(pixels(node.image), matched) < 0.1)
    NM.restore(mat)
    check("...Neck Restore: the map as it was", node.image == own_image)

    for undo in ("wrinkles", "bake", "neck"):
        bake()
        under = node.image
        over = bpy.data.images.new("old_neck_matched", SIZE, SIZE)          # an older version: the match on top
        over.pixels.foreach_set(np.concatenate([both, np.ones((SIZE, SIZE, 1), np.float32)], 2).ravel())
        node.image, node[TM.NECK_FROM], node[TM.NECK_TO] = over, under.name, over.name
        if undo == "wrinkles":
            WB.restore(mat)
            check("a match an older version made over a bake: Restore Wrinkle Maps leaves the match",
                  levels(pixels(node.image), matched) < 2.1, f"{levels(pixels(node.image), matched):.1f}")
        elif undo == "bake":
            bake()
            check("...Bake again doesn't double the creases", levels(pixels(node.image), both) < 2.1,
                  f"{levels(pixels(node.image), both):.1f}")
        NM.restore(mat)
        if undo == "neck":
            check("...Neck Restore leaves the bake", node.image == under)
        WB.restore(mat)
        check(f"...and all is restored ({undo} first)", node.image == own_image, node.image.name)


def two_characters_one_name():
    _folder, maps = start()
    first = build(maps, "Ada")
    nails(first)
    mat, name = body_of(first).active_material, shown(body_of(first).active_material).name
    second = build(maps, "Ada")
    check("a second character named Ada has materials of its own, and the first keeps its nails",
          body_of(second).active_material != mat and shown(body_of(first).active_material).name == name,
          f"{mat.name}, {body_of(second).active_material.name}")


def under_the_unreal_look():
    folder, maps = start()
    arms = build(maps)
    mat = body_of(arms).active_material
    root = next(c for c in look.characters(ctx.scene))
    look.turn_on(root, ctx.scene)
    preview = body_of(arms).active_material
    state = shown(mat).name
    for label, (done, why) in (("Nails and Palms", nails(arms)), ("Hand Detail", paint_hands(arms))):
        check(f"{label} is refused on the Unreal Look's preview material", not done and "Unreal Look" in why, why)
    ctx.scene.mfb_expr.armature = arms["head"]
    why = refused(NM.match, ctx, arms["head"], "BOTH", 3.0)
    check("Neck Seam Match is refused on the preview material", "Unreal Look" in why, why)
    select(arms["head"])
    done, why = op("expr_texture_transfer")
    check("Transfer Texture is refused on the preview material", not done and "Unreal Look" in why, why)
    why = refused(NM.restore, preview) if preview != mat else "the same material"
    check("the character's own material is left alone", preview != mat and shown(mat).name == state, why)
    look.turn_off(root)
    done, why = nails(arms)
    check("with the look off the nails go on", done and mat.get("mfb_nails") is not None, why)
    pictures = {}
    for on in (False, True):
        target = folder / f"look_{on}"
        target.mkdir()
        if on:
            look.turn_on(root, ctx.scene)
        export_ue.export_unreal(ctx, arms["body"], target, animation=False, dna=False)
        pictures[on] = sorted(p.name for p in target.glob("*.png"))
    check("Export to Unreal writes the nails' textures with the look on as with it off",
          pictures[False] and pictures[True] == pictures[False], pictures)


def sixteen_bit_colour():
    for bits in (8, 16):
        _folder, maps = start(bits)
        arms = build(maps)
        mat = body_of(arms).active_material
        img = shown(mat)
        before = texture.linear_to_srgb(pixels(img)) if img.is_float else pixels(img)
        done, why = paint_hands(arms)
        after = texture.linear_to_srgb(pixels(shown(mat))) if shown(mat).is_float else pixels(shown(mat))
        moved = np.abs(np.median(after, (0, 1)) - np.median(before, (0, 1))).max()
        check(f"painted hands on a {bits}-bit base colour leave the rest of the skin as it was",
              done and img.is_float == shown(mat).is_float == (bits == 16) and moved < 0.02, f"{moved:.3f} {why}")


def sixteen_bit_normal_map():
    """A slope of 6 levels of 255 across the map: 8 bits hold it in 7 steps, 16 bits smoothly."""
    for saved in (True, False):
        _folder, maps = start()
        slope = np.float32([0.5, 0.5, 1.0]) + np.stack([6 / 255 * U, 0 * U, 0 * U], 2).astype(np.float32)
        rgba = np.concatenate([slope, np.ones((SIZE, SIZE, 1), np.float32)], 2)
        (maps / "body_normal.png").write_bytes(texture.png16(rgba))
        if not saved:
            bpy.ops.wm.read_homefile(use_empty=True, use_factory_startup=True)
            fresh()
        arms = build(maps)
        mat = body_of(arms).active_material
        done, why = paint_hands(arms)
        img = HD.texture_nodes(mat)["normal"].image
        row = pixels(img)[SIZE // 2, :, 0]
        where = "saved beside the .blend" if saved else "packed"
        check(f"a 16-bit normal map stays 16-bit ({where})", done and img.is_float and img.name.endswith("_hands")
              and levels(pixels(img), slope) < 0.6 and len(np.unique(row)) > 400
              and bool(img.packed_file) != saved, f"{len(np.unique(row))} steps, {levels(pixels(img), slope):.2f} {why}")
        if not saved:
            bpy.ops.wm.save_as_mainfile(filepath=str(_folder / "t.blend"))
        name = img.name
        reopen()
        check("...also after the file is opened again", levels(pixels(bpy.data.images[name]), slope) < 0.6)


run((neck_match_after_reopening, neck_match_and_painted_hands, nails_over_neck_match, nails_and_painted_hands,
     wrinkle_maps_and_neck_match, two_characters_one_name, under_the_unreal_look, sixteen_bit_colour,
     sixteen_bit_normal_map), only)
