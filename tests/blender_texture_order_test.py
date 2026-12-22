"""Headless test of the tools that repaint a character's skin textures, one over another: Neck Seam Match, Nails and
Palms, Hand Detail, Wrinkle Map Baker, Transfer Texture and the Unreal Look.

blender -b --factory-startup --python tests/blender_texture_order_test.py -- <ArchetypeDNA folder> <out_dir> [case ...]

Undoing them gives the character's own textures back, in the order that can, also after the file was saved and
opened; nails applied again keep painted hands; a second character with the same name keeps out of the first one's
materials; the Unreal Look's preview material is never the one changed or exported; a 16-bit base colour bakes to the
same colours.
"""
import sys
from pathlib import Path

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _character import arguments, character, check, fresh, op, run, select, temp  # noqa: E402
from mfb.blender import (export_ue, hand_detail as HD, look, neck_match as NM, penetration,  # noqa: E402
                         texture_transfer as TT)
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


def shown(mat):
    """The image the skin's base colour shows."""
    socket = TT._from(TT._surface(mat).inputs["Base Color"])
    while socket is not None and socket.node.type == "MIX":
        socket = TT._from(socket.node.inputs["A"])
    return socket.node.image if socket else None


def pixels(img) -> np.ndarray:
    w, h = img.size
    p = np.empty(w * h * img.channels, np.float32)
    img.pixels.foreach_get(p)
    return p.reshape(h, w, img.channels)[..., :3].copy()


def nails(arms):
    select(arms["body"])
    st = ctx.scene.mfb_nails
    st.fingernails, st.style, st.colour = True, "PLAIN", (0.6, 0.0, 0.02)
    return op("nails_apply")


def neck(arms):
    ctx.scene.mfb_expr.armature = arms["head"]
    return NM.match(ctx, arms["head"], "BODY", 3.0)


def paint_hands(arms, colour=(0.1, 0.3, 0.9)):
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
    values[:, :3] = colour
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
    mat = body_of(arms).active_material
    name, before = shown(mat).name, pixels(shown(mat))
    neck(arms)
    check("Neck Seam Match shows a texture of its own", shown(mat).name != name, shown(mat).name)
    bpy.ops.wm.save_mainfile()
    bpy.ops.wm.open_mainfile(filepath=bpy.data.filepath)
    mat = bpy.data.materials["T_body"]
    NM.restore(mat)
    check("saved and opened again, Restore still gives the body's own texture back", shown(mat).name == name
          and np.abs(pixels(shown(mat)) - before).max() < 0.01, shown(mat).name)


def painted_hands_over_neck_match():
    _folder, maps = start()
    arms = build(maps)
    mat = body_of(arms).active_material
    name = shown(mat).name
    neck(arms)
    done, why = paint_hands(arms)
    check("Hand Detail bakes over a neck match", done, why)
    over = shown(mat).name
    why = refused(NM.restore, mat)
    check("Neck Restore under the hands is refused, and says what goes first", "Hand Detail" in why
          and shown(mat).name == over, why)
    HD.restore(mat)
    NM.restore(mat)
    check("hands first, then the neck: the body's own texture is back", shown(mat).name == name, shown(mat).name)


def nails_over_neck_match():
    _folder, maps = start()
    arms = build(maps)
    mat = body_of(arms).active_material
    name = shown(mat).name
    neck(arms)
    done, why = nails(arms)
    check("nails go over a neck match", done, why)
    why = refused(NM.restore, mat)
    check("Neck Restore under the nails is refused", bool(why), why)
    done, _ = op("nails_restore")
    NM.restore(mat)
    check("nails first, then the neck: the body's own texture is back", done and shown(mat).name == name,
          shown(mat).name)


def nails_again_keep_painted_hands():
    _folder, maps = start()
    arms = build(maps)
    mat = body_of(arms).active_material
    nails(arms)
    before = pixels(shown(mat))
    paint_hands(arms)
    after = pixels(shown(mat))
    painted = np.abs(after - before).max(2) > 0.05
    nails(arms)
    again = pixels(shown(mat))
    kept = (np.abs(again - after)[painted].max(1) < 0.05).mean() if painted.any() else 0
    check("nails applied again keep the painted hands", painted.sum() > 100 and kept > 0.9,
          f"{100 * kept:.0f}% of {int(painted.sum())} painted texels")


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
        after = pixels(shown(mat))
        moved = np.abs(np.median(after, (0, 1)) - np.median(before, (0, 1))).max()
        check(f"painted hands on a {bits}-bit base colour leave the rest of the skin as it was",
              done and img.is_float == (bits == 16) and moved < 0.02, f"{moved:.3f} {why}")


run((neck_match_after_reopening, painted_hands_over_neck_match, nails_over_neck_match,
     nails_again_keep_painted_hands, two_characters_one_name, under_the_unreal_look, sixteen_bit_colour), only)
