"""Headless test of the hair tools on the archetype: all the strands of a hair object, where it was made, in any units.

blender -b --factory-startup --python tests/blender_hair_fixes_test.py -- <ArchetypeDNA folder> <out_dir> [case ...]

Hair that shows half its strands in the viewport gives cards, a saved style, a check and a hat copy with all of them;
hair on a turned head gives guides, cards and a binding mesh at rest, and Hat Hair says why it can't; hair refit to
another character follows that one, and growing on the first leaves it there; detaching hair leaves the eyelashes
their rest position; widths, cards and card files are the same size in a scene in centimetres; growing again keeps
the material.
"""
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils.kdtree import KDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _character import (MIO, arguments, character, check, fresh, op, roots, run, select, strands, temp,  # noqa: E402
                        turn)
from mfb.blender import bind, hair_cards  # noqa: E402
from mfb.groom import (attach, binding, check as groom_check, export as gexport, grow as G, hat_hair,  # noqa: E402
                       styles, ui as gui)

(arch, out), only = arguments(2)
ctx = bpy.context


def build(name="C", **kw):
    fresh()
    return character(arch, name, **kw)["body"]


def head_of(arm):
    return bind.character_mesh(arm, "head")


def hairs():
    return [o for o in ctx.scene.objects if o.type == "CURVES"]


def grow(arm, style="BROWS_SHORT", share=1.0):
    st = ctx.scene.mfb_grow
    st.armature, st.style, st.viewport_share = arm, style, share
    old = set(hairs())
    done, why = op("groom_grow")
    made = [o for o in hairs() if o not in old]
    check(f"{style} grows on {arm.name}", done and len(made) == 1, why)
    return made[0]


def attached(arm, style="BROWS_SHORT", share=1.0):
    hair = grow(arm, style, share)
    select(hair, arm)
    done, why = op("groom_attach", skin="HEAD")
    check("and is attached to the head", done, why)
    return hair


def gap_mm(a, b) -> float:
    """The largest distance from a point of `a` to the nearest of `b`, in mm."""
    tree = KDTree(len(b))
    for i, p in enumerate(b):
        tree.insert(p, i)
    tree.balance()
    return max(tree.find(p)[2] for p in a) * 1000


def hat_over(arm):
    """A dome over the head, 3 cm off it."""
    points = [head_of(arm).matrix_world @ v.co for v in head_of(arm).data.vertices]
    top = max(p.z for p in points)
    centre = sum((p.y for p in points if p.z > top - 0.05)) / sum(1 for p in points if p.z > top - 0.05)
    bpy.ops.mesh.primitive_uv_sphere_add(segments=48, ring_count=32, radius=0.125, location=(0, centre, top - 0.095))
    hat = ctx.object
    hat.name = "Hat"
    return hat


def every_strand():
    arm = build()
    hair = grow(arm, share=0.5)
    n = len(hair.data.curves)
    check("half the strands show", len(roots(hair)) < 0.6 * n, f"{len(roots(hair))} of {n}")
    read, seen = hair_cards.read_strands, []
    hair_cards.read_strands = lambda *a, **k: seen.append(read(*a, **k)) or seen[-1]
    try:
        select(hair)
        done, why = op("hair_cards_make")
    finally:
        hair_cards.read_strands = read
    check("Make Cards uses them all", done and len(seen[0][0].sizes) == n, why or len(seen[0][0].sizes))
    style, *_ = styles.make_style(ctx, [hair], "All", arm)
    check("so does a saved style", sum(len(p.sizes) for p in style.parts) == n)
    counted, inner = [], groom_check._run

    def count(context, entries, *args):
        counted.append([len(roots(e.obj)) for e in entries])
        return inner(context, entries, *args)
    groom_check._run = count
    try:
        select(hair)
        op("groom_check")
    finally:
        groom_check._run = inner
    check("and Groom Check", counted and n in counted[0], counted)
    check("the viewport still shows half after them", len(roots(hair)) < 0.6 * n)


def hat_on_shown_half():
    arm = build()
    hair = attached(arm, "SCALP_SHORT", share=0.5)
    n = len(hair.data.curves)
    hat = hat_over(arm)
    gui.refresh(ctx)
    row = next(it for it in ctx.scene.mfb_groom.items if it.obj == hair)
    row.group_id, row.group_name = 7, "scalp"
    select(hat, hair)
    done, why = op("groom_hat_hair", remove_hidden=False)
    copy = next((o for o in hairs() if o.name == hair.name + hat_hair.SUFFIX), None)
    check("Hat Hair copies every strand, not the shown half", done and copy and len(copy.data.curves) == n,
          why or (copy and len(copy.data.curves)))
    if copy is None:
        return
    check("the copy keeps its attachment to the head", [m.type for m in copy.modifiers] == [m.type for m in
                                                                                         hair.modifiers])
    rows = {it.obj: it for it in ctx.scene.mfb_groom.items if it.obj}
    check("the Groom Exporter has the copy in the hair's group", rows[copy].group_id == 7
          and rows[copy].group_name == "scalp", (rows[copy].group_id, rows[copy].group_name))
    check("Grow Hair takes the hair for its own, not the copy", G.PROP_GROW in hair and G.PROP_GROW not in copy)
    bpy.data.objects.remove(copy)
    hair.hide_set(False)
    turn(arm, {"head": (0, 0, 40)})
    before = len(hairs())
    select(hat, hair)
    done, why = op("groom_hat_hair", remove_hidden=False)
    check("on a turned head Hat Hair is refused: its copy would keep the pose", not done and "rest" in why
          and len(hairs()) == before, why)


def at_rest():
    arm = build()
    hair = attached(arm, "SCALP_SHORT")
    rest = roots(hair)
    turn(arm, {"head": (0, 0, 40)})
    check("the hair turns with the head", np.abs(roots(hair) - rest).max() > 0.02)
    select(hair)
    done, why = op("groom_make_guides")
    guides = next((o for o in hairs() if o != hair), None)
    check("Make Guides on a turned head", done and guides is not None, why)
    if guides is not None:
        with attach.at_rest([hair, guides]):
            far = gap_mm(roots(guides), roots(hair))
        check("the guides export where the hair does, at rest", far < 1, f"{far:.2f} mm")
    select(hair)
    done, why = op("hair_cards_make")
    cards = hair_cards.cards_of(hair)
    middle = np.array([c.matrix_world @ v.co for c in cards[:1] for v in c.data.vertices]).mean(0)
    with attach.at_rest([hair]):
        off = np.linalg.norm(middle - strands(hair)[0].mean(0)) * 1000
    check("so are the cards", done and off < 15, f"{off:.1f} mm between the middles {why}")
    skin = head_of(arm)
    gui.refresh(ctx)
    entries = [e for e in gui.entries_from_settings(ctx.scene.mfb_groom) if e.obj == hair]
    check("hair attached to the head counts as written at rest", entries and binding._rest(entries))
    mesh = binding._world_mesh(skin, ctx.evaluated_depsgraph_get(), rest=True)
    made = np.array([v.co for v in mesh.vertices])
    basis = MIO.basis_positions(skin.data)
    world = np.array(skin.matrix_world)
    check("the binding's source mesh is the head at rest, as the groom is",
          np.abs(made - (basis @ world[:3, :3].T + world[:3, 3])).max() < 1e-5)
    bpy.data.meshes.remove(mesh)


def refit_to_another():
    first = build("A")
    second = character(arch, "B")["body"]
    second.location.x = 1
    ctx.view_layer.update()
    hair = attached(first)
    select(hair)
    done, why = op("refit_groom", source_kind="CHARACTER", source=first.name, target=second.name, result="REPLACE")
    check("the hair is refit to the other character", done and hair.data.surface == head_of(second), why)
    head = head_of(second)
    before = roots(hair)
    turn(second, {"head": (0, 0, 40)})
    skin = head.evaluated_get(ctx.evaluated_depsgraph_get()).to_mesh()
    far = gap_mm(roots(hair), [head.matrix_world @ v.co for v in skin.vertices])
    check("it follows that one's head", np.abs(roots(hair) - before).max() > 0.02 and far < 8, f"{far:.1f} mm off it")
    turn(second, {"head": (0, 0, 0)})
    again = grow(first)
    check("growing the style on the first character leaves it", hair.name in bpy.data.objects
          and hair.data.surface == head_of(second) and again != hair)


def detach_keeps_lashes():
    arm = build()
    hair = attached(arm)
    head = head_of(arm)
    select(arm)
    done, why = op("make_eyelashes")
    check("eyelashes are made on the same head", done and head.add_rest_position_attribute, why)
    select(hair)
    done, why = op("groom_detach")
    check("detaching the brows leaves the rest position the lashes use", done and head.add_rest_position_attribute,
          why)
    select(arm)
    done, why = op("remove_eyelashes")
    check("it goes with the last hair that uses it", done and not head.add_rest_position_attribute, why)
    select(arm)
    op("make_eyelashes")
    select(hair, arm)
    op("groom_attach", skin="HEAD")
    select(arm)
    op("remove_eyelashes")
    check("the other way round, the brows keep it", head.add_rest_position_attribute)
    select(hair)
    op("groom_detach")
    check("and give it back", not head.add_rest_position_attribute)


def centimetres():
    seen = {}
    for metres in (True, False):
        arm = build(metres=metres)
        mm = 1000 * ctx.scene.unit_settings.scale_length
        hair = grow(arm)
        grown = max(p.radius for p in hair.data.points) * 2 * mm
        hair.mfb_strand_look.use_width = True
        select(hair)
        op("strand_look_apply")
        look = max(p.radius for p in hair.data.points) * 2 * mm
        folder = temp(out)
        op("hair_cards_make")
        card = max(hair_cards.cards_of(hair)[0].dimensions) * mm
        done, why = op("hair_cards_export", directory=str(folder))
        check("the cards are written", done, why)
        old = set(bpy.data.objects)
        bpy.ops.import_scene.fbx(filepath=str(next(folder.rglob("*.fbx"))))
        mesh = next(o for o in bpy.data.objects if o not in old and o.type == "MESH")
        span = np.ptp(np.array([v.co for v in mesh.data.vertices]), axis=0).max()
        hair.data.attributes.remove(hair.data.attributes["radius"])
        read = gexport.read_hair(hair, ctx.evaluated_depsgraph_get(), gexport.ExportOptions(),
                                 gexport.ExportReport(""))
        seen[metres] = np.array([grown, look, card, span, read.radius.max() * 2 * mm])
    ratio = seen[False] / seen[True]
    for i, label in enumerate(("grown strands", "Strand Look's width", "a card", "a card in its FBX file",
                               "the exporter's default width")):
        check(f"{label}: the same size in a scene in centimetres", abs(ratio[i] - 1) < 0.02,
              f"{seen[True][i]:.4g} and {seen[False][i]:.4g}")


def grow_again_keeps_material():
    arm = build()
    hair = grow(arm)
    name = hair.name
    hair.data.materials.append(bpy.data.materials.new("Mine"))
    done, why = op("groom_grow")
    check("growing the hair again keeps its material", done and "Mine" in
          [m.name for m in bpy.data.objects[name].data.materials if m], why)


run((every_strand, hat_on_shown_half, at_rest, refit_to_another, detach_keeps_lashes, centimetres,
     grow_again_keeps_material), only)
