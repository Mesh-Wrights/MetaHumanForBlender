"""Headless test of the hair tools on the archetype: all the strands of a hair object, where it was made, in any units.

blender -b --factory-startup --python tests/blender_hair_fixes_test.py -- <ArchetypeDNA folder> <out_dir> [case ...]

Hair that shows part of its strands in the viewport gives cards, a saved style, guide weights, a strand look, a check
and a hat copy with all of them; hair on a turned head gives guides, cards, a check and a binding mesh at rest, and Hat
Hair says why it can't; hair and eyelashes refit to another character follow that one, belong to it, and growing on the
first leaves them there; detaching hair leaves the eyelashes, and hair set up by hand, their rest position; widths,
cards and card files are the same size in a scene in centimetres; growing again keeps the material.
"""
import contextlib
import io
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils.kdtree import KDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _character import (MIO, arguments, character, check, fresh, op, roots, run, select, strands, temp,  # noqa: E402
                        turn)
from mfb.blender import bind, hair_cards  # noqa: E402
from mfb.groom import (attach, binding, check as groom_check, export as gexport, eyelash, grow as G,  # noqa: E402
                       guides as gguides, hat_hair, styles, ui as gui)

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


def said(name, **kw) -> str:
    """What an operator reports."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        done, why = op(name, **kw)
    return why or out.getvalue()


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
    ctx.scene.mfb_groom_guides.include_rare = ctx.scene.mfb_groom_guides.write_weights = True
    select(hair)
    text = said("groom_make_guides")
    check("Make Guides writes guide weights for them", gguides.has_weights(hair) and "modifiers" not in text, text)
    look = hair.mfb_strand_look
    look.use_clumps, look.clump_source, look.clump_guides = True, "GUIDES", gguides.linked_guides(hair)
    text = said("strand_look_apply")
    check("Strand Look has nothing to say about modifiers", "clump_id" in hair.data.attributes
          and "modifiers" not in text, text)
    check("the viewport still shows half after them", len(roots(hair)) < 0.6 * n)
    double = bpy.data.node_groups.new("Double", "GeometryNodeTree")
    for way in ("INPUT", "OUTPUT"):
        double.interface.new_socket("Geometry", in_out=way, socket_type="NodeSocketGeometry")
    begin, aside, both, end = (double.nodes.new(n) for n in (
        "NodeGroupInput", "GeometryNodeTransform", "GeometryNodeJoinGeometry", "NodeGroupOutput"))
    for a, b in ((begin, aside), (begin, both), (aside, both), (both, end)):
        double.links.new(a.outputs[0], b.inputs[0])
    hair.modifiers.new("Twice", "NODES").node_group = double
    select(hair)
    text = said("groom_write_guide_weights")
    check("a modifier that adds strands is named, not Viewport Share", "Apply Twice first" in text, text)


def attached_share():
    """Attach Hair's own Viewport Strands counts as little as Grow Hair's share."""
    arm = build()
    hair = attached(arm)
    n = len(hair.data.curves)
    share = attach.share_socket(attach.node_group())
    share.default_value = 0.3
    check("a third of the strands show", len(roots(hair)) < 0.4 * n, f"{len(roots(hair))} of {n}")
    gui.refresh(ctx)
    entries = [e for e in gui.entries_from_settings(ctx.scene.mfb_groom) if e.obj == hair]
    lines = groom_check.run(ctx, entries, gui.options_from_settings(ctx.scene.mfb_groom), groom_check.G.Limits())
    counts = next(ln.text for ln in lines if ln.check == "COUNTS")
    check("Groom Check counts them all", f"{n:,}" in counts, counts)
    turn(arm, {"head": (0, 0, 40)})
    check("Hat Hair still sees that the hair is posed", hat_hair._posed(ctx, [hair], 1000) == [hair.name])
    check("the share is as it was", abs(share.default_value - 0.3) < 1e-6 and len(roots(hair)) < 0.4 * n)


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
    gui.refresh(ctx)
    entries = gui.entries_from_settings(ctx.scene.mfb_groom)

    def checked():
        found = groom_check.run(ctx, entries, gui.options_from_settings(ctx.scene.mfb_groom), groom_check.G.Limits())
        return [ln.text for ln in found]
    lines = checked()
    select(hair)
    op("groom_make_guides")
    made = strands(gguides.linked_guides(hair), evaluated=False)[0]
    turn(arm, {"head": (0, 0, 40), "neck_01": (25, 0, 20)})
    check("Groom Check says the same of a posed head", checked() == lines,
          [a for a, b in zip(checked(), lines) if a != b])
    check("the hair turns with the head", np.abs(roots(hair) - rest).max() > 0.02)
    select(hair)
    done, why = op("groom_make_guides")
    guides = next((o for o in hairs() if o != hair), None)
    check("Make Guides on a turned head", done and guides is not None, why)
    again = guides.data.position_data
    points = np.zeros(len(again) * 3)
    again.foreach_get("vector", points)
    where = np.array(hair.matrix_world)
    check("its guides are those made at rest", len(points) == made.size and np.abs(
        points.reshape(-1, 3) @ where[:3, :3].T + where[:3, 3] - made).max() < 1e-5)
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
    ctx.scene.mfb_grow.armature = second
    count = len(hairs())
    op("groom_grow")
    check("growing it on the second grows the refit hair again", len(hairs()) == count
          and hair.data.surface == head_of(second))
    first_head = head_of(first)
    check("the first head let its Rest Position go", not first_head.add_rest_position_attribute
          and head_of(second).add_rest_position_attribute)
    before = roots(hair, evaluated=False)
    select(hair)
    done, why = op("groom_detach")
    check("Detach keeps the hair on the second", done and hair.parent == head_of(second)
          and hair.data.surface == head_of(second) and np.abs(roots(hair) - before).max() < 1e-4, why)


def refit_with_records():
    first = build("A")
    second = character(arch, "B")["body"]
    second.location.x = 1
    ctx.view_layer.update()

    def refit(hair, result="REPLACE"):
        old = set(hairs())
        select(*hair)
        done, why = op("refit_groom", source_kind="CHARACTER", source=first.name, target=second.name, result=result)
        check(f"refit, {result.title()}", done, why)
        return [o for o in hairs() if o not in old]

    def lash_mesh(arm):
        return next(o for o in arm.children if o.data.name.startswith("eyelashes_lod"))
    select(first)
    done, why = op("make_eyelashes")
    lashes = eyelash.lashes_of(first)
    check("eyelashes on the first character", done and lashes is not None and lash_mesh(first).hide_get(), why)
    refit([lashes])
    check("refit, they are the second's eyelashes", eyelash.lashes_of(first) is None
          and eyelash.lashes_of(second) == lashes)
    check("the first shows its lash mesh again, the second hides its own", not lash_mesh(first).hide_get()
          and lash_mesh(second).hide_get())
    check("the first head let its Rest Position go", not head_of(first).add_rest_position_attribute
          and head_of(second).add_rest_position_attribute)
    select(first)
    done, why = op("make_eyelashes")
    own = eyelash.lashes_of(first)
    check("Make Eyelashes on the first makes new ones", done and own != lashes
          and lashes.data.surface == head_of(second), why)
    copy, = refit([own], "COPY")
    check("a copy on a character with lashes is only hair", eyelash.lashes_of(second) == lashes
          and eyelash.PROP not in copy and eyelash.lashes_of(first) == own)

    # hair with a guides object, its child, named to come first
    hair = grow(first)
    ctx.scene.mfb_groom_guides.include_rare = True
    select(hair)
    op("groom_make_guides")
    guides = gguides.linked_guides(hair)
    guides.name = "0 guides"
    hair.parent = first                             # as hair parented to the rig by hand
    hair.matrix_parent_inverse = first.matrix_world.inverted()
    select(hair, first)
    op("groom_attach", skin="HEAD")
    refit([guides, hair])
    ctx.view_layer.update()
    far = gap_mm(roots(guides), roots(hair))
    check("guides refit with the hair they hang on stay with it", far < 1, f"{far:.2f} mm")
    select(hair)
    op("groom_detach")
    check("hair that was on the first rig is on the second after Detach", hair.parent == second, hair.parent)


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
    lashes = eyelash.lashes_of(arm)
    before = roots(lashes)
    turn(arm, {"head": (0, 0, 40)})
    check("so they still move with the skin", np.abs(roots(lashes) - before).max() > 0.02)
    turn(arm, {"head": (0, 0, 0)})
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

    # hair moved by the user's own modifier, with Blender's node inside a node group
    by_hand = grow(arm, "MOUSTACHE")
    inner, outer = (bpy.data.node_groups.new(n, "GeometryNodeTree") for n in ("Inner", "Outer"))
    for tree, middle in ((inner, attach.DEFORM_NODE), (outer, "GeometryNodeGroup")):
        for way in ("INPUT", "OUTPUT"):
            tree.interface.new_socket("Geometry", in_out=way, socket_type="NodeSocketGeometry")
        a, b, c = (tree.nodes.new(t) for t in ("NodeGroupInput", middle, "NodeGroupOutput"))
        if tree == outer:
            b.node_tree = inner
        tree.links.new(a.outputs[0], b.inputs[0])
        tree.links.new(b.outputs[0], c.inputs[0])
    by_hand.modifiers.new("Mine", "NODES").node_group = outer
    select(hair, arm)
    op("groom_attach", skin="HEAD")
    select(hair)
    op("groom_detach")
    check("hair set up by hand keeps it too", head.add_rest_position_attribute)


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
        read = gexport.read_hair(hair, ctx.evaluated_depsgraph_get(),
                                 gui.options_from_settings(ctx.scene.mfb_groom), gexport.ExportReport(""))
        seen[metres] = np.array([grown, look, card, span, read.radius.max() * 2 * mm])
    ratio = seen[False] / seen[True]
    for i, label in enumerate(("grown strands", "Strand Look's width", "a card", "a card in its FBX file",
                               "the exporter's default width")):
        check(f"{label}: the same size in a scene in centimetres", abs(ratio[i] - 1) < 0.02,
              f"{seen[True][i]:.4g} and {seen[False][i]:.4g}")
    check("the default width is Default Width, 0.1 mm", abs(seen[True][-1] - 0.1) < 1e-4, seen[True][-1])


def grow_again_keeps_material():
    arm = build()
    hair = grow(arm)
    name = hair.name
    hair.data.materials.append(bpy.data.materials.new("Mine"))
    done, why = op("groom_grow")
    check("growing the hair again keeps its material", done and "Mine" in
          [m.name for m in bpy.data.objects[name].data.materials if m], why)


run((every_strand, attached_share, hat_on_shown_half, at_rest, refit_to_another, refit_with_records,
     detach_keeps_lashes, centimetres,
     grow_again_keeps_material), only)
