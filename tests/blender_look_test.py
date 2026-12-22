"""Headless test of Unreal Look (Character Assembler -> Unreal Look): the preview materials are made, swapped in and
given back, with undo; the light setups and what they replace; small EEVEE and Cycles renders.

blender -b --factory-startup --python tests/blender_look_test.py -- <archetype dir> <out dir> [<MetaHuman export>]

The archetype's SKM_Face.dna and SKM_Body.dna are assembled with stand-in textures named as MetaHuman Creator's
Export to DCC names them (Head_Basecolor, Body_Cavity, Eyes_Color...), and stand-in wrinkle maps and masks. With a
MetaHuman export folder (head.dna, body.dna, Maps) as the third argument, it also renders that character with each
light setup, for a look by eye (<out dir>/export_<setup>.png).
"""
import sys
import traceback
from pathlib import Path

import bpy

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "addon"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _testutil import reset_scene  # noqa: E402
import mfb  # noqa: E402
from mfb.blender import look as LK, materials as M  # noqa: E402
from mfb.blender.assemble import AssembleOptions, assemble, scan_folder  # noqa: E402
from mfb.core import look as L  # noqa: E402

args = sys.argv[sys.argv.index("--") + 1:]
arch, out = Path(args[0]), Path(args[1])
export = Path(args[2]) if len(args) > 2 else None
out.mkdir(parents=True, exist_ok=True)
results = []


def check(label, cond, detail=""):
    results.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{' - ' + str(detail) if detail != '' else ''}")


def run(op, **kw):
    try:
        return op(**kw)
    except RuntimeError as exc:                     # an operator's ERROR report raises in background mode
        return str(exc)


def stand_in_textures(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    flat = {"Head_Basecolor": (0.62, 0.45, 0.38, 1), "Head_Normal": (0.5, 0.5, 1, 1),
            "Body_Basecolor": (0.6, 0.44, 0.37, 1), "Body_Normal": (0.5, 0.5, 1, 1), "Body_Cavity": (0.8, 0.8, 0.8, 1),
            "Teeth_Color": (0.9, 0.88, 0.8, 1), "Teeth_Normal": (0.5, 0.5, 1, 1), "Eyes_Normal": (0.5, 0.5, 1, 1),
            "Eyelashes_Color": (1, 1, 1, 0.5)}
    for n in (1, 2, 3):
        flat[f"Head_Basecolor_Animated_CM{n}"] = (0.7, 0.4, 0.35, 1)
        flat[f"Head_Normal_Animated_WM{n}"] = (0.5, 0.5, 1, 1)
    for mask in {v[0] for v in M.wrinkle_masks().values()}:
        flat[mask] = (1, 1, 1, 1)
    for name, rgba in flat.items():
        img = bpy.data.images.new(name, 16, 16, alpha=True)
        img.pixels = list(rgba) * (16 * 16)
        img.filepath_raw = str(folder / f"{name}.png"); img.file_format = "PNG"; img.save()
        bpy.data.images.remove(img)
    # an eye: a brown iris disc in the middle of a white sclera, as Eyes_Color lays it out
    n = 64
    img = bpy.data.images.new("Eyes_Color", n, n, alpha=True)
    px = []
    for y in range(n):
        for x in range(n):
            iris = L.iris_mask((x + 0.5) / n, (y + 0.5) / n)
            px += [0.9 - 0.6 * iris, 0.88 - 0.7 * iris, 0.85 - 0.8 * iris, 1.0]
    img.pixels = px
    img.filepath_raw = str(folder / "Eyes_Color.png"); img.file_format = "PNG"; img.save()
    bpy.data.images.remove(img)


def slots(obj):
    return [s.material.name if s.material else None for s in obj.material_slots]


def by_part(meshes):
    return {L.part_of(o.data.name): o for o in meshes}


def render(path: Path, engine: str, size: int, samples: int = 8) -> float:
    """Render a still; the mean brightness of the image (0 = black), or -1 when nothing was written."""
    scene = bpy.context.scene
    if engine == "EEVEE":
        scene.render.engine = "BLENDER_EEVEE" if "BLENDER_EEVEE" in {
            e.identifier for e in bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items} \
            else "BLENDER_EEVEE_NEXT"
        scene.eevee.taa_render_samples = samples
    else:
        scene.render.engine = "CYCLES"
        scene.cycles.samples = samples
        scene.cycles.device = "CPU"
    scene.render.resolution_x = scene.render.resolution_y = size
    scene.render.resolution_percentage = 100
    scene.render.filepath = str(path)
    if path.exists():
        path.unlink()
    bpy.ops.render.render(write_still=True)
    if not path.exists():
        return -1.0
    img = bpy.data.images.load(str(path))
    px = list(img.pixels)
    bpy.data.images.remove(img)
    rgb = [v for i, v in enumerate(px) if i % 4 != 3]
    return sum(rgb) / len(rgb)


def camera_on_face(target, upm=1.0):
    scene = bpy.context.scene
    cam = scene.camera
    if cam is None:
        cam = bpy.data.objects.new("LookCam", bpy.data.cameras.new("LookCam"))
        scene.collection.objects.link(cam)
        scene.camera = cam
    cam.data.type = "PERSP"
    cam.data.lens = 85
    cam.location = (target[0], target[1] - 0.75 * upm, target[2] + 0.02 * upm)
    cam.rotation_euler = (1.5708, 0, 0)
    cam.data.clip_start, cam.data.clip_end = 0.01 * upm, 100 * upm
    for o in bpy.data.objects:
        if o.type in {"ARMATURE", "FONT", "EMPTY"} or "_faceboard" in o.name:
            o.hide_render = True


def main():
    reset_scene()
    bpy.ops.wm.save_as_mainfile(filepath=str(out / "look_test.blend"))
    mfb.register()
    tex = out / "Maps"
    stand_in_textures(tex)
    scene = bpy.context.scene
    res = assemble(AssembleOptions(head_dna=str(arch / "SKM_Face.dna"), body_dna=str(arch / "SKM_Body.dna"),
                                   textures=str(tex), name="Ada", blend_shapes=False, face_board=False,
                                   body_rig=False))
    root = res["collection"]
    parts = by_part(res["meshes"])
    check("the assembled character is found, with its MetaHuman meshes",
          LK.characters(scene) == [root] and len(LK.part_meshes(root)) == len(res["meshes"]),
          [o.name for o in LK.part_meshes(root)])
    head, body = parts["head"], parts["body"]
    simple = {p: slots(o) for p, o in parts.items()}
    simple_attrs = sum(1 for n in head.active_material.node_tree.nodes if n.type == "ATTRIBUTE")

    # the user's own materials: teeth replaced, the eye shell with no material at all, a bound shirt, hair curves
    mine = bpy.data.materials.new("MyTeeth")
    parts["teeth"].material_slots[0].material = mine
    parts["eyeshell"].data.materials.clear()
    shirt = bpy.data.objects.new("Shirt", bpy.data.meshes.new("Shirt"))
    root.objects.link(shirt)
    shirt.data.materials.append(bpy.data.materials.new("ShirtCloth"))
    hair = None
    if hasattr(bpy.data, "hair_curves"):
        hair = bpy.data.objects.new("Brows", bpy.data.hair_curves.new("Brows"))
        scene.collection.objects.link(hair)
        hair.parent = head
        brown = bpy.data.materials.new("BrowsBrown")
        if hasattr(brown, "use_nodes") and not brown.use_nodes:
            brown.use_nodes = True
        p = next(n for n in brown.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
        p.inputs["Base Color"].default_value = (0.3, 0.15, 0.05, 1)
        hair.data.materials.append(brown)
        if hasattr(hair.data, "add_curves"):
            hair.data.add_curves([4] * 20)
            pos = hair.data.attributes["position"].data
            t = head.matrix_world @ head.data.vertices[0].co
            for i in range(80):
                c, k = divmod(i, 4)
                pos[i].vector = (t.x + 0.005 * (c - 10), t.y - 0.1, t.z + 0.01 * k)
    before = {p: slots(o) for p, o in parts.items()}
    spaces = {i.name: i.colorspace_settings.name for i in bpy.data.images}
    lash = next(n.image for n in parts["eyelashes"].active_material.node_tree.nodes if n.type == "TEX_IMAGE")
    lash.pixels[0] = 0.25                           # painted in Blender, not saved to its file yet

    # --- refused: not a character
    r = run(bpy.ops.mfb.unreal_look, character="Nobody", enable=True)
    check("a name that isn't a character is refused and changes nothing",
          isinstance(r, str) and "Character Assembler" in r and {p: slots(o) for p, o in parts.items()} == before, r)

    # --- on, with undo
    bpy.ops.ed.undo_push(message="Before")
    r = bpy.ops.mfb.unreal_look(character=root.name, enable=True)
    look_slots = {p: slots(o) for p, o in parts.items()}
    check("paint on a texture that isn't saved yet stays", lash.is_dirty and abs(lash.pixels[0] - 0.25) < 0.01,
          lash.pixels[0])
    check("turned on", r == {"FINISHED"} and LK.is_on(root))
    kinds = {p: (o.material_slots[0].material.get(LK.PROP_KIND) if o.material_slots and
                 o.material_slots[0].material else None) for p, o in parts.items()}
    check("every MetaHuman part shows its preview material",
          all(kinds[p] == L.kind_of(f"{p}_lod0_mesh") for p in parts), kinds)
    check("the shirt bound to the character keeps its own material", slots(shirt) == ["ShirtCloth"])
    check("the eye shell, which had no material, got a slot for the preview", len(parts["eyeshell"].material_slots) == 1)
    hm = head.active_material
    b = LK._principled(hm)
    radius, scale = L.subsurface(1.0)
    check("skin: scattering at the size of skin", b.inputs["Subsurface Weight"].default_value == 1.0
          and abs(b.inputs["Subsurface Scale"].default_value - scale) < 1e-6
          and b.subsurface_method == "RANDOM_WALK_SKIN")
    check("skin: a second, tighter specular lobe and a sheen", b.inputs["Coat Weight"].default_value > 0
          and b.inputs["Sheen Weight"].default_value > 0)
    attrs = sum(1 for n in hm.node_tree.nodes if n.type == "ATTRIBUTE")
    check("skin: the head keeps the wrinkle maps", attrs == simple_attrs and attrs > 0, (attrs, simple_attrs))
    check("skin: the head's colour is the base colour texture",
          any(n.type == "TEX_IMAGE" and n.image and n.image.name.lower().startswith("head_basecolor.")
              for n in hm.node_tree.nodes))
    bb = LK._principled(body.active_material)
    check("skin: the body's cavity map drives its roughness and specular",
          bb.inputs["Roughness"].is_linked and bb.inputs["Specular IOR Level"].is_linked
          and bb.inputs["Roughness"].links[0].from_node.type == "MAP_RANGE")
    em = parts["eyeLeft"].active_material
    eb = LK._principled(em)
    check("eye: a clear coat at the cornea's IOR over the eye",
          eb.inputs["Coat Weight"].default_value == 1.0
          and abs(eb.inputs["Coat IOR"].default_value - L.EYE["cornea_ior"]) < 1e-6
          and not eb.inputs["Coat Normal"].is_linked)
    check("eye: the iris sunk with a bump, its roughness its own",
          eb.inputs["Normal"].links[0].from_node.type == "BUMP" and eb.inputs["Roughness"].is_linked)
    check("eye: the colour is Eyes_Color", any(n.type == "TEX_IMAGE" and n.image and
                                                n.image.name.lower().startswith("eyes_color") for n in em.node_tree.nodes))
    lm = parts["eyelashes"].active_material
    check("lashes: cut out by the strand mask",
          LK._principled(lm).inputs["Alpha"].is_linked and getattr(lm, "surface_render_method", "DITHERED")
          == "DITHERED")
    check("eye shell: see-through", LK._principled(parts["eyeshell"].active_material).inputs["Alpha"].default_value
          == 0.0)
    if hair is not None:
        hmat = hair.material_slots[0].material
        hn = next((n for n in hmat.node_tree.nodes if n.type == "BSDF_HAIR_PRINCIPLED"), None)
        targets = sorted(n.target for n in hmat.node_tree.nodes if n.type == "OUTPUT_MATERIAL")
        check("hair: Principled Hair BSDF in the hair's own colour, a stand-in for EEVEE",
              hn is not None and hn.parametrization == "COLOR" and tuple(round(c, 3) for c in
                                                                         hn.inputs["Color"].default_value[:3])
              == (0.3, 0.15, 0.05) and targets == ["CYCLES", "EEVEE"], (targets, hmat.name))
    check("one preview material per part, named after the character",
          all(m.name.startswith("Ada_") for p, o in parts.items() for m in [o.active_material]))

    bpy.ops.ed.undo_push(message="Unreal Look")
    bpy.ops.ed.undo()
    parts = by_part(o for o in bpy.data.objects if o.type == "MESH" and o.get("mfb_role"))
    root = bpy.data.collections["Ada"]
    check("undone: the character's own materials, no record", {p: slots(o) for p, o in parts.items()} == before
          and not LK.is_on(root) and not any(LK.PROP_SLOTS in o for o in bpy.data.objects))
    bpy.ops.ed.redo()
    parts = by_part(o for o in bpy.data.objects if o.type == "MESH" and o.get("mfb_role"))
    root = bpy.data.collections["Ada"]
    check("redone: the preview again", {p: slots(o) for p, o in parts.items()} == look_slots and LK.is_on(root))
    scene = bpy.context.scene

    # --- on again: rebuilt, the record of the user's materials kept
    r = bpy.ops.mfb.unreal_look(character=root.name, enable=True)
    check("on again while on: still records the character's own materials",
          dict(parts["teeth"][LK.PROP_SLOTS]["saved"])["0"].name == "MyTeeth"
          and {p: slots(o) for p, o in parts.items()} == look_slots)

    # --- off: the user changed the body's slot meanwhile
    body = parts["body"]
    body.material_slots[0].material = bpy.data.materials.new("PaintedBody")
    r = bpy.ops.mfb.unreal_look(character=root.name, enable=False)
    now = {p: slots(o) for p, o in parts.items()}
    expect = dict(before, body=["PaintedBody"])
    check("off: every slot gets its own material back; the body keeps the one put there since",
          r == {"FINISHED"} and now == expect, {p: (now[p], expect[p]) for p in now if now[p] != expect[p]})
    check("off: the eye shell has no slot again, the teeth have MyTeeth",
          len(parts["eyeshell"].material_slots) == 0 and now["teeth"] == ["MyTeeth"])
    if hair is not None:
        hair = bpy.data.objects["Brows"]
        check("off: the hair has its own material back", slots(hair) == ["BrowsBrown"])
    check("off: no record left, and the preview materials are gone",
          not LK.is_on(root) and not any(LK.PROP_SLOTS in o for o in bpy.data.objects)
          and not [m.name for m in bpy.data.materials if m.get(LK.PROP_KIND)])
    now = {i.name: i.colorspace_settings.name for i in bpy.data.images}
    check("off: every texture is read in the colour space it was before", spaces["Eyelashes_Color.png"] == "sRGB"
          and all(now[n] == s for n, s in spaces.items()), {n: (s, now[n]) for n, s in spaces.items() if now[n] != s})
    body.material_slots[0].material = bpy.data.materials[simple["body"][0]]

    # --- light setups
    original_world = bpy.data.worlds.new("MyWorld")
    scene.world = original_world
    vt = scene.view_settings.view_transform
    scene.view_settings.exposure = 0.7
    bpy.ops.ed.undo_push(message="Before lights")
    r = bpy.ops.mfb.unreal_look_lights(preset="STUDIO", character=root.name)
    coll = bpy.data.collections.get(LK.LIGHTS_NAME)
    lights = [o for o in coll.objects] if coll else []
    check("Studio: three area lights in a collection of their own, a world of its own",
          r == {"FINISHED"} and len(lights) == 3 and all(o.data.type == "AREA" for o in lights)
          and scene.world != original_world and scene.world.get(LK.PROP_KIND) == "world")
    check("Studio: Blender's ACES view, exposure 0", scene.view_settings.view_transform.startswith("ACES")
          and scene.view_settings.exposure == 0.0, scene.view_settings.view_transform)
    tgt = LK.head_target(root, scene)
    key = next(o for o in lights if o.name.endswith("Key"))
    aim = (key.matrix_world.to_3x3() @ LK.Vector((0, 0, -1))).normalized()
    to_head = (tgt - key.location).normalized()
    check("Studio: the key light points at the head", aim.dot(to_head) > 0.999, aim.dot(to_head))
    r = bpy.ops.mfb.unreal_look_lights(preset="OUTDOOR", character=root.name)
    ours = [o for o in bpy.data.objects if o.type == "LIGHT"]
    check("Outdoor: the studio's lights replaced by a sun, one lights collection",
          len(ours) == 1 and ours[0].data.type == "SUN"
          and len([c for c in bpy.data.collections if c.name.startswith(LK.LIGHTS_NAME)]) == 1)
    check("Outdoor: the studio's world removed", len([w for w in bpy.data.worlds if w.get(LK.PROP_KIND)]) == 1)

    # --- the user's own objects in the lights collection
    for older in (False, True):
        bpy.ops.mfb.unreal_look_lights(preset="STUDIO", character=root.name)
        coll = scene[LK.PROP_SCENE]["collection"]
        copied = next(o for o in coll.objects if o.name.startswith("MFB Look Key")).copy()
        copied.data = copied.data.copy()            # as Shift D leaves it
        ball = bpy.data.objects.new("Ball", bpy.data.meshes.new("Ball"))
        lamp = bpy.data.objects.new("Lamp", bpy.data.lights.new("Lamp", "POINT"))
        inner = bpy.data.collections.new("Props")
        coll.children.link(inner)
        cube = bpy.data.objects.new("Cube", None)
        inner.objects.link(cube)
        for o in (copied, ball, lamp):
            coll.objects.link(o)
        if older:                                   # which lights are the setup's wasn't recorded
            del scene[LK.PROP_SCENE]["lights"]
        for preset in ("OUTDOOR", "SCENE"):
            r = run(bpy.ops.mfb.unreal_look_lights, preset=preset, character=root.name)
            left = {o.name for o in scene.objects if o.type == "LIGHT" or o in (ball, cube)}
            want = {copied.name, "Ball", "Lamp", "Cube"} | ({"MFB Look Sun"} if preset == "OUTDOOR" else set())
            check(f"{preset}{' after an older version' if older else ''}: the user's lights and objects stay in the "
                  f"scene, the setup's go", r == {"FINISHED"} and left == want, (r, sorted(left ^ want)))
        for o in (copied, ball, lamp, cube):
            bpy.data.objects.remove(o)
        bpy.data.collections.remove(inner)
    bpy.ops.mfb.unreal_look_lights(preset="OUTDOOR", character=root.name)
    bpy.ops.mfb.unreal_look(character=root.name, enable=True)
    camera_on_face(tgt)
    try:
        lum = render(out / "look_eevee.png", "EEVEE", 96)
        check("EEVEE renders the look", lum > 0.01, f"mean {lum:.3f}")
    except Exception as exc:
        check("EEVEE renders the look", False, exc)
    try:
        lum = render(out / "look_cycles.png", "CYCLES", 48, samples=4)
        check("Cycles renders the look", lum > 0.01, f"mean {lum:.3f}")
    except Exception as exc:
        check("Cycles renders the look", False, exc)
    r = bpy.ops.mfb.unreal_look_lights(preset="SCENE")
    check("Scene: the scene's own world and colours back, the setup's lights and worlds gone",
          r == {"FINISHED"} and scene.world == original_world and scene.view_settings.view_transform == vt
          and abs(scene.view_settings.exposure - 0.7) < 1e-6 and not [o for o in bpy.data.objects
                                                                       if o.type == "LIGHT"]
          and not [w for w in bpy.data.worlds if w.get(LK.PROP_KIND)] and LK.PROP_SCENE not in scene
          and not bpy.data.collections.get(LK.LIGHTS_NAME))
    bpy.ops.mfb.unreal_look_lights(preset="DARK", character=root.name)
    bpy.ops.ed.undo_push(message="Dark")
    bpy.ops.ed.undo()
    scene = bpy.context.scene
    check("undone: the Dark setup", scene.get(LK.PROP_SCENE) is None or scene[LK.PROP_SCENE]["preset"] != "DARK")
    bpy.ops.mfb.unreal_look(character="Ada", enable=False)

    # --- the Character Assembler's option
    res2 = assemble(AssembleOptions(head_dna=str(arch / "SKM_Face.dna"), textures=str(tex), name="Bo",
                                    blend_shapes=False, face_board=False, unreal_look=True))
    root2 = res2["collection"]
    k2 = {L.part_of(o.data.name): o.active_material.get(LK.PROP_KIND) for o in res2["meshes"]}
    check("Assemble with Unreal Look: the character shows the preview at once",
          LK.is_on(root2) and k2.get("head") == "skin" and k2.get("eyeLeft") == "eye", k2)
    bpy.ops.mfb.unreal_look(character=root2.name, enable=False)
    check("...and turned off, the Character Assembler's own materials",
          all(o.active_material.name == f"Bo_{L.part_of(o.data.name)}" for o in res2["meshes"]),
          [o.active_material.name for o in res2["meshes"]])

    # --- the panel draws
    try:
        class _Layout:
            def __getattr__(self, name):
                return lambda *a, **k: self if name not in {"operator"} else type("Op", (), {})()

        class _Panel:
            layout = _Layout()
        LK.MFB_PT_unreal_look.draw(_Panel(), bpy.context)
        check("the Unreal Look panel draws", True)
    except Exception as exc:
        check("the Unreal Look panel draws", False, exc)

    # --- a real export, for a look by eye
    if export is not None and export.is_dir():
        reset_scene()                               # the add-on stays registered
        scan = scan_folder(export)
        res3 = assemble(AssembleOptions(head_dna=scan.head, body_dna=scan.body, textures=scan.textures, name="Real",
                                        blend_shapes=False, face_board=False, body_rig=False, unreal_look=True))
        root3 = res3["collection"]
        t = LK.head_target(root3, bpy.context.scene)
        camera_on_face(t)
        for preset in L.PRESETS:
            bpy.ops.mfb.unreal_look_lights(preset=preset, character=root3.name)
            lum = render(out / f"export_{preset.lower()}.png", "EEVEE", 512, samples=16)
            check(f"the export renders with {preset} lights", lum > 0.005, f"mean {lum:.3f}")
        lum = render(out / "export_cycles.png", "CYCLES", 256, samples=32)
        check("the export renders in Cycles", lum > 0.005, f"mean {lum:.3f}")
        bpy.ops.mfb.unreal_look(character=root3.name, enable=False)
        bpy.ops.mfb.unreal_look_lights(preset="STUDIO", character=root3.name)
        lum = render(out / "export_simple.png", "EEVEE", 512, samples=16)
        check("the simple look renders too, for comparison", lum > 0.005, f"mean {lum:.3f}")


try:
    main()
except Exception:
    traceback.print_exc()
    results.append(False)
failed = results.count(False)
print(f"\n{len(results) - failed} passed, {failed} failed")
sys.exit(1 if failed else 0)
