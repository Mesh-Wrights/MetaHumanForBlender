"""Headless test that every panel, list and menu of the add-on draws, whatever is in the scene.

blender -b --factory-startup --python tests/blender_panels_test.py -- <ArchetypeDNA folder> [template.dna]

Blender draws panels in a window only, so each is drawn here on a stand-in layout that knows Blender's own: it fails
on an exception, a property, operator, operator property, menu, list or layout function that doesn't exist, and an
icon this Blender doesn't have (there the panel stops drawing at that line). Drawn with an empty scene, with objects
that are no character, and with characters assembled in each way, with every kind of object active in each of its
modes, and after the character was deleted. Without the folder: only the scenes that need no DNA.
"""
import inspect
import sys
import traceback
from pathlib import Path

import bpy

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "addon"), str(ROOT / "tests")]
from _testutil import reset_scene  # noqa: E402
import mfb  # noqa: E402
from mfb.blender.assemble import AssembleOptions, assemble, scan_folder  # noqa: E402

args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
ctx = bpy.context
UI = bpy.types.UILayout.bl_rna
FUNCTIONS = {f.identifier: f.parameters for f in UI.functions}
ATTRIBUTES = {p.identifier for p in UI.properties}
ICONS = set(UI.functions["label"].parameters["icon"].enum_items.keys())
TEXT = {"text", "text_ctxt", "translate", "heading"}
found: dict[tuple[str, str], str] = {}       # {(panel, problem): the first scene it showed in}
where = ["", ""]                             # the panel being drawn, the scene
drawn = scenes = 0


def bad(problem: str) -> None:
    found.setdefault((where[0], problem), where[1])


class OperatorProperties:
    """What layout.operator returns: takes the operator's own properties only."""

    def __init__(self, idname, rna):
        object.__setattr__(self, "_op", (idname, rna, {}))

    def __setattr__(self, name, value):
        idname, rna, values = self._op
        if name not in rna.properties:
            bad(f"operator {idname} has no property {name}")
        values[name] = value

    def __getattr__(self, name):
        return self._op[2].get(name, "")


class Layout:
    """A stand-in UILayout: checks every call against Blender's and draws nothing."""

    def __setattr__(self, name, value):
        if name not in ATTRIBUTES:
            bad(f"a layout has no attribute {name}")

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        if name not in FUNCTIONS:
            if name not in ATTRIBUTES:
                bad(f"a layout has no function {name}")
                return lambda *a, **k: Layout()
            return 1.0
        return lambda *a, **k: self._call(name, a, k)

    def _call(self, name, a, k):
        for key in k:
            if key not in FUNCTIONS[name] and key not in TEXT:
                bad(f"layout.{name} has no argument {key}")
        if isinstance(k.get("icon"), str) and k["icon"] not in ICONS:
            bad(f"no icon {k['icon']}")
        if name == "label" and a:
            bad("layout.label takes keywords only")
        elif name in {"prop", "prop_search", "prop_menu_enum", "prop_enum", "prop_tabs_enum"}:
            self._property(name, *a[:2])
        elif name in {"operator", "operator_menu_enum"}:
            module, _, op = a[0].partition(".")
            try:
                return OperatorProperties(a[0], getattr(getattr(bpy.ops, module), op).get_rna_type())
            except Exception:
                bad(f"no operator {a[0]}")
        elif name == "menu" and not hasattr(bpy.types, a[0]):
            bad(f"no menu {a[0]}")
        elif name == "template_list":
            self._list(*a[:6])
        elif name in {"panel", "panel_prop"}:
            return Layout(), Layout()
        return Layout()

    @staticmethod
    def _property(call, data, prop):
        if data is None:
            bad(f"layout.{call}(None, {prop!r})")
        elif prop.startswith("["):
            if prop[2:-2] not in data.keys():
                bad(f"no custom property {prop} on {type(data).__name__}")
        elif prop not in data.bl_rna.properties:
            bad(f"{type(data).__name__} has no property {prop}")

    @staticmethod
    def _list(idname, _id, data, prop, active, active_prop):
        items, cls = getattr(data, prop, None), getattr(bpy.types, idname, None)
        if active_prop not in active.bl_rna.properties or items is None or cls is None:
            bad(f"list {idname} of {prop}, {active_prop}: one of them doesn't exist")
            return
        if not cls.__module__.startswith("mfb"):
            return
        me = Self(cls)
        me.layout_type, me.bitflag_filter_item, me.filter_name = "DEFAULT", 1 << 30, ""
        me.use_filter_sort_alpha = False
        if "filter_items" in cls.__dict__:
            cls.filter_items(me, ctx, data, prop)
        count = len(inspect.signature(cls.draw_item).parameters)
        for i, item in list(enumerate(items))[:40]:
            cls.draw_item(*(me, ctx, Layout(), data, item, 0, active, active_prop, i, 0)[:count])


class Self:
    """A stand-in panel, list or menu instance: the class's own methods on a stand-in layout."""

    def __init__(self, cls):
        object.__setattr__(self, "_cls", cls)
        object.__setattr__(self, "layout", Layout())

    def __getattr__(self, name):
        cls = object.__getattribute__(self, "_cls")
        if inspect.isfunction(inspect.getattr_static(cls, name, None)):
            return getattr(cls, name).__get__(self)
        return getattr(cls, name)


def panels() -> list:
    out, todo = [], [bpy.types.Panel, bpy.types.Menu]
    while todo:
        for cls in todo.pop().__subclasses__():
            todo.append(cls)
            if cls.__module__.startswith("mfb") and hasattr(bpy.types, getattr(cls, "bl_idname", None) or cls.__name__):
                out.append(cls)
    return out


def draw(scene: str) -> None:
    global drawn, scenes
    scenes += 1
    for cls in panels():
        where[:] = [cls.__name__, scene]
        try:
            if hasattr(cls, "poll") and not cls.poll(ctx):
                continue
            me = Self(cls)
            if "draw_header" in cls.__dict__:
                cls.draw_header(me, ctx)
            cls.draw(me, ctx)
            drawn += 1
        except Exception as exc:
            at = traceback.extract_tb(exc.__traceback__)[-1]
            bad(f"{type(exc).__name__}: {exc} ({Path(at.filename).name}:{at.lineno})")


def activate(obj, mode=None) -> None:
    if ctx.object is not None and ctx.object.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")
    for o in ctx.selected_objects:
        o.select_set(False)
    ctx.view_layer.objects.active = obj
    if obj is not None:
        obj.hide_viewport = False
        obj.hide_set(False)
        obj.select_set(True)
        if mode:
            bpy.ops.object.mode_set(mode=mode)


MODES = {"ARMATURE": ("POSE", "EDIT"), "MESH": ("EDIT", "SCULPT", "WEIGHT_PAINT"), "CURVES": ("EDIT",)}


def tour(scene: str, objects) -> None:
    """Draw with nothing active, then with each object active, in each mode."""
    activate(None)
    draw(f"{scene}, nothing active")
    for obj in dict.fromkeys(objects):
        for mode in (None, *MODES.get(obj.type, ())):
            activate(obj, mode)
            draw(f"{scene}, {obj.name} active in {mode or 'OBJECT'} mode")
    activate(None)


def characters(folder: str, template: str) -> None:
    scan = scan_folder(folder)
    ways = [("one skeleton", {}), ("two skeletons", {"combine_skeletons": False}), ("a head", {"body_dna": ""}),
            ("a body", {"head_dna": ""}), ("no live body rig", {"body_rig": False})]
    if template:
        ways.append(("the template head", {"head_dna": template, "body_dna": ""}))
    for scene, options in ways:
        reset_scene()
        bpy.ops.mesh.primitive_uv_sphere_add(radius=0.2, location=(0, 0, 1.2))
        garment = ctx.object
        made = assemble(AssembleOptions(**{"head_dna": scan.head, "body_dna": scan.body, "name": "C",
                                           "materials": False, "lods": {0}, **options}))
        arms = list(dict.fromkeys(made["armatures"].values()))
        skins = [o for o in made["meshes"] if o.data.name.startswith(("head_lod0", "body_lod0"))]
        tour(scene, [*arms, *skins, garment])
        if options:
            continue
        activate(skins[0])
        bpy.ops.object.curves_empty_hair_add()
        tour(f"{scene} with hair", [ctx.object])
        for arm in arms:
            bpy.data.objects.remove(arm)
        draw("a character whose armature was deleted")
        for o in list(bpy.data.objects):
            bpy.data.objects.remove(o)
        draw("a character deleted altogether")


reset_scene()
mfb.register()
draw("an empty scene")
bpy.ops.mesh.primitive_cube_add()
cube = ctx.object
bpy.ops.object.armature_add()
tour("no character", [cube, ctx.object])
if args:
    characters(args[0], args[1] if len(args) > 1 else "")
for (panel, problem), scene in sorted(found.items()):
    print(f"[FAIL] {panel}: {problem} (first with {scene})")
if drawn < 30:
    print(f"[FAIL] only {drawn} panels were drawn")
elif not found:
    print(f"[PASS] {len(panels())} panels and menus draw in {scenes} scenes, {drawn} times")
sys.exit(1 if found or drawn < 30 else 0)
