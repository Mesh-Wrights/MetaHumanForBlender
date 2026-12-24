"""Groom export presets: per-groom settings and export options as JSON."""
from __future__ import annotations

import json
from pathlib import Path

PRESET_VERSION = 1
OPTION_KEYS = ("filepath", "up_axis", "unit_scale", "export_root_uv", "export_color", "export_ids",
               "default_radius_mm", "export_roughness", "export_clumps")
MAX_GROUP_ID = 2 ** 31 - 1          # what a row's Group ID holds


def settings_to_dict(settings) -> dict:
    return {
        "version": PRESET_VERSION,
        "options": {k: getattr(settings, k) for k in OPTION_KEYS},
        "grooms": [
            {"object": it.obj.name if it.obj else it.name, "include": it.include, "group_id": it.group_id,
             "group_name": it.group_name, "guides": it.guides}
            for it in settings.items
        ],
    }


def save_preset(settings, path: str) -> None:
    Path(path).write_text(json.dumps(settings_to_dict(settings), indent=2), encoding="utf-8")


class PresetError(ValueError):
    """The file can't be opened as a groom preset; nothing was set. The message says why."""


def _option(settings, key: str, value):
    """A preset's value for one export option, as the option takes it. Raises PresetError for one it doesn't take."""
    prop = settings.bl_rna.properties[key]
    if prop.type == "BOOLEAN" and isinstance(value, (bool, int)):
        return bool(value)
    if prop.type in {"FLOAT", "INT"} and isinstance(value, (int, float)) and not isinstance(value, bool) \
            and value == value and abs(value) != float("inf"):
        return min(max(value, prop.hard_min), prop.hard_max) if prop.type == "FLOAT" else int(value)
    if prop.type == "STRING" and isinstance(value, str):
        return value
    if prop.type == "ENUM" and value in {e.identifier for e in prop.enum_items}:
        return value
    raise PresetError(f"its {prop.name} is {json.dumps(value)}")


def read_preset(settings, path: str) -> tuple[dict, list[tuple]]:
    """Read a preset file, whole, before anything is set: ({option: value}, [(object name, include, group ID, group
    name, guides)]). Raises PresetError for a file that isn't a groom preset."""
    name = Path(path).name
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except OSError as exc:
        raise PresetError(f"Can't read {name}: {exc.strerror or exc}") from exc
    except ValueError as exc:                       # not JSON (cut off, edited by hand), or not text
        raise PresetError(f"{name} is not a groom preset: it can't be read as JSON ({exc})") from exc
    try:
        if not isinstance(data, dict) or not ({"options", "grooms"} & set(data)):
            raise PresetError("it has no export options and no grooms")
        found, grooms = data.get("options", {}), data.get("grooms", [])
        if not isinstance(found, dict) or not isinstance(grooms, list):
            raise PresetError("its options or grooms are not what Save Preset writes")
        options = {k: _option(settings, k, v) for k, v in found.items() if k in OPTION_KEYS and hasattr(settings, k)}
        rows = []
        for g in grooms:
            if not isinstance(g, dict) or not isinstance(g.get("object", ""), str):
                raise PresetError("one of its grooms has no object name")
            try:
                rows.append((g.get("object", ""), bool(g.get("include", True)),
                             min(max(int(g.get("group_id", 0)), 0), MAX_GROUP_ID),
                             str(g.get("group_name", "")), bool(g.get("guides", False))))
            except (TypeError, ValueError, OverflowError):
                raise PresetError(f"the group ID of {g.get('object', '') or 'one of its grooms'} is "
                                  f"{json.dumps(g.get('group_id'))}") from None
    except PresetError as exc:
        raise PresetError(f"{name} is not a groom preset: {exc}") from None
    return options, rows


def apply_preset(settings, preset: tuple[dict, list[tuple]], objects) -> tuple[int, list[str]]:
    """Apply what read_preset read. Grooms are matched to scene objects by name. Returns (matched, missing names)."""
    options, rows = preset
    for k, v in options.items():
        setattr(settings, k, v)
    by_name = {it.obj.name if it.obj else it.name: it for it in settings.items}
    matched, missing = 0, []
    for name, include, group_id, group_name, guides in rows:
        item = by_name.get(name)
        if item is None:
            obj = objects.get(name)
            if obj is None or obj.type != "CURVES":
                missing.append(name)
                continue
            item = settings.items.add()
            item.obj, item.name = obj, obj.name
        item.include, item.group_id, item.group_name, item.guides = include, group_id, group_name, guides
        matched += 1
    return matched, missing


def load_preset(settings, path: str, objects) -> tuple[int, list[str]]:
    """Apply a preset. Grooms are matched to scene objects by name. Returns (matched, missing names). Raises
    PresetError, before anything is set, for a file that isn't a groom preset."""
    return apply_preset(settings, read_preset(settings, path), objects)
