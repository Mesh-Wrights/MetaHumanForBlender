"""Groom Exporter: Blender hair (Curves objects) to an Alembic groom for Unreal Engine.

Entry points for the add-on: `from .groom import register as register_groom, unregister as unregister_groom`.
"""

from . import check, ui


def register():
    ui.register()
    check.register()


def unregister():
    check.unregister()
    ui.unregister()
