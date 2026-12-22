"""Groom Exporter: Blender hair (Curves objects) to an Alembic groom for Unreal Engine.

Entry points for the add-on: `from .groom import register as register_groom, unregister as unregister_groom`.
"""

from . import hat_hair, ui


def register():
    ui.register()
    hat_hair.register()


def unregister():
    hat_hair.unregister()
    ui.unregister()
