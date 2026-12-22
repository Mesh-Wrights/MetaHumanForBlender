"""Groom Exporter: Blender hair (Curves objects) to an Alembic groom for Unreal Engine.

Entry points for the add-on: `from .groom import register as register_groom, unregister as unregister_groom`.
"""

from . import binding, ui


def register():
    ui.register()
    binding.register()


def unregister():
    binding.unregister()
    ui.unregister()
