"""Groom Exporter: Blender hair (Curves objects) to an Alembic groom for Unreal Engine, and Grow Hair to start a groom
from ready-made regions of the MetaHuman head.

Entry points for the add-on: `from .groom import register as register_groom, unregister as unregister_groom`.
"""

from . import grow, ui


def register():
    ui.register()
    grow.register()


def unregister():
    grow.unregister()
    ui.unregister()
