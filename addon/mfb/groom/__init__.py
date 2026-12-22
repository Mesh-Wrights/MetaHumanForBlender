"""Groom Exporter: Blender hair (Curves objects) to an Alembic groom for Unreal Engine.

Entry points for the add-on: `from .groom import register as register_groom, unregister as unregister_groom`.
"""

from . import ui
from . import eyelash


def register():
    ui.register()
    eyelash.register()


def unregister():
    eyelash.unregister()
    ui.unregister()
