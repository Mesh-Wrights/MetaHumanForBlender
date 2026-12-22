"""Groom Exporter: Blender hair (Curves objects) to an Alembic groom for Unreal Engine.

Entry points for the add-on: `from .groom import register as register_groom, unregister as unregister_groom`.
"""

from . import guides  # Physics Guides: a sub-panel of the Groom Exporter
from . import ui


def register():
    ui.register()
    guides.register()


def unregister():
    guides.unregister()
    ui.unregister()
