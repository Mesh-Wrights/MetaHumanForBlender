"""Groom Exporter: Blender hair (Curves objects) to an Alembic groom for Unreal Engine, and Grow Hair to start a groom
from ready-made regions of the MetaHuman head.

Entry points for the add-on: `from .groom import register as register_groom, unregister as unregister_groom`.
"""

from . import check, grow
from . import guides  # Physics Guides: a sub-panel of the Groom Exporter
from . import ui


def register():
    ui.register()
    grow.register()
    check.register()
    guides.register()


def unregister():
    guides.unregister()
    check.unregister()
    grow.unregister()
    ui.unregister()
