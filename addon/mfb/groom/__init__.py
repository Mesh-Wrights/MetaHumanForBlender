"""Groom Exporter: Blender hair (Curves objects) to an Alembic groom for Unreal Engine.

Entry points for the add-on: `from .groom import register as register_groom, unregister as unregister_groom`.
"""

from . import strand_look, ui


def register():
    ui.register()
    strand_look.register()          # its panel sits inside the Groom Exporter's


def unregister():
    strand_look.unregister()
    ui.unregister()
