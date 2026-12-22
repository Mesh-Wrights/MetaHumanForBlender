"""Groom Exporter: Blender hair (Curves objects) to an Alembic groom for Unreal Engine.

Entry points for the add-on: `from .groom import register as register_groom, unregister as unregister_groom`.
"""

from . import styles, ui


def register():
    ui.register()
    styles.register()


def unregister():
    styles.unregister()
    ui.unregister()
