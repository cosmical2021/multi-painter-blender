# SPDX-License-Identifier: GPL-3.0-or-later
"""Access to the compiled GPU engine (multi_paint_gpu.pyd built from the Rust crate).

One Engine instance lives for the whole Blender session: it owns the GPU
device, the uploaded texture layers and the undo history.
"""

import traceback

import bpy

_MODULE = None
_MODULE_ERROR = None
_ENGINE = None
_ENGINE_ERROR = None


class BackendError(RuntimeError):
    pass


def _prefs():
    try:
        return bpy.context.preferences.addons[__package__].preferences
    except (KeyError, AttributeError):
        return None


def module():
    """Import the extension module (cached); raise BackendError when missing."""
    global _MODULE, _MODULE_ERROR
    if _MODULE is not None:
        return _MODULE
    if _MODULE_ERROR is not None:
        raise BackendError(_MODULE_ERROR)
    try:
        from . import multi_paint_gpu as m
    except Exception as ex:  # ImportError, OSError (missing VC runtime), ...
        _MODULE_ERROR = (f"The GPU engine module could not be loaded ({ex}). "
                         "Build it with build.ps1 (cargo build --release) and copy "
                         "multi_paint_gpu.pyd next to __init__.py.")
        raise BackendError(_MODULE_ERROR) from ex
    _MODULE = m
    return m


def engine():
    """The shared Engine; created on first use."""
    global _ENGINE, _ENGINE_ERROR
    if _ENGINE is not None:
        return _ENGINE
    if _ENGINE_ERROR is not None:
        raise BackendError(_ENGINE_ERROR)
    m = module()
    prefs = _prefs()
    high = prefs.high_performance_gpu if prefs is not None else True
    try:
        eng = m.Engine(high)
    except Exception as ex:
        traceback.print_exc()
        _ENGINE_ERROR = f"No usable GPU for Multi-Paint ({ex})"
        raise BackendError(_ENGINE_ERROR) from ex
    if prefs is not None:
        eng.set_undo_limits(prefs.undo_steps, int(prefs.undo_memory_mb) * 1024 * 1024)
    _ENGINE = eng
    return eng


def ready():
    return _ENGINE is not None


def status():
    """(ok, message) for the UI without forcing device creation."""
    if _ENGINE is not None:
        return True, _ENGINE.adapter_info()
    if _ENGINE_ERROR is not None:
        return False, _ENGINE_ERROR
    if _MODULE_ERROR is not None:
        return False, _MODULE_ERROR
    try:
        module()
    except BackendError as ex:
        return False, str(ex)
    return True, "GPU engine loaded (device is created when painting starts)"


def undo_count():
    return _ENGINE.undo_count() if _ENGINE is not None else 0


def redo_count():
    return _ENGINE.redo_count() if _ENGINE is not None else 0


def apply_undo_limits():
    prefs = _prefs()
    if _ENGINE is not None and prefs is not None:
        _ENGINE.set_undo_limits(prefs.undo_steps, int(prefs.undo_memory_mb) * 1024 * 1024)


def shutdown():
    global _ENGINE, _ENGINE_ERROR
    if _ENGINE is not None:
        try:
            _ENGINE.clear_undo()
            _ENGINE.clear_layers()
        except Exception:
            pass
    _ENGINE = None
    _ENGINE_ERROR = None
