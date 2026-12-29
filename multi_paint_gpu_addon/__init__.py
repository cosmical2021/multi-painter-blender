# SPDX-License-Identifier: GPL-3.0-or-later
"""Multi-Paint GPU: paint, clone, path-clone, heal and inpaint on many texture
layers at once, with all pixel work done by the Rust/wgpu engine."""

from . import backend, operators, props, ui

_modules = (props, operators, ui)


def register():
    for m in _modules:
        m.register()


def unregister():
    for m in reversed(_modules):
        m.unregister()
    backend.shutdown()
