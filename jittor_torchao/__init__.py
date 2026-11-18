"""Pinned torchao on Jittor.

The upstream package and the Jittor runtime are upstream; this package owns the
pin and the version contract, nothing else.
"""

from . import pins

__version__ = pins.VERSION

__all__ = ["compatibility", "describe_versions", "pins", "verify_runtime"]

compatibility = pins.compatibility
describe_versions = pins.describe_versions
verify_runtime = pins.verify_runtime
