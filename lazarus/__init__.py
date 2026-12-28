"""Lazarus 1.1: restoration of retro video captured through cheap AV-to-HDMI converters."""
__version__ = "1.1.0"
from .pipeline import LazarusRestorer, Lazarus, restore  # noqa: F401
from .upscale import OutputScaler, scale_output, output_geometry  # noqa: F401
