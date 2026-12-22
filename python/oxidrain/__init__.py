"""oxidrain: unofficial, independent, Drain3-compatible log template miner (Rust core)."""

from importlib.metadata import version as _version

from oxidrain.template_miner import TemplateMiner

__version__ = _version("oxidrain")
DRAIN3_COMPAT = "0.9.11"

__all__ = ["DRAIN3_COMPAT", "TemplateMiner", "__version__"]
