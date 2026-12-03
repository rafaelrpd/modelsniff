"""modelsniff - sniff AI model files before you load them."""

__version__ = "0.1.0"

from .core import Finding, Result, Severity  # noqa: F401
from .detect import analyze_file  # noqa: F401
from .scan import scan  # noqa: F401

__all__ = ["__version__", "Finding", "Result", "Severity", "analyze_file", "scan"]
