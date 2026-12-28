"""Local detection and redaction with MiniLM, rules, or both."""

from .privacy import Finding, PrivacyFilter, Result
from .hybrid import HybridFilter
from .detectors import ModelFilter, RulesFilter, load_filter

__version__ = "0.1.1"

__all__ = ["Finding", "PrivacyFilter", "HybridFilter", "ModelFilter", "RulesFilter",
           "Result", "load_filter", "__version__"]
