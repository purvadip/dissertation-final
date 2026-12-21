"""UAE Corporate Tax compliance RAG prototype ("From Rulebook to Risk Signal")."""

from .config import Settings
from .pipeline import Answer, ComplianceAssistant

__all__ = ["Answer", "ComplianceAssistant", "Settings"]
__version__ = "2.0.0"
