"""Compatibility imports for earlier LOINC scripts."""
import sys
from pathlib import Path

if not __package__ and str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from lib.terminology.workspace import (
    NAME, SANDBOX, ScriptBackend as LabWorkspace, _isolated_python, allow_workspace, call_record,
)

__all__ = ["LabWorkspace", "NAME", "SANDBOX", "_isolated_python", "allow_workspace", "call_record"]
