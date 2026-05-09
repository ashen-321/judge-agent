"""Shared pytest fixtures for cross-cutting judge tests."""
from __future__ import annotations

import os
import sys
from pathlib import Path

# Make the project root importable without installing the package.
_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

os.environ.setdefault("AUDIT_LOG_PATH", str(_ROOT / "data" / "audit_log.jsonl"))
