"""Shared pytest fixtures for cross-cutting judge tests."""
from __future__ import annotations

import os
import sys
from pathlib import Path

# Make the impl/ directory importable without installing the package.
_HERE = Path(__file__).resolve().parent
_IMPL = _HERE.parent
if str(_IMPL) not in sys.path:
    sys.path.insert(0, str(_IMPL))

os.environ.setdefault("AUDIT_LOG_PATH", str(_IMPL / "data" / "audit_log.jsonl"))
