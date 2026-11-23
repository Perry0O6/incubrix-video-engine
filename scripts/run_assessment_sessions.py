#!/usr/bin/env python3
"""One-command assessment session launcher for IncuBrix Video Engine M9."""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure src/ is on PYTHONPATH
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from runner.cli import main

if __name__ == "__main__":
    sys.exit(main())
