"""Pytest configuration for discrimination_module tests."""

import sys
from pathlib import Path

DISC_ROOT = Path(__file__).resolve().parent.parent
if str(DISC_ROOT) not in sys.path:
    sys.path.insert(0, str(DISC_ROOT))
