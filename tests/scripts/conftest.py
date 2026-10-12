"""Add the repository root to the import path so tests can import ``scripts``."""

import sys
from pathlib import Path

_repo_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_repo_root))

import scripts  # noqa: F401
