"""Puts the project root on sys.path so ``scripts/`` resolves as a package."""

import sys
from pathlib import Path

# Runs at module load time, before any test module is imported.
_repo_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_repo_root))

# Explicitly import the scripts package to verify it works
import scripts  # noqa: F401
