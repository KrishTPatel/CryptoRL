"""Portable locations for repository resources and local runtime state."""

import os
from pathlib import Path


ROOT = Path(os.environ.get("CRYPTORL_ROOT", Path(__file__).resolve().parents[1])).expanduser().resolve()
MODELS = ROOT / "models"
FROZEN = MODELS / "phase11"
PAPER_DB = Path(os.environ.get("CRYPTORL_PAPER_DB", ROOT / "runs/paper_trading/terminal.sqlite3")).expanduser().resolve()
