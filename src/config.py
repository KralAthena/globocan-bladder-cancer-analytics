from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
EXTERNAL_DATA_DIR = DATA_DIR / "external"

OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
TABLES_DIR = OUTPUTS_DIR / "tables"
REPORTS_DIR = OUTPUTS_DIR / "reports"
COUNTRY_BRIEFS_DIR = REPORTS_DIR / "country_briefs"
BOOKLETS_DIR = REPORTS_DIR / "booklets"


def ensure_directories() -> None:
    for path in [
        RAW_DATA_DIR,
        PROCESSED_DATA_DIR,
        EXTERNAL_DATA_DIR,
        FIGURES_DIR,
        TABLES_DIR,
        REPORTS_DIR,
        COUNTRY_BRIEFS_DIR,
        BOOKLETS_DIR,
        PROJECT_ROOT / "app",
        PROJECT_ROOT / "notebooks",
        PROJECT_ROOT / "tests",
    ]:
        path.mkdir(parents=True, exist_ok=True)
