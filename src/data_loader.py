from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from src.config import RAW_DATA_DIR


@dataclass(frozen=True)
class LoadedDataset:
    source_file: Path
    dataframe: pd.DataFrame


def discover_csv_files(raw_dir: Path = RAW_DATA_DIR) -> list[Path]:
    return sorted(raw_dir.glob("*.csv"))


def load_csv(path: Path, encoding: str = "utf-8") -> pd.DataFrame:
    try:
        return pd.read_csv(path, encoding=encoding)
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="latin1")


def load_all_csvs(raw_dir: Path = RAW_DATA_DIR) -> list[LoadedDataset]:
    return [
        LoadedDataset(source_file=path, dataframe=load_csv(path))
        for path in discover_csv_files(raw_dir)
    ]


def require_non_empty_datasets(datasets: list[LoadedDataset]) -> None:
    if not datasets:
        raise FileNotFoundError(
            "No CSV files found in data/raw. Add Kaggle files first, then rerun pipeline."
        )
