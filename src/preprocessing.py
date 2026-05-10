from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from src.config import PROCESSED_DATA_DIR, REPORTS_DIR, ensure_directories
from src.data_loader import load_all_csvs, require_non_empty_datasets
from src.utils import normalize_text, safe_to_numeric, setup_logging, to_snake_case

SEX_MAP = {
    "male": "Male",
    "m": "Male",
    "female": "Female",
    "f": "Female",
    "both": "Both",
    "both sexes": "Both",
}


@dataclass
class PreprocessResult:
    master_df: pd.DataFrame
    log_lines: list[str]


def _normalize_categorical(df: pd.DataFrame, col: str) -> None:
    df[col] = df[col].where(df[col].notna(), None)
    df[col] = df[col].map(lambda v: normalize_text(v) if v is not None else None)
    if "sex" in col:
        df[col] = df[col].map(
            lambda x: SEX_MAP.get(str(x).lower(), str(x).title()) if x is not None else None
        )


def clean_single_dataframe(df: pd.DataFrame, source_file: str) -> tuple[pd.DataFrame, list[str]]:
    work = df.copy()
    work.columns = [to_snake_case(col) for col in work.columns]
    logs = [f"- Kaynak: `{source_file}` | başlangıç satırı={len(work)} | sütun={len(work.columns)}"]

    object_cols = [col for col in work.columns if work[col].dtype == "object"]
    for col in object_cols:
        _normalize_categorical(work, col)

    metric_cols = [
        col
        for col in work.columns
        if any(
            k in col for k in ["incidence", "mortality", "death", "case", "rate", "asr", "crude"]
        )
    ]
    for col in metric_cols:
        work[col] = safe_to_numeric(work[col])

    before_dupes = len(work)
    work = work.drop_duplicates().reset_index(drop=True)
    dropped = before_dupes - len(work)
    if dropped:
        logs.append(f"  - Tam yinelenen satırlar silindi: {dropped}")

    work["source_file"] = source_file
    logs.append(f"  - Son satır sayısı: {len(work)}")
    return work, logs


def build_master_dataset(
    output_path: Path = PROCESSED_DATA_DIR / "cleaned_master.csv",
) -> PreprocessResult:
    ensure_directories()
    logger = setup_logging()
    datasets = load_all_csvs()
    require_non_empty_datasets(datasets)

    cleaned_frames: list[pd.DataFrame] = []
    logs: list[str] = ["# Ön işlem günlüğü", ""]
    for dataset in datasets:
        cleaned_df, local_logs = clean_single_dataframe(dataset.dataframe, dataset.source_file.name)
        cleaned_frames.append(cleaned_df)
        logs.extend(local_logs)
        logger.info("Cleaned %s: %s rows", dataset.source_file.name, len(cleaned_df))

    master_df = pd.concat(cleaned_frames, ignore_index=True, sort=False)
    master_df.to_csv(output_path, index=False)
    (REPORTS_DIR / "preprocessing_log.md").write_text("\n".join(logs), encoding="utf-8")
    return PreprocessResult(master_df=master_df, log_lines=logs)


if __name__ == "__main__":
    build_master_dataset()
