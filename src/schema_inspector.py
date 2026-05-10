from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from src.config import REPORTS_DIR, TABLES_DIR, ensure_directories
from src.data_loader import LoadedDataset, load_all_csvs, require_non_empty_datasets
from src.utils import setup_logging

KEYWORD_GROUPS = {
    "country": ["country", "nation", "location"],
    "sex": ["sex", "gender", "male", "female"],
    "age": ["age", "group", "year"],
    "incidence": ["incidence", "new", "case"],
    "mortality": ["mortality", "death", "deaths"],
    "rate": ["rate", "asr", "crude"],
}


@dataclass
class FileSchemaSummary:
    file_name: str
    rows: int
    columns: int
    potential_key_columns: str
    semantic_columns: str


def _potential_keys(df: pd.DataFrame) -> list[str]:
    keys: list[str] = []
    for col in df.columns:
        if df[col].isna().mean() < 0.05 and df[col].nunique(dropna=True) == len(df):
            keys.append(col)
    return keys


def _semantic_columns(df: pd.DataFrame) -> list[str]:
    hits: list[str] = []
    lower_cols = [c.lower() for c in df.columns]
    for label, keywords in KEYWORD_GROUPS.items():
        if any(any(key in col for key in keywords) for col in lower_cols):
            hits.append(label)
    return hits


def inspect_dataset(dataset: LoadedDataset) -> tuple[pd.DataFrame, FileSchemaSummary]:
    df = dataset.dataframe
    detail = pd.DataFrame(
        {
            "file_name": dataset.source_file.name,
            "column_name": df.columns,
            "dtype": [str(df[c].dtype) for c in df.columns],
            "missing_count": [int(df[c].isna().sum()) for c in df.columns],
            "missing_ratio": [float(df[c].isna().mean()) for c in df.columns],
            "n_unique": [int(df[c].nunique(dropna=True)) for c in df.columns],
        }
    )
    summary = FileSchemaSummary(
        file_name=dataset.source_file.name,
        rows=len(df),
        columns=df.shape[1],
        potential_key_columns=", ".join(_potential_keys(df)) or "None",
        semantic_columns=", ".join(_semantic_columns(df)) or "None",
    )
    return detail, summary


def build_schema_audit_report() -> tuple[pd.DataFrame, pd.DataFrame]:
    ensure_directories()
    logger = setup_logging()
    datasets = load_all_csvs()
    require_non_empty_datasets(datasets)

    details: list[pd.DataFrame] = []
    summaries: list[dict[str, object]] = []
    for dataset in datasets:
        detail, summary = inspect_dataset(dataset)
        details.append(detail)
        summaries.append(summary.__dict__)
        logger.info(
            "Audited %s (%s rows, %s columns)", summary.file_name, summary.rows, summary.columns
        )

    detail_df = pd.concat(details, ignore_index=True)
    summary_df = pd.DataFrame(summaries)
    detail_df.to_csv(TABLES_DIR / "schema_audit_columns.csv", index=False)
    summary_df.to_csv(TABLES_DIR / "schema_audit_files.csv", index=False)
    _write_markdown_report(summary_df, detail_df, REPORTS_DIR / "schema_audit_report.md")
    return summary_df, detail_df


def _write_markdown_report(
    summary_df: pd.DataFrame, detail_df: pd.DataFrame, output_path: Path
) -> None:
    lines = [
        "# Şema denetim raporu",
        "",
        "Bu rapor `data/raw` altındaki CSV dosyalarından otomatik üretilmiştir.",
        "",
        "## Dosya düzeyi özet",
        "",
        summary_df.to_markdown(index=False),
        "",
        "## Sütun düzeyi ayrıntılar",
        "",
        detail_df.to_markdown(index=False),
        "",
        "> Tıbbi uyarı: Analiz yalnızca bilgilendirme ve eğitim amaçlıdır.",
    ]
    output_path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    build_schema_audit_report()
