from __future__ import annotations

from src.analysis import run_analysis
from src.schema_inspector import build_schema_audit_report
from src.visualizations import create_all_figures


def run_full_pipeline() -> None:
    build_schema_audit_report()
    featured_df = run_analysis()
    create_all_figures(featured_df)


if __name__ == "__main__":
    run_full_pipeline()
