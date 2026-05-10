from pathlib import Path
from unittest.mock import patch

import pandas as pd

from src.analysis import (
    build_country_benchmark,
    compute_data_quality_metrics,
    detect_columns,
    explain_ai_risk_drivers,
    export_country_briefs,
    export_top_burden_pdf_booklet,
    generate_ai_analysis_brief,
    generate_country_brief,
    generate_country_policy_note,
    generate_dynamic_insights,
    generate_metric_trend_projection,
    select_metric_column,
    simulate_ai_policy_scenario,
)
from src.feature_engineering import add_engineered_features


def test_add_engineered_features_creates_ratio_and_rank() -> None:
    df = pd.DataFrame(
        {
            "country": ["A", "B"],
            "sex": ["Male", "Female"],
            "incidence": [100, 50],
            "mortality": [40, 10],
        }
    )
    out = add_engineered_features(df)
    assert "mortality_incidence_ratio" in out.columns
    assert "incidence_rank" in out.columns
    assert "mortality_rank" in out.columns
    assert out["incidence_rank"].min() == 1


def test_add_engineered_features_handles_empty_df() -> None:
    df = pd.DataFrame(columns=["country", "incidence", "mortality"])
    out = add_engineered_features(df)
    assert isinstance(out, pd.DataFrame)


def test_detect_columns_and_metric_selection() -> None:
    df = pd.DataFrame({"country": ["A"], "incidence_rate": [12.0], "asr": [10.0]})
    detected = detect_columns(df)
    assert detected["country"] == "country"
    assert select_metric_column(df, "rate") == "incidence_rate"
    assert select_metric_column(df, "asr") == "asr"


def test_quality_and_insight_generation() -> None:
    df = pd.DataFrame(
        {
            "country": ["United States", "Germany"],
            "region": ["North America", "Europe"],
            "incidence": [100, 90],
            "mortality": [40, 30],
            "burden_score": [0.8, 0.7],
            "mortality_incidence_ratio": [0.4, 0.33],
        }
    )
    quality = compute_data_quality_metrics(df)
    insights = generate_dynamic_insights(df)
    assert quality["rows"] == 2
    assert isinstance(insights, list)
    assert len(insights) >= 1


def test_build_country_benchmark() -> None:
    df = pd.DataFrame(
        {
            "country": ["A", "B", "A"],
            "region": ["R1", "R1", "R1"],
            "incidence": [100, 50, 120],
            "mortality": [40, 20, 45],
            "mortality_incidence_ratio": [0.4, 0.4, 0.375],
            "burden_score": [0.8, 0.5, 0.9],
        }
    )
    benchmark = build_country_benchmark(df, "A")
    assert not benchmark.empty
    assert {"metric", "selected_country", "region_median", "global_median"}.issubset(
        benchmark.columns
    )


def test_generate_ai_analysis_brief() -> None:
    df = pd.DataFrame(
        {
            "country": ["A", "B", "C", "A"],
            "region": ["R1", "R1", "R2", "R1"],
            "incidence": [120, 80, 60, 100],
            "mortality": [50, 30, 20, 40],
            "mortality_incidence_ratio": [0.42, 0.38, 0.33, 0.40],
            "rate": [20.0, 16.0, 12.0, 18.0],
        }
    )
    brief = generate_ai_analysis_brief(df, metric_type="rate")
    assert isinstance(brief, dict)
    assert "risk_level" in brief
    assert "risk_score" in brief
    assert "findings" in brief and isinstance(brief["findings"], list)
    assert "actions" in brief and isinstance(brief["actions"], list)
    assert "risk_drivers" in brief
    assert "priority_table" in brief
    assert brief["risk_score"] >= 0


def test_simulate_ai_policy_scenario() -> None:
    df = pd.DataFrame(
        {
            "country": ["A", "B", "C", "A"],
            "region": ["R1", "R1", "R2", "R1"],
            "incidence": [120, 80, 60, 100],
            "mortality": [50, 30, 20, 40],
            "mortality_incidence_ratio": [0.42, 0.38, 0.33, 0.40],
        }
    )
    out = simulate_ai_policy_scenario(
        df,
        metric_type="count",
        incidence_reduction_pct=10.0,
        mortality_reduction_pct=20.0,
    )
    assert isinstance(out, dict)
    assert "base_risk_score" in out
    assert "new_risk_score" in out
    assert "delta_risk_score" in out
    assert isinstance(out["summary"], str)


def test_ai_explanation_and_policy_note_and_trend_projection() -> None:
    df = pd.DataFrame(
        {
            "country": ["A", "A", "B", "B", "C", "C"],
            "region": ["R1", "R1", "R1", "R1", "R2", "R2"],
            "year": [2020, 2021, 2020, 2021, 2020, 2021],
            "incidence": [120, 125, 80, 84, 60, 63],
            "mortality": [50, 52, 30, 31, 20, 21],
            "mortality_incidence_ratio": [0.42, 0.42, 0.38, 0.37, 0.33, 0.33],
        }
    )
    brief = generate_ai_analysis_brief(df, metric_type="count")
    explanation = explain_ai_risk_drivers(brief)
    trend = generate_metric_trend_projection(df, metric_type="count", horizon_years=2)
    note = generate_country_policy_note(df, "A", metric_type="count")

    assert isinstance(explanation, list)
    assert len(explanation) >= 1
    assert isinstance(trend, dict)
    assert "available" in trend
    assert isinstance(note, str)
    assert "Politika Notu - A" in note


def test_generate_country_brief_contains_sections() -> None:
    df = pd.DataFrame(
        {
            "country": ["A", "B"],
            "region": ["R1", "R1"],
            "incidence": [100, 50],
            "mortality": [40, 20],
            "mortality_incidence_ratio": [0.4, 0.4],
            "burden_score": [0.8, 0.5],
        }
    )
    brief = generate_country_brief(df, "A", audience="research")
    assert "Ülke Özeti" in brief
    assert "Karşılaştırma özeti" in brief
    assert "Etik" in brief
    assert "Metod notları" in brief


def test_export_country_briefs_writes_files(tmp_path: Path) -> None:
    df = pd.DataFrame(
        {
            "country": ["A", "B"],
            "region": ["R1", "R1"],
            "incidence": [100, 50],
            "mortality": [40, 20],
            "mortality_incidence_ratio": [0.4, 0.4],
            "burden_score": [0.8, 0.5],
        }
    )
    with patch("src.analysis.COUNTRY_BRIEFS_DIR", tmp_path):
        count = export_country_briefs(df, audience_modes=("executive", "research"))
    files = list(tmp_path.glob("*_brief.md"))
    assert count == 4
    assert len(files) == 4


def test_export_top_burden_pdf_booklet(tmp_path: Path) -> None:
    df = pd.DataFrame(
        {
            "country": ["A", "B", "C"],
            "region": ["R1", "R1", "R2"],
            "incidence": [100, 50, 40],
            "mortality": [40, 20, 10],
            "mortality_incidence_ratio": [0.4, 0.4, 0.25],
            "burden_score": [0.9, 0.5, 0.4],
        }
    )
    out = export_top_burden_pdf_booklet(df, top_n=2, output_path=tmp_path / "booklet.pdf")
    assert out is not None
    assert out.exists()
