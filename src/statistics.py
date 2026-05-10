from __future__ import annotations

import pandas as pd
from scipy.stats import mannwhitneyu


def descriptive_statistics(df: pd.DataFrame, metric_cols: list[str]) -> pd.DataFrame:
    available = [c for c in metric_cols if c in df.columns]
    if not available:
        return pd.DataFrame()
    return df[available].describe().T


def sex_group_difference(
    df: pd.DataFrame, sex_col: str, metric_col: str
) -> dict[str, float | None]:
    if sex_col not in df.columns or metric_col not in df.columns:
        return {"u_statistic": None, "p_value": None}
    males = df.loc[df[sex_col].str.lower() == "male", metric_col].dropna()
    females = df.loc[df[sex_col].str.lower() == "female", metric_col].dropna()
    if len(males) < 2 or len(females) < 2:
        return {"u_statistic": None, "p_value": None}
    stat, p_value = mannwhitneyu(males, females, alternative="two-sided")
    return {"u_statistic": float(stat), "p_value": float(p_value)}
