from __future__ import annotations

import numpy as np
import pandas as pd

from src.region_mapping import RegionMapper


def _pick_col(columns: list[str], keywords: list[str]) -> str | None:
    for col in columns:
        if any(key in col.lower() for key in keywords):
            return col
    return None


def _minmax(series: pd.Series) -> pd.Series:
    min_v = series.min(skipna=True)
    max_v = series.max(skipna=True)
    if pd.isna(min_v) or pd.isna(max_v) or max_v == min_v:
        return pd.Series(np.nan, index=series.index)
    return (series - min_v) / (max_v - min_v)


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    work = df.copy()
    cols = list(work.columns)
    country_col = _pick_col(cols, ["country", "location", "nation"])
    incidence_col = _pick_col(cols, ["incidence", "new_case", "case"])
    mortality_col = _pick_col(cols, ["mortality", "death"])

    if incidence_col and mortality_col:
        work["mortality_incidence_ratio"] = work[mortality_col] / work[incidence_col].replace(
            0, np.nan
        )

    if country_col:
        mapper = RegionMapper()
        work["region"] = work[country_col].map(mapper.map_country_to_region)
    else:
        work["region"] = "Unknown"

    if incidence_col:
        work["incidence_rank"] = work[incidence_col].rank(ascending=False, method="min")
    if mortality_col:
        work["mortality_rank"] = work[mortality_col].rank(ascending=False, method="min")

    if incidence_col and mortality_col:
        i_norm = _minmax(work[incidence_col].fillna(0))
        m_norm = _minmax(work[mortality_col].fillna(0))
        ratio_norm = _minmax(work["mortality_incidence_ratio"].fillna(0))
        work["burden_score"] = 0.45 * i_norm + 0.45 * m_norm + 0.10 * ratio_norm
        work["normalized_burden_index"] = _minmax(work["burden_score"].fillna(0))
        non_null = work["normalized_burden_index"].dropna()
        if len(non_null) >= 3 and non_null.nunique() >= 2:
            codes = pd.qcut(
                work["normalized_burden_index"].fillna(0),
                q=3,
                labels=False,
                duplicates="drop",
            )
            label_map = {0: "Low", 1: "Medium", 2: "High"}
            work["severity_band"] = (
                pd.Series(codes, index=work.index).map(label_map).fillna("Unknown")
            )
        else:
            work["severity_band"] = "Unknown"

    sex_col = _pick_col(cols, ["sex", "gender"])
    if country_col and sex_col and incidence_col:
        pivot = (
            work.pivot_table(
                index=country_col, columns=sex_col, values=incidence_col, aggfunc="sum"
            )
            .reset_index()
            .rename_axis(None, axis=1)
        )
        if "Male" in pivot.columns and "Female" in pivot.columns:
            pivot["male_female_gap"] = pivot["Male"] - pivot["Female"]
            work = work.merge(pivot[[country_col, "male_female_gap"]], on=country_col, how="left")

    return work
