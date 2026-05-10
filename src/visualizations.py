from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import plotly.express as px
import seaborn as sns
from matplotlib import cm

from src.config import FIGURES_DIR, PROCESSED_DATA_DIR, ensure_directories
from src.region_mapping import country_to_iso3

sns.set_theme(style="whitegrid", context="talk")
plt.rcParams["figure.dpi"] = 180


def _pick_col(columns: list[str], keywords: list[str]) -> str | None:
    for col in columns:
        if any(k in col.lower() for k in keywords):
            return col
    return None


def _savefig(name: str) -> Path:
    path = FIGURES_DIR / name
    plt.tight_layout()
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    return path


def create_all_figures(master_df: pd.DataFrame) -> None:
    ensure_directories()
    cols = list(master_df.columns)
    country_col = _pick_col(cols, ["country", "location", "nation"])
    sex_col = _pick_col(cols, ["sex", "gender"])
    age_col = _pick_col(cols, ["age"])
    incidence_col = _pick_col(cols, ["incidence", "new_case", "case"])
    mortality_col = _pick_col(cols, ["mortality", "death"])

    if country_col and incidence_col:
        top_inc = (
            master_df[[country_col, incidence_col]]
            .dropna()
            .groupby(country_col)[incidence_col]
            .sum()
            .nlargest(10)
        )
        plt.figure(figsize=(12, 6))
        sns.barplot(x=top_inc.values, y=top_inc.index, color="#2F6BAA")
        plt.title("İnsidansa Göre İlk 10 Ülke")
        plt.xlabel("İnsidans (sayım)")
        plt.ylabel("Ülke")
        _savefig("top_incidence_countries.png")

    if country_col and mortality_col:
        top_m = (
            master_df[[country_col, mortality_col]]
            .dropna()
            .groupby(country_col)[mortality_col]
            .sum()
            .nlargest(10)
        )
        plt.figure(figsize=(12, 6))
        sns.barplot(x=top_m.values, y=top_m.index, color="#B22222")
        plt.title("Mortaliteye Göre İlk 10 Ülke")
        plt.xlabel("Mortalite (sayım)")
        plt.ylabel("Ülke")
        _savefig("top_mortality_countries.png")

    if sex_col and incidence_col:
        plt.figure(figsize=(8, 5))
        sns.barplot(
            data=master_df,
            x=sex_col,
            y=incidence_col,
            estimator="mean",
            errorbar=None,
            palette="Set2",
        )
        plt.title("Cinsiyete Göre İnsidans Karşılaştırması")
        plt.xlabel("Cinsiyet")
        plt.ylabel("Ortalama İnsidans")
        _savefig("sex_comparison.png")

    if age_col and incidence_col:
        plt.figure(figsize=(12, 5))
        age_summary = (
            master_df.groupby(age_col)[incidence_col].mean(numeric_only=True).reset_index()
        )
        sns.barplot(data=age_summary, x=age_col, y=incidence_col, color="#4C72B0")
        plt.xticks(rotation=45, ha="right")
        plt.title("Yaş Grubuna Göre Dağılım (Ortalama İnsidans)")
        _savefig("age_distribution.png")

    if incidence_col and mortality_col:
        plt.figure(figsize=(8, 6))
        sns.scatterplot(
            data=master_df,
            x=incidence_col,
            y=mortality_col,
            hue="region" if "region" in cols else None,
        )
        plt.title("Mortalite ve İnsidans")
        _savefig("mortality_vs_incidence_scatter.png")

        corr_cols = [
            c
            for c in [incidence_col, mortality_col, "mortality_incidence_ratio", "burden_score"]
            if c in cols
        ]
        if len(corr_cols) >= 2:
            plt.figure(figsize=(7, 5))
            sns.heatmap(
                master_df[corr_cols].corr(numeric_only=True), annot=True, cmap="coolwarm", fmt=".2f"
            )
            plt.title("Korelasyon Isı Haritası")
            _savefig("heatmap_country_metrics.png")

    if country_col and incidence_col:
        map_df = master_df[[country_col, incidence_col]].copy()
        map_df["iso3"] = map_df[country_col].map(country_to_iso3)
        map_df = map_df.dropna(subset=["iso3"])
        map_fig = px.choropleth(
            map_df,
            locations="iso3",
            locationmode="ISO-3",
            color=incidence_col,
            hover_name=country_col,
            title="Ülke Düzeyinde İnsidans (Küresel Isı Haritası)",
            color_continuous_scale="Blues",
        )
        map_fig.write_html(FIGURES_DIR / "choropleth_incidence.html")

    if country_col and mortality_col:
        map_df = master_df[[country_col, mortality_col]].copy()
        map_df["iso3"] = map_df[country_col].map(country_to_iso3)
        map_df = map_df.dropna(subset=["iso3"])
        map_fig = px.choropleth(
            map_df,
            locations="iso3",
            locationmode="ISO-3",
            color=mortality_col,
            hover_name=country_col,
            title="Ülke Düzeyinde Mortalite (Küresel Isı Haritası)",
            color_continuous_scale="Reds",
        )
        map_fig.write_html(FIGURES_DIR / "choropleth_mortality.html")

    if "region" in cols and incidence_col:
        region_summary = (
            master_df.groupby("region")[incidence_col].sum().sort_values(ascending=False)
        )
        plt.figure(figsize=(10, 5))
        sns.barplot(x=region_summary.index, y=region_summary.values, color="#4C72B0")
        plt.xticks(rotation=30, ha="right")
        plt.title("Bölge Özeti (İnsidans)")
        plt.ylabel("Toplam İnsidans")
        _savefig("region_summary_bar.png")

    rate_col = _pick_col(cols, ["asr", "crude", "rate"])
    if rate_col:
        plt.figure(figsize=(9, 5))
        if "region" in cols:
            sns.violinplot(data=master_df, x="region", y=rate_col, inner="quartile")
        else:
            sns.violinplot(data=master_df, y=rate_col, inner="quartile")
        plt.title("Bölgeye Göre Oran Dağılımı")
        _savefig("rates_violin.png")

    if country_col and "burden_score" in cols:
        ranked = (
            master_df.groupby(country_col)["burden_score"]
            .mean()
            .sort_values(ascending=False)
            .head(15)
        )
        plt.figure(figsize=(12, 7))
        plt.hlines(y=ranked.index, xmin=0, xmax=ranked.values, color="#1f77b4")
        plt.plot(ranked.values, ranked.index, "o")
        plt.title("Sıralı Lollipop: Yük Skoru")
        plt.xlabel("Yük Skoru")
        if len(ranked):
            top_name = ranked.index[0]
            top_val = ranked.iloc[0]
            plt.annotate(
                f"En yüksek: {top_name}",
                xy=(top_val, top_name),
                xytext=(top_val * 0.85, top_name),
                arrowprops={"arrowstyle": "->"},
            )
        _savefig("ranked_lollipop_burden.png")

    if country_col and incidence_col and mortality_col:
        quad = master_df[[country_col, incidence_col, mortality_col]].dropna().copy()
        if not quad.empty:
            inc_median = quad[incidence_col].median()
            mort_median = quad[mortality_col].median()
            quad["zone"] = "Diğer"
            quad.loc[
                (quad[incidence_col] >= inc_median) & (quad[mortality_col] >= mort_median),
                "zone",
            ] = "Yüksek-Yüksek Aykırı Bölge"
            plt.figure(figsize=(9, 7))
            sns.scatterplot(data=quad, x=incidence_col, y=mortality_col, hue="zone")
            plt.axvline(inc_median, linestyle="--", color="gray")
            plt.axhline(mort_median, linestyle="--", color="gray")
            plt.title("Aykırı Değer Kuadranı: İnsidans vs Mortalite")
            _savefig("outlier_quadrant.png")

    if country_col and sex_col and incidence_col:
        slope = (
            master_df[master_df[sex_col].isin(["Male", "Female"])]
            .groupby([country_col, sex_col])[incidence_col]
            .sum()
            .unstack(fill_value=0)
        )
        if "Male" in slope.columns and "Female" in slope.columns and len(slope) > 0:
            top_countries = slope.assign(total=slope["Male"] + slope["Female"]).nlargest(
                10, "total"
            )
            plt.figure(figsize=(10, 6))
            for idx, (_, row) in enumerate(top_countries.iterrows()):
                plt.plot([0, 1], [row["Female"], row["Male"]], marker="o", color=cm.tab20(idx % 20))
            plt.xticks([0, 1], ["Kadın", "Erkek"])
            plt.ylabel("İnsidans")
            plt.title("Eğim Çizgisi: Kadın ve Erkek İnsidansı")
            _savefig("slope_chart_sex.png")

    if country_col and "burden_score" in cols and "region" in cols:
        treemap_df = (
            master_df.groupby(["region", country_col], dropna=False)["burden_score"]
            .mean()
            .reset_index()
        )
        treemap_df["region"] = treemap_df["region"].astype(str).str.strip()
        treemap_df[country_col] = treemap_df[country_col].astype(str).str.strip()
        treemap_df = treemap_df[
            (treemap_df["region"] != "")
            & (treemap_df["region"].str.lower() != "unknown")
            & (treemap_df[country_col] != "")
            & (treemap_df[country_col].str.lower() != "unknown")
        ]
        if not treemap_df.empty:
            treemap = px.treemap(
                treemap_df,
                path=["region", country_col],
                values="burden_score",
                color="burden_score",
                color_continuous_scale="Viridis",
                title="Treemap: Bölge ve Ülkelere Göre Yük Skoru",
            )
            treemap.write_html(FIGURES_DIR / "treemap_burden.html")


if __name__ == "__main__":
    path = PROCESSED_DATA_DIR / "cleaned_master.csv"
    if path.exists():
        create_all_figures(pd.read_csv(path))
