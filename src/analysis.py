from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages

from src.config import (
    BOOKLETS_DIR,
    COUNTRY_BRIEFS_DIR,
    PROCESSED_DATA_DIR,
    REPORTS_DIR,
    TABLES_DIR,
    ensure_directories,
)
from src.feature_engineering import add_engineered_features
from src.preprocessing import build_master_dataset
from src.region_mapping import country_to_iso3
from src.statistics import descriptive_statistics


def _pick_col(columns: list[str], keywords: list[str]) -> str | None:
    for col in columns:
        if any(k in col.lower() for k in keywords):
            return col
    return None


def _safe_top(df: pd.DataFrame, col: str, n: int = 10) -> pd.DataFrame:
    return df.sort_values(col, ascending=False).head(n).reset_index(drop=True)


def detect_columns(df: pd.DataFrame) -> dict[str, str | None]:
    cols = list(df.columns)
    return {
        "country": _pick_col(cols, ["country", "location", "nation"]),
        "sex": _pick_col(cols, ["sex", "gender"]),
        "age": _pick_col(cols, ["age"]),
        "incidence": _pick_col(cols, ["incidence", "new_case", "case"]),
        "mortality": _pick_col(cols, ["mortality", "death"]),
        "rate": _pick_col(cols, ["rate", "crude"]),
        "asr": _pick_col(cols, ["asr", "age_standardized"]),
        "burden_score": "burden_score" if "burden_score" in cols else None,
        "mir": "mortality_incidence_ratio" if "mortality_incidence_ratio" in cols else None,
    }


def select_metric_column(df: pd.DataFrame, metric_type: str = "auto") -> str | None:
    detected = detect_columns(df)
    if metric_type == "count":
        return detected["incidence"] or detected["mortality"]
    if metric_type == "rate":
        return detected["rate"] or detected["asr"] or detected["incidence"]
    if metric_type == "asr":
        return detected["asr"] or detected["rate"] or detected["incidence"]
    return detected["incidence"] or detected["rate"] or detected["asr"]


def compute_data_quality_metrics(df: pd.DataFrame) -> dict[str, object]:
    detected = detect_columns(df)
    country_col = detected["country"]
    missing_ratio = float(df.isna().mean().mean()) if len(df.columns) else 0.0
    missing_cells = int(df.isna().sum().sum())
    coverage = {"iso3_coverage_ratio": None, "mapped_country_count": 0, "unmapped_country_count": 0}
    unmapped: list[str] = []
    if country_col:
        countries = sorted(
            {str(v).strip() for v in df[country_col].dropna().unique() if str(v).strip()}
        )
        mapped = [country_to_iso3(c) for c in countries]
        mapped_count = sum(1 for m in mapped if m)
        unmapped = [c for c, m in zip(countries, mapped, strict=False) if not m]
        coverage = {
            "iso3_coverage_ratio": (mapped_count / len(countries)) if countries else 0.0,
            "mapped_country_count": mapped_count,
            "unmapped_country_count": len(unmapped),
        }
    return {
        "missing_ratio": missing_ratio,
        "missing_cells": missing_cells,
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "unmapped_countries": unmapped[:25],
        **coverage,
    }


def generate_dynamic_insights(df: pd.DataFrame) -> list[str]:
    detected = detect_columns(df)
    country_col = detected["country"]
    incidence_col = detected["incidence"]
    mortality_col = detected["mortality"]
    insights: list[str] = []

    if country_col and "burden_score" in df.columns:
        top_country = (
            df.groupby(country_col)["burden_score"]
            .mean()
            .sort_values(ascending=False)
            .head(1)
            .index.tolist()
        )
        if top_country:
            insights.append(f"En yüksek ortalama yük skoru: {top_country[0]}.")

    if incidence_col and mortality_col:
        corr = df[[incidence_col, mortality_col]].corr(numeric_only=True).iloc[0, 1]
        if not np.isnan(corr):
            insights.append(
                f"İnsidans–mortalite birlikte hareketi (betimsel korelasyon): {corr:.2f}."
            )

    if "mortality_incidence_ratio" in df.columns and country_col:
        mir_top = (
            df.groupby(country_col)["mortality_incidence_ratio"]
            .mean()
            .replace([np.inf, -np.inf], np.nan)
            .dropna()
            .sort_values(ascending=False)
            .head(1)
            .index.tolist()
        )
        if mir_top:
            insights.append(f"En yüksek mortalite/insidans oranı gözlemi: {mir_top[0]}.")

    if "male_female_gap" in df.columns:
        mean_gap = (
            float(df["male_female_gap"].dropna().mean())
            if df["male_female_gap"].notna().any()
            else np.nan
        )
        if not np.isnan(mean_gap):
            direction = "erkek tarafı daha yüksek" if mean_gap > 0 else "kadın tarafı daha yüksek"
            insights.append(
                f"Cinsiyet farkı yönü ortalama olarak {direction} (ölçü: {mean_gap:.2f})."
            )

    if "region" in df.columns and incidence_col:
        top_region = (
            df.groupby("region")[incidence_col]
            .mean(numeric_only=True)
            .sort_values(ascending=False)
            .head(1)
            .index
        )
        if len(top_region):
            insights.append(
                f"Mevcut filtreye göre en yüksek ortalama insidans bölgesi: {top_region[0]}."
            )

    if not insights:
        insights.append(
            "Mevcut filtre için sağlam içgörü üretimine yetecek kadar veri sınırlı görünüyor."
        )
    return insights[:5]


def _risk_level_from_score(risk_score: float) -> str:
    if risk_score >= 75:
        return "Çok Yüksek"
    if risk_score >= 55:
        return "Yüksek"
    if risk_score >= 35:
        return "Orta"
    return "Görece Düşük"


def _safe_ratio(numerator: float, denominator: float, default: float = 0.0) -> float:
    if denominator <= 0:
        return default
    return numerator / denominator


def generate_ai_analysis_brief(df: pd.DataFrame, metric_type: str = "auto") -> dict[str, object]:
    """
    Deterministic, explainable AI-style assistant summary.
    """
    if df.empty:
        return {
            "risk_level": "Bilinmiyor",
            "risk_score": 0.0,
            "headline": "AI değerlendirmesi üretilemedi.",
            "findings": ["Filtrelenmiş veri boş olduğu için analiz yapılamadı."],
            "actions": ["Filtreleri genişletip tekrar deneyin."],
            "confidence_note": "Düşük güven: yeterli gözlem yok.",
            "risk_drivers": [],
            "priority_table": pd.DataFrame(),
        }

    detected = detect_columns(df)
    country_col = detected["country"]
    incidence_col = detected["incidence"]
    mortality_col = detected["mortality"]
    selected_metric_col = select_metric_column(df, metric_type=metric_type)

    quality = compute_data_quality_metrics(df)
    findings: list[str] = []
    actions: list[str] = []

    mortality_component = 0.0
    mir_component = 0.0
    concentration_component = 0.0
    quality_penalty = 0.0

    if mortality_col and mortality_col in df.columns:
        mort_series = pd.to_numeric(df[mortality_col], errors="coerce").dropna()
        if not mort_series.empty:
            q90 = float(mort_series.quantile(0.90))
            q50 = float(mort_series.quantile(0.50))
            mortality_component = min(1.0, max(0.0, _safe_ratio(q50, q90)))

    if "mortality_incidence_ratio" in df.columns:
        mir_series = (
            pd.to_numeric(df["mortality_incidence_ratio"], errors="coerce")
            .replace([np.inf, -np.inf], np.nan)
            .dropna()
        )
        if not mir_series.empty:
            mir_mean = float(mir_series.mean())
            mir_component = min(1.0, max(0.0, _safe_ratio(mir_mean, 0.60)))

    if country_col and selected_metric_col and selected_metric_col in df.columns:
        metric_by_country = (
            df.groupby(country_col)[selected_metric_col]
            .mean(numeric_only=True)
            .sort_values(ascending=False)
        )
        top5_share = _safe_ratio(
            float(metric_by_country.head(5).sum()), float(metric_by_country.sum())
        )
        concentration_component = min(1.0, max(0.0, top5_share))

    missing_ratio = float(quality["missing_ratio"])
    iso3_cov = float(quality["iso3_coverage_ratio"] or 0.0)
    quality_penalty = min(1.0, max(0.0, (missing_ratio * 1.5) + (1.0 - iso3_cov) * 0.7))

    risk_score = round(
        (
            0.35 * mortality_component
            + 0.30 * mir_component
            + 0.20 * concentration_component
            + 0.15 * quality_penalty
        )
        * 100,
        2,
    )
    risk_level = _risk_level_from_score(risk_score)

    if country_col and selected_metric_col and selected_metric_col in df.columns:
        top_country = (
            df.groupby(country_col)[selected_metric_col]
            .mean(numeric_only=True)
            .sort_values(ascending=False)
            .head(1)
            .index.tolist()
        )
        if top_country:
            findings.append(f"Seçili metrikte en yüksek ortalama yük {top_country[0]} ülkesinde.")

    if "region" in df.columns and selected_metric_col and selected_metric_col in df.columns:
        top_region = (
            df.groupby("region")[selected_metric_col]
            .mean(numeric_only=True)
            .sort_values(ascending=False)
            .head(1)
            .index.tolist()
        )
        if top_region:
            findings.append(f"Bölgesel odak noktası: {top_region[0]}.")

    if incidence_col and mortality_col:
        corr = (
            df[[incidence_col, mortality_col]]
            .apply(pd.to_numeric, errors="coerce")
            .corr(numeric_only=True)
            .iloc[0, 1]
        )
        if not np.isnan(corr):
            findings.append(f"İnsidans-mortalite ilişkisi: {corr:.2f} (betimsel).")
            if corr > 0.7:
                actions.append("Erken tanı ve tedaviye erişim müdahaleleri birlikte planlanmalı.")

    if risk_level in {"Çok Yüksek", "Yüksek"}:
        actions.append(
            "Yüksek riskli ülke kümeleri için hedefli tarama programları hızlandırılmalı."
        )
        actions.append("Birinci basamakta semptom farkındalığı ve sevk zinciri güçlendirilmeli.")
    else:
        actions.append(
            "Mevcut izlem stratejisi sürdürülmeli ve periyodik trend kontrolleri yapılmalı."
        )

    if missing_ratio > 0.08:
        actions.append("Eksik veri oranı yüksek; karar öncesi veri kalite iyileştirmesi önerilir.")
    if iso3_cov < 0.90:
        actions.append("Harita kapsaması için ülke adı standardizasyonu güçlendirilmeli.")

    if not findings:
        findings.append("Mevcut filtrede güçlü bulgu üretmek için veri kapsamı sınırlı.")
    if not actions:
        actions.append("İzlem ve veri doğrulama süreçleri korunmalı.")

    confidence = "Yüksek güven"
    if missing_ratio > 0.12 or iso3_cov < 0.75:
        confidence = "Orta güven"
    if len(df) < 20:
        confidence = "Düşük-Orta güven"

    priority_table = pd.DataFrame()
    if country_col:
        candidate_cols = [
            c
            for c in [incidence_col, mortality_col, "mortality_incidence_ratio"]
            if c and c in df.columns
        ]
        if candidate_cols:
            group_df = df.groupby(country_col)[candidate_cols].mean(numeric_only=True).reset_index()
            for col in candidate_cols:
                col_std = float(group_df[col].std(ddof=0)) if group_df[col].notna().any() else 0.0
                if col_std > 0:
                    group_df[f"{col}_z"] = (group_df[col] - float(group_df[col].mean())) / col_std
                else:
                    group_df[f"{col}_z"] = 0.0
            z_cols = [c for c in group_df.columns if c.endswith("_z")]
            if z_cols:
                group_df["oncelik_skoru"] = group_df[z_cols].mean(axis=1).fillna(0.0)
                priority_table = (
                    group_df[[country_col, "oncelik_skoru"]]
                    .sort_values("oncelik_skoru", ascending=False)
                    .head(10)
                    .rename(columns={country_col: "ulke"})
                    .reset_index(drop=True)
                )

    risk_drivers = [
        {
            "bilesen": "Mortalite Baskısı",
            "deger": round(mortality_component * 100, 2),
            "agirlik": 0.35,
        },
        {"bilesen": "MIR Baskısı", "deger": round(mir_component * 100, 2), "agirlik": 0.30},
        {
            "bilesen": "Yoğunlaşma (Top 5)",
            "deger": round(concentration_component * 100, 2),
            "agirlik": 0.20,
        },
        {
            "bilesen": "Veri Kalite Cezası",
            "deger": round(quality_penalty * 100, 2),
            "agirlik": 0.15,
        },
    ]

    headline = f"AI Ön Değerlendirme: Risk seviyesi {risk_level} (skor: {risk_score}/100)."
    confidence_note = (
        f"{confidence}. Aktif görünümde {quality['rows']} satır · "
        f"eksik gözlem %{missing_ratio * 100:.1f} · "
        f"ISO3 harita kapsamı %{iso3_cov * 100:.1f}"
    )
    return {
        "risk_level": risk_level,
        "risk_score": risk_score,
        "headline": headline,
        "findings": findings[:5],
        "actions": actions[:5],
        "confidence_note": confidence_note,
        "risk_drivers": risk_drivers,
        "priority_table": priority_table,
    }


def simulate_ai_policy_scenario(
    df: pd.DataFrame,
    metric_type: str = "auto",
    incidence_reduction_pct: float = 0.0,
    mortality_reduction_pct: float = 0.0,
) -> dict[str, object]:
    """
    Simulate risk impact under hypothetical incidence/mortality reductions.
    """
    if df.empty:
        return {
            "base_risk_score": 0.0,
            "new_risk_score": 0.0,
            "delta_risk_score": 0.0,
            "base_risk_level": "Bilinmiyor",
            "new_risk_level": "Bilinmiyor",
            "summary": "Veri olmadığı için senaryo simülasyonu çalıştırılamadı.",
        }

    base = generate_ai_analysis_brief(df, metric_type=metric_type)
    simulated = df.copy()
    detected = detect_columns(simulated)
    incidence_col = detected["incidence"]
    mortality_col = detected["mortality"]

    if incidence_col and incidence_col in simulated.columns and incidence_reduction_pct > 0:
        simulated[incidence_col] = pd.to_numeric(simulated[incidence_col], errors="coerce") * (
            1.0 - incidence_reduction_pct / 100.0
        )
    if mortality_col and mortality_col in simulated.columns and mortality_reduction_pct > 0:
        simulated[mortality_col] = pd.to_numeric(simulated[mortality_col], errors="coerce") * (
            1.0 - mortality_reduction_pct / 100.0
        )
    if (
        incidence_col
        and mortality_col
        and incidence_col in simulated.columns
        and mortality_col in simulated.columns
    ):
        denom = pd.to_numeric(simulated[incidence_col], errors="coerce").replace(0, np.nan)
        numer = pd.to_numeric(simulated[mortality_col], errors="coerce")
        simulated["mortality_incidence_ratio"] = numer / denom

    after = generate_ai_analysis_brief(simulated, metric_type=metric_type)
    delta = round(float(after["risk_score"]) - float(base["risk_score"]), 2)
    direction = "azalma" if delta < 0 else "artış"
    summary = (
        f"Senaryo sonrası risk skoru {after['risk_score']}/100 oldu "
        f"({abs(delta):.2f} puan {direction})."
    )

    return {
        "base_risk_score": float(base["risk_score"]),
        "new_risk_score": float(after["risk_score"]),
        "delta_risk_score": delta,
        "base_risk_level": str(base["risk_level"]),
        "new_risk_level": str(after["risk_level"]),
        "summary": summary,
    }


def explain_ai_risk_drivers(ai_brief: dict[str, object]) -> list[str]:
    """
    Convert risk driver table into explainable natural-language bullets.
    """
    drivers = ai_brief.get("risk_drivers", [])
    if not isinstance(drivers, list) or not drivers:
        return ["Risk sürücüsü bilgisi üretilemedi."]

    ranked = sorted(
        [d for d in drivers if isinstance(d, dict)],
        key=lambda x: float(x.get("deger", 0.0)),
        reverse=True,
    )
    top_two = ranked[:2]
    lines: list[str] = []
    for item in top_two:
        bilesen = str(item.get("bilesen", "Bilinmeyen bileşen"))
        deger = float(item.get("deger", 0.0))
        agirlik = float(item.get("agirlik", 0.0))
        lines.append(
            f'"{bilesen}" bileşeni {deger:.1f}/100 etki üretip toplam skora {agirlik:.2f} ağırlıkla yansıyor.'
        )
    if len(ranked) >= 3:
        third = ranked[2]
        lines.append(
            f'İkincil katkı: "{third.get("bilesen", "Bilinmeyen")}" ({float(third.get("deger", 0.0)):.1f}/100).'
        )
    return lines


def generate_metric_trend_projection(
    df: pd.DataFrame, metric_type: str = "auto", horizon_years: int = 3
) -> dict[str, object]:
    """
    Linear trend projection if year-like column exists.
    """
    year_col = _pick_col(list(df.columns), ["year", "yil", "date", "period"])
    metric_col = select_metric_column(df, metric_type=metric_type)
    if not year_col or not metric_col or df.empty:
        return {
            "available": False,
            "message": "Trend tahmini için yıl/zaman değişkeni bulunamadı.",
            "series": pd.DataFrame(),
        }

    ts = df[[year_col, metric_col]].copy()
    ts[year_col] = pd.to_numeric(ts[year_col], errors="coerce")
    ts[metric_col] = pd.to_numeric(ts[metric_col], errors="coerce")
    ts = ts.dropna().groupby(year_col, as_index=False)[metric_col].mean(numeric_only=True)
    if len(ts) < 3:
        return {
            "available": False,
            "message": "Trend tahmini için en az 3 zaman noktası gerekli.",
            "series": ts,
        }

    x = ts[year_col].to_numpy(dtype=float)
    y = ts[metric_col].to_numpy(dtype=float)
    slope, intercept = np.polyfit(x, y, 1)
    last_year = int(np.max(x))
    future_years = np.arange(last_year + 1, last_year + 1 + max(1, horizon_years))
    future_values = intercept + slope * future_years

    future_df = pd.DataFrame(
        {year_col: future_years, metric_col: future_values, "kaynak": "tahmin"}
    )
    history_df = ts.copy()
    history_df["kaynak"] = "gozlem"
    series = pd.concat([history_df, future_df], ignore_index=True)

    direction = "artış" if slope > 0 else "azalış"
    return {
        "available": True,
        "message": (
            f"Lineer eğilim tahminine göre {metric_col} metriğinde yıllık yaklaşık {slope:.3f} birim {direction} bekleniyor."
        ),
        "series": series,
        "year_col": year_col,
        "metric_col": metric_col,
        "slope": float(slope),
    }


def generate_country_policy_note(
    df: pd.DataFrame, country_name: str, metric_type: str = "auto"
) -> str:
    """
    Produce concise policy memo text for selected country.
    """
    benchmark = build_country_benchmark(df, country_name)
    ai_brief = generate_ai_analysis_brief(df, metric_type=metric_type)
    if benchmark.empty:
        return (
            f"# Politika Notu - {country_name}\n\n"
            "Seçili filtre kapsamında kıyas verisi bulunamadı.\n"
            "Öneri: filtre kapsamını genişletip tekrar üretin.\n"
        )

    key_rows = benchmark.head(3).copy()
    key_rows["gap_vs_global"] = key_rows["selected_country"] - key_rows["global_median"]
    gap_lines = [
        (
            f"- {row.metric}: ülke ort.={row.selected_country:.3f}, "
            f"küresel medyan={row.global_median:.3f}, fark={row.gap_vs_global:+.3f}"
        )
        for row in key_rows.itertuples(index=False)
    ]

    action_lines = [f"- {x}" for x in ai_brief.get("actions", [])[:3]]
    finding_lines = [f"- {x}" for x in ai_brief.get("findings", [])[:3]]
    return "\n".join(
        [
            f"# Politika Notu - {country_name}",
            "",
            "## AI Risk Özeti",
            f"- Risk seviyesi: {ai_brief.get('risk_level', 'Bilinmiyor')}",
            f"- Risk skoru: {ai_brief.get('risk_score', 0)}/100",
            "",
            "## Ana Bulgular",
            *finding_lines,
            "",
            "## Ülke/Küresel Kıyas",
            *gap_lines,
            "",
            "## Öncelikli Aksiyonlar",
            *action_lines,
            "",
            "## Not",
            "- Bu metin betimseldir, klinik karar desteği değildir.",
        ]
    )


def build_country_benchmark(df: pd.DataFrame, country_name: str) -> pd.DataFrame:
    detected = detect_columns(df)
    country_col = detected["country"]
    if not country_col or not country_name:
        return pd.DataFrame()
    selected = df[df[country_col] == country_name]
    if selected.empty:
        return pd.DataFrame()
    selected_region = (
        selected["region"].dropna().iloc[0]
        if "region" in selected.columns and selected["region"].notna().any()
        else None
    )
    region_df = (
        df[df["region"] == selected_region]
        if selected_region and "region" in df.columns
        else pd.DataFrame()
    )

    benchmark_rows: list[dict[str, object]] = []
    metric_cols = [
        detected["incidence"],
        detected["mortality"],
        detected["mir"],
        detected["burden_score"],
    ]
    metric_cols = [c for c in metric_cols if c and c in df.columns]

    for metric in metric_cols:
        benchmark_rows.append(
            {
                "metric": metric,
                "selected_country": float(selected[metric].mean(numeric_only=True)),
                "region_median": (
                    float(region_df[metric].median(numeric_only=True))
                    if not region_df.empty
                    else np.nan
                ),
                "global_median": float(df[metric].median(numeric_only=True)),
            }
        )
    return pd.DataFrame(benchmark_rows)


def _sparkline(values: list[float]) -> str:
    bars = "▁▂▃▄▅▆▇█"
    clean = [float(v) for v in values if not pd.isna(v)]
    if not clean:
        return "yok"
    low, high = min(clean), max(clean)
    if high == low:
        return bars[0] * len(clean)
    return "".join(bars[min(7, int((v - low) / (high - low) * 7))] for v in clean)


def generate_country_brief(df: pd.DataFrame, country_name: str, audience: str = "executive") -> str:
    benchmark = build_country_benchmark(df, country_name)
    quality = compute_data_quality_metrics(df)
    insights = generate_dynamic_insights(df)
    audience_label = audience.lower()
    if benchmark.empty:
        return (
            "# Ülke Özeti\n\n"
            f"## Ülke\n- {country_name}\n\n"
            "Geçerli filtreler altında bu ülke için kıyas verisi oluşturulamadı.\n"
        )

    benchmark["trend_marker"] = benchmark.apply(
        lambda row: _sparkline(
            [row["selected_country"], row["region_median"], row["global_median"]]
        ),
        axis=1,
    )
    if audience_label == "research":
        purpose = "- Bu özet **araştırma** odaklıdır: metrik yapısı, kıyas bağlamı ve sınırlamalar vurgulanır."
    else:
        purpose = (
            "- Bu özet **yürütücü** odaklıdır: kısa yorum ve politika diline uygun çerçeve sunar."
        )

    bench_md = benchmark.rename(
        columns={
            "metric": "Metrik",
            "selected_country": "Ülke ortalaması",
            "region_median": "Bölge medyanı",
            "global_median": "Küresel medyan",
            "trend_marker": "Mini seri sırası (ülke→bölge→küresel)",
        }
    ).to_markdown(index=False)

    lines = [
        "# Ülke Özeti",
        "",
        "## Kapsam",
        f"- Ülke: {country_name}",
        f"- Aktif filtreden üretilen satır sayısı: {len(df)}",
        "- Bu metin betimseldir; nedensellik iddiası taşımaz.",
        purpose,
        "",
        "## Karşılaştırma özeti",
        "",
        bench_md,
        "",
        "## Dinamik içgörüler",
    ]
    lines.extend([f"- {item}" for item in insights])
    lines.extend(
        [
            "",
            "## Veri kalitesi",
            f"- Eksik gözlem oranı: {float(quality['missing_ratio']) * 100:.1f}%",
            (
                f"- ISO3 harita kapsamı: {float(quality['iso3_coverage_ratio']) * 100:.1f}%"
                if quality["iso3_coverage_ratio"] is not None
                else "- ISO3 harita kapsamı: Yok"
            ),
            f"- Haritada eşlenemeyen ülke sayısı: {quality['unmapped_country_count']}",
            "- Mini seri sırası: önce ülke ortalaması, sonra bölge medyanı, en sonda küresel medyan.",
            "",
            "## Etik",
            "- Yalnızca bilgilendirme amaçlı analitik; tanı veya tedavi kararı için kullanılamaz.",
        ]
    )
    if audience_label == "research":
        lines.extend(
            [
                "",
                "## Metod notları",
                "- Ülke düzeyinde kıyas değerleri betimsel olarak birleştirilmiştir.",
                "- Sonuçlar aktif filtre kapsamına ve değişken kullanılabilirliğine duyarlıdır.",
            ]
        )
    return "\n".join(lines)


def export_country_briefs(
    df: pd.DataFrame,
    max_countries: int | None = None,
    audience_modes: tuple[str, ...] = ("executive",),
) -> int:
    detected = detect_columns(df)
    country_col = detected["country"]
    if not country_col:
        return 0
    countries = sorted(
        {str(v).strip() for v in df[country_col].dropna().unique() if str(v).strip()}
    )
    if max_countries:
        countries = countries[:max_countries]
    exported = 0
    for country in countries:
        for audience in audience_modes:
            brief = generate_country_brief(df, country, audience=audience)
            filename = (
                f"{country.replace(' ', '_').replace('/', '_').lower()}_{audience.lower()}_brief.md"
            )
            (COUNTRY_BRIEFS_DIR / filename).write_text(brief, encoding="utf-8")
            exported += 1
    return exported


def export_top_burden_pdf_booklet(
    df: pd.DataFrame, top_n: int = 10, output_path: Path | None = None
) -> Path | None:
    detected = detect_columns(df)
    country_col = detected["country"]
    burden_col = detected["burden_score"] or detected["incidence"] or detected["mortality"]
    incidence_col = detected["incidence"]
    mortality_col = detected["mortality"]
    if not country_col or not burden_col:
        return None

    output = output_path or (BOOKLETS_DIR / "top_burden_booklet.pdf")
    ranking = (
        df.groupby(country_col)[burden_col]
        .mean(numeric_only=True)
        .sort_values(ascending=False)
        .head(top_n)
    )
    if ranking.empty:
        return None

    with PdfPages(output) as pdf:
        cover = plt.figure(figsize=(8.27, 11.69))
        cover.text(0.08, 0.92, "Mesane Kanseri Yük Kitapçığı", fontsize=20, weight="bold")
        cover.text(
            0.08,
            0.86,
            "Üst sıra ülkeler — betimsel analitik; nedensel ve klinik iddia içermez.",
            fontsize=11,
        )
        cover.text(0.08, 0.80, f"Ülke sayısı: {len(ranking)}", fontsize=11)
        pdf.savefig(cover, bbox_inches="tight")
        plt.close(cover)

        for idx, (country, burden_value) in enumerate(ranking.items(), start=1):
            country_df = df[df[country_col] == country]
            inc = (
                float(country_df[incidence_col].mean(numeric_only=True))
                if incidence_col and incidence_col in country_df
                else np.nan
            )
            mort = (
                float(country_df[mortality_col].mean(numeric_only=True))
                if mortality_col and mortality_col in country_df
                else np.nan
            )
            mir = (
                float(country_df["mortality_incidence_ratio"].mean(numeric_only=True))
                if "mortality_incidence_ratio" in country_df
                else np.nan
            )
            region = (
                str(country_df["region"].dropna().iloc[0])
                if "region" in country_df and country_df["region"].notna().any()
                else "Bilinmiyor"
            )

            fig = plt.figure(figsize=(8.27, 11.69))
            fig.text(0.08, 0.93, f"{idx}. {country}", fontsize=18, weight="bold")
            fig.text(0.08, 0.89, f"Bölge: {region}", fontsize=11)
            fig.text(0.08, 0.86, f"Yük skoru (ortalama): {burden_value:.4f}", fontsize=11)
            fig.text(0.08, 0.83, f"İnsidans (ortalama): {inc:.2f}", fontsize=11)
            fig.text(0.08, 0.80, f"Mortalite (ortalama): {mort:.2f}", fontsize=11)
            fig.text(0.08, 0.77, f"MIR (ortalama): {mir:.4f}", fontsize=11)

            ax = fig.add_axes([0.08, 0.55, 0.84, 0.17])
            metric_names = ["İnsidans", "Mortalite", "MIR", "Yük Skoru"]
            metric_values = [
                0.0 if pd.isna(inc) else inc,
                0.0 if pd.isna(mort) else mort,
                0.0 if pd.isna(mir) else mir,
                0.0 if pd.isna(burden_value) else float(burden_value),
            ]
            ax.bar(metric_names, metric_values, color=["#2F6BAA", "#B22222", "#7D5BA6", "#2E8B57"])
            ax.set_title("Profil metrikleri", fontsize=11)
            ax.grid(axis="y", linestyle="--", alpha=0.4)

            fig.text(
                0.08,
                0.44,
                "Yorum: yalnızca betimsel kıyas; klinik veya nedensel iddia içermez.",
                fontsize=10,
            )
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)

    return output


def run_analysis(master_path: Path = PROCESSED_DATA_DIR / "cleaned_master.csv") -> pd.DataFrame:
    ensure_directories()
    if master_path.exists():
        master_df = pd.read_csv(master_path)
    else:
        master_df = build_master_dataset().master_df

    featured = add_engineered_features(master_df)
    featured.to_csv(PROCESSED_DATA_DIR / "cleaned_master.csv", index=False)

    cols = list(featured.columns)
    country_col = _pick_col(cols, ["country", "location", "nation"])
    sex_col = _pick_col(cols, ["sex", "gender"])
    age_col = _pick_col(cols, ["age"])
    incidence_col = _pick_col(cols, ["incidence", "new_case", "case"])
    mortality_col = _pick_col(cols, ["mortality", "death"])

    if country_col and incidence_col:
        _safe_top(featured[[country_col, incidence_col]].dropna(), incidence_col).to_csv(
            TABLES_DIR / "top10_incidence.csv", index=False
        )
    if country_col and mortality_col:
        _safe_top(featured[[country_col, mortality_col]].dropna(), mortality_col).to_csv(
            TABLES_DIR / "top10_mortality.csv", index=False
        )
    if sex_col and incidence_col:
        sex_summary = featured.groupby(sex_col, dropna=False)[incidence_col].agg(
            ["sum", "mean", "median"]
        )
        sex_summary.reset_index().to_csv(TABLES_DIR / "male_female_comparison.csv", index=False)
        sex_summary.reset_index().to_csv(PROCESSED_DATA_DIR / "sex_level_summary.csv", index=False)

    if age_col and incidence_col:
        featured.groupby(age_col, dropna=False)[incidence_col].agg(
            ["sum", "mean", "median"]
        ).reset_index().to_csv(PROCESSED_DATA_DIR / "age_level_summary.csv", index=False)

    if "region" in featured.columns and incidence_col:
        featured.groupby("region", dropna=False)[incidence_col].agg(
            ["sum", "mean", "median"]
        ).reset_index().to_csv(PROCESSED_DATA_DIR / "region_level_summary.csv", index=False)

    if country_col:
        metric_candidates = [col for col in [incidence_col, mortality_col, "burden_score"] if col]
        country_summary = featured.groupby(country_col, dropna=False)[metric_candidates].mean(
            numeric_only=True
        )
        country_summary.reset_index().to_csv(
            PROCESSED_DATA_DIR / "country_level_summary.csv", index=False
        )

    metric_cols = [
        c
        for c in featured.columns
        if any(k in c for k in ["incidence", "mortality", "rate", "ratio", "burden"])
        and pd.api.types.is_numeric_dtype(featured[c])
    ]
    desc = descriptive_statistics(featured, metric_cols)
    desc.to_csv(TABLES_DIR / "descriptive_statistics.csv", index=True)

    _write_data_dictionary(featured)
    _write_exec_reports(featured, country_col, incidence_col, mortality_col)
    quality = compute_data_quality_metrics(featured)
    pd.DataFrame([quality]).to_csv(TABLES_DIR / "data_quality_summary.csv", index=False)
    export_country_briefs(featured, audience_modes=("executive", "research"))
    export_top_burden_pdf_booklet(featured, top_n=10)
    return featured


def _write_data_dictionary(df: pd.DataFrame) -> None:
    rows = []
    for col in df.columns:
        col_lower = col.lower()
        if "asr" in col_lower:
            metric_type = "yaşa standardize oran (ASR)"
        elif "rate" in col_lower:
            metric_type = "oran"
        elif any(k in col_lower for k in ["incidence", "mortality", "death", "case"]):
            metric_type = "sayım veya yük metriği"
        else:
            metric_type = "tanımlayıcı alan"
        rows.append(
            {
                "sutun": col,
                "metrik_tipi": metric_type,
                "ulkeler_arasi_kiyas": (
                    "Evet" if "asr" in col_lower or "rate" in col_lower else "Duruma bağlı"
                ),
                "notlar": "Sağlık bağlamında dikkatli yorumlanmalı; klinik iddia yoktur.",
            }
        )
    dictionary_df = pd.DataFrame(rows)
    (TABLES_DIR / "data_dictionary_table.md").write_text(
        dictionary_df.to_markdown(index=False), encoding="utf-8"
    )
    from src.config import REPORTS_DIR

    report_lines = [
        "# Veri sözlüğü",
        "",
        "Bu sözlük temizlenmiş ana veri kümesinden otomatik üretilmiştir.",
        "",
        dictionary_df.to_markdown(index=False),
        "",
        "## Kullanım rehberi",
        "- Mutlak sayıları ve oranları ayrı yorumlayın.",
        "- Ülkeler arası kıyas için ASR ve uygun oranlar tercih edilmelidir.",
        "- Tüm içgörüler betimseldir; klinik kullanım için değildir.",
    ]
    (REPORTS_DIR / "data_dictionary.md").write_text("\n".join(report_lines), encoding="utf-8")


def _write_exec_reports(
    df: pd.DataFrame, country_col: str | None, incidence_col: str | None, mortality_col: str | None
) -> None:
    total_cases = (
        float(df[incidence_col].sum()) if incidence_col and incidence_col in df else np.nan
    )
    total_deaths = (
        float(df[mortality_col].sum()) if mortality_col and mortality_col in df else np.nan
    )
    n_countries = int(df[country_col].nunique()) if country_col and country_col in df else 0
    top_country = (
        df.groupby(country_col)[incidence_col].sum().sort_values(ascending=False).head(1).index[0]
        if country_col and incidence_col and len(df)
        else "—"
    )
    insights = generate_dynamic_insights(df)
    quality = compute_data_quality_metrics(df)
    iso3_pct = (
        f"{float(quality['iso3_coverage_ratio']) * 100:.1f}%"
        if quality["iso3_coverage_ratio"] is not None
        else "yok"
    )
    executive = f"""# Yürütücü özet

## Kapsam
- Veri kaynağı: GLOBOCAN 2022 mesane kanseri kayıtları (`data/raw`).
- Kapsanan ülke sayısı: {n_countries}
- Tahmini toplam insidans yükü: {total_cases:,.0f}
- Tahmini toplam mortalite yükü: {total_deaths:,.0f}
- Mevcut kümede insidansı en yüksek görünen ülke: {top_country}

## Öne çıkan bulgular
{chr(10).join([f"- {line}" for line in insights])}

## Önemli uyarılar
- Analiz betimseldir; nedensellik iddiası içermez.
- Ülkeler arası kıyasta mutlak sayılardan çok oran/ASR tercih edilmelidir.
- ISO3 harita kapsamı: {iso3_pct}.

## Kullanım çerçevesi
- Yük önceliklendirme, farkındalık ve hipotez üretimi için uygundur.
- Tanı veya tedavi kararı için kullanılmamalıdır.
"""
    findings = f"""# Teknik bulgular raporu

## Veri kaynakları
Girdi CSV dosyaları `data/raw` altından yüklenir; şema denetimi `src/schema_inspector.py` ile yapılır.

## Metodoloji
1. Şema denetimi ve sütun profili
2. Temizleme ve standardizasyon
3. Özellik mühendisliği (yük skoru, şiddet bandı, MIR)
4. Betimsel analitik ve yayın tarzı görsel çıktılar
5. Ülke kıyası ve kalite paneli içeren etkileşimli panel

## Dinamik içgörü özeti
{chr(10).join([f"- {line}" for line in insights])}

## Veri kalitesi özeti
- Satır: {quality["rows"]}, Sütun: {quality["columns"]}
- Eksik hücre: {quality["missing_cells"]} (oran: {float(quality["missing_ratio"]) * 100:.1f}%)
- Haritada eşlenen ülke: {quality["mapped_country_count"]}
- Eşlenemeyen ülke: {quality["unmapped_country_count"]}

## Sınırlamalar
- Yalnızca betimsel analitik; nedensel çıkarım yoktur.
- Ülke adlandırma ve eşleme kalitesi koroplet kapsamını etkileyebilir.
- Alt grup filtrelerinde bazı metrikler seyrek olabilir.

## Etik not
Çıktılar bilgilendirme amaçlıdır; tıbbi tavsiye veya klinik rehber değildir.
"""
    (REPORTS_DIR / "executive_summary.md").write_text(executive, encoding="utf-8")
    (REPORTS_DIR / "findings_report.md").write_text(findings, encoding="utf-8")


if __name__ == "__main__":
    run_analysis()
