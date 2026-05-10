from __future__ import annotations

import html
import sys
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

# ruff: noqa: E402
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.analysis import (
    build_country_benchmark,
    compute_data_quality_metrics,
    detect_columns,
    explain_ai_risk_drivers,
    generate_ai_analysis_brief,
    generate_country_brief,
    generate_country_policy_note,
    generate_dynamic_insights,
    generate_metric_trend_projection,
    run_analysis,
    select_metric_column,
    simulate_ai_policy_scenario,
)
from src.config import PROCESSED_DATA_DIR
from src.region_mapping import country_to_iso3


def kart_sayi(etiket: str, deger: str) -> None:
    st.markdown(
        f"""
        <div class="kpi-kart">
            <div class="kpi-etiket">{etiket}</div>
            <div class="kpi-deger">{deger}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def grafik_stili(fig: go.Figure, yukseklik: int = 430) -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="#ffffff",
        plot_bgcolor="#f8fafc",
        font=dict(color="#1f2937"),
        margin=dict(l=24, r=24, t=56, b=24),
        height=yukseklik,
        title=dict(font=dict(size=19, color="#0f172a")),
        legend=dict(bgcolor="rgba(255,255,255,0.82)"),
    )
    fig.update_xaxes(showgrid=True, gridcolor="#e5e7eb")
    fig.update_yaxes(showgrid=True, gridcolor="#e5e7eb")
    return fig


def metrik_etiketi(metrik: str | None) -> str:
    if not metrik:
        return "Metrik"
    ad_haritasi = {
        "new_cases_2022": "Yeni Vaka Sayısı (2022)",
        "deaths_2022": "Ölüm Sayısı (2022)",
        "incidence": "İnsidans",
        "mortality": "Mortalite",
        "incidence_rate": "İnsidans Oranı",
        "mortality_rate": "Mortalite Oranı",
        "asr": "Yaşa Standardize Oran (ASR)",
        "burden_score": "Yük Skoru",
        "mortality_incidence_ratio": "Mortalite/İnsidans Oranı (MIR)",
    }
    if metrik in ad_haritasi:
        return ad_haritasi[metrik]
    return metrik.replace("_", " ").title()


def bolge_etiketi_seri(series: pd.Series) -> pd.Series:
    bolge_haritasi = {
        "Americas": "Amerika",
        "Europe": "Avrupa",
        "Asia": "Asya",
        "Africa": "Afrika",
        "Oceania": "Okyanusya",
        "Unknown": "Bilinmiyor",
    }
    return series.astype(str).replace(bolge_haritasi)


st.set_page_config(
    page_title="Mesane Kanseri Etki Paneli",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
    :root{
        --arka:#f1f5f9;
        --yazi:#0f172a;
        --alt:#475569;
        --kart:#ffffff;
        --vurgumavi:#0284c7;
    }
    html, body, [class*="css"]  {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    }
    .stApp{
        background: radial-gradient(1200px 500px at -10% -10%, #dbeafe 0, transparent 50%),
                    radial-gradient(900px 420px at 110% 0%, #cffafe 0, transparent 45%),
                    var(--arka);
        color: var(--yazi);
    }
    [data-testid="stSidebar"]{
        background: linear-gradient(180deg,#ffffff 0%,#f8fbff 55%,#f1f5f9 100%);
        border-right: 1px solid #e2e8f0;
        box-shadow: 6px 0 26px rgba(15,23,42,.06);
    }
    [data-testid="stSidebar"] > div:first-child{
        padding-top: 0.6rem;
    }
    [data-testid="stSidebar"] h2{
        font-size: 1.35rem;
        letter-spacing: .2px;
        margin-top: .25rem;
        margin-bottom: .9rem;
    }
    [data-testid="stSidebar"] .stButton > button{
        border-radius: 10px;
        border: 1px solid #bfdbfe;
        background: linear-gradient(130deg, #eff6ff, #dbeafe);
        color: #1e3a8a;
        font-weight: 600;
        transition: all .2s ease;
    }
    [data-testid="stSidebar"] .stButton > button:hover{
        transform: translateY(-1px);
        border-color: #93c5fd;
        box-shadow: 0 8px 16px rgba(37,99,235,.12);
    }
    [data-testid="stSidebar"] .stSelectbox > div[data-baseweb="select"] > div,
    [data-testid="stSidebar"] .stMultiSelect > div[data-baseweb="select"] > div,
    [data-testid="stSidebar"] .stTextInput > div > div > input{
        border-radius: 10px !important;
        border: 1px solid #dbeafe !important;
        background: #ffffff !important;
        min-height: 42px;
    }
    [data-testid="stSidebar"] .stSelectbox > div[data-baseweb="select"] > div:hover,
    [data-testid="stSidebar"] .stMultiSelect > div[data-baseweb="select"] > div:hover{
        border-color: #93c5fd !important;
    }
    [data-testid="stSidebar"] .stTextInput > div > div > input:focus{
        border-color: #60a5fa !important;
        box-shadow: 0 0 0 3px rgba(59,130,246,.15);
    }
    [data-testid="stSidebar"] [data-testid="stExpander"]{
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        background: rgba(255,255,255,.72);
        backdrop-filter: blur(4px);
        box-shadow: 0 4px 14px rgba(15,23,42,.05);
    }
    [data-testid="stSidebar"] [data-testid="stExpander"] details summary p{
        font-weight: 600;
        color: #1e293b;
    }
    [data-testid="stSidebar"] .stSlider [data-baseweb="slider"]{
        padding-top: .35rem;
    }
    [data-testid="stSidebar"] .stSlider [role="slider"]{
        box-shadow: 0 0 0 3px rgba(14,165,233,.18);
    }
    [data-testid="stSidebar"] .stRadio label p{
        font-weight: 500;
    }
    .hero{
        border-radius: 20px;
        padding: 22px 24px;
        background: linear-gradient(120deg,#ffffff,#f8fafc);
        border: 1px solid #dbeafe;
        box-shadow: 0 10px 24px rgba(15,23,42,.08);
        animation: yumusakGiris .7s ease-out;
        position: relative;
        overflow: hidden;
        margin-bottom: 14px;
    }
    .hero::after{
        content:"";
        position:absolute;
        width:140px;height:140px;right:-20px;top:-30px;
        border-radius:999px;
        background: radial-gradient(circle,#93c5fd 0%, rgba(147,197,253,0) 70%);
        animation: nefes 3.3s ease-in-out infinite;
    }
    .hero h1{margin:0;color:#0f172a;font-size:1.95rem}
    .hero p{margin:.4rem 0 0 0;color:#334155}
    .uyari-kutu{
        margin-top:8px;
        border-left:4px solid #0ea5e9;
        background:#e0f2fe;
        color:#0c4a6e;
        border-radius:8px;
        padding:10px 12px;
    }
    .icgoru-kart{
        background: linear-gradient(160deg,#ffffff,#f8fafc);
        border:1px solid #dbeafe;
        border-radius:12px;
        padding:12px;
        box-shadow: 0 4px 12px rgba(2,132,199,.08);
        animation: yumusakGiris .8s ease-out;
    }
    .kpi-kart{
        background: var(--kart);
        border:1px solid #e2e8f0;
        border-radius:14px;
        padding:13px 14px;
        box-shadow:0 8px 20px rgba(15,23,42,.06);
        transition: transform .25s ease, box-shadow .25s ease;
        animation: yukariKay .65s ease-out;
    }
    .kpi-kart:hover{
        transform: translateY(-3px);
        box-shadow:0 16px 26px rgba(14,116,144,.10);
    }
    .kpi-etiket{
        color:var(--alt);
        font-size:.82rem;
        text-transform:uppercase;
        letter-spacing:.6px;
    }
    .kpi-deger{
        color:var(--yazi);
        font-weight:700;
        font-size:1.35rem;
        animation: nefes 3.8s ease-in-out infinite;
    }
    .ai-panel-sol{
        background: linear-gradient(150deg,#ffffff 0%,#f8fbff 100%);
        border:1px solid #dbeafe;
        border-radius:16px;
        padding:14px 16px 16px 16px;
        box-shadow: 0 10px 26px rgba(2,132,199,.08);
        animation: yumusakGiris .7s ease-out;
    }
    .ai-metin-baslik{
        font-size:1.05rem;
        color:#0f172a;
        line-height:1.45;
        margin:0 0 10px 0;
        font-weight:500;
    }
    .ai-rozet-satir{ margin:4px 0 0 0; }
    .ai-guven-metin{
        color:#64748b;
        font-size:0.88rem;
        margin:12px 0 0 0;
        line-height:1.55;
    }
    .ai-rozet{
        display:inline-block;
        padding:6px 10px;
        border-radius:999px;
        background:#eff6ff;
        border:1px solid #bfdbfe;
        color:#1e3a8a;
        font-size:.83rem;
        margin-right:6px;
    }
    .ai-politika{
        background:#f8fafc;
        border:1px solid #e2e8f0;
        border-radius:12px;
        padding:14px 16px;
    }
    .section-shell{
        background: linear-gradient(145deg, rgba(255,255,255,.92), rgba(248,250,252,.94));
        border: 1px solid #e2e8f0;
        border-radius: 16px;
        padding: 14px 16px 12px 16px;
        box-shadow: 0 8px 26px rgba(15,23,42,.06);
        margin: 8px 0 14px 0;
    }
    .section-kicker{
        font-size: .78rem;
        text-transform: uppercase;
        letter-spacing: .75px;
        color: #64748b;
        margin-bottom: 6px;
    }
    .section-title{
        font-size: 1.1rem;
        font-weight: 700;
        color: #0f172a;
        margin: 0 0 8px 0;
    }
    .hero-subgrid{
        display: grid;
        grid-template-columns: repeat(4,minmax(0,1fr));
        gap: 10px;
    }
    @media (max-width: 1200px){
        .hero-subgrid{
            grid-template-columns: repeat(2,minmax(0,1fr));
        }
    }
    [data-testid="stTabs"] [role="tablist"]{
        gap: 8px;
        border-bottom: 1px solid #e2e8f0;
        padding-bottom: 6px;
    }
    [data-testid="stTabs"] [role="tab"]{
        border-radius: 10px 10px 0 0;
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-bottom: none;
        padding: 8px 12px;
    }
    [data-testid="stTabs"] [role="tab"][aria-selected="true"]{
        background: #ffffff;
        color: #0f172a;
        box-shadow: inset 0 2px 0 #38bdf8;
    }
    [data-testid="stMetric"]{
        background: linear-gradient(160deg,#ffffff,#f8fafc);
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 6px 10px;
    }
    .yanpanel-kart{
        background: linear-gradient(135deg, rgba(255,255,255,.95), rgba(241,245,249,.95));
        border:1px solid #dbeafe;
        border-radius:14px;
        padding:11px 13px;
        margin:6px 0 10px 0;
        box-shadow: 0 6px 14px rgba(15,23,42,.06);
    }
    .yanpanel-baslik{
        font-size:.78rem;
        color:#334155;
        margin-bottom:6px;
        text-transform:uppercase;
        letter-spacing:.7px;
    }
    .yanpanel-ozet{
        font-size:.9rem;
        color:#0f172a;
        line-height:1.4;
    }
    @keyframes yumusakGiris{
        from{opacity:0;transform:translateY(8px)}
        to{opacity:1;transform:translateY(0)}
    }
    @keyframes yukariKay{
        from{opacity:0;transform:translateY(14px)}
        to{opacity:1;transform:translateY(0)}
    }
    @keyframes nefes{
        0%{transform:scale(1)}
        50%{transform:scale(1.02)}
        100%{transform:scale(1)}
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero">
      <h1>🧬 Mesane Kanseri Küresel Etki Paneli</h1>
      <p>GLOBOCAN 2022 verileriyle ülke, bölge, cinsiyet ve yaş kırılımında hastalık yükünü etkileşimli analiz eder.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

master_path = PROCESSED_DATA_DIR / "cleaned_master.csv"
if not master_path.exists():
    st.info("İşlenmiş veri bulunamadı; analiz hattı bir kez çalıştırılıyor...")
    try:
        run_analysis()
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.stop()

df = pd.read_csv(master_path)
detected = detect_columns(df)
country_col = detected["country"]
region_col = "region" if "region" in df.columns else None
sex_col = detected["sex"]
age_col = detected["age"]
incidence_col = detected["incidence"]
mortality_col = detected["mortality"]

metrik_turu_haritasi = {
    "Otomatik (önerilen)": "auto",
    "Mutlak değer": "count",
    "Oran": "rate",
    "ASR": "asr",
}

with st.sidebar:
    st.header("Filtreler ve Kontroller")
    st.markdown(
        '<div class="yanpanel-kart"><div class="yanpanel-baslik">Kullanım İpucu</div>'
        '<div class="yanpanel-ozet">Önce metrik türünü seç, sonra ülke/bölge filtreleriyle odak alanını daralt.</div></div>',
        unsafe_allow_html=True,
    )
    st.markdown("#### Hazır Modlar")
    hazir_mod = st.selectbox(
        "Hızlı preset",
        ["Özel", "Yüksek Yük Odak", "ASR Kıyas Modu", "Yönetici Hızlı Bakış"],
        index=0,
        key="sb_hazir_mod",
    )
    if st.button("Preseti Uygula", use_container_width=True):
        if hazir_mod == "Yüksek Yük Odak":
            st.session_state["sb_gorunum"] = "Keşif"
            st.session_state["sb_metrik_turu"] = "Mutlak değer"
            st.session_state["sb_top_n"] = 15
        elif hazir_mod == "ASR Kıyas Modu":
            st.session_state["sb_gorunum"] = "Keşif"
            st.session_state["sb_metrik_turu"] = "ASR"
            st.session_state["sb_top_n"] = 12
        elif hazir_mod == "Yönetici Hızlı Bakış":
            st.session_state["sb_gorunum"] = "Yönetici Özeti"
            st.session_state["sb_metrik_turu"] = "Otomatik (önerilen)"
            st.session_state["sb_top_n"] = 8
        st.rerun()

    if st.button("Filtreleri Temizle", use_container_width=True):
        for key in [
            "sb_hazir_mod",
            "sb_gorunum",
            "sb_metrik_turu",
            "sb_top_n",
            "sb_ulkeler",
            "sb_bolgeler",
            "sb_cinsiyetler",
            "sb_yas_gruplari",
            "sb_ulke_ara",
            "sb_bolge_ara",
        ]:
            if key in st.session_state:
                del st.session_state[key]
        st.rerun()

    with st.expander("Temel Ayarlar", expanded=True):
        gorunum = st.radio("Görünüm", ["Keşif", "Yönetici Özeti"], index=0, key="sb_gorunum")
        metrik_turu_etiketi = st.selectbox(
            "Metrik türü",
            list(metrik_turu_haritasi.keys()),
            index=0,
            key="sb_metrik_turu",
        )
        top_n = st.slider(
            "En yüksek ülke sayısı",
            min_value=5,
            max_value=30,
            value=10,
            key="sb_top_n",
        )
    metric_type = metrik_turu_haritasi[metrik_turu_etiketi]
    filtered_df = df.copy()
    with st.expander("Detay Filtreler", expanded=True):
        if country_col:
            ulke_ops_all = sorted(filtered_df[country_col].dropna().unique())
            ulke_ara = st.text_input(
                "Ülke ara", value="", key="sb_ulke_ara", placeholder="Örn: Turkey"
            )
            ulke_ops = (
                [u for u in ulke_ops_all if ulke_ara.lower() in str(u).lower()]
                if ulke_ara
                else ulke_ops_all
            )
            ulkeler = st.multiselect(
                "Ülke",
                ulke_ops,
                key="sb_ulkeler",
                placeholder="Ülke seç...",
            )
            if ulkeler:
                filtered_df = filtered_df[filtered_df[country_col].isin(ulkeler)]
        else:
            ulkeler = []
        if region_col:
            bolge_ops_all = sorted(filtered_df[region_col].dropna().unique())
            bolge_ara = st.text_input(
                "Bölge ara", value="", key="sb_bolge_ara", placeholder="Örn: Europe"
            )
            bolge_ops = (
                [b for b in bolge_ops_all if bolge_ara.lower() in str(b).lower()]
                if bolge_ara
                else bolge_ops_all
            )
            bolgeler = st.multiselect(
                "Bölge",
                bolge_ops,
                key="sb_bolgeler",
                placeholder="Bölge seç...",
            )
            if bolgeler:
                filtered_df = filtered_df[filtered_df[region_col].isin(bolgeler)]
        else:
            bolgeler = []
        if sex_col:
            cinsiyetler = st.multiselect(
                "Cinsiyet",
                sorted(filtered_df[sex_col].dropna().unique()),
                key="sb_cinsiyetler",
                placeholder="Cinsiyet seç...",
            )
            if cinsiyetler:
                filtered_df = filtered_df[filtered_df[sex_col].isin(cinsiyetler)]
        else:
            cinsiyetler = []
        if age_col:
            yas_gruplari = st.multiselect(
                "Yaş grubu",
                sorted(filtered_df[age_col].dropna().unique()),
                key="sb_yas_gruplari",
                placeholder="Yaş grubu seç...",
            )
            if yas_gruplari:
                filtered_df = filtered_df[filtered_df[age_col].isin(yas_gruplari)]
        else:
            yas_gruplari = []

    aktif_filtre_sayisi = (
        int(bool(ulkeler)) + int(bool(bolgeler)) + int(bool(cinsiyetler)) + int(bool(yas_gruplari))
    )
    filtre_ozet_satirlari = []
    if ulkeler:
        filtre_ozet_satirlari.append(f"Ülke: {len(ulkeler)}")
    if bolgeler:
        filtre_ozet_satirlari.append(f"Bölge: {len(bolgeler)}")
    if cinsiyetler:
        filtre_ozet_satirlari.append(f"Cinsiyet: {len(cinsiyetler)}")
    if yas_gruplari:
        filtre_ozet_satirlari.append(f"Yaş: {len(yas_gruplari)}")
    filtre_ozet = (
        " | ".join(filtre_ozet_satirlari) if filtre_ozet_satirlari else "Henüz filtre seçilmedi"
    )
    st.markdown(
        f'<div class="yanpanel-kart"><div class="yanpanel-baslik">Filtre Özeti</div>'
        f'<div class="yanpanel-ozet">Aktif filtre: <b>{aktif_filtre_sayisi}</b><br>'
        f"Görünen satır: <b>{len(filtered_df):,}</b><br>{filtre_ozet}</div></div>",
        unsafe_allow_html=True,
    )

if filtered_df.empty:
    st.warning("Mevcut filtrelerle eşleşen veri yok. Lütfen filtreleri güncelleyin.")
    st.stop()

selected_metric = select_metric_column(filtered_df, metric_type=metric_type)
quality = compute_data_quality_metrics(filtered_df)
insights = generate_dynamic_insights(filtered_df)
ai_brief = generate_ai_analysis_brief(filtered_df, metric_type=metric_type)
ai_explain = explain_ai_risk_drivers(ai_brief)
trend_projection = generate_metric_trend_projection(
    filtered_df, metric_type=metric_type, horizon_years=3
)

if metric_type in {"count", "auto"}:
    st.markdown(
        '<div class="uyari-kutu"><strong>Yorum notu:</strong> Mutlak değerler toplam yükü verir; ülkeler arası kıyas için oran/ASR daha güvenlidir.</div>',
        unsafe_allow_html=True,
    )
else:
    st.markdown(
        '<div class="uyari-kutu"><strong>Yorum notu:</strong> Oran ve ASR metrikleri çapraz ülke karşılaştırmaları için daha uygundur.</div>',
        unsafe_allow_html=True,
    )

st.markdown('<div class="section-shell">', unsafe_allow_html=True)
st.markdown('<div class="section-kicker">Hızlı İçgörü Paneli</div>', unsafe_allow_html=True)
st.markdown('<div class="section-title">⭐ Öne Çıkan 3 İçgörü</div>', unsafe_allow_html=True)
ust_icgoruler = insights[:3] if insights else ["Filtre koşullarında üretilebilen içgörü sınırlı."]
icgoru_kolonlar = st.columns(3, gap="medium")
for idx, metin in enumerate(ust_icgoruler):
    icgoru_kolonlar[idx].markdown(
        f'<div class="icgoru-kart"><strong>İçgörü {idx + 1}:</strong> {metin}</div>',
        unsafe_allow_html=True,
    )

toplam_insidans = filtered_df[incidence_col].sum() if incidence_col else 0
toplam_mortalite = filtered_df[mortality_col].sum() if mortality_col else 0
ulke_sayisi = filtered_df[country_col].nunique() if country_col else 0
harita_kapsami = (quality["iso3_coverage_ratio"] or 0.0) * 100

kpi_cols = st.columns(4, gap="small")
with kpi_cols[0]:
    kart_sayi("Toplam İnsidans", f"{toplam_insidans:,.0f}")
with kpi_cols[1]:
    kart_sayi("Toplam Mortalite", f"{toplam_mortalite:,.0f}")
with kpi_cols[2]:
    kart_sayi("Kapsanan Ülke", f"{ulke_sayisi:,}")
with kpi_cols[3]:
    kart_sayi("Harita Kapsamı", f"%{harita_kapsami:.1f}")
st.markdown("</div>", unsafe_allow_html=True)

if gorunum == "Yönetici Özeti":
    st.markdown('<div class="section-shell">', unsafe_allow_html=True)
    st.markdown('<div class="section-kicker">Kısa Rapor</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-title">🧾 Yönetici Özeti</div>', unsafe_allow_html=True)
    for i, yazi in enumerate(ust_icgoruler, start=1):
        st.markdown(f"{i}. {yazi}")
    st.markdown("</div>", unsafe_allow_html=True)

st.markdown('<div class="section-shell">', unsafe_allow_html=True)
st.markdown('<div class="section-kicker">Karar Destek Katmanı</div>', unsafe_allow_html=True)
st.markdown('<div class="section-title">🤖 AI Strateji Stüdyosu</div>', unsafe_allow_html=True)
ust_sol, ust_sag = st.columns([1.2, 1], gap="medium")
with ust_sol:
    rl = html.escape(str(ai_brief["risk_level"]))
    rs = html.escape(str(ai_brief["risk_score"]))
    guven = html.escape(str(ai_brief["confidence_note"]))
    st.markdown(
        f'<div class="ai-panel-sol">'
        f'<p class="ai-metin-baslik">AI Ön Değerlendirme: Risk seviyesi <strong>{rl}</strong> '
        f"(skor: {rs}/100).</p>"
        f'<p class="ai-rozet-satir"><span class="ai-rozet">Risk Seviyesi: {rl}</span>'
        f'<span class="ai-rozet">Risk Skoru: {rs}/100</span></p>'
        f'<p class="ai-guven-metin"><span style="font-weight:600;color:#475569;">Güven notu:</span> {guven}</p>'
        f"</div>",
        unsafe_allow_html=True,
    )
with ust_sag:
    gauge_val = float(ai_brief["risk_score"])
    gauge = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=gauge_val,
            number={
                "suffix": "/100",
                "font": {"size": 26, "color": "#0f172a"},
                "valueformat": ".1f",
            },
            title={"text": "AI Risk Endeksi", "font": {"size": 14}},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": "#2563eb"},
                "steps": [
                    {"range": [0, 35], "color": "#dcfce7"},
                    {"range": [35, 55], "color": "#fef9c3"},
                    {"range": [55, 75], "color": "#fde68a"},
                    {"range": [75, 100], "color": "#fecaca"},
                ],
            },
        )
    )
    gauge.update_layout(
        paper_bgcolor="#ffffff",
        margin=dict(l=24, r=64, t=52, b=16),
        height=284,
        font=dict(color="#1f2937"),
        autosize=True,
    )
    st.plotly_chart(gauge, use_container_width=True, config={"displayModeBar": False})
st.markdown("</div>", unsafe_allow_html=True)

ai_tablar = st.tabs(
    ["📌 Genel Bakış", "🔍 Açıklanabilirlik", "🧪 Senaryo Laboratuvarı", "🧾 Politika Notu"]
)

with ai_tablar[0]:
    ai_sol, ai_sag = st.columns(2, gap="medium")
    with ai_sol:
        st.markdown("#### Ana Bulgular")
        for item in ai_brief["findings"]:
            st.markdown(f"- {item}")
    with ai_sag:
        st.markdown("#### Önerilen Aksiyonlar")
        for item in ai_brief["actions"]:
            st.markdown(f"- {item}")
    if (
        isinstance(ai_brief.get("priority_table"), pd.DataFrame)
        and not ai_brief["priority_table"].empty
    ):
        st.markdown("#### AI Önceliklendirme Tablosu")
        st.dataframe(ai_brief["priority_table"], use_container_width=True, hide_index=True)

with ai_tablar[1]:
    st.markdown("#### Neden Bu Risk Seviyesi?")
    for line in ai_explain:
        st.markdown(f"- {line}")

    surucu_df = pd.DataFrame(ai_brief["risk_drivers"])
    if not surucu_df.empty:
        fig_surucu = px.bar(
            surucu_df,
            x="bilesen",
            y="deger",
            color="bilesen",
            title="Risk skoruna katkı yapan ana bileşenler",
            text="deger",
        )
        fig_surucu.update_traces(texttemplate="%{text:.1f}", textposition="outside")
        st.plotly_chart(grafik_stili(fig_surucu), use_container_width=True)

        radar = go.Figure(
            data=[
                go.Scatterpolar(
                    r=surucu_df["deger"],
                    theta=surucu_df["bilesen"],
                    fill="toself",
                    line=dict(color="#1d4ed8"),
                    name="Katkı Düzeyi",
                )
            ]
        )
        radar.update_layout(
            title="Risk Sürücü Radar Haritası",
            paper_bgcolor="#ffffff",
            plot_bgcolor="#f8fafc",
            polar=dict(
                bgcolor="#f8fafc",
                radialaxis=dict(gridcolor="#e2e8f0", range=[0, 100]),
                angularaxis=dict(gridcolor="#e2e8f0"),
            ),
            font=dict(color="#1f2937"),
        )
        st.plotly_chart(radar, use_container_width=True)

    st.markdown("#### Trend Tahmini")
    st.markdown(trend_projection["message"])
    if trend_projection.get("available"):
        series = trend_projection["series"]
        year_col = trend_projection["year_col"]
        metric_col = trend_projection["metric_col"]
        metric_label = metrik_etiketi(metric_col)
        fig_trend = px.line(
            series,
            x=year_col,
            y=metric_col,
            color="kaynak",
            markers=True,
            title=f"{metric_label} Trend ve 3 Yıllık Tahmin",
            color_discrete_map={"gozlem": "#2563eb", "tahmin": "#dc2626"},
            labels={year_col: "Yıl", metric_col: metric_label, "kaynak": "Seri"},
        )
        st.plotly_chart(grafik_stili(fig_trend), use_container_width=True)

with ai_tablar[2]:
    st.markdown("#### Müdahale Simülasyonu")
    sim_col1, sim_col2 = st.columns(2, gap="small")
    with sim_col1:
        senaryo_insidans_azalt = st.slider(
            "Varsayımsal insidans azaltımı (%)",
            min_value=0,
            max_value=40,
            value=10,
            step=5,
        )
    with sim_col2:
        senaryo_mortalite_azalt = st.slider(
            "Varsayımsal mortalite azaltımı (%)",
            min_value=0,
            max_value=40,
            value=15,
            step=5,
        )
    senaryo = simulate_ai_policy_scenario(
        filtered_df,
        metric_type=metric_type,
        incidence_reduction_pct=float(senaryo_insidans_azalt),
        mortality_reduction_pct=float(senaryo_mortalite_azalt),
    )
    st.caption(senaryo["summary"])
    k1, k2, k3 = st.columns(3)
    k1.metric("Baz Risk", f"{senaryo['base_risk_score']:.2f}", senaryo["base_risk_level"])
    k2.metric("Senaryo Risk", f"{senaryo['new_risk_score']:.2f}", senaryo["new_risk_level"])
    k3.metric("Fark", f"{senaryo['delta_risk_score']:+.2f}", "puan")

    cmp_df = pd.DataFrame(
        {
            "durum": ["Baz", "Senaryo"],
            "risk_skoru": [senaryo["base_risk_score"], senaryo["new_risk_score"]],
        }
    )
    fig_cmp = px.bar(
        cmp_df,
        x="durum",
        y="risk_skoru",
        color="durum",
        text="risk_skoru",
        title="Risk Skoru Karşılaştırması",
        color_discrete_map={"Baz": "#64748b", "Senaryo": "#2563eb"},
    )
    fig_cmp.update_traces(texttemplate="%{text:.2f}", textposition="outside")
    st.plotly_chart(grafik_stili(fig_cmp), use_container_width=True)

with ai_tablar[3]:
    st.markdown("#### AI Politika Notu Üretimi")
    if country_col:
        ai_politika_ulke = st.selectbox(
            "Politika notu ülkesi",
            sorted(filtered_df[country_col].dropna().unique().tolist()),
            key="ai_policy_country",
        )
        politika_notu = generate_country_policy_note(
            filtered_df,
            ai_politika_ulke,
            metric_type=metric_type,
        )
        st.download_button(
            label="Politika Notunu İndir (Markdown)",
            data=politika_notu,
            file_name=f"ai_politika_notu_{ai_politika_ulke.replace(' ', '_').lower()}.md",
            mime="text/markdown",
        )
        st.markdown('<div class="ai-politika">', unsafe_allow_html=True)
        st.markdown(politika_notu)
        st.markdown("</div>", unsafe_allow_html=True)
    else:
        st.info("Politika notu üretmek için ülke değişkeni bulunamadı.")

tabs = st.tabs(
    [
        "🌍 Küresel Görünüm",
        "🧭 Bölgesel Karşılaştırma",
        "🎯 Ülke Aykırı Değer ve Kıyas",
        "🧠 Metodoloji ve Etik Çerçeve",
    ]
)

with tabs[0]:
    st.subheader("Küresel Görünüm")
    st.caption("Aktif filtreye göre küresel yük dağılımı.")
    if country_col and selected_metric:
        secili_metrik_ad = metrik_etiketi(selected_metric)
        top_metric = (
            filtered_df.groupby(country_col, dropna=False)[selected_metric]
            .sum()
            .sort_values(ascending=False)
            .head(top_n)
            .reset_index()
        )
        top_metric["sira"] = np.arange(1, len(top_metric) + 1)
        toplam_yuk = float(top_metric[selected_metric].sum())
        top_metric["pay"] = np.where(
            toplam_yuk > 0,
            (top_metric[selected_metric] / toplam_yuk) * 100,
            0.0,
        )
        top_metric["kume_payi"] = (
            top_metric[selected_metric].cumsum() / top_metric[selected_metric].sum() * 100
        )
        top3_payi = (
            float(top_metric["pay"].head(3).sum())
            if len(top_metric) >= 3
            else float(top_metric["pay"].sum())
        )
        lider_ulke = str(top_metric[country_col].iloc[0]) if not top_metric.empty else "N/A"

        fig_top = make_subplots(specs=[[{"secondary_y": True}]])
        fig_top.add_trace(
            go.Bar(
                x=top_metric[country_col],
                y=top_metric[selected_metric],
                name=secili_metrik_ad,
                marker=dict(
                    color=top_metric[selected_metric],
                    colorscale="Magma",
                    line=dict(color="#dbeafe", width=1),
                ),
                hovertemplate=(
                    "<b>%{x}</b><br>"
                    + "Sıra: %{customdata[0]}<br>"
                    + f"{secili_metrik_ad}: "
                    + "%{y:,.0f}<br>"
                    + "Pay: %{customdata[1]:.1f}%<extra></extra>"
                ),
                customdata=top_metric[["sira", "pay"]],
            ),
            secondary_y=False,
        )
        fig_top.add_trace(
            go.Scatter(
                x=top_metric[country_col],
                y=top_metric["kume_payi"],
                name="Kümülatif Pay (%)",
                mode="lines+markers",
                line=dict(color="#ef4444", width=3, shape="spline"),
                marker=dict(size=7, color="#ef4444"),
                hovertemplate="<b>%{x}</b><br>Kümülatif pay: %{y:.1f}%<extra></extra>",
            ),
            secondary_y=True,
        )
        fig_top.update_layout(
            title=f"Ülkelere Göre Yük Paretosu ({secili_metrik_ad}) + Kümülatif Pay",
            xaxis_title="Ülke",
            yaxis_title=secili_metrik_ad,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0.01),
        )
        fig_top.add_annotation(
            x=0.01,
            y=1.15,
            xref="paper",
            yref="paper",
            text=(
                f"Lider ülke: <b>{lider_ulke}</b> | "
                f"İlk 3 ülke toplam payı: <b>%{top3_payi:.1f}</b>"
            ),
            showarrow=False,
            font=dict(size=12, color="#334155"),
            bgcolor="#f8fafc",
            bordercolor="#dbeafe",
            borderwidth=1,
            borderpad=6,
        )
        fig_top.update_yaxes(title_text=secili_metrik_ad, secondary_y=False)
        fig_top.update_yaxes(title_text="Kümülatif Pay (%)", range=[0, 105], secondary_y=True)
        st.plotly_chart(grafik_stili(fig_top), use_container_width=True)

    if incidence_col and mortality_col:
        scatter_src = filtered_df.copy()
        insidans_ad = metrik_etiketi(incidence_col)
        mortalite_ad = metrik_etiketi(mortality_col)
        scatter_src[incidence_col] = pd.to_numeric(scatter_src[incidence_col], errors="coerce")
        scatter_src[mortality_col] = pd.to_numeric(scatter_src[mortality_col], errors="coerce")
        scatter_src = scatter_src.dropna(subset=[incidence_col, mortality_col])
        scatter_src = scatter_src[scatter_src[incidence_col] >= 0]
        scatter_src = scatter_src[scatter_src[mortality_col] >= 0]
        if scatter_src.empty:
            st.info("Dağılım grafiği için yeterli sayısal veri bulunamadı.")
        else:
            size_col = "_nokta_boyutu"
            scatter_src[size_col] = scatter_src[incidence_col].fillna(0.0)
            scatter_src[size_col] = np.where(
                scatter_src[size_col] <= 0,
                1.0,
                scatter_src[size_col],
            )
        if region_col and region_col in scatter_src.columns:
            scatter_src = scatter_src.copy()
            scatter_src["bolge_tr"] = bolge_etiketi_seri(scatter_src[region_col])
            color_col = "bolge_tr"
        else:
            color_col = None
        if not scatter_src.empty:
            x_med = float(scatter_src[incidence_col].median())
            y_med = float(scatter_src[mortality_col].median())
            scatter_src["kuadran"] = np.select(
                [
                    (scatter_src[incidence_col] >= x_med) & (scatter_src[mortality_col] >= y_med),
                    (scatter_src[incidence_col] >= x_med) & (scatter_src[mortality_col] < y_med),
                    (scatter_src[incidence_col] < x_med) & (scatter_src[mortality_col] >= y_med),
                ],
                [
                    "Yüksek İnsidans + Yüksek Ölüm",
                    "Yüksek İnsidans + Düşük Ölüm",
                    "Düşük İnsidans + Yüksek Ölüm",
                ],
                default="Düşük İnsidans + Düşük Ölüm",
            )
            fig_scat = px.scatter(
                scatter_src,
                x=incidence_col,
                y=mortality_col,
                color=color_col,
                symbol="kuadran",
                hover_name=country_col if country_col else None,
                opacity=0.86,
                title=f"{insidans_ad} ve {mortalite_ad} Dağılımı",
                labels={
                    incidence_col: insidans_ad,
                    mortality_col: mortalite_ad,
                    "bolge_tr": "Bölge",
                    "kuadran": "Risk Kuadranı",
                },
                size=size_col,
                size_max=18,
                color_discrete_sequence=px.colors.qualitative.Bold,
            )
            fig_scat.update_traces(marker_line_color="white", marker_line_width=0.7)
            fig_scat.add_vline(
                x=x_med,
                line_dash="dash",
                line_color="#64748b",
                annotation_text="Medyan İnsidans",
                annotation_position="top right",
            )
            fig_scat.add_hline(
                y=y_med,
                line_dash="dash",
                line_color="#64748b",
                annotation_text="Medyan Mortalite",
                annotation_position="bottom right",
            )
            x_max = float(scatter_src[incidence_col].max())
            y_max = float(scatter_src[mortality_col].max())
            fig_scat.add_shape(
                type="rect",
                x0=x_med,
                y0=y_med,
                x1=x_max,
                y1=y_max,
                fillcolor="rgba(239,68,68,0.08)",
                line_width=0,
            )
            fig_scat.add_shape(
                type="rect",
                x0=x_med,
                y0=0,
                x1=x_max,
                y1=y_med,
                fillcolor="rgba(14,165,233,0.06)",
                line_width=0,
            )
            fig_scat.add_shape(
                type="rect",
                x0=0,
                y0=y_med,
                x1=x_med,
                y1=y_max,
                fillcolor="rgba(245,158,11,0.06)",
                line_width=0,
            )
            fig_scat.add_shape(
                type="rect",
                x0=0,
                y0=0,
                x1=x_med,
                y1=y_med,
                fillcolor="rgba(34,197,94,0.05)",
                line_width=0,
            )

            if len(scatter_src) >= 3:
                slope, intercept = np.polyfit(
                    scatter_src[incidence_col], scatter_src[mortality_col], 1
                )
                x_line = np.linspace(
                    float(scatter_src[incidence_col].min()),
                    float(scatter_src[incidence_col].max()),
                    60,
                )
                y_line = slope * x_line + intercept
                fig_scat.add_trace(
                    go.Scatter(
                        x=x_line,
                        y=y_line,
                        mode="lines",
                        line=dict(color="#0f172a", width=2, dash="dot"),
                        name="Eğilim Çizgisi",
                        hovertemplate="Trend<extra></extra>",
                    )
                )
            q_hh = int(
                (
                    (scatter_src[incidence_col] >= x_med) & (scatter_src[mortality_col] >= y_med)
                ).sum()
            )
            q_hl = int(
                ((scatter_src[incidence_col] >= x_med) & (scatter_src[mortality_col] < y_med)).sum()
            )
            q_lh = int(
                ((scatter_src[incidence_col] < x_med) & (scatter_src[mortality_col] >= y_med)).sum()
            )
            q_ll = int(
                ((scatter_src[incidence_col] < x_med) & (scatter_src[mortality_col] < y_med)).sum()
            )
            fig_scat.add_annotation(
                x=x_med * 1.05,
                y=y_med * 1.08,
                text=f"Yüksek-Yüksek: {q_hh}",
                showarrow=False,
                bgcolor="#fee2e2",
            )
            fig_scat.add_annotation(
                x=x_med * 1.05,
                y=y_med * 0.65,
                text=f"Yüksek-Düşük: {q_hl}",
                showarrow=False,
                bgcolor="#e0f2fe",
            )
            fig_scat.add_annotation(
                x=x_med * 0.55,
                y=y_med * 1.08,
                text=f"Düşük-Yüksek: {q_lh}",
                showarrow=False,
                bgcolor="#ffedd5",
            )
            fig_scat.add_annotation(
                x=x_med * 0.55,
                y=y_med * 0.65,
                text=f"Düşük-Düşük: {q_ll}",
                showarrow=False,
                bgcolor="#dcfce7",
            )
            st.plotly_chart(grafik_stili(fig_scat), use_container_width=True)

    if country_col and selected_metric:
        secili_metrik_ad = metrik_etiketi(selected_metric)
        map_df = filtered_df[[country_col, selected_metric]].copy()
        map_df["iso3"] = map_df[country_col].map(country_to_iso3)
        map_df = map_df.dropna(subset=["iso3"])
        if not map_df.empty:
            map_df = (
                map_df.groupby([country_col, "iso3"], as_index=False)[selected_metric]
                .sum()
                .sort_values(selected_metric, ascending=False)
            )
            map_df["siralama"] = np.arange(1, len(map_df) + 1)
            kontrol1, kontrol2, kontrol3 = st.columns(3, gap="small")
            with kontrol1:
                projeksiyon = st.selectbox(
                    "Harita projeksiyonu",
                    ["natural earth", "equirectangular", "orthographic"],
                    index=0,
                    key="map_projection_mode",
                )
            with kontrol2:
                palet = st.selectbox(
                    "Renk paleti",
                    ["Inferno", "Turbo", "Viridis", "Magma", "Plasma"],
                    index=0,
                    key="map_palette_mode",
                )
            with kontrol3:
                quant_range = st.slider(
                    "Kontrast aralığı (quantile %)",
                    min_value=0,
                    max_value=100,
                    value=(5, 95),
                    step=1,
                    key="map_quantile_clip",
                )

            q_low = float(map_df[selected_metric].quantile(quant_range[0] / 100))
            q_high = float(map_df[selected_metric].quantile(quant_range[1] / 100))
            if q_high <= q_low:
                q_low = float(map_df[selected_metric].min())
                q_high = float(map_df[selected_metric].max())

            try:
                map_df["seviye"] = pd.qcut(
                    map_df[selected_metric],
                    q=3,
                    labels=["Düşük", "Orta", "Yüksek"],
                    duplicates="drop",
                )
            except ValueError:
                map_df["seviye"] = "Orta"

            fig_map = px.choropleth(
                map_df,
                locations="iso3",
                locationmode="ISO-3",
                color=selected_metric,
                hover_name=country_col,
                color_continuous_scale=palet,
                title=f"{secili_metrik_ad} Dünya Isı Haritası (Öncelik Sıralı)",
                labels={
                    selected_metric: secili_metrik_ad,
                    "siralama": "Sıralama",
                    "seviye": "Seviye",
                },
                hover_data={"siralama": True, selected_metric: ":,.0f", "seviye": True},
                range_color=(q_low, q_high),
            )
            fig_map.update_geos(
                showcountries=True,
                countrycolor="#cbd5e1",
                showcoastlines=True,
                coastlinecolor="#94a3b8",
                showframe=False,
                projection_type=projeksiyon,
                bgcolor="rgba(0,0,0,0)",
            )

            top_hotspots = map_df.head(12).copy()
            hotspot_scale = top_hotspots[selected_metric].max() if not top_hotspots.empty else 1.0
            hotspot_scale = hotspot_scale if hotspot_scale > 0 else 1.0
            fig_map.add_trace(
                go.Scattergeo(
                    locations=top_hotspots["iso3"],
                    locationmode="ISO-3",
                    mode="markers",
                    text=top_hotspots[country_col],
                    customdata=np.stack(
                        [
                            top_hotspots[selected_metric],
                            top_hotspots["siralama"],
                        ],
                        axis=-1,
                    ),
                    marker=dict(
                        size=(top_hotspots[selected_metric] / hotspot_scale * 26).clip(lower=6),
                        color="#22c55e",
                        opacity=0.58,
                        line=dict(width=1, color="#14532d"),
                    ),
                    name="Hotspot",
                    hovertemplate=(
                        "<b>%{text}</b><br>" + f"{secili_metrik_ad}: " + "%{customdata[0]:,.0f}<br>"
                        "Sıralama: %{customdata[1]}<extra></extra>"
                    ),
                )
            )

            fig_map.update_layout(
                coloraxis_colorbar=dict(title=secili_metrik_ad),
                margin=dict(l=0, r=0, t=56, b=0),
                legend=dict(orientation="h", yanchor="bottom", y=1.01, x=0.01),
            )
            st.plotly_chart(grafik_stili(fig_map, yukseklik=560), use_container_width=True)

            alt_sol, alt_sag = st.columns([1.2, 1], gap="medium")
            with alt_sol:
                ilk_uc = ", ".join(map_df[country_col].head(3).tolist())
                st.caption(f"Harita içgörüsü: En yüksek yük kümeleri -> {ilk_uc}")
            with alt_sag:
                hotspot_bar = px.bar(
                    top_hotspots.sort_values(selected_metric, ascending=True),
                    x=selected_metric,
                    y=country_col,
                    orientation="h",
                    color=selected_metric,
                    color_continuous_scale=palet,
                    title=f"Öncü 12 Hotspot Ülke ({secili_metrik_ad})",
                    labels={selected_metric: secili_metrik_ad, country_col: "Ülke"},
                )
                st.plotly_chart(grafik_stili(hotspot_bar, yukseklik=300), use_container_width=True)

with tabs[1]:
    st.subheader("Bölgesel Karşılaştırma")
    if region_col and selected_metric:
        secili_metrik_ad = metrik_etiketi(selected_metric)
        region_summary = (
            filtered_df.groupby(region_col)[selected_metric]
            .agg(["mean", "median", "sum"])
            .reset_index()
            .sort_values("mean", ascending=False)
        )
        region_summary[region_col] = bolge_etiketi_seri(region_summary[region_col])
        fig_bolge = px.bar(
            region_summary,
            x=region_col,
            y="mean",
            color="mean",
            color_continuous_scale="Teal",
            hover_data=["median", "sum"],
            title=f"Bölge Bazında Ortalama {secili_metrik_ad}",
            labels={region_col: "Bölge", "mean": f"Ortalama {secili_metrik_ad}"},
        )
        st.plotly_chart(grafik_stili(fig_bolge), use_container_width=True)

        if {"mean", "median"}.issubset(region_summary.columns):
            radar = go.Figure(
                data=[
                    go.Scatterpolar(
                        r=region_summary["mean"],
                        theta=region_summary[region_col],
                        fill="toself",
                        name="Ortalama",
                        line=dict(color="#0284c7"),
                    ),
                    go.Scatterpolar(
                        r=region_summary["median"],
                        theta=region_summary[region_col],
                        fill="toself",
                        name="Medyan",
                        line=dict(color="#0f766e"),
                    ),
                ]
            )
            radar.update_layout(
                title=f"Bölgesel Radar Görünümü ({secili_metrik_ad})",
                paper_bgcolor="#ffffff",
                plot_bgcolor="#f8fafc",
                polar=dict(
                    bgcolor="#f8fafc",
                    radialaxis=dict(gridcolor="#e2e8f0"),
                    angularaxis=dict(gridcolor="#e2e8f0"),
                ),
                font=dict(color="#1f2937"),
            )
            st.plotly_chart(radar, use_container_width=True)

with tabs[2]:
    st.subheader("Ülke Aykırı Değer ve Kıyas")
    if country_col:
        country_options = sorted(filtered_df[country_col].dropna().unique().tolist())
        selected_country = (
            st.selectbox("Ülke profili", country_options) if country_options else None
        )
        brief_hedef = st.radio(
            "Rapor hedefi",
            ["Yönetici", "Araştırmacı"],
            horizontal=True,
            index=0,
        )
    else:
        selected_country = None
        brief_hedef = "Yönetici"

    st.markdown("#### Dinamik içgörüler")
    for insight in insights:
        st.markdown(f"- {insight}")

    if selected_country:
        benchmark_df = build_country_benchmark(filtered_df, selected_country)
        if not benchmark_df.empty:
            st.markdown("#### Seçili ülke / Bölge medyanı / Küresel medyan karşılaştırması")
            st.dataframe(benchmark_df, use_container_width=True)

            audience_map = {"Yönetici": "executive", "Araştırmacı": "research"}
            audience_key = audience_map[brief_hedef]
            brief_md = generate_country_brief(
                filtered_df,
                selected_country,
                audience=audience_key,
            )
            st.download_button(
                label="Ülke Özeti İndir (Markdown)",
                data=brief_md,
                file_name=f"ulke_ozeti_{selected_country.replace(' ', '_').lower()}_{audience_key}.md",
                mime="text/markdown",
            )

    if incidence_col and mortality_col and country_col:
        scatter_df = filtered_df[[country_col, incidence_col, mortality_col]].dropna()
        if not scatter_df.empty:
            scatter_df["yuk_bolgesi"] = np.where(
                (scatter_df[incidence_col] >= scatter_df[incidence_col].median())
                & (scatter_df[mortality_col] >= scatter_df[mortality_col].median()),
                "Yüksek insidans + yüksek mortalite",
                "Diğer",
            )
            fig_outlier = px.scatter(
                scatter_df,
                x=incidence_col,
                y=mortality_col,
                color="yuk_bolgesi",
                hover_name=country_col,
                title="Aykırı Değer Çeyrek Analizi",
                color_discrete_sequence=["#ef4444", "#3b82f6"],
            )
            st.plotly_chart(grafik_stili(fig_outlier), use_container_width=True)

with tabs[3]:
    st.subheader("Metodoloji ve Etik Çerçeve")
    st.markdown(
        "Bu panel, denetim -> temizleme -> özellik türetme -> betimsel analiz -> görselleştirme "
        "hattıyla üretilmiştir. Tüm dönüşümler tekrar üretilebilir şekilde kodlanmıştır."
    )
    st.markdown(
        "Çıktılar betimseldir; nedensellik göstermez. Eğitim, farkındalık ve politika ön değerlendirme "
        "amaçlı kullanılmalıdır. Tanı/tedavi karar desteği yerine geçmez."
    )
    st.markdown("#### Veri Kalitesi Şeffaflığı")
    st.json(
        {
            "satir_sayisi": quality["rows"],
            "sutun_sayisi": quality["columns"],
            "eksik_veri_orani": round(float(quality["missing_ratio"]), 6),
            "eslesen_ulke_sayisi": quality["mapped_country_count"],
            "eslesmeyen_ulke_sayisi": quality["unmapped_country_count"],
            "iso3_kapsama_orani": quality["iso3_coverage_ratio"],
        }
    )
    if quality["unmapped_countries"]:
        st.markdown(
            "**Haritada eşleşmeyen ülke adları (örnek):** "
            + ", ".join(quality["unmapped_countries"][:10])
            + " (bu durum yükün sıfır olduğu anlamına gelmez, isim eşleşme kaynaklıdır)."
        )

st.subheader("Filtrelenmiş Veriyi İndir")
csv_buffer = StringIO()
filtered_df.to_csv(csv_buffer, index=False)
st.download_button(
    label="CSV İndir",
    data=csv_buffer.getvalue(),
    file_name="filtrelenmis_mesane_kanseri_verisi.csv",
    mime="text/csv",
)
