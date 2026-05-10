# globocan-bladder-cancer-analytics

**GLOBOCAN 2022 mesane kanseri küresel yük analitiği**

[![Python](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](https://www.python.org/)
[![Lint](https://img.shields.io/badge/Code%20Style-black%20%7C%20ruff-black)](https://github.com/psf/black)
[![Streamlit](https://img.shields.io/badge/App-Streamlit-red)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Kaggle kaynaklı **[Bladder Cancer: Global (GLOBOCAN 2022)](https://www.kaggle.com/)** verisiyle kurulmuş, **tekrar üretilebilir** bir analiz ve ürünleştirme deposudur: şema denetimi, temizleme/standardizasyon, keşif analizi, görsel anlatım, özet karar içgörüleri ve Türkçe **Streamlit** paneli tek akışta sunulur.

> Tüm çıktılar bilgilendirme içindir; **teşhis veya klinik karar için kullanılamaz.**

## Bu proje neyi yanıtlar?

Mesane kanseri ölçümü (**insidans, mortalite, oranlar, yaş/cinsiyet/bölge kırılımları**) küreselde nasıl dağılıyor?

- Hangi ülkelerde görünür yük daha yüksek?
- İnsidans ile mortalite birlikte nasıl hareket ediyor?
- Bölgesel örüntüler ve olası aykırı ülkeler nelerdir?
- Filtreye bağlı olarak dinamik özet karşılaştırmalar neler öneriyor?

## Veri kümesi

- **Kaynak:** Kaggle · *Bladder Cancer - Global (GLOBOCAN 2022)*  
- **Dosyalar:** `data/raw/` altında CSV’ler (orijinal indirmeler burada tutulur)  
- **Tür:** Açıklayıcı (betimsel), ağırlıklı olarak ülke düzeyi yük göstergeleri

## Hedefler

- Otomatik şema özeti ve veri denetimi  
- Tüm girdileri tek ana veri setine normalize etmek (`data/processed/`)  
- Statik ve etkileşimli grafik çıktıları (`outputs/figures/`)  
- Yürütücü / teknik raporlar (`outputs/reports/`)  
- Türkçe, filtre-duyarlı **Mesane Kanseri Etki Paneli** (Streamlit)

## Teknolojiler

- Python **3.11+** · **pandas**, **numpy**  
- **matplotlib**, **seaborn**, **plotly** · **scipy**, **statsmodels**  
- **streamlit** · **pycountry**, **country_converter**  
- Kalite: **pytest**, **black**, **ruff**, **isort**

## Proje yapısı

```text
project-root/
├─ data/
│  ├─ raw/           # Kaynak CSV'ler (siz eklersiniz)
│  ├─ processed/     # Temiz ana veri (pipeline üretir)
│  └─ external/
├─ notebooks/
├─ src/             # İş mantığı ve pipeline
├─ app/             # Streamlit arayüzü
├─ outputs/
│  ├─ figures/
│  ├─ reports/
│  └─ tables/
├─ tests/
├─ docs/images/      # README için pano ekran görüntüleri (isteğe bağlı)
├─ requirements.txt
├─ pyproject.toml
├─ README.md
└─ LICENSE
```

## Kurulum

**Windows (PowerShell)**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**Linux / macOS**

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Nasıl çalıştırılır?

1. Kaggle’dan gelen CSV’leri `data/raw/` içine koyun.
2. Tüm süreci (temizlik, özellikler, figürler, raporlar) çalıştırın:

```bash
python -m src.main
```

3. Paneli başlatın:

```bash
streamlit run app/streamlit_app.py
```

4. Kod kalitesi (isteğe bağlı):

```bash
ruff check .
black --check .
pytest
```

Tarayıcıda genelde adres: `http://localhost:8501`

## Hızlı başlangıç (özet)

1. `python -m src.main` — işlenmiş veri ve çıktılar güncellenir.  
2. `streamlit run app/streamlit_app.py` — paneli açın.  
3. Yan çubukta **metrik türünü** (otomatik/sayı/oran/ASR) akışınıza göre seçin; **görünüm modunda** gerekiyorsa *Yönetici Özeti*ni kullanın.  
4. **Öne çıkan içgörü** kartlarını okuyun; **Küresel Görünüm** ve **Ülke Aykırı Değer ve Kıyas** sekmelerini gezin.  
5. Ülke profili oluşturmak için ilgili sekmelerden ülke seçip metin çıktılarını (**ülke özeti**, **politika notu** vb.) kullanın veya filtreyi **CSV olarak indirin**.

## Pipeline çıktı örnekleri

`python -m src.main` sonrası örnek üretilen dosyalar:

- `outputs/figures/top_incidence_countries.png`  
- `outputs/figures/top_mortality_countries.png`  
- `outputs/figures/mortality_vs_incidence_scatter.png`  
- `outputs/figures/choropleth_incidence.html`  
- `outputs/figures/choropleth_mortality.html`  
- `outputs/tables/top10_incidence.csv`  
- `outputs/reports/executive_summary.md`  
- `outputs/reports/country_briefs/` (birçok ülke özeti `.md`; çalıştırınca üretilir)  
- `outputs/reports/booklets/` (PDF kitapçık; varsa)

> **Git notu:** `country_briefs/*.md` ve `booklets/*` yerel üretim dosyaları olduğu için `.gitignore` ile repoya eklenmez; temiz bir klon için `python -m src.main` çalıştırmanız yeterlidir.

(Tam liste veri içeriğinize bağlı olarak genişleyebilir.)

## Panel özellikleri

Streamlit uygulamasında öne çıkanlar:

- **Sekmeli akış:** *Küresel Görünüm* · *Bölgesel Karşılaştırma* · *Ülke Aykırı Değer ve Kıyas* · *Metodoloji ve Etik Çerçeve*  
- **KPI kartları**, hazır **filtre ön ayarları** ve arama dostu seçiciler  
- **Dinamik içgörü** üretimi (aktif filtreye göre)  
- **Ülke profili:** seçili ülke vs bölge medyanı vs küresel medyan  
- **ISO-3 dünya haritası** (ısı + öncü hotspot kabarcıkları)  
- **AI Strateji Stüdyosu:** risk özeti, açıklanabilirlik, senaryo ve politika notu (kural tabanlı, deterministik “AI” katmanı)  
- Veri şeffaflığı (**eksiklik**, **ISO3 örtüşmesi**) ve filtreyi **CSV olarak indirme**

### Panodan ekran görüntüleri (`docs/images/`)

![Ülkelere göre yük paretosu ve kümülatif pay](docs/images/%C3%9Clkelere%20G%C3%B6re%20Y%C3%BCk%20Paretosu%20%28%7Bmetrik%7D%29%20%2B%20K%C3%BCm%C3%BClatif%20Pay.png)

![İnsidans–mortalite risk kuadran haritası](docs/images/%C4%B0nsidans%E2%80%93Mortalite%20Risk%20Kuadran%20Haritas%C4%B1%20%282022%29.png)

![Küresel ısı haritası ve öncü hotspot kabarcıkları](docs/images/K%C3%BCresel%20Is%C4%B1%20Haritas%C4%B1%20%28%7Bmetrik%7D%29%20%2B%20%C3%96nc%C3%BC%20Hotspot%20Kabarc%C4%B1klar%C4%B1.png)

![Öncü 12 hotspot ülke sıralaması](docs/images/%C3%96nc%C3%BC%2012%20Hotspot%20%C3%9Clke%20%28Yeni%20Vaka%20Say%C4%B1s%C4%B1%20%282022%29%29.png)

![Karar destek katmanı — AI Strateji Stüdyosu](docs/images/Karar%20Destek%20Katman%C4%B1%20%E2%86%92%20AI%20Strateji%20St%C3%BCdyosu.png)

## Mimari özet

```mermaid
flowchart TD
  ham[Ham CSV] --> denetim[Şema denetimi]
  denetim --> temiz[Temizleme ve standardizasyon]
  temiz --> ozellik[Özellik mühendisliği]
  ozellik --> analiz[İçgörü ve kıyaslar]
  analiz --> panel[Streamlit paneli]
  analiz --> rapor[Yürütücü ve teknik raporlar]
  panel --> ihrac[Ülke özeti ve CSV ihracı]
```

## Üretilen bulgular (dosya konumları)

Örnek hedef dizinler:

- `outputs/reports/executive_summary.md`  
- `outputs/reports/findings_report.md`  
- `outputs/tables/data_quality_summary.csv`  
- `outputs/reports/country_briefs/*.md`  
- `outputs/reports/booklets/top_burden_booklet.pdf` *(varsa)*  

## Sınırlamalar

- Analizler **betimseldir**; nedensellik veya doğrudan “etki kanıtı” iddiası taşımaz.  
- Sonuçlar kaynak CSV’lerin **tamlığına ve tutarlılığına** bağlıdır.  
- Ülke adı ile **ISO kodu** eşlemesi harita ve birleştirmelerde kritiktir.

## Etik uyarı

Bu depo öğretim ve analiz amaçlıdır. Üretilen metin ve skorlar **tıbbi tavsiye, teşhis veya resmi politik karar sürecinin yerine geçmez**.

## Önerilen gelişmeler

- CI rozetleri (lint + test)  
- PDF özet dışa aktarımının genişletilmesi  
- Politika özeti şablonlarının yapılandırılmış çıktıları  
- Figür doğrulama ve veri kalite kontrollerinin otomasyonu  

## Lisans

**MIT** — ayrıntılar için `LICENSE` dosyasına bakın.

## Katkı / notlar

Portfolio odaklı analitik bir ürün tasarımıdır; gereksinimlere uygun olarak modüler ve tekrarlanabilir yapıdadır.
