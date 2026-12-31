"""Builds the complete 50-main-slide + 16-appendix-slide English PowerPoint deck with Turkish speaker notes."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from presentation_layout import (
    BLUE,
    NAVY,
    ORANGE,
    PURPLE,
    TEAL,
    add_bullets_slide,
    add_figure_slide,
    add_table_slide,
    add_title_slide,
    add_two_column_slide,
    create_presentation,
    render_recorded_describe_png,
)


def _tr_note(how: str, numbers: str, rationale: str, q_hint: str, limit: str, src: str) -> str:
    return (
        f"[ANLATIM] {how}\n"
        f"[SAYISAL YORUM] {numbers}\n"
        f"[YÖNTEM GEREKÇESİ] {rationale}\n"
        f"[OLASI HOCA SORUSU] {q_hint}\n"
        f"[ÖNEMLİ KISIT] {limit}\n"
        f"[KAYNAK GÖREV] {src}"
    )


def build_complete_deck(root: Path, pres_dir: Path) -> tuple[Any, list[dict], list[dict]]:
    """Constructs all 50 main slides + 16 appendix slides. Returns (prs, asset_records, slide_notes_records)."""
    prs = create_presentation()
    assets: list[dict] = []
    notes_log: list[dict] = []

    def _rec(slide_id: str, title: str, task: str, scope: str, asset_path: str, kind: str, mandatory: bool, notes: str) -> None:
        assets.append(
            dict(
                slide_id=slide_id,
                slide_title=title,
                source_task=task,
                scope=scope,
                asset_path=asset_path,
                asset_kind=kind,
                mandatory_hw_plot=mandatory,
            )
        )
        notes_log.append(dict(slide_id=slide_id, title=title, source_task=task, scope=scope, notes_tr=notes))

    def _fig(rel: str) -> Path:
        p = root / rel
        if not p.exists():
            raise FileNotFoundError(f"Required figure missing: {p}")
        return p

    # Load verified structured tables
    examples_df = pd.read_csv(root / "reports/tables/presentation_dataset_examples.csv")
    iqr_df = pd.read_csv(root / "reports/tables/train_iqr_summary.csv")
    attr_df = pd.read_csv(root / "reports/tables/attribute_dictionary.csv")
    opt_df = pd.read_csv(root / "reports/tables/lightgbm_optuna_trials.csv")
    t15 = opt_df[opt_df["trial_number"] == 15].iloc[0]
    t21_df = pd.read_csv(root / "reports/tables/final_test_model_metrics.csv")
    t21_min = pd.read_csv(root / "reports/tables/final_test_minority_diagnostics.csv")
    t21_boot = pd.read_csv(root / "reports/tables/final_test_paired_comparisons.csv")
    comp_df = pd.read_csv(root / "reports/final/ACADEMIC_COMPLIANCE_MATRIX.csv")
    res_df = pd.read_csv(root / "reports/final/FINAL_RESOURCE_USAGE.csv")

    # Render Slide 08 Recorded Python describe() Output PNG from real TASK-06 text file
    desc_png = render_recorded_describe_png(
        root / "reports/tables/working_train_describe.txt",
        pres_dir / "assets/recorded_python_describe_output.png",
    )

    # =========================================================================
    # SECTION A — INTRODUCTION & DATASET (SLIDES 01–05)
    # =========================================================================
    n01 = _tr_note(
        "Proje başlığını, ekip üyelerini ve çalışmanın amacını net biçimde tanıtarak sunuma başla.",
        "250,000 kilitli çalışma kaydı, 3 model ailesi, 2 sentetik yöntem, 6 zorunlu grafik.",
        "Uçtan uca, sızıntısız ve tekrarlanabilir tablo makine öğrenmesi karşılaştırması.",
        "Bu veri setindeki hedef değişken tam olarak neyi ölçüyor?",
        "Öğrenci/kurum yer tutucuları teslim öncesi gerçek bilgilerle doldurulmalıdır.",
        "TASK-01, TASK-24",
    )
    add_title_slide(
        prs,
        "US Traffic Accident Severity Prediction",
        "A Comparative Study of Missing Value Imputation, Synthetic Data Generation, Machine Learning and Temporal Generalization",
        [
            "Course & Department: [Course Name / Department Placeholder]  |  Academic Term: [Term Placeholder]",
            "Instructor: [Instructor Name Placeholder]",
            "Student 1 (Data Architect & Oral Presenter): [Student 1 Name / ID Placeholder]",
            "Student 2 (Classical ML & GBDT — Code Presenter 1): [Student 2 Name / ID Placeholder]",
            "Student 3 (TabNet & Comparative Analytics — Code Presenter 2): [Student 3 Name / ID Placeholder]",
        ],
        n01,
    )
    _rec("01", "Title Slide", "TASK-01, TASK-24", "OVERVIEW", "NATIVE_TITLE", "NATIVE_SLIDE", False, n01)

    n02 = _tr_note(
        "Problemin trafik akışı etkisi tahmini olduğunu vurgula; tıbbi yaralanma veya kaza olma olasılığı ile karıştırılmamasını netleştir.",
        "Severity 1 (en düşük trafik etkisi) -> Severity 4 (en yüksek trafik etkisi), 4 sınıflı dengesiz problem.",
        "Trafik yönetimi araştırmaları ve geriye dönük ulaşım analitiği için doğru problem tanımı.",
        "Severity 1 en hafif kaza mı yoksa ölümlü kaza mı?",
        "Gerçek zamanlı acil sevk veya tıbbi ciddiyet tahmini kapsam dışıdır.",
        "TASK-01, TASK-24",
    )
    add_bullets_slide(
        prs, "Project Motivation and Problem Definition", "Section A — Introduction", "02 / 50", "TASK-01, TASK-24", "PROBLEM_SCOPE",
        "Goal: Predict traffic-flow impact severity (Classes 1–4) of already-occurred US traffic incidents.",
        [
            "Domain Motivation: Highway incidents cause severe congestion, secondary delays, and economic loss; traffic-impact modeling supports retrospective transportation analytics.",
            "Target Definition (Severity 1–4): Ordinal traffic-flow impact scale where Severity 1 = lowest delay impact and Severity 4 = highest traffic delay impact.",
            "Formulation: 4-class, severely imbalanced tabular classification using pre-incident spatial, roadway, temporal, and timestamp-guarded weather attributes.",
            "Strict Non-Goals: NOT accident occurrence prediction, NOT medical injury/fatality prediction, and NOT autonomous emergency dispatch.",
        ],
        n02,
        callout="CRITICAL SEMANTIC GUARDRAIL: Severity 1 is the LOWEST traffic-flow impact class, never medical injury or mortality.",
        warn_banner=True,
    )
    _rec("02", "Project Motivation and Problem Definition", "TASK-01, TASK-24", "PROBLEM_SCOPE", "NATIVE_BULLETS", "NATIVE_SLIDE", False, n02)

    n03 = _tr_note(
        "Araştırma sorularını, 3 model ailesini, 2 MVI ve 2 sentetik yöntemi ile CPU kısıtlarını özetle.",
        "3 sınıflandırıcı (Perceptron, LightGBM, TabNet), 2 MVI (B0, A1), 2 sentetik (SMOTENC, CTGAN) + ROS kontrolü.",
        "Tek seferlik kilitli TEST değerlendirmesi ve deterministik CPU yürütmesi ile adil bilimsel kıyaslama.",
        "Neden CPU üzerinde 4 thread sınırı ve sabit seed kullandınız?",
        "CTGAN 30k fit sınırı ve TabNet 2-mimari kıyaslaması CPU bütçe kısıtlarına tabidir.",
        "TASK-01, TASK-04, TASK-24",
    )
    add_two_column_slide(
        prs, "Research Objectives, Scope and Constraints", "Section A — Introduction", "03 / 50", "TASK-01–24", "STUDY_DESIGN",
        "Four core research questions tested under strict leakage-free chronological validation and CPU budgets.",
        "Research Questions & Methodological Scope",
        [
            "RQ1 (MVI): Does IterativeImputer (A1) beat Median/Mode (B0) in reconstruction and classification?",
            "RQ2 (Synthetic): How do SMOTENC and CTGAN compare in fidelity, structure, utility, and vs. ROS?",
            "RQ3 (Models): How do Perceptron, Optuna LightGBM, and TabNet generalize across 2016–2023?",
            "RQ4 (Explainability): Which features drive predictions and why do minority classes fail?",
        ],
        "Hard Engineering & Academic Constraints",
        [
            "Dataset locked at WORKING_DATASET_V1 (250,000 rows; 35 primary predictors).",
            "Strict chronological split: TRAIN (150k) -> VAL (50k) -> Locked TEST (50k).",
            "Deterministic seeds (42/43/44), CPU-only (<=4 threads), SHA-256 locked manifests.",
            "Single frozen TEST evaluation protocol: zero model/threshold tuning on TEST.",
        ],
        n03,
    )
    _rec("03", "Research Objectives, Scope and Constraints", "TASK-01–24", "STUDY_DESIGN", "NATIVE_TWO_COL", "NATIVE_SLIDE", False, n03)

    n04 = _tr_note(
        "Veri setinin gerçek trafik API akışlarından toplandığını (elle girilmediğini) ve doğrulanmış kaynakları belirt.",
        "US Accidents (Mart 2023), Moosavi et al. (arXiv:1906.05409), 2016-01-14 ile 2023-03-31 arası.",
        "Gerçek dünya sensör/API verisi olması yüksek dış geçerlilik ve gerçekçi veri kalitesi sorunları sunar.",
        "Veri gerçek veri mi, tek tek elle mi girildi?",
        "Yayıncı SHA-256'sı ve birincil Kaggle lisans metni dış kaynaklardan bağımsız doğrulanmamıştır.",
        "TASK-01, TASK-02",
    )
    add_bullets_slide(
        prs, "Dataset Source and Collection Process", "Section A — Dataset", "04 / 50", "TASK-01, TASK-02", "RAW_PROVENANCE",
        "Real-world streaming traffic API records (2016–2023) — NOT manually entered synthetic or toy data.",
        [
            "Dataset: US Accidents (March 2023 local release; Kaggle: sobhanmoosavi/us-accidents).",
            "Verified Primary Literature: Moosavi et al. (2019), 'A Countrywide Traffic Accident Dataset', arXiv:1906.05409.",
            "Collection Methodology: Automated streaming traffic APIs aggregating reports from state/local transport agencies, law enforcement, traffic cameras, and roadway sensors.",
            "Observed Coverage: January 14, 2016 through March 31, 2023 across 49 contiguous US states (excluding AK/HI).",
            "Provenance Transparency: Local CSV SHA-256 verified; publisher checksum and primary Kaggle license text remain unauthenticated secondary metadata.",
        ],
        n04,
    )
    _rec("04", "Dataset Source and Collection Process", "TASK-01, TASK-02", "RAW_PROVENANCE", "NATIVE_BULLETS", "NATIVE_SLIDE", False, n04)

    ex_cols = ["Severity", "Start_Time", "State", "Temperature(F)", "Weather_Condition", "Traffic_Signal"]
    ex_rows = [[str(r[c]) for c in ex_cols] for _, r in examples_df.head(7).iterrows()]
    n05 = _tr_note(
        "7.73 milyon ham kayıttan 250 bin çalışma verisine geçişi ve gerçek kaza örneklerini tablo üzerinden göster.",
        "Ham CSV: 7,728,394 satır x 46 sütun (2.85 GiB); Çalışma seti: 250,000 satır.",
        "Gerçek örnekler sayısal, kategorik ve boolean karışık yapıyı somut olarak gösterir.",
        "Bu tablodaki örnekler gerçek kayıtlar mı yoksa sentetik mi?",
        "Kimlik (ID) sütunu gereksiz tanımlayıcı metin olmaması için tabloda gizlenmiştir.",
        "TASK-01, TASK-02, TASK-06",
    )
    add_table_slide(
        prs, "Dataset Overview and Real-World Examples", "Section A — Dataset", "05 / 50", "TASK-01, TASK-02, TASK-06", "RAW_&_TRAIN_SAMPLES",
        "Raw: 7,728,394 rows x 46 cols (2.85 GiB) -> Locked Working Sample: 250,000 rows (150k TRAIN / 50k VAL / 50k TEST).",
        ex_cols, ex_rows, n05,
        footnote="Actual real-world incident records from presentation_dataset_examples.csv (no synthetic records; ID omitted for clarity).",
        font_pt=14.0,
    )
    _rec("05", "Dataset Overview and Real-World Examples", "TASK-01, TASK-02", "RAW_&_TRAIN_SAMPLES", "reports/tables/presentation_dataset_examples.csv", "EDITABLE_TABLE", False, n05)

    # =========================================================================
    # SECTION B — EDA & DATA QUALITY (SLIDES 06–13)
    # =========================================================================
    n06 = _tr_note(
        "46 ham sütunun mantıksal tiplere göre dağılımını ve öne çıkan öznitelikleri özetle; tam 46 sütunun ekte olduğunu belirt.",
        "9 sayısal, 8 nominal kategorik, 12 Boolean, 2 zaman damgası, 1 hedef, 14 hariç tutulan (kimlik/metin/sızıntı/sabit).",
        "Karma veri tipi yapısı hem encoding hem scaling hem de karma sentetik üretim gerektirir.",
        "46 sütunun hangileri modele girdi olarak kullanıldı?",
        "Tam 46 sütunluk sözlük Appendix A01–A03 slaytlarında yer almaktadır.",
        "TASK-02, TASK-04",
    )
    add_table_slide(
        prs, "Attribute Description and Data Types", "Section B — EDA & Quality", "06 / 50", "TASK-02, TASK-04", "SCHEMA_46_COLS",
        "46 raw attributes span numeric, nominal, Boolean, datetime, text, identifier, and target roles (full 46-col dictionary in Appendix A01–A03).",
        ["Attribute Group", "Count", "Representative Attributes", "Modeling Role"],
        [
            ["Target", "1", "Severity (1, 2, 3, 4)", "Multiclass traffic-impact label (excluded from X)"],
            ["Numerical Predictors", "9", "Start_Lat, Start_Lng, Temp(F), Wind_Chill, Humidity, Pressure, Visibility, Wind_Speed, Precip", "Retained base predictors"],
            ["Nominal Categorical", "8", "State (49), Timezone (4), Wind_Direction (24), Weather_Condition (70), 4 Twilight/Sunrise", "OHE (155 cols) / TabNet IDs"],
            ["Boolean Roadway", "12", "Traffic_Signal, Crossing, Junction, Stop, Station, Railway, Amenity, Bump, ...", "Retained 0/1 indicators"],
            ["Temporal Source", "2", "Start_Time (derives 6 cyclical features), Weather_Timestamp (guard only)", "Start_Time -> Sin/Cos; raw timestamps excluded"],
            ["Excluded Columns", "14", "ID, Source, End_Time, End_Lat/Lng, Distance(mi), Description, Street, City, County, Zip, Country, Airport, Turning_Loop", "Excluded (leakage, ID, text, constant, metadata)"],
        ],
        n06,
        footnote="29 leak-free base features + 6 deterministic cyclical features (Hour/DayOfWeek/Month Sin/Cos) = 35 primary predictors.",
        font_pt=13.0,
    )
    _rec("06", "Attribute Description and Data Types", "TASK-02, TASK-04", "SCHEMA_46_COLS", "reports/tables/attribute_dictionary.csv", "EDITABLE_TABLE", False, n06)

    n07 = _tr_note(
        "Değişken değer aralıklarını, kategorik kardinaliteyi ve doğal eksiklik oranlarını (özellikle hava özelliklerinde) göster.",
        "Ham 46 sütun doğal eksiklik %4.38; 29 temel özellik doğal eksiklik %3.28 (TRAIN %4.87, VAL %0.89).",
        "Eksikliğin hava değişkenlerinde yoğunlaşması ileri MVI ve No-Weather kontrolünü zorunlu kılar.",
        "Hangi değişkenlerde en çok eksik değer var?",
        "Ham veri (7.73M) ile çalışma verisi (250k) oranları ayrı raporlanmalıdır.",
        "TASK-02, TASK-06, TASK-07",
    )
    add_table_slide(
        prs, "Variable Values and Natural Missing Value Table", "Section B — EDA & Quality", "07 / 50", "TASK-02, TASK-06, TASK-07", "TRAIN_150K_NATURAL",
        "Weather variables account for the vast majority of natural missingness; spatial & Boolean fields are nearly complete.",
        ["Feature", "Type / Unit", "TRAIN Observed Range / Cardinality", "TRAIN Natural Missing %"],
        [
            ["Start_Lat / Start_Lng", "Numeric (deg)", "24.57 to 48.99  /  -124.50 to -68.04", "0.00%"],
            ["Temperature(F)", "Numeric (F)", "-77.8 to 129.2 (median 63.0)", "1.85%"],
            ["Wind_Chill(F)", "Numeric (F)", "-54.1 to 115.0 (median 54.0)", "55.81%"],
            ["Humidity(%)", "Numeric (%)", "2.0 to 100.0 (median 68.0)", "1.96%"],
            ["Pressure(in)", "Numeric (inHg)", "2.99 to 31.15 (median 29.96)", "1.63%"],
            ["Visibility(mi)", "Numeric (mi)", "0.0 to 80.0 (median 10.0, IQR=0)", "2.13%"],
            ["Wind_Speed(mph)", "Numeric (mph)", "0.0 to 703.1* (median 7.0)", "13.42%"],
            ["Precipitation(in)", "Numeric (in)", "0.0 to 10.0 (median 0.0, IQR=0)", "60.45%"],
            ["State / Weather_Condition", "Nominal", "49 states / 70 TRAIN weather labels", "0.00% / 2.23%"],
        ],
        n07,
        footnote="*703.1 mph Wind_Speed (raw_row_index=2638812) is an unverified extreme preserved in real TRAIN but excluded from synthetic donors.",
        font_pt=13.5,
    )
    _rec("07", "Variable Values and Natural Missing Value Table", "TASK-06, TASK-07", "TRAIN_150K_NATURAL", "reports/tables/working_train_describe.txt", "EDITABLE_TABLE", False, n07)

    n08 = _tr_note(
        "TASK-06'da kaydedilen gerçek pandas describe() çıktısını göster; bunun canlı ekran görüntüsü değil kaydedilmiş Python çıktısı olduğunu dürüstçe belirt.",
        "n=150,000 TRAIN sayısal özetleri: Temperature ort 61.36 F, Wind_Speed maks 703.1 mph, Precipitation 25/50/75% = 0.0.",
        "Hocanın istediği Python describe() doğrulamasını ham metinden okunabilir terminal görseline dönüştürdük.",
        "Bu çıktı hangi veri bölümü üzerinde üretildi?",
        "Açıkça 'Recorded Python describe() Output' olarak etiketlenmiştir; yapay ekran görüntüsü iddiası yoktur.",
        "TASK-06",
    )
    add_figure_slide(
        prs, "Recorded Python Descriptive Statistics (describe())", "Section B — EDA & Quality", "08 / 50", "TASK-06", "TRAIN_150K",
        "Exact pandas describe() statistics recorded on all 150,000 realized TRAIN records (raw numeric view before leakage exclusion).",
        desc_png,
        "Recorded Python describe() Output rendered from TASK-06 reports/tables/working_train_describe.txt (NOT an interactive live screenshot).",
        [],
        n08,
    )
    _rec("08", "Recorded Python Descriptive Statistics", "TASK-06", "TRAIN_150K", "reports/final/presentation/assets/recorded_python_describe_output.png", "RECORDED_OUTPUT_PNG", False, n08)

    n09 = _tr_note(
        "Ham 7.73M veri seti ile 250k çalışma setindeki sınıf dağılımlarını ve aşırı dengesizliği (1:161) göster.",
        "Ham veride Sev2 %79.7, Sev3 %16.8, Sev4 %2.65, Sev1 %0.87; çalışma TRAIN'de Sev1=631 (%0.42), Sev2=101,671 (%67.8).",
        "Aşırı sınıf dengesizliği nedeniyle Accuracy yanıltıcıdır; birincil metrik Macro F1 seçilmiştir.",
        "Sınıf dengesizliği oranı nedir?",
        "Zaman dilimleri arasında sınıf oranları sabit değildir (2022–2023 TEST'te Sev2 %91.7).",
        "TASK-01, TASK-06",
    )
    add_figure_slide(
        prs, "Original Class Distribution & Extreme Imbalance", "Section B — EDA & Quality", "09 / 50", "TASK-01, TASK-06", "RAW_&_WORKING_250K",
        "Severity 2 dominates across all splits while Severity 1 (<2%) and Severity 4 (~2–3%) are extreme minorities.",
        _fig("reports/figures/sampling/sample_class_distribution.png"),
        "Class distribution across realized TRAIN (150k), VALIDATION (50k), and TEST (50k) partitions (TASK-06).",
        [
            "Raw 7.73M: Sev1 0.87%, Sev2 79.67%, Sev3 16.81%, Sev4 2.65%.",
            "TRAIN (150k): Sev1=631 (0.42%), Sev2=101,671 (67.78%), Sev3=43,082 (28.72%), Sev4=4,616 (3.08%).",
            "Minority-to-majority ratio in TRAIN is ~1:161 (Sev1 vs Sev2).",
            "Accuracy alone is misleading; Macro F1 is locked as primary metric.",
        ],
        n09,
    )
    _rec("09", "Original Class Distribution", "TASK-06", "RAW_&_WORKING_250K", "reports/figures/sampling/sample_class_distribution.png", "EXISTING_PNG", False, n09)

    n10 = _tr_note(
        "Sayısal dağılımlardaki çarpıklığı ve Visibility/Precipitation'daki sıfır-IQR nokta yığılmalarını göster.",
        "Visibility medyan=10.0 mi (Q1=Q3=10.0); Precipitation medyan=0.0 in (Q1=Q3=0.0); Wind_Speed sağa çarpık.",
        "Dağılım şekilleri RobustScaler + zero-IQR fallback tasarımının temelini oluşturur.",
        "Visibility ve Precipitation neden özel işlem gerektiriyor?",
        "Grafik geliştirme bölümü (TRAIN/VAL) gözlemlerini gösterir.",
        "TASK-03",
    )
    add_figure_slide(
        prs, "Numerical and Categorical Distributions", "Section B — EDA & Quality", "10 / 50", "TASK-03", "TRAIN_VAL_EDA",
        "Skewed weather tails and point masses in Visibility (10 mi) and Precipitation (0 in) shape preprocessing choices.",
        _fig("reports/figures/eda/numerical_histograms_central.png"),
        "Central numerical feature histograms across development data (TASK-03).",
        [
            "Temperature & Humidity exhibit broad multi-modal regional spreads.",
            "Visibility(mi) concentrates heavily at 10.0 mi (IQR = 0).",
            "Precipitation(in) is zero-inflated (Q1 = Q2 = Q3 = 0.0).",
            "Categorical cardinality: State=49, Wind_Direction=24, Weather_Condition=70 (TRAIN).",
        ],
        n10,
    )
    _rec("10", "Numerical and Categorical Distributions", "TASK-03", "TRAIN_VAL_EDA", "reports/figures/eda/numerical_histograms_central.png", "EXISTING_PNG", False, n10)

    n11 = _tr_note(
        "Tekrar eden kayıtlar, geçerlilik kuralları ve çelişkili etiket denetimlerini açıkla; potansiyel tekrar ile kesin kopya ayrımını koru.",
        "Guarded veri setinde 0 hard-invalid hücre; 1 doğrulanmamış aşırı hız kaydı (703.1 mph); 0 silinen satır.",
        "Dış polis/olay kimliği olmadan satır silmek veri kaybına yol açacağından potansiyel tekrarlar silinmedi.",
        "Tekrar eden kayıtları neden silmediniz?",
        "Potansiyel tekrarlar kesin kopya (confirmed duplicate) olarak değerlendirilemez.",
        "TASK-05, TASK-07",
    )
    add_bullets_slide(
        prs, "Duplicate and Validity Analysis", "Section B — EDA & Quality", "11 / 50", "TASK-05, TASK-07", "QUALITY_AUDIT",
        "Zero rows deleted: potential repeated incidents are audited, and hard physical validity rules are enforced cleanly.",
        [
            "Exact vs. Potential Duplicates: Records sharing identical Start_Time + coordinates are flagged as potential repeated incidents — NOT deleted as confirmed duplicates because external incident IDs are absent.",
            "Hard Physical Validity Rules: Lat in [-90, 90], Lng in [-180, 180], Humidity in [0, 100], Pressure > 0, non-negative Visibility / Wind_Speed / Precipitation.",
            "Observed Violations: Zero hard-invalid cells in guarded TRAIN, VALIDATION, and TEST partitions (invalid_to_missing = 0).",
            "Suspicious Unverified Observation: Wind_Speed = 703.1 mph (raw_row_index=2638812) flagged in validity_audit_flags.parquet; retained in real TRAIN, excluded from synthetic donors.",
        ],
        n11,
    )
    _rec("11", "Duplicate and Validity Analysis", "TASK-05, TASK-07", "QUALITY_AUDIT", "data/interim/prepared/validity_audit_flags.parquet", "NATIVE_SLIDE", False, n11)

    iqr_cols = list(iqr_df.columns[:7])
    iqr_rows = [[f"{r[c]:.2f}" if isinstance(r[c], float) else str(r[c]) for c in iqr_cols] for _, r in iqr_df.head(9).iterrows()]
    n12 = _tr_note(
        "Hocanın doğrudan sorduğu 'IQR değeriniz kaç?' sorusuna gerçek tablo ve formülle yanıt ver; aykırı değerlerin neden otomatik silinmediğini açıkla.",
        "IQR = Q3 - Q1; örn. Temperature Q1=49.0, Q3=75.2 -> IQR=26.2 F (fences: 9.7 to 114.5 F); Visibility/Precip IQR=0.",
        "Aşırı değerlerin gerçekliği veya Severity 4 ile nedensel bağı kanıtlanmadan, istatistiksel bayrakla otomatik silme yapılmadı.",
        "IQR değeriniz kaç? Aykırı değerleri neden silmediniz?",
        "Aşırı değerlerin kesinlikle gerçek veya Severity 4 kaynaklı olduğu kanıtlanmış değildir; ihtiyatlı koruma uygulanmıştır.",
        "TASK-07",
    )
    add_table_slide(
        prs, "IQR and Outlier Detection (Why Not Deleted)", "Section B — EDA & Quality", "12 / 50", "TASK-07", "TRAIN_150K",
        "IQR = Q3 - Q1; Fences = [Q1 - 1.5*IQR, Q3 + 1.5*IQR]. Outliers are flagged, NOT automatically deleted.",
        iqr_cols, iqr_rows, n12,
        footnote="Example: Temp IQR = 75.2 - 49.0 = 26.2 F. Automatic deletion risks discarding legitimate severe weather events; extreme validity is not assumed proven.",
        font_pt=12.5,
    )
    _rec("12", "IQR and Outlier Detection", "TASK-07", "TRAIN_150K", "reports/tables/train_iqr_summary.csv", "EDITABLE_TABLE", False, n12)

    n13 = _tr_note(
        "Sabit (zero-variance) sütunların neden çıkarıldığını, buna karşılık nadir Boolean yol özelliklerinin neden korunduğunu açıkla.",
        "Country (%100 US) ve Turning_Loop (%100 False) sıfır varyanslıdır ve çıkarılmıştır; Roundabout/Bump nadir ama bilgi taşıyabilir.",
        "Sıfır varyanslı sütunlar sıfır bilgi taşır; nadir yol altyapısı göstergeleri ise azınlık trafik etkisinde ayırt edici olabilir.",
        "Turning_Loop ve Country'yi neden çıkardınız?",
        "Nadir Boolean göstergelerin düşük desteği nedeniyle katsayı varyansı yüksek olabilir.",
        "TASK-04, TASK-05",
    )
    add_two_column_slide(
        prs, "Zero and Near-Zero Variance Audit", "Section B — EDA & Quality", "13 / 50", "TASK-04, TASK-05", "QUALITY_AUDIT",
        "Constant columns carry zero predictive signal and are removed; rare road infrastructure Booleans are preserved.",
        "Removed Zero-Variance Features",
        [
            "Country: Constant ('US') across all 7.73M raw and 250k working records -> removed.",
            "Turning_Loop: Constant (False) across all observed records -> removed.",
            "Zero-variance features add noise/collinearity with zero discriminative value.",
        ],
        "Preserved Near-Zero-Variance Booleans",
        [
            "12 roadway Booleans retained (e.g., Traffic_Signal, Crossing, Junction, Stop, Railway, Bump, Roundabout, Traffic_Calming).",
            "Even rare road features can be informative for rare Severity 1/4 traffic-flow impacts.",
            "Tree models (LightGBM) and sparsemax TabNet naturally ignore uninformative rare indicators.",
        ],
        n13,
        left_color=ORANGE,
        right_color=TEAL,
    )
    _rec("13", "Zero and Near-Zero Variance", "TASK-04, TASK-05", "QUALITY_AUDIT", "NATIVE_TWO_COL", "NATIVE_SLIDE", False, n13)

    # =========================================================================
    # SECTION C — DATA PREPARATION & MVI (SLIDES 14–23)
    # =========================================================================
    n14 = _tr_note(
        "46 ham sütundan 29 temel özniteliğe geçişi ve sızıntı engelleme kurallarını anlat; 17 sütunun hepsinin ID olmadığını doğru kategorilerle belirt.",
        "46 ham = 1 hedef + 29 temel öznitelik + 16 hariç tutulan (1 ID, 4 kaza-sonrası sızıntı, 6 yüksek-kardinalite/metin, 2 sabit, 2 ham zaman damgası, 1 tanısal Source).",
        "End_Time ve Distance(mi) kaza bittikten sonra bilindiği için şiddet tahmininde ağır hedef sızıntısı yaratır.",
        "Neden Distance(mi) ve End_Time'ı çıkardınız?",
        "Weather_Timestamp <= Start_Time bile gerçek zamanlı yayın erişimini kesin kanıtlamaz.",
        "TASK-04, TASK-07",
    )
    add_bullets_slide(
        prs, "Leakage Prevention and Feature Selection", "Section C — Data Preparation", "14 / 50", "TASK-04, TASK-07", "FEATURE_POLICY",
        "46 raw columns -> 1 target + 29 leak-free base features + 16 excluded (post-incident leakage, text, metadata, constants).",
        [
            "Post-Incident Leakage Excluded (4): End_Time, End_Lat, End_Lng, Distance(mi) — known only after incident clearance.",
            "Identifiers, Free Text & High-Cardinality Location Excluded (7): ID, Description, Street, City, County, Zipcode, Airport_Code.",
            "Constants & Diagnostic Metadata Excluded (3): Country (constant), Turning_Loop (constant), Source (diagnostic metadata only, never a predictor).",
            "Raw Timestamps Excluded from Direct Input (2): Start_Time (used only to derive 6 cyclical features) and Weather_Timestamp (used only for leakage guard).",
            "Timestamp-Guarded Weather Policy: Mask all 9 weather features whenever Weather_Timestamp > Start_Time or timestamp is unknown.",
        ],
        n14,
    )
    _rec("14", "Leakage Prevention and Feature Selection", "TASK-04, TASK-07", "FEATURE_POLICY", "configs/feature_policy.json", "NATIVE_SLIDE", False, n14)

    n15 = _tr_note(
        "7.73 milyon kayıttan 250 bin kayda deterministik örnekleme stratejisini ve temsil gücünü göster.",
        "PCG64 (seed=42), yerine koymadan eşit olasılıklı örnekleme; 150k TRAIN + 50k VAL + 50k TEST.",
        "20,000 alt sınırının 12.5 katı ölçekte, CPU'da CTGAN/MICE/Optuna/TabNet'i tekrarlanabilir kılmak için.",
        "Örnekleme ham veri dağılımını korudu mu?",
        "Çalışma örneklemi ham verinin %3.23'üdür; örnekleme sırasında hedef etikete erişilmemiştir.",
        "TASK-06",
    )
    add_figure_slide(
        prs, "Deterministic Sampling Strategy (7.73M -> 250K)", "Section C — Data Preparation", "15 / 50", "TASK-06", "POPULATION_VS_SAMPLE",
        "Equal-probability PCG64 sampling without replacement (seed=42) preserves population distributions while enabling full CPU benchmarking.",
        _fig("reports/figures/sampling/population_vs_sample_distribution.png"),
        "Population vs. sampled working dataset distribution check (TASK-06).",
        [
            "Population: 7,728,394 rows across 3 chronological windows.",
            "Sample: 250,000 rows (12.5x instructor 20,000 lower bound).",
            "Target-blind selection: ordered raw_row_index pools + SeedSequence(42).",
            "Zero row overlap verified across TRAIN, VALIDATION, and TEST.",
        ],
        n15,
    )
    _rec("15", "Deterministic Sampling Strategy", "TASK-06", "POPULATION_VS_SAMPLE", "reports/figures/sampling/population_vs_sample_distribution.png", "EXISTING_PNG", False, n15)

    n16 = _tr_note(
        "Kronolojik bölme tarihlerini, gerçekleşen sınıf sayılarını ve 3 genişleyen zamansal CV fold'unu göster.",
        "TRAIN 2016–2020 (150k), VAL 2020–2021 (50k), TEST 2022–2023 (50k); Fold 1/2/3 = 60k/90k/120k -> 30k.",
        "Rastgele bölme gelecek trafik desenlerini eğitime sızdırır; zamansal bölme gerçek dağılım kaymasını ölçer.",
        "Split'i neye göre seçtiniz? Zamana göre mi?",
        "Satır çakışmasının sıfır olması tek başına tüm sızıntı risklerini (örn. hava zaman damgası) ortadan kaldırmaz.",
        "TASK-06, TASK-12",
    )
    add_figure_slide(
        prs, "Temporal Split and Expanding Cross-Validation", "Section C — Data Preparation", "16 / 50", "TASK-06, TASK-12", "TEMPORAL_PARTITION",
        "Strict chronological splits and 3 expanding temporal folds prevent future leakage and expose real temporal shift.",
        _fig("reports/figures/sampling/temporal_split_realized.png"),
        "Realized chronological TRAIN / VALIDATION / TEST partitions (TASK-06).",
        [
            "TRAIN (150k): 2016-01-01 <= t < 2020-05-01 | Sev [631, 101671, 43082, 4616].",
            "VALIDATION (50k): 2020-05-01 <= t < 2022-01-01 | Sev [294, 43071, 5550, 1085].",
            "TEST (50k): 2022-01-01 <= t < 2023-04-01 | Sev [944, 45843, 1991, 1222].",
            "3 Expanding CV Folds inside TRAIN: 60k/90k/120k fit -> 30k eval each.",
        ],
        n16,
    )
    _rec("16", "Temporal Split and Cross-Validation", "TASK-06, TASK-12", "TEMPORAL_PARTITION", "reports/figures/sampling/temporal_split_realized.png", "EXISTING_PNG", False, n16)

    n17 = _tr_note(
        "Uçtan uca ön-işleme boru hattını (UnifiedPreprocessor) ve değerlendirme verisinin sentetik dala asla girmediğini anlat.",
        "P0_PRIMARY_B0 (182/35), C0_NO_WEATHER (81/26) ve 3 bağımsız fold pipeline'ı SHA-256 ile donduruldu.",
        "Tüm imputer, encoder ve scaler bileşenleri yalnızca yetkili TRAIN/fold-TRAIN üzerinde fit edilir.",
        "Pipeline veri sızıntısını kod düzeyinde nasıl engelliyor?",
        "Her fold kendi bağımsız sözlüğüne ve scaler'ına sahiptir.",
        "TASK-12",
    )
    add_figure_slide(
        prs, "End-to-End Leak-Free Preprocessing Pipeline", "Section C — Data Preparation", "17 / 50", "TASK-12", "FROZEN_PIPELINE",
        "UnifiedPreprocessor fits exclusively on TRAIN/fold-TRAIN; evaluation data never enters synthetic augmentation branches.",
        _fig("reports/figures/pipeline/end_to_end_preprocessing_pipeline.png"),
        "End-to-end leak-free preprocessing, representation, and evaluation pipeline (TASK-12).",
        [],
        n17,
    )
    _rec("17", "End-to-End Preprocessing Pipeline", "TASK-12", "FROZEN_PIPELINE", "reports/figures/pipeline/end_to_end_preprocessing_pipeline.png", "EXISTING_PNG", False, n17)

    n18 = _tr_note(
        "Eksik değer kaynaklarını (doğal, geçersiz->eksik, zaman-damgası maskeleme ve kontrollü enjeksiyon) birbirinden ayırarak göster.",
        "TRAIN doğal=211,695 (%4.87), timestamp-masked=566,379 (toplam %17.89); TEST doğal=13,341, masked=217,499.",
        "Farklı eksiklik mekanizmalarını ayırmak hem sızıntıyı önler hem de MVI analizini şeffaflaştırır.",
        "Zaman damgası maskelemesi neden eksiklik oranını %17.89'a çıkardı?",
        "Timestamp maskeleme akademik %5 eksik veri hesabına dahil edilmemiştir.",
        "TASK-07, TASK-08",
    )
    add_figure_slide(
        prs, "Missing Value Analysis: Causes and Proportions", "Section C — Missingness & MVI", "18 / 50", "TASK-07, TASK-08", "TRAIN_&_VAL",
        "Natural missingness, timestamp masking, and academic injection are tracked as strictly separate provenance causes.",
        _fig("reports/figures/missingness/missingness_cause_distribution.png"),
        "Missingness cause breakdown across development partitions (TASK-08).",
        [
            "Natural Missing (29 base): TRAIN 4.87% (211,695 cells), VAL 0.89% (12,918).",
            "Invalid-to-Missing: 0 cells across guarded TRAIN, VAL, and TEST.",
            "Timestamp Masking (AFTER_START/UNKNOWN): 566,379 TRAIN / 217,679 VAL / 217,499 TEST cells.",
            "Academic Injection (TRAIN only): 124,546 controlled cells.",
        ],
        n18,
    )
    _rec("18", "Missing Value Analysis", "TASK-07, TASK-08", "TRAIN_&_VAL", "reports/figures/missingness/missingness_cause_distribution.png", "EXISTING_PNG", False, n18)

    n19 = _tr_note(
        "Zorunlu 1a grafiği: Guarded missingness korelasyon ısı haritasını sun; hava özelliklerinin zaman-damgası kuralı nedeniyle blok halinde birlikte eksik olduğunu açıkla.",
        "9 hava özelliği zaman-damgası maskelemesi altında yüksek pozitif eksiklik korelasyonu (>0.85) gösterir.",
        "Blok eksiklik yapısı R3 Weather-block yeniden yapılandırma testinin temelini oluşturur.",
        "Hava değişkenleri neden birlikte eksik?",
        "Gözlemlenen korelasyon çoğunlukla kaza-sonrası timestamp maskelemesinden kaynaklanır.",
        "TASK-08",
    )
    add_figure_slide(
        prs, "Mandatory Plot 1a: Missingness Correlation Heatmap", "Section C — Missingness & MVI", "19 / 50", "TASK-08", "TRAIN_VAL_GUARDED",
        "[MANDATORY PLOT] Guarded missingness heatmap reveals tight block co-missingness across all 9 weather features.",
        _fig("reports/figures/missingness/guarded_missingness_correlation_heatmap.png"),
        "Mandatory Plot 1a — Guarded missingness correlation heatmap (TASK-08).",
        [
            "All 9 weather features co-occur as missing under timestamp guard.",
            "4 twilight/sunrise indicators form a separate, tiny missingness cluster.",
            "Spatial and roadway Booleans have near-zero missingness.",
            "Motivated dedicated R3 Weather-block MVI benchmark.",
        ],
        n19,
    )
    _rec("19", "Mandatory Plot 1a: Missingness Heatmap", "TASK-08", "TRAIN_VAL_GUARDED", "reports/figures/missingness/guarded_missingness_correlation_heatmap.png", "MANDATORY_PNG", True, n19)

    n20 = _tr_note(
        "Zorunlu 1b grafiği: Eksiklik dendrogramını sun; MCAR/MAR/MNAR hakkında kesin kanıt olmadan aşırı iddia yapma.",
        "Hiyerarşik kümeleme hava, alacakaranlık ve eksiksiz konum/yol özniteliklerini net dallara ayırır.",
        "Gözlemlenen veriden MNAR kesin kanıtlanamaz; bu yüzden R1 (MCAR-benzeri), R2 (MAR-benzeri) ve R3 blok testleri tasarlandı.",
        "Eksik veriler MCAR mı, MAR mı, MNAR mı?",
        "Yalnızca gözlemlenen veriden kesin MCAR/MAR/MNAR ayrımı kanıtlanamaz.",
        "TASK-08",
    )
    add_figure_slide(
        prs, "Mandatory Plot 1b: Missingness Dendrogram", "Section C — Missingness & MVI", "20 / 50", "TASK-08", "TRAIN_VAL_GUARDED",
        "[MANDATORY PLOT] Hierarchical dendrogram confirms structural weather vs. twilight missingness clusters.",
        _fig("reports/figures/missingness/missingness_dendrogram.png"),
        "Mandatory Plot 1b — Hierarchical missingness dendrogram (TASK-08).",
        [
            "Weather features merge at low linkage distance (joint missingness).",
            "Twilight indicators cluster together separately from weather.",
            "Caution: Observed patterns alone cannot prove true MCAR/MAR/MNAR.",
            "Used to design realistic R1/R2/R3 MVI holdout experiments.",
        ],
        n20,
    )
    _rec("20", "Mandatory Plot 1b: Missingness Dendrogram", "TASK-08", "TRAIN_VAL_GUARDED", "reports/figures/missingness/missingness_dendrogram.png", "MANDATORY_PNG", True, n20)

    n21 = _tr_note(
        "Akademik %5 eksik veri kriterinin 29-temel ve 35-mühendislik paydalarındaki dürüst hesabını ve CONDITIONAL durumunu sun.",
        "Doğal 237,954 + enjekte 124,546 = 362,500; 29 özellikte %5.0000, 35 özellikte %4.1429 (75,000 hücre farkı).",
        "Enjeksiyon yalnızca TRAIN'de yapıldı; VALIDATION/TEST bozulmadı ve timestamp maskeleme hesaba katılmadı.",
        "Neden %5 kriterini koşulsuz PASS yerine CONDITIONAL yazdınız?",
        "6 döngüsel zaman özelliği eksiksiz olduğundan 35 özellikli paydada oran %4.14'e düşer.",
        "TASK-08",
    )
    add_table_slide(
        prs, "Controlled Missing Value Injection & 5% Bound", "Section C — Missingness & MVI", "21 / 50", "TASK-08", "ACADEMIC_COMPLIANCE",
        "Conditional compliance: 5.00% exactly on 29 base features; 4.14% on 35 post-engineering features (timestamp masking excluded).",
        ["Schema View", "Total Cells (250k Rows)", "Natural + Injected NaNs", "Missing %", "Compliance Status"],
        [
            ["29 Base Features (Pre-Engineering)", "7,250,000", "237,954 + 124,546 = 362,500", "5.0000%", "MEETS >=5% BOUND"],
            ["35 Engineered Features (+6 Cyclical)", "8,750,000", "362,500 (0 NaN in cyclical)", "4.1429%", "SHORTFALL (75,000 cells)"],
            ["Timestamp Masking (Leakage Guard)", "Excluded from bound", "Not counted toward 5% rule", "Separate", "LEAKAGE_GUARD_ONLY"],
        ],
        n21,
        footnote="Artificial injection (124,546 cells) was applied strictly to TRAIN; VALIDATION and TEST received zero artificial missingness.",
        font_pt=14.0,
    )
    _rec("21", "Controlled Missing Value Injection", "TASK-08", "ACADEMIC_COMPLIANCE", "configs/academic_missingness_manifest.json", "EDITABLE_TABLE", False, n21)

    n22 = _tr_note(
        "Basit B0 (Medyan/Mod) ile ileri A1 (IterativeImputer / BayesianRidge) yöntemlerini ve R1/R2/R3 yeniden yapılandırma tasarımını açıkla.",
        "R1 MCAR-benzeri, R2 MAR-benzeri ve R3 hava-bloğu maskeleri üzerinde kontrollü karşılaştırma.",
        "Hocanın basit medyan/mod yetersizdir kuralına uygun olarak çok değişkenli MICE-benzeri A1 kıyaslandı.",
        "A1 neden KNNImputer yerine IterativeImputer (BayesianRidge) seçildi?",
        "A1 full-TRAIN'de max_iter=10 yakınsama uyarısı verdi.",
        "TASK-09, TASK-10",
    )
    add_two_column_slide(
        prs, "Baseline vs. Advanced Imputation Strategy", "Section C — Missingness & MVI", "22 / 50", "TASK-09, TASK-10", "MVI_BENCHMARK",
        "Comparing naive B0 (Median/Mode) against multivariate A1 (IterativeImputer + BayesianRidge) on TRAIN-only fits.",
        "B0 — Baseline Imputation",
        [
            "Numerical features: TRAIN median (e.g., Temp=63.0 F, Pressure=29.96 in).",
            "Categorical/Boolean: TRAIN mode (e.g., Weather='Clear', State='CA').",
            "Fast, deterministic, zero convergence risk, ignores feature correlations.",
        ],
        "A1 — Advanced MICE (IterativeImputer)",
        [
            "Estimator: BayesianRidge chained equations (max_iter=10, seed=42) on numeric features; mode on nominal.",
            "Evaluated across R1 (MCAR-style), R2 (MAR-style), and R3 (Weather-block) holdout masks.",
            "Example (Temp missing): B0 fills constant 63.0 F; A1 predicts from Wind_Chill, Humidity, Lat/Lng.",
        ],
        n22,
    )
    _rec("22", "Baseline vs. Advanced Imputation", "TASK-09, TASK-10", "MVI_BENCHMARK", "NATIVE_TWO_COL", "NATIVE_SLIDE", False, n22)

    n23 = _tr_note(
        "MVI sonuçlarını ve 'ne öğrendik?' mesajını net ver: A1 yeniden yapılandırmada B0'ı açıkça geçti ama sınıflandırmada B0 önde kaldı.",
        "NMAE: B0=0.7053 -> A1=0.5798; NRMSE: B0=1.0625 -> A1=0.8833; Downstream Macro F1: B0=0.3118 vs A1=0.3042.",
        "Daha iyi sayısal rekonstruksiyon otomatik olarak daha iyi sınıflandırıcı anlamına gelmez.",
        "Madem A1 daha iyi doldurdu, neden B0'ı birincil pipeline yaptınız?",
        "A1 yakınsama uyarısı ve daha yüksek işlem maliyeti ile sınıflandırmada kazanç sağlamamıştır.",
        "TASK-10",
    )
    add_figure_slide(
        prs, "Imputation Results and Lessons Learned", "Section C — Missingness & MVI", "23 / 50", "TASK-10", "RECONSTRUCTION_&_DOWNSTREAM",
        "Key Lesson: A1 beat B0 by ~18% in reconstruction error (NMAE/NRMSE), yet did NOT improve downstream Macro F1.",
        _fig("reports/figures/imputation/imputation_error_improvement_heatmap.png"),
        "Reconstruction error improvement heatmap: A1 vs. B0 across R1/R2/R3 masks (TASK-10).",
        [
            "Overall NMAE: B0 = 0.705266  vs.  A1 = 0.579826 (A1 wins).",
            "Overall NRMSE: B0 = 1.062483  vs.  A1 = 0.883349 (A1 wins).",
            "Downstream Fixed LGBM Macro F1: B0 = 0.311848  vs.  A1 = 0.304160.",
            "A1 emitted max_iter=10 convergence warnings on full-TRAIN.",
            "Takeaway: Better weather recovery != automatic classification gain.",
        ],
        n23,
    )
    _rec("23", "Imputation Results and Lessons Learned", "TASK-10", "RECONSTRUCTION_&_DOWNSTREAM", "reports/figures/imputation/imputation_error_improvement_heatmap.png", "EXISTING_PNG", False, n23)

    # =========================================================================
    # SECTION D — FEATURE ENGINEERING & SYNTHETIC DATA (SLIDES 24–32)
    # =========================================================================
    n24 = _tr_note(
        "Kategorik kodlama stratejisini gerçek State ve Weather_Condition örnekleriyle anlat (OHE vs TabNet ID).",
        "8 nominal sütun -> 155 OHE sütunu (State=49, Weather=70, WindDir=24, Timezone=4, 4x2 Twilight); TabNet'te unknown=0.",
        "Linear ve ağaç modelleri OHE CSR alırken TabNet tamsayı ID'lerden embedding öğrenir.",
        "TEST'te eğitimde görülmemiş bir kategori gelirse ne oluyor?",
        "TEST'te 17 bilinmeyen Weather_Condition hücresi OHE'de sıfır vektör, TabNet'te ID=0 olarak işlendi.",
        "TASK-11, TASK-21",
    )
    add_table_slide(
        prs, "Categorical Encoding with Real Examples", "Section D — Feature Engineering", "24 / 50", "TASK-11, TASK-21", "P0_PRIMARY_B0",
        "Model-aware encoding: 155 OHE columns for Perceptron/LightGBM vs. native integer IDs (0 = unknown) for TabNet.",
        ["Original Feature", "Raw Value Example", "Perceptron / LightGBM (OHE CSR)", "TabNet Native Input (ID)", "Unseen Category Policy"],
        [
            ["State (49 TRAIN cats)", "'CA'", "State_CA = 1, other 48 State_* = 0", "Integer ID in [1..49]", "All-zero OHE / ID = 0"],
            ["Weather_Condition (70)", "'Light Rain'", "Weather_Condition_Light Rain = 1", "Integer ID in [1..70]", "All-zero OHE / ID = 0 (17 TEST cells)"],
            ["Timezone (4 cats)", "'US/Eastern'", "Timezone_US/Eastern = 1", "Integer ID in [1..4]", "All-zero OHE / ID = 0"],
            ["Traffic_Signal (Boolean)", "True / False", "1.0 / 0.0 (binary column)", "1.0 / 0.0 (binary)", "Strict {0, 1} domain check"],
        ],
        n24,
        footnote="All vocabularies are frozen on TRAIN/fold-TRAIN only; never fitted on VALIDATION or TEST.",
        font_pt=13.5,
    )
    _rec("24", "Categorical Encoding with Real Examples", "TASK-11", "P0_PRIMARY_B0", "configs/model_representation_manifest.json", "EDITABLE_TABLE", False, n24)

    n25 = _tr_note(
        "Standard ve Robust scaling formüllerini, gerçek TRAIN istatistikleriyle önce/sonra örneğini ve zero-IQR fallback kuralını göster.",
        "Temp=75.2 F (med=63.0, IQR=26.2) -> Robust=(75.2-63.0)/26.2 = +0.466; Visibility IQR=0 -> StandardScaler fallback.",
        "Perceptron ve TabNet ölçeğe duyarlıdır; LightGBM ağaç bölünmeleri ölçekten bağımsız olduğundan ham birimde kalır.",
        "Neden LightGBM'de scaling yapmadınız?",
        "Scaler istatistikleri yalnızca TRAIN üzerinde hesaplanmıştır.",
        "TASK-11, TASK-12",
    )
    add_table_slide(
        prs, "Numerical Scaling & Zero-IQR Fallback", "Section D — Feature Engineering", "25 / 50", "TASK-11, TASK-12", "ROBUST_FALLBACK",
        "RobustScaler: (x - median) / IQR with automatic StandardScaler fallback (x - mean) / std when IQR = 0.",
        ["Feature", "Raw Value", "TRAIN Median / IQR", "ROBUST_FALLBACK Output", "LightGBM Input"],
        [
            ["Temperature(F)", "75.2 F", "63.0 / 26.2", "(75.2 - 63.0) / 26.2 = +0.466", "75.2 (Unscaled)"],
            ["Humidity(%)", "85.0 %", "68.0 / 36.0", "(85.0 - 68.0) / 36.0 = +0.472", "85.0 (Unscaled)"],
            ["Pressure(in)", "30.10 in", "29.96 / 0.33", "(30.10 - 29.96) / 0.33 = +0.424", "30.10 (Unscaled)"],
            ["Visibility(mi)", "10.0 mi", "10.0 / 0.0 (ZERO IQR)", "StandardScaler fallback = +0.314", "10.0 (Unscaled)"],
            ["Precipitation(in)", "0.00 in", "0.00 / 0.0 (ZERO IQR)", "StandardScaler fallback = -0.090", "0.00 (Unscaled)"],
        ],
        n25,
        footnote="Perceptron & TabNet receive ROBUST_FALLBACK scaled numericals; LightGBM retains original physical units.",
        font_pt=13.5,
    )
    _rec("25", "Numerical Scaling with Examples", "TASK-11", "ROBUST_FALLBACK", "configs/model_representation_manifest.json", "EDITABLE_TABLE", False, n25)

    n26 = _tr_note(
        "Döngüsel zaman kodlamasını (Sin/Cos) ve model bazlı nihai boyutları (182 CSR, 35 TabNet, 81 No-Weather) özetle.",
        "Hour/24, DayOfWeek/7, Month/12 için sin(2*pi*t/P) ve cos(2*pi*t/P) -> 6 birim-çember özniteliği.",
        "23:00 ile 00:00 veya Aralık ile Ocak arasındaki sürekliliği yapay kopma olmadan korur.",
        "Neden 35 öznitelik LightGBM'de 182 sütun oluyor?",
        "Döngüsel özellikler zaten [-1, 1] aralığında olduğu için yeniden ölçeklenmez.",
        "TASK-11, TASK-12",
    )
    add_table_slide(
        prs, "Cyclical Temporal Features & Model Representations", "Section D — Feature Engineering", "26 / 50", "TASK-11, TASK-12", "REPRESENTATIONS",
        "Sin/Cos encoding preserves wrap-around continuity: 29 base + 6 cyclical = 35 features (182 CSR OHE / 35 dense TabNet).",
        ["Representation", "Models Served", "Feature Composition", "Full-TRAIN Dim", "No-Weather Dim"],
        [
            ["P1_PERCEPTRON", "Perceptron (OvR)", "155 OHE + 12 Bool + 9 Scaled Num + 6 Unscaled Cyclical", "182 (CSR Sparse)", "81 (CSR Sparse)"],
            ["P2_LIGHTGBM", "LightGBM (GBDT)", "155 OHE + 12 Bool + 9 Original-Unit Num + 6 Cyclical", "182 (CSR Sparse)", "81 (CSR Sparse)"],
            ["P3_TABNET", "TabNet (Deep)", "8 Nominal IDs + 12 Bool + 9 Scaled Num + 6 Cyclical", "35 (Dense float32)", "26 (Dense float32)"],
        ],
        n26,
        footnote="Cyclical formulas: sin(2*pi*Hour/24), cos(2*pi*Hour/24); DayOfWeek / 7; (Month-1) / 12 — unit-circle verified (sin^2+cos^2=1).",
        font_pt=13.5,
    )
    _rec("26", "Cyclical Features & Representations", "TASK-11, TASK-12", "REPRESENTATIONS", "configs/model_representation_manifest.json", "EDITABLE_TABLE", False, n26)

    n27 = _tr_note(
        "Sınıf dengesizliği ve eşleştirilmiş sentetik artırma bütçelerini (Full-TRAIN 11,756 ve 3 fold) tablo halinde sun.",
        "Full-TRAIN: Sev1 631 -> +2,524 (5x); Sev4 4,616 -> +9,232 (3x); Toplam 11,756 -> 161,756 kayıt.",
        "SMOTENC, CTGAN Extended ve ROS birebir aynı sınıf bütçelerinde adil biçimde karşılaştırıldı.",
        "Neden Severity 2 ve 3 için sentetik veri üretmediniz?",
        "Fold 1/2/3'te Severity 1 gerçek desteği yalnızca 25/30/32 olduğundan LOW_SUPPORT uyarısı korunur.",
        "TASK-13, TASK-14A",
    )
    add_table_slide(
        prs, "Class Imbalance and Matched Augmentation Budgets", "Section D — Synthetic Data", "27 / 50", "TASK-13, TASK-14A", "AUGMENTATION_BUDGET",
        "Identical minority-only budgets (11,756 full-TRAIN synthetic -> 161,756 rows) shared across SMOTENC, CTGAN Ext, and ROS.",
        ["Scope", "Real Fit Rows", "Real Sev 1 / Sev 4", "Added Sev 1 (+4x)", "Added Sev 4 (+2x)", "Total Added", "Augmented Total"],
        [
            ["FULL_TRAIN", "150,000", "631 / 4,616", "+2,524", "+9,232", "+11,756", "161,756"],
            ["FOLD_1 (CV)", "60,000", "25 / 2,030", "+100", "+4,060", "+4,160", "64,160"],
            ["FOLD_2 (CV)", "90,000", "30 / 2,843", "+120", "+5,686", "+5,806", "95,806"],
            ["FOLD_3 (CV)", "120,000", "32 / 3,794", "+128", "+7,588", "+7,716", "127,716"],
        ],
        n27,
        footnote="Severity 2 & 3 are never augmented. Donor exclusion: raw_row_index=2638812 (703.1 mph) excluded from all synthetic donor pools.",
        font_pt=13.5,
    )
    _rec("27", "Class Imbalance and Augmentation Budgets", "TASK-13", "AUGMENTATION_BUDGET", "configs/synthetic_augmentation_budget.json", "EDITABLE_TABLE", False, n27)

    n28 = _tr_note(
        "SMOTENC'nin karma sayısal/kategorik üretim mantığını (k=5) ve sıfır hard-invalid ile tam bütçe başarısını anlat.",
        "k=5 komşu, seed=42; 11,756 Full-TRAIN ve tüm 3 fold bütçeleri 0 geçersiz kayıtla tamamlandı.",
        "Sayısal sütunlarda doğrusal interpolasyon, kategorik sütunlarda komşu çoğunluk oylaması yapar.",
        "SMOTENC standart SMOTE'dan ne açıdan farklıdır?",
        "SMOTENC yalnızca yerel komşuluk içinde üretim yapar; yeni bölgeler keşfedemez.",
        "TASK-13",
    )
    add_figure_slide(
        prs, "SMOTENC Mixed-Type Synthetic Generation", "Section D — Synthetic Data", "28 / 50", "TASK-13", "FULL_TRAIN_&_FOLDS",
        "SMOTENC (k=5) interpolates numeric features while preserving categorical domains via neighbor majority voting.",
        _fig("reports/figures/smotenc/smotenc_synthetic_generation_methodology.png"),
        "SMOTENC mixed-type synthetic generation workflow (TASK-13).",
        [
            "Input: 9 scaled numeric + 23 categorical/Boolean/discrete fields.",
            "Inverse-scaled back to original physical units after generation.",
            "All 11,756 full-TRAIN + fold budgets satisfied with 0 hard-invalid rows.",
            "Strict provenance separation: synthetic IDs never impersonate raw_row_index.",
        ],
        n28,
    )
    _rec("28", "SMOTENC Methodology", "TASK-13", "FULL_TRAIN_&_FOLDS", "reports/figures/smotenc/smotenc_synthetic_generation_methodology.png", "EXISTING_PNG", False, n28)

    n29 = _tr_note(
        "CTGAN mimarisini, 30k fit sınırını, 50 epoch eğitimini, TASK-14'teki 909 Severity 1 eksiğini ve TASK-14A kurtarma çözümünü dürüstçe anlat.",
        "4 bağımsız CTGAN (50 epoch, 30k cap); TASK-14 909 eksik -> TASK-14A seed=43 sınırlı örnekleme ile 909/909 tamamlandı.",
        "Yeniden GAN eğitimi, etiket zorlama veya SMOTENC fallback yapılmadan şeffaf kurtarma sağlandı.",
        "TASK-14 neden PARTIAL kaldı ve TASK-14A'da ne yaptınız?",
        "Rejection sampling kabul edilen dağılımı değiştirebilir; bütçe tamamlanması yüksek fidelity demek değildir.",
        "TASK-14, TASK-14A",
    )
    add_figure_slide(
        prs, "CTGAN Architecture, Training & TASK-14A Recovery", "Section D — Synthetic Data", "29 / 50", "TASK-14, TASK-14A", "CTGAN_V1_EXTENDED",
        "CTGAN (50 epochs, 30k CPU fit cap) completed via TASK-14A bounded checkpoint sampling (909 Sev1 rows recovered, NO retraining).",
        _fig("reports/figures/ctgan_recovery/severity1_generation_before_after_recovery.png"),
        "Severity 1 generation before (TASK-14 PARTIAL) and after TASK-14A checkpoint sampling recovery.",
        [
            "Fixed config: embedding_dim=128, G/D=(128,128), batch=500, pac=10, 50 epochs.",
            "TASK-14 initial 50x cap left 909 Sev1 shortfall (570 FULL, 96 F1, 117 F2, 126 F3).",
            "TASK-14A loaded exact SHA-256 frozen checkpoints (seed=43) -> 11,756/11,756 met.",
            "Zero GAN retraining, zero label overwrite, zero SMOTENC fallback.",
        ],
        n29,
    )
    _rec("29", "CTGAN Architecture and Recovery", "TASK-14, TASK-14A", "CTGAN_V1_EXTENDED", "reports/figures/ctgan_recovery/severity1_generation_before_after_recovery.png", "EXISTING_PNG", False, n29)

    n30 = _tr_note(
        "Zorunlu 2. grafik: Gerçek vs. SMOTENC vs. CTGAN sayısal dağılım karşılaştırmasını ve KS/Wasserstein/TVD sonuçlarını sun.",
        "KS: SMOTENC 0.0289 vs CTGAN 0.5142; Norm-W: 0.0414 vs 0.2598; Kategorik TVD: 0.0421 vs 0.1005.",
        "SMOTENC bu deney koşullarında gerçek marjinal dağılımlara CTGAN'dan çok daha yakın kaldı.",
        "CTGAN neden KS=0.514 gibi yüksek bir fark üretti?",
        "CTGAN 30k satır/50 epoch CPU bütçesiyle sınırlandırılmıştır; bu sonuçlar bu deney koşullarına özgüdür.",
        "TASK-15",
    )
    add_figure_slide(
        prs, "Mandatory Plot 2: Real vs. Synthetic Distributions", "Section D — Synthetic Fidelity", "30 / 50", "TASK-15", "FULL_TRAIN_FIDELITY",
        "[MANDATORY PLOT] SMOTENC closely tracks real marginals (KS=0.0289), whereas CTGAN exhibits severe mode smoothing (KS=0.5142).",
        _fig("reports/figures/synthetic_fidelity/01_real_vs_synthetic_numerical_kde_histogram.png"),
        "Mandatory Plot 2 — Real vs. SMOTENC vs. CTGAN Extended numerical KDE/histogram distributions (TASK-15).",
        [
            "KS Statistic (lower=better): SMOTENC 0.02893 vs CTGAN Ext 0.51419.",
            "Norm. Wasserstein (W / Real STD): SMOTENC 0.04136 vs CTGAN Ext 0.25982.",
            "Categorical TVD: SMOTENC 0.04206 vs CTGAN Ext 0.10048.",
            "Matched-size 5x subsampling sensitivity confirmed stability.",
        ],
        n30,
    )
    _rec("30", "Mandatory Plot 2: Real vs Synthetic KDE/Hist", "TASK-15", "FULL_TRAIN_FIDELITY", "reports/figures/synthetic_fidelity/01_real_vs_synthetic_numerical_kde_histogram.png", "MANDATORY_PNG", True, n30)

    n31 = _tr_note(
        "Zorunlu 3. grafik: Mutlak korelasyon fark matrisini (|Corr_Real - Corr_Synthetic|) sun; SMOTENC'nin yapısal korelasyonu daha iyi koruduğunu göster.",
        "Ortalama |Pearson farkı|: SMOTENC 0.02681 vs CTGAN Extended 0.09315.",
        "Aynı renk ölçeği üzerinde iki yöntemin özellikler arası ilişkileri koruma başarısı doğrudan kıyaslanır.",
        "Yüksek korelasyon koruması yüksek sınıflandırma başarısı garantiler mi?",
        "Nominal kategorilere doğrudan Pearson uygulanmamış, 9 sayısal + 12 Boolean üzerinde hesaplanmıştır.",
        "TASK-15",
    )
    add_figure_slide(
        prs, "Mandatory Plot 3: Absolute Correlation Difference Matrix", "Section D — Synthetic Structure", "31 / 50", "TASK-15", "FULL_TRAIN_STRUCTURE",
        "[MANDATORY PLOT] SMOTENC preserves inter-feature correlations ~3.5x better than CTGAN Extended (0.0268 vs. 0.0932).",
        _fig("reports/figures/synthetic_fidelity/02_absolute_correlation_difference_matrix.png"),
        "Mandatory Plot 3 — Absolute Correlation Difference Matrix |Corr_Real - Corr_Synthetic| on shared scale (TASK-15).",
        [
            "Mean |Corr_Real - Corr_Synth| (9 num + 12 Bool): SMOTENC 0.02681 vs CTGAN 0.09315.",
            "CTGAN shows higher state-coordinate bounding-box & daylight anomalies.",
            "SMOTENC fidelity superiority is specific to these CPU-bounded experiments.",
            "Next slide tests whether fidelity translates into ML utility.",
        ],
        n31,
    )
    _rec("31", "Mandatory Plot 3: Correlation Difference Matrix", "TASK-15", "FULL_TRAIN_STRUCTURE", "reports/figures/synthetic_fidelity/02_absolute_correlation_difference_matrix.png", "MANDATORY_PNG", True, n31)

    n32 = _tr_note(
        "Sentetik utility (TRTR, TSTR, dengeli 2,524 kayıt, artırma ve ROS kontrolü) sonuçlarını sun; TSTR ön-işleme ayrımını vurgula.",
        "Sabit LightGBM VAL Macro F1: Dummy 0.2314, Real 0.3048, +SMOTENC 0.3128, +ROS 0.3103, +CTGAN 0.3012.",
        "4 sınıflı 8,000 kayıtlık saf sentetik havuzlarla TSTR ölçüldü; sentetik veri tek başına mucize yaratmaz.",
        "TSTR'de preprocessing gerçek veride mi yoksa sentetik veride mi fit edildi?",
        "Birincil TSTR gerçek TRAIN ön-işlemesi kullanır (TSTR_WITH_FROZEN_REAL_PREPROCESSING); saf sentetik ön-işleme ayrı raporlandı.",
        "TASK-16",
    )
    add_figure_slide(
        prs, "Synthetic Utility: TRTR, TSTR & Augmentation", "Section D — Synthetic Utility", "32 / 50", "TASK-16", "VALIDATION_UTILITY",
        "Fidelity != automatic utility: Real+SMOTENC (+0.008) & ROS (+0.005) edged Real-only on fixed LightGBM, while CTGAN declined.",
        _fig("reports/figures/synthetic_utility/03_trtr_vs_tstr_classification_performance.png"),
        "Fixed LightGBM TRTR vs. TSTR and augmented training Macro F1 on VALIDATION (TASK-16).",
        [
            "Utility Pools: 8,000 synthetic rows (2,000/class) per method; 2,524 balanced check.",
            "Fixed LightGBM VAL Macro F1: Real=0.3048, +SMOTENC=0.3128, +ROS=0.3103, +CTGAN=0.3012.",
            "TSTR_WITH_FROZEN_REAL_PREPROCESSING separated from synthetic-only preprocessing.",
            "Severity 1 argmax recall remained 0 across all fixed LightGBM runs.",
        ],
        n32,
    )
    _rec("32", "Synthetic Utility: TRTR vs TSTR", "TASK-16", "VALIDATION_UTILITY", "reports/figures/synthetic_utility/03_trtr_vs_tstr_classification_performance.png", "EXISTING_PNG", False, n32)

    # =========================================================================
    # SECTION E — MODEL ENGINEERING & TRAINING (SLIDES 33–41)
    # =========================================================================
    n33 = _tr_note(
        "Model 1 (Perceptron) OvR doğrusal mimarisini, ağırlıklı toplamı ve doğrusal ayrılabilirlik sınırlarını özetle.",
        "182 CSR girdi -> 4 OvR doğrusal sınıflandırıcı -> argmax(w_c^T x + b_c).",
        "Doğrusal taban çizgisi (baseline) olarak ağaç ve derin mimarilerin doğrusal olmayan kazancını ölçmemizi sağlar.",
        "Perceptron neden olasılık çıktısı veremiyor?",
        "Ham karar skorları kalibre olasılık değildir; log-loss NOT_APPLICABLE'dır.",
        "TASK-17",
    )
    add_figure_slide(
        prs, "Model 1: Perceptron OvR Linear Architecture", "Section E — Model Engineering", "33 / 50", "TASK-17", "MODEL_ARCHITECTURE",
        "One-vs-Rest multiclass linear baseline over 182 CSR scaled/OHE features updated incrementally via partial_fit.",
        _fig("reports/figures/perceptron/01_perceptron_architecture.png"),
        "Multiclass One-vs-Rest Perceptron architecture and update pipeline (TASK-17).",
        [
            "4 independent OvR linear hyperplanes over 182 CSR columns.",
            "Incremental partial_fit with deterministic per-epoch shuffling.",
            "Outputs raw decision_function margins (NOT probabilities).",
            "Linear boundary cannot capture complex spatial-temporal interactions.",
        ],
        n33,
    )
    _rec("33", "Perceptron Architecture", "TASK-17", "MODEL_ARCHITECTURE", "reports/figures/perceptron/01_perceptron_architecture.png", "EXISTING_PNG", False, n33)

    n34 = _tr_note(
        "Perceptron 12 konfigürasyon x 5 epoch kontrol noktası (60 aday) aramasını ve seçilen 20-epoch ayarını göster.",
        "Seçilen: ROBUST_FALLBACK, eta0=0.01, L2 (alpha=0.0001), 20 epoch; CV kazananı P17-06_ROS (CV 0.2953, VAL 0.2419).",
        "Seçim yalnızca 3 zamansal fold ortalamasıyla yapıldı; VALIDATION epoch seçimi için kullanılmadı.",
        "Perceptron öğrenme eğrisinde loss neden dalgalanıyor?",
        "Perceptron sıfır-bir/hinge benzeri güncellemelerle çalıştığından monoton düşüş garanti etmez.",
        "TASK-17",
    )
    add_figure_slide(
        prs, "Perceptron Training, Epochs & Best Setting", "Section E — Model Engineering", "34 / 50", "TASK-17", "TEMPORAL_CV",
        "12 configs x 5 epoch checkpoints (60 candidates) -> ROBUST_FALLBACK, eta0=0.01, L2, 20 epochs selected via 3-fold CV.",
        _fig("reports/figures/perceptron/02_epoch_learning_curves.png"),
        "Perceptron epoch-level learning curves across temporal CV folds (TASK-17).",
        [
            "Grid: 2 scalers x 3 eta0 (0.001/0.01/0.1) x 2 penalties (None/L2).",
            "Winner: ROBUST_FALLBACK, eta0=0.01, L2 (alpha=1e-4), 20 epochs.",
            "Best Real-only VAL Macro F1: 0.2630; CV-selected P17-06_ROS CV=0.2953.",
            "Balanced weighting raised Sev1 recall to 0.7211 at 10,373 false positives!",
        ],
        n34,
    )
    _rec("34", "Perceptron Training & Epochs", "TASK-17", "TEMPORAL_CV", "reports/figures/perceptron/02_epoch_learning_curves.png", "EXISTING_PNG", False, n34)

    n35 = _tr_note(
        "Model 2 (LightGBM) yaprak-odaklı (leaf-wise) gradient boosting mimarisini ve 182 CSR unscaled girişini açıkla.",
        "multiclass softmax hedefi; her boosting iterasyonunda 4 sınıf için 4 karar ağacı eklenir.",
        "Tablo verisinde yüksek etkileşimli doğrusal olmayan sınırları hızlı ve ölçekten bağımsız öğrenir.",
        "Leaf-wise büyüme aşırı öğrenme (overfitting) riski taşır mı?",
        "max_depth, num_leaves, min_child_samples ve L1/L2 düzenlileştirme ile kontrol edilir.",
        "TASK-18",
    )
    add_figure_slide(
        prs, "Model 2: LightGBM Gradient Boosting Architecture", "Section E — Model Engineering", "35 / 50", "TASK-18", "MODEL_ARCHITECTURE",
        "Leaf-wise multiclass GBDT over 182 CSR features (unscaled physical numeric units + OHE + Boolean + cyclical).",
        _fig("reports/figures/lightgbm/01_lightgbm_architecture.png"),
        "Multiclass LightGBM leaf-wise GBDT architecture (TASK-18).",
        [
            "Additive ensemble minimizing multiclass log-loss (4 trees/iteration).",
            "Native CSR sparse handling without dense memory blowup.",
            "Scale-invariant splits retain original units (F, mph, deg).",
            "Explicit sample_weight used for weighting (class_weight=None).",
        ],
        n35,
    )
    _rec("35", "LightGBM Architecture", "TASK-18", "MODEL_ARCHITECTURE", "reports/figures/lightgbm/01_lightgbm_architecture.png", "EXISTING_PNG", False, n35)

    n36 = _tr_note(
        "30 denemeli sıralı Optuna TPE hiperparametre aramasını ve Trial #0'dan Trial #15'e CV kazancını göster.",
        "Trial #0 baseline CV=0.3481 -> Trial #15 optimized CV=0.3668 (+0.0186 Macro F1).",
        "Early stopping kullanmadan n_estimators doğrudan Optuna tarafından seçilerek fold iyimserliği önlendi.",
        "Optuna hedef fonksiyonu hangi veri üzerinde hesaplandı?",
        "Yalnızca P0_PRIMARY_B0 gerçek-verili 3 zamansal fold ortalaması; VALIDATION/TEST hiç görülmedi.",
        "TASK-18",
    )
    add_figure_slide(
        prs, "LightGBM Optuna Hyperparameter Optimization", "Section E — Model Engineering", "36 / 50", "TASK-18", "TEMPORAL_CV_OPTUNA",
        "30 sequential TPE trials on 3 expanding temporal folds lifted real-only CV Macro F1 from 0.3481 (Trial #0) to 0.3668 (Trial #15).",
        _fig("reports/figures/lightgbm/02_optuna_optimization_history.png"),
        "Optuna TPE 30-trial optimization history on 3-fold temporal CV Macro F1 (TASK-18).",
        [
            "Sampler: TPESampler(seed=42, n_startup_trials=10), NopPruner, SQLite.",
            "Trial #0 enqueued exact TASK-16 baseline (100 iter, lr=0.1, leaves=31).",
            "Trial #15 won: CV Macro F1 = 0.366768 (Balanced Acc = 0.361+).",
            "Locked via SHA-256 prior to outer VALIDATION evaluation.",
        ],
        n36,
    )
    _rec("36", "LightGBM Optuna Optimization", "TASK-18", "TEMPORAL_CV_OPTUNA", "reports/figures/lightgbm/02_optuna_optimization_history.png", "EXISTING_PNG", False, n36)

    n37 = _tr_note(
        "Trial #15'in dondurulmuş kesin hiperparametrelerini ve 400 boosting iterasyonu = 1,600 ağaç ayrımını öğrenme eğrisiyle göster.",
        f"Trial #15: n_estimators={int(t15['n_estimators'])} (1,600 trees), lr={t15['learning_rate']:.4f}, max_depth={int(t15['max_depth'])}, num_leaves={int(t15['num_leaves'])}.",
        "Öğrenme eğrileri tanısaldır; kilitlenen 400 iterasyon sayısı sonradan değiştirilmemiştir.",
        "400 iterasyon neden 1,600 ağaç ediyor?",
        "4 sınıf x 400 iterasyon = 1,600 toplam karar ağacı.",
        "TASK-18",
    )
    add_figure_slide(
        prs, "LightGBM Training & Selected Trial #15 Setting", "Section E — Model Engineering", "37 / 50", "TASK-18", "LIGHTGBM_TRIAL15",
        f"Frozen Trial #15: 400 boosting iterations (1,600 trees), lr={t15['learning_rate']:.4f}, max_depth={int(t15['max_depth'])}, num_leaves={int(t15['num_leaves'])}.",
        _fig("reports/figures/lightgbm/04_boosting_iteration_learning_curves.png"),
        "LightGBM Trial #15 boosting-iteration diagnostic learning curves (TASK-18).",
        [
            f"n_estimators = {int(t15['n_estimators'])} (1,600 multiclass trees).",
            f"learning_rate = {t15['learning_rate']:.4f} | max_depth = {int(t15['max_depth'])} | num_leaves = {int(t15['num_leaves'])}.",
            f"min_child_samples = {int(t15['min_child_samples'])} | subsample = {t15['subsample']} | colsample = {t15['colsample_bytree']}.",
            f"reg_alpha = {t15['reg_alpha']:.4f} | reg_lambda = {t15['reg_lambda']:.4f} | min_split_gain = {t15['min_split_gain']}.",
        ],
        n37,
    )
    _rec("37", "LightGBM Training & Trial #15", "TASK-18", "LIGHTGBM_TRIAL15", "reports/figures/lightgbm/04_boosting_iteration_learning_curves.png", "EXISTING_PNG", False, n37)

    n38 = _tr_note(
        "Model 3 (TabNet) mimarisini — kategorik gömme, attentive transformer, feature transformer, 3 karar adımı ve sparsemax maskelerini anlat.",
        "35 yoğun özellik -> 8 kategorik embedding (dim=2) -> 3 ardışık karar adımı -> sparsemax seyrek özellik seçimi.",
        "TabNet hem derin temsil öğrenir hem de adım bazlı yorumlanabilir dikkat maskeleri (attention masks) üretir.",
        "Sparsemax ile softmax arasındaki temel fark nedir?",
        "Sparsemax birçok ağırlığı tam sıfıra indirerek seyrek (örnek başına ~3 özellik) seçim sağlar.",
        "TASK-19",
    )
    add_figure_slide(
        prs, "Model 3: TabNet Sequential Attention Architecture", "Section E — Model Engineering", "38 / 50", "TASK-19", "MODEL_ARCHITECTURE",
        "Deep tabular TabNet processes 35 native features with categorical embeddings and 3 sparsemax decision steps.",
        _fig("reports/figures/tabnet/01_tabnet_architecture.png"),
        "TabNet sequential attention, embedding, and sparsemax masking architecture (TASK-19).",
        [
            "Native 35 dense inputs (8 integer nominal IDs with dim=2 embeddings).",
            "Attentive Transformer + Sparsemax selects sparse feature subsets per step.",
            "Prior scale gamma=1.3 discourages reusing the exact same features every step.",
            "Explicit weighted CrossEntropyLoss with weights=0 (no unintended sampling).",
        ],
        n38,
    )
    _rec("38", "TabNet Architecture", "TASK-19", "MODEL_ARCHITECTURE", "reports/figures/tabnet/01_tabnet_architecture.png", "EXISTING_PNG", False, n38)

    n39 = _tr_note(
        "TabNet Compact vs Medium kontrollü mimari karşılaştırmasını, 15 epoch eğitimini ve parametre sayısını sun; bunun kapsamlı HPO olmadığını belirt.",
        "T19-B_MEDIUM (n_d=16, n_a=16, n_steps=3, 15 epoch, 25,684 full-TRAIN / 25,664 fold params) CV'de Compact'ı geçti (0.2779 vs 0.2752).",
        "CPU bütçesinde sabit 15 epoch ve 2 kontrollü mimari ile şeffaf karşılaştırma yapıldı.",
        "Fold ve Full-TRAIN parametre sayıları neden 20 parametre farklı?",
        "Full-TRAIN nominal sözlükleri fold'lardan biraz daha geniş olduğu için embedding tablosu 20 parametre büyüktür (Erratum #4).",
        "TASK-19",
    )
    add_figure_slide(
        prs, "TabNet Training & Controlled Architecture Selection", "Section E — Model Engineering", "39 / 50", "TASK-19", "TABNET_CV",
        "Controlled 2-architecture check (NOT exhaustive HPO) selected T19-B_MEDIUM (n_d=16, n_a=16, n_steps=3, 15 epochs, 25,684 params).",
        _fig("reports/figures/tabnet/03_epoch_learning_curves.png"),
        "TabNet 15-epoch learning curves across temporal CV folds (TASK-19).",
        [
            "T19-A_COMPACT (8/8, 8,568 params): 3-fold CV Macro F1 = 0.2752 (254s).",
            "T19-B_MEDIUM (16/16, 25,664 fold / 25,684 full): CV Macro F1 = 0.2779 (298s).",
            "Fixed: Adam lr=0.02, batch=2048, virtual_batch=256, lambda_sparse=0.001.",
            "Best development TabNet: T19-04_SMOTENC (VAL Macro F1 = 0.3322).",
        ],
        n39,
    )
    _rec("39", "TabNet Training & Selection", "TASK-19", "TABNET_CV", "reports/figures/tabnet/03_epoch_learning_curves.png", "EXISTING_PNG", False, n39)

    n40 = _tr_note(
        "Sınıf ağırlıklandırma ve artırma stratejilerinin üç model ailesinde farklı etki yarattığını geliştirme metrikleriyle göster.",
        "Ağırlık formülü w_c = (N / (4*N_c))^gamma; TabNet'te SMOTENC/ROS büyük sıçrama yaparken LightGBM'de etki daha sınırlı.",
        "Rebalancing/augmentation zayıf veya kalibre edilmemiş azınlık temsiline daha çok yardımcı olur, güçlü GBDT'de kazanım daha dardır.",
        "Ağırlıklandırma ile sentetik veriyi birlikte denediniz mi?",
        "Evet, TASK-20'de 4 kombinasyon (ROS/SMOTENC + gamma=0.25) eğitildi.",
        "TASK-17–20",
    )
    add_figure_slide(
        prs, "Class Weighting & Augmentation Across Model Families", "Section E — Imbalance", "40 / 50", "TASK-17–20", "CV_&_VALIDATION",
        "Rebalancing effects depend strongly on model family: SMOTENC/ROS boosted TabNet markedly, while LightGBM gains were modest.",
        _fig("reports/figures/imbalance_policy/02_weighting_and_augmentation_combination_results.png"),
        "Comparison of weighting, ROS, SMOTENC, CTGAN, and weighted-augmentation strategies (TASK-20).",
        [
            "Weighting formula: w_c = (N / (4 * N_c))^gamma (normalized mean = 1).",
            "LightGBM CV winner: I20-L02_LGBM_ROS_W025 (CV=0.3800, VAL=0.3107).",
            "TabNet CV winner: I20-T02_TABNET_ROS_W025 (CV=0.3254, VAL=0.2864).",
            "Perceptron CV winner: P17-06_ROS (CV=0.2953, VAL=0.2419).",
        ],
        n40,
    )
    _rec("40", "Class Weighting & Augmentation", "TASK-20", "CV_&_VALIDATION", "reports/figures/imbalance_policy/02_weighting_and_augmentation_combination_results.png", "EXISTING_PNG", False, n40)

    n41 = _tr_note(
        "540 karar politikası aramasını ve Severity 1'deki precision/recall ödünleşimini gerçek TabNet SMOTENC sayılarıyla anlat.",
        "TabNet SMOTENC'te Sev1 TP 37->94 çıkarken FP 200->3,088'e fırladı ve Macro F1 0.3322->0.3026'ya düştü.",
        "Yalnızca recall artırmak yanlış alarm patlamasına yol açar; bu yüzden FPR<=0.01 koruma kuralıyla P_IDENTITY korundu.",
        "Neden hiçbir birincil modelde eşik çarpanı kullanmadınız?",
        "540 politikadan 15'i geçse de genel CV kazananlarında kabul edilebilir net iyileşme sağlamadı.",
        "TASK-20",
    )
    add_figure_slide(
        prs, "Decision Policy & Minority False-Positive Protection", "Section E — Imbalance", "41 / 50", "TASK-20", "OOF_POLICY_SEARCH",
        "Higher recall alone fails: raising TabNet SMOTENC Sev1 TP (37->94) exploded FP (200->3,088) and dropped Macro F1 (0.332->0.303).",
        _fig("reports/figures/imbalance_policy/03_severity1_precision_recall_tradeoff.png"),
        "Severity 1 precision-recall & false-positive trade-off across 540 OOF decision policies (TASK-20).",
        [
            "540 OOF policies (18 candidates x 30 multiplier grids) evaluated.",
            "Guardrails: per-fold Sev1 FPR <= 0.01, precision >= 2x prevalence, fold drop <= 0.02.",
            "Only 15/540 non-identity policies passed; all CV winners kept P_IDENTITY.",
            "10 final candidates locked in final_test_candidate_registry.json.",
        ],
        n41,
    )
    _rec("41", "Decision Policy & Minority Protection", "TASK-20", "OOF_POLICY_SEARCH", "reports/figures/imbalance_policy/03_severity1_precision_recall_tradeoff.png", "EXISTING_PNG", False, n41)

    # =========================================================================
    # SECTION F — FINAL RESULTS ON LOCKED TEST (SLIDES 42–46)
    # =========================================================================
    n42 = _tr_note(
        "Tek seferlik dondurulmuş TEST değerlendirme protokolünü ve 10 kilitli adayın 3 rol grubunu anlat.",
        "50,000 TEST kaydı (2022-01..2023-03); Sev {1:944, 2:45843, 3:1991, 4:1222}; 10 tahmin Parquet'i etiketlerden ÖNCE kilitlendi.",
        "TEST üzerinde sıfır ayarlama, sıfır yeniden eğitim ve sıfır registry değişikliği ile bilimsel bütünlük korundu.",
        "TEST verisine daha önce hiç dokunulmadı mı?",
        "TASK-01/02 ham özetleri tüm dönemi kapsadı; ancak ilk sınıflandırıcı çıkarımı yalnızca TASK-21'de yapıldı.",
        "TASK-21",
    )
    add_bullets_slide(
        prs, "Final Locked TEST Evaluation Protocol", "Section F — Final TEST Results", "42 / 50", "TASK-21", "FINAL_TEST_50K",
        "Single frozen evaluation protocol: 10 pre-registered candidates evaluated once on 50,000 unseen 2022–2023 TEST records.",
        [
            "Locked TEST Partition: 50,000 rows (2022-01-01 to 2023-03-31); Severity support = {1: 944, 2: 45,843, 3: 1,991, 4: 1,222}.",
            "3 Primary CV-Selected Candidates: PRIM_PERC (P17-06_ROS), PRIM_LGBM (I20-L02 ROS+w0.25), PRIM_TABN (I20-T02 ROS+w0.25).",
            "5 Controlled References: REF_DUMMY_MAJORITY, REF_P17_01, REF_L18_01, REF_T19_01, REF_L18_10_NO_WEATHER.",
            "2 Secondary Dev References: SEC_DEV_L18_08_ROS (LightGBM), SEC_DEV_T19_04_SMOTENC (TabNet).",
            "Integrity Lock: All 10 prediction Parquets SHA-256 locked BEFORE reading TEST Severity labels; zero post-TEST tuning.",
        ],
        n42,
    )
    _rec("42", "Final Locked TEST Protocol", "TASK-21", "FINAL_TEST_50K", "configs/final_test_evaluation_manifest.json", "NATIVE_SLIDE", False, n42)

    n43 = _tr_note(
        "Ana TEST sonuç tablosunu sun: Birincil CV kazananı LightGBM (0.2688), TabNet ortada (0.2565), Perceptron sonda (0.1764); en yüksek gözlenen LightGBM ROS (0.2789), en yüksek real-only No-Weather LightGBM (0.2732).",
        "Dummy %91.69 doğruluk alsa da Balanced Acc 0.2500 ve Macro F1 0.2392'dir.",
        "Birincil kazanan ile post-hoc en yüksek gözlenen aday ayrımı seçim yanlılığını önler.",
        "Neden Primary LightGBM (0.2688) Secondary LightGBM ROS'tan (0.2789) düşük çıktı?",
        "CV'de seçilen ek w0.25 ağırlıklandırması 2022–2023 zaman kayması altında ağırlıksız ROS'un hafifçe gerisinde kaldı. Tam 10 aday Appendix A11'de.",
        "TASK-21",
    )
    add_table_slide(
        prs, "Final Locked TEST: Comprehensive Model Comparison", "Section F — Final TEST Results", "43 / 50", "TASK-21", "FINAL_TEST_50K",
        "Primary Winner: LightGBM (0.2688) > TabNet (0.2565) > Perceptron (0.1764) | Best Observed: LightGBM ROS (0.2789).",
        ["Candidate (Role)", "Macro F1*", "Accuracy", "Bal. Acc", "Wtd F1", "Macro ROC-AUC", "Macro AP"],
        [
            ["PRIM LightGBM (ROS+w0.25)", "0.2688", "0.6517", "0.3712", "0.7304", "0.6189", "0.2766"],
            ["PRIM TabNet (ROS+w0.25)", "0.2565", "0.6571", "0.3209", "0.7356", "0.5871", "0.2643"],
            ["PRIM Perceptron (ROS)", "0.1764", "0.3992", "0.2702", "0.5226", "0.5035", "0.2472"],
            ["SEC LightGBM (ROS — Best Obs.)", "0.2789", "0.7045", "0.3562", "0.7662", "0.6208", "0.2774"],
            ["REF No-Weather LGBM (Best Real)", "0.2732", "0.6942", "0.3484", "0.7596", "0.6400", "0.2788"],
            ["SEC TabNet (SMOTENC)", "0.2720", "0.7414", "0.3123", "0.7901", "0.5726", "0.2640"],
            ["REF Majority Dummy (Baseline)", "0.2392", "0.9169", "0.2500", "0.8771", "0.5000", "0.2500"],
        ],
        n43,
        footnote="*Primary metric = Macro F1. Perceptron uses raw decision scores (log-loss N/A). Full 10-candidate table in Appendix A11.",
        font_pt=13.0,
    )
    _rec("43", "Comprehensive Model Comparison", "TASK-21", "FINAL_TEST_50K", "reports/tables/final_test_model_metrics.csv", "EDITABLE_TABLE", False, n43)

    n44 = _tr_note(
        "Zorunlu 5a grafiği: Çok-sınıflı OvR ROC eğrilerini sun — LightGBM Severity 3 (0.719) ve 4 (0.738) sınıflarında açık lider, TabNet ortada, Perceptron diyagonale yakın.",
        "Macro ROC-AUC: LightGBM 0.6189, TabNet 0.5871, Perceptron 0.5035; ancak Severity 1'de tüm modeller <0.50.",
        "OvR ROC sınıf bazlı sıralama becerisini eşikten bağımsız olarak ortaya koyar.",
        "Severity 1 ROC-AUC neden 0.50'nin altında?",
        "Perceptron eğrisi ham karar skorlarıyla hesaplanmıştır; Severity 1 çöküşü Slide 47'de incelenmiştir.",
        "TASK-21",
    )
    add_figure_slide(
        prs, "Mandatory Plot 5a: Combined Multiclass OvR ROC Curves", "Section F — Final TEST Results", "44 / 50", "TASK-21", "FINAL_TEST_50K",
        "[MANDATORY PLOT] Gradient boosting wins on Severity 3 (0.719) & 4 (0.738); TabNet sits in between; Severity 1 collapses (<0.50).",
        _fig("reports/figures/final_test/06_combined_multiclass_ovr_roc_curves.png"),
        "Mandatory Plot 5a — Combined multiclass OvR ROC curves on final locked TEST (n=50,000, TASK-21).",
        [],
        n44,
    )
    _rec("44", "Mandatory Plot 5a: Combined ROC Curves", "TASK-21", "FINAL_TEST_50K", "reports/figures/final_test/06_combined_multiclass_ovr_roc_curves.png", "MANDATORY_PNG", True, n44)

    n45 = _tr_note(
        "Zorunlu 5b grafiği: Precision-Recall eğrilerini sun; Average Precision ile trapezoidal PR-AUC ayrımını vurgula (Dummy 0.625 artefaktını konuşmacı notunda açıkla).",
        "Macro AP: LightGBM 0.2766, TabNet 0.2643, Perceptron 0.2472; Severity 4 AP: LightGBM 0.079 (prevalans 0.024'ün 3.2x'i).",
        "Aşırı dengesiz sınıflarda PR eğrisi ROC'un gizlediği yanlış pozitif baskısını doğrudan gösterir.",
        "Dummy'nin trapezoidal PR-AUC'si neden 0.625 çıktı?",
        "Sabit skorlarda precision_recall_curve (0,1)-(1,prevalans) doğrusal yamuğu (1+prev)/2 -> makro 0.625 üretir; bu sıralama becerisi değildir (Erratum #8).",
        "TASK-21, TASK-22",
    )
    add_figure_slide(
        prs, "Mandatory Plot 5b: Combined Precision-Recall Curves", "Section F — Final TEST Results", "45 / 50", "TASK-21", "FINAL_TEST_50K",
        "[MANDATORY PLOT] PR curves expose minority precision pressure; AP and trapezoidal PR-AUC are reported separately.",
        _fig("reports/figures/final_test/07_combined_precision_recall_curves.png"),
        "Mandatory Plot 5b — Combined multiclass Precision-Recall curves on final locked TEST (TASK-21).",
        [],
        n45,
    )
    _rec("45", "Mandatory Plot 5b: Combined PR Curves", "TASK-21", "FINAL_TEST_50K", "reports/figures/final_test/07_combined_precision_recall_curves.png", "MANDATORY_PNG", True, n45)

    n46 = _tr_note(
        "Zorunlu 6. grafik: Üç birincil modelin ortak renk ölçekli satır-normalize karmaşıklık matrisini sun.",
        "Severity 1'in %83–90'ı Severity 2'ye çöküyor; LightGBM Severity 3'te %52 ve Severity 4'te %28 recall yakalarken Perceptron yaygın yanlış alarmlar üretiyor.",
        "Satır-bazlı normalizasyon dengesiz sınıflarda her sınıfın recall ve hata dağılımını adil gösterir.",
        "En büyük hata çiftleri hangileri?",
        "Primary LightGBM top-3 hata çifti: 2->3 (11,125), 2->4 (3,203), 1->2 (850).",
        "TASK-21, TASK-22",
    )
    add_figure_slide(
        prs, "Mandatory Plot 6: 3-Model Normalized Confusion Matrix Grid", "Section F — Final TEST Results", "46 / 50", "TASK-21", "FINAL_TEST_50K",
        "[MANDATORY PLOT] Shared-scale normalized confusion matrices: Severity 1 collapses into 2 (83–90%); LightGBM best balances Sev 3 & 4.",
        _fig("reports/figures/final_test/08_three_model_normalized_confusion_matrix_grid.png"),
        "Mandatory Plot 6 — Three-model row-normalized confusion matrix grid on final locked TEST (TASK-21).",
        [],
        n46,
    )
    _rec("46", "Mandatory Plot 6: 3-Model Confusion Matrix Grid", "TASK-21", "FINAL_TEST_50K", "reports/figures/final_test/08_three_model_normalized_confusion_matrix_grid.png", "MANDATORY_PNG", True, n46)

    # =========================================================================
    # SECTION G — ERROR ANALYSIS, EXPLAINABILITY & CONCLUSION (SLIDES 47–50)
    # =========================================================================
    n47 = _tr_note(
        "Hata analizi ve zamansal dağılım kayması bulgularını sun; gözlemlenen olgular ile makul açıklamaları kesinlikle ayır.",
        "TRAIN->TEST TVD=0.2537; Source1 %27.46->%88.12; Sev1 ROC-AUC VAL->TEST: LGBM 0.708->0.433, TabNet 0.769->0.495; 9,162 ortak hata (%18.3).",
        "Severity 1 başarısızlığının yalnızca eşik değil, ağır kayma altındaki sıralama çöküşü olduğunu kanıtlar.",
        "Source değişimi kesinlikle etiket politikasının değiştiğini kanıtlar mı?",
        "Hayır: Source kayması OBSERVED/PLAUSIBLE_EXPLANATION'dır; dış sağlayıcı etiketleme politikası doğrulanmadığından nedensellik NOT_ESTABLISHED.",
        "TASK-22",
    )
    add_figure_slide(
        prs, "Error Analysis & Temporal Distribution Shift", "Section G — Error & Drift", "47 / 50", "TASK-22", "TRAIN_VAL_TEST_DRIFT",
        "Severe temporal & Source shift (TVD=0.2537, Source1 27.5%->88.1%) drove Sev1 ranking collapse (LGBM AUC 0.708->0.433).",
        _fig("reports/figures/error_analysis/02_temporal_class_distribution_shift.png"),
        "Split-level and monthly TEST Severity distribution shift (2016–2023; 2023-01..03 absent Sev1 & Sev3, TASK-22).",
        [
            "OBSERVED: TRAIN->TEST label TVD = 0.2537; Sev2 67.8% -> 91.7%.",
            "OBSERVED: Source1 share jumped 27.46% -> 88.12% (metadata only).",
            "OBSERVED: Sev1 ROC-AUC fell VAL->TEST: LGBM 0.708->0.433, TabNet 0.769->0.495.",
            "OBSERVED: 9,162 TEST rows (18.3%) missed by ALL 3 primary models.",
            "PLAUSIBLE (not proven causal): Non-stationary API feed reporting.",
        ],
        n47,
    )
    _rec("47", "Error Analysis & Temporal Shift", "TASK-22", "TRAIN_VAL_TEST_DRIFT", "reports/figures/error_analysis/02_temporal_class_distribution_shift.png", "EXISTING_PNG", False, n47)

    n48 = _tr_note(
        "Zorunlu 4. grafik: GBDT Özellik Önemi vs. TabNet Adım-Bazlı Dikkat Maskelerini sun; açıklanabilirliğin VALIDATION üzerinde yapıldığını ve nedensellik olmadığını vurgula.",
        "LightGBM Coğrafya gain=%46.45 (Lng %16.43 + Lat %15.25 + State %13.39 + TZ %1.38); TabNet seyreklik %91.7 / %92.5 / %89.5 (2.6–3.7 aktif özellik); TreeSHAP max_dev <= 3.20e-14.",
        "İki model de coğrafyaya dayanır ama LightGBM önemini yayarken TabNet her adımda çok az özellik seçer.",
        "Neden SHAP ve maskeleri TEST yerine VALIDATION'da hesapladınız?",
        "TEST üzerinde sıfır yeni çıkarım kuralını korumak için; özellik önemi nedensellik değildir.",
        "TASK-23",
    )
    add_figure_slide(
        prs, "Mandatory Plot 4: GBDT Importance vs. TabNet Masking", "Section G — Explainability", "48 / 50", "TASK-23", "VALIDATION_ONLY",
        "[MANDATORY PLOT] Both models rely on geography, but LightGBM spreads gain (46.45% Geo) while TabNet selects only ~3 sparse features/step.",
        _fig("reports/figures/explainability/06_gbdt_feature_importance_vs_tabnet_masking.png"),
        "Mandatory Plot 4 — GBDT Feature Importance vs. TabNet Sequential Attention Masks (VALIDATION only, zero TEST inference, TASK-23).",
        [
            "LightGBM Geo gain = 46.45% (Lng 16.43%, Lat 15.25%, State 13.39%, TZ 1.38%).",
            "TabNet sparsity: S0 91.7% (2.9), S1 92.5% (2.6), S2 89.5% (3.7 active).",
            "Bundle Perm Drop: Geo LGBM +0.0610 vs Weather +0.0027.",
            "Native TreeSHAP additivity verified (max_dev <= 3.20e-14); non-causal.",
        ],
        n48,
    )
    _rec("48", "Mandatory Plot 4: GBDT vs TabNet Masking", "TASK-23", "VALIDATION_ONLY", "reports/figures/explainability/06_gbdt_feature_importance_vs_tabnet_masking.png", "MANDATORY_PNG", True, n48)

    n49 = _tr_note(
        "İş sonuçlarını, potansiyel araştırma kullanım alanlarını ve neden operasyonel dağıtıma hazır olmadığını açıkça sun.",
        "Macro F1 0.2688–0.2789, Sev1 recall <0.02, kalibre edilmemiş skorlar -> NOT_READY_FOR_OPERATIONAL_DEPLOYMENT.",
        "Bilimsel dürüstlük ve sorumlu yapay zeka ilkeleri gereği mevcut performansla canlı sevk/yönetim önerilmez.",
        "Bu modeller gerçek bir trafik merkezinde kullanılabilir mi?",
        "Yalnızca geriye dönük ulaşım analitiği ve karar destek fizibilite araştırmaları için uygundur.",
        "TASK-22, TASK-24",
    )
    add_two_column_slide(
        prs, "Business Implications & Scientific Limitations", "Section G — Business & Limits", "49 / 50", "TASK-22, TASK-24", "DEPLOYMENT_ASSESSMENT",
        "Suitable for retrospective transportation research ONLY — explicitly NOT_READY_FOR_OPERATIONAL_DEPLOYMENT.",
        "Appropriate Research Applications",
        [
            "Retrospective traffic-impact analytics & congestion pattern studies.",
            "Incident prioritization research & methodological benchmarking.",
            "Decision-support feasibility studies under temporal shift.",
            "NOT for accident occurrence, injury/fatality, or emergency dispatch.",
        ],
        "Major Scientific & Operational Limitations",
        [
            "Extreme imbalance & Sev1 ranking collapse (AUC < 0.50 on 2022–2023 TEST).",
            "Severe TRAIN->TEST label/Source drift (TVD=0.2537, Source1 88.1%).",
            "Uncalibrated probabilities & unverified real-time weather availability.",
            "Conditional 5% academic missingness (29-base vs 35-engineered schema).",
        ],
        n49,
        left_color=TEAL,
        right_color=ORANGE,
    )
    _rec("49", "Business Implications & Limitations", "TASK-22, TASK-24", "DEPLOYMENT_ASSESSMENT", "NATIVE_TWO_COL", "NATIVE_SLIDE", False, n49)

    n50 = _tr_note(
        "Tüm 25 görevin temel bilimsel bulgularını net biçimde özetle, gelecek çalışma yönlerini paylaş ve Soru-Cevap / Canlı Kod Savunmasına geçiş yap.",
        "Primary: LightGBM 0.2688 > TabNet 0.2565 > Perc 0.1764 | Best Obs: LGBM ROS 0.2789 | Best Real: No-Weather 0.2732.",
        "Sızıntısız, tekrarlanabilir ve doğrulanmış tam akademik proje teslimi.",
        "Soru & Cevap ve Öğrenci 2–3 canlı kod savunmasına geçebiliriz.",
        "Gelecek öneriler mevcut kilitli TEST seti üzerinde uygulanmamıştır.",
        "TASK-21–25",
    )
    add_bullets_slide(
        prs, "Conclusion, Future Work & Questions", "Section G — Conclusion", "50 / 50", "TASK-21–25", "FINAL_SYNTHESIS",
        "Gradient boosting (LightGBM) led on locked TEST; temporal shift and geography dominate real-world accident severity modeling.",
        [
            "Model Ranking (Locked TEST): Primary LightGBM (0.2688) > TabNet (0.2565) > Perceptron (0.1764); Best Observed = LightGBM ROS (0.2789); Best Real-Only = No-Weather LightGBM (0.2732).",
            "Imputation & Synthetic Data: Advanced MICE improved weather reconstruction without consistent classification gain; SMOTENC beat CTGAN in fidelity and boosted TabNet (+0.0216), while ROS led LightGBM.",
            "Explainability & Drift: Geography drove 46.45% of LightGBM gain and the largest permutation drop (+0.0610), while severe Source/temporal shift collapsed Severity 1 ranking.",
            "Future Work: Source-aware domain adaptation, dedicated chronological probability calibration, richer roadway/traffic-volume features, and rolling temporal retraining.",
        ],
        n50,
        callout="Thank You!  —  Questions & Answers  |  Ready for Live Code Defense (Students 2 & 3)  |  Appendix Slides A01–A16 Available",
    )
    _rec("50", "Conclusion and Future Work", "TASK-21–25", "FINAL_SYNTHESIS", "NATIVE_BULLETS", "NATIVE_SLIDE", False, n50)

    # =========================================================================
    # APPENDIX SLIDES (A01–A16 — SEPARATELY NUMBERED BACKUP DECK)
    # =========================================================================
    def _app_note(topic: str, src: str) -> str:
        return _tr_note(
            f"Yedek ek slayt ({topic}): Jüri veya hoca ayrıntı sorarsa bu slaydı aç.",
            "Doğrulanmış kilitli tablo/grafik değerleri birebir aktarılmıştır.",
            "Ana 50 slaydı boğmadan eksiksiz akademik kanıt sunmak için ayrılmıştır.",
            f"{topic} hakkında detaylı sayısal kanıt gösterebilir misiniz?",
            "Ana sunum süresine dahil değildir; soru-cevap yedek slaytıdır.",
            src,
        )

    # A01–A03: Full 46-Column Attribute Dictionary (split into 3 readable slides: 16 + 15 + 15)
    chunks = [(0, 16, "A01 / A16", "1–16"), (16, 31, "A02 / A16", "17–31"), (31, 46, "A03 / A16", "32–46")]
    for lo, hi, lbl, rng_s in chunks:
        sub_a = attr_df.iloc[lo:hi]
        a_rows = [[str(r["attribute_name"]), str(r["logical_data_type"]), f"{float(r['missing_percentage']):.2f}%", str(r["model_role"])[:22], str(r["description_en"])[:44]] for _, r in sub_a.iterrows()]
        nt = _app_note(f"46-Column Attribute Dictionary ({rng_s})", "TASK-02, TASK-04")
        add_table_slide(prs, f"Appendix: Full Attribute Dictionary ({rng_s} of 46)", "Appendix — Schema", lbl, "TASK-02, TASK-04", "RAW_46_SCHEMA",
                        f"Complete verified raw dataset schema attributes {rng_s} of 46 (from attribute_dictionary.csv).",
                        ["Attribute", "Type", "Raw Miss%", "Role", "Description"], a_rows, nt, font_pt=10.5)
        _rec(lbl.split()[0], f"Appendix Attribute Dictionary ({rng_s})", "TASK-02", "RAW_46_SCHEMA", "reports/tables/attribute_dictionary.csv", "APPENDIX_TABLE", False, nt)

    # A04: Full Numerical Descriptive Statistics & Missingness Summary
    nt_a04 = _app_note("Full Numerical & Missingness Summary", "TASK-06, TASK-08")
    add_figure_slide(prs, "Appendix: Feature-Level Missingness Percentages", "Appendix — Missingness", "A04 / A16", "TASK-08", "TRAIN_VAL_MISSINGNESS",
                     "Complete feature-level missingness rates before and after timestamp-guarded weather masking.",
                     _fig("reports/figures/missingness/feature_level_missingness_percentages.png"),
                     "Feature-level natural vs. timestamp-guarded missingness percentages (TASK-08).", [], nt_a04)
    _rec("A04", "Appendix Feature Missingness", "TASK-08", "TRAIN_VAL_MISSINGNESS", "reports/figures/missingness/feature_level_missingness_percentages.png", "APPENDIX_PNG", False, nt_a04)

    # A05: Imputation Reconstruction & Runtime Comparison
    nt_a05 = _app_note("Imputation Runtime & Distribution Check", "TASK-10")
    add_figure_slide(prs, "Appendix: Imputation Runtime & Observed vs. Imputed", "Appendix — MVI", "A05 / A16", "TASK-10", "MVI_BENCHMARK",
                     "A1 (IterativeImputer BayesianRidge) incurs substantially higher runtime than B0 (Median/Mode) without classification gain.",
                     _fig("reports/figures/imputation/observed_vs_imputed_distributions.png"),
                     "Observed vs. B0/A1 imputed numerical distributions (TASK-10).", [], nt_a05)
    _rec("A05", "Appendix Imputation Distributions", "TASK-10", "MVI_BENCHMARK", "reports/figures/imputation/observed_vs_imputed_distributions.png", "APPENDIX_PNG", False, nt_a05)

    # A06: CTGAN Training Loss Curves
    nt_a06 = _app_note("CTGAN 50-Epoch Generator/Discriminator Loss Curves", "TASK-14")
    add_figure_slide(prs, "Appendix: CTGAN Generator & Discriminator Loss Curves", "Appendix — Synthetic", "A06 / A16", "TASK-14", "CTGAN_TRAINING",
                     "50-epoch CPU training loss trajectories across Full-TRAIN and 3 expanding temporal folds.",
                     _fig("reports/figures/ctgan/ctgan_loss_by_epoch.png"),
                     "CTGAN generator and discriminator loss by epoch (TASK-14).", [], nt_a06)
    _rec("A06", "Appendix CTGAN Loss Curves", "TASK-14", "CTGAN_TRAINING", "reports/figures/ctgan/ctgan_loss_by_epoch.png", "APPENDIX_PNG", False, nt_a06)

    # A07: Synthetic Fidelity vs. Utility Comparison
    nt_a07 = _app_note("Fidelity vs. Classification Utility Trade-off", "TASK-16")
    add_figure_slide(prs, "Appendix: Fidelity vs. Classification Utility", "Appendix — Synthetic", "A07 / A16", "TASK-16", "VALIDATION_UTILITY",
                     "Direct visual contrast between statistical fidelity (KS/TVD) and downstream fixed-LightGBM Macro F1 utility.",
                     _fig("reports/figures/synthetic_utility/10_fidelity_vs_classification_utility_comparison.png"),
                     "Fidelity vs. classification utility comparison (TASK-16).", [], nt_a07)
    _rec("A07", "Appendix Fidelity vs Utility", "TASK-16", "VALIDATION_UTILITY", "reports/figures/synthetic_utility/10_fidelity_vs_classification_utility_comparison.png", "APPENDIX_PNG", False, nt_a07)

    # A08: Exact Model Hyperparameter Table (All 3 Families)
    nt_a08 = _app_note("Exact Frozen Hyperparameters", "TASK-17–19")
    add_table_slide(prs, "Appendix: Exact Frozen Hyperparameters (3 Families)", "Appendix — Models", "A08 / A16", "TASK-17–19", "FROZEN_MODELS",
                    "Exact locked hyperparameters verified by SHA-256 prior to TASK-21 final TEST evaluation.",
                    ["Model Family", "Key Frozen Hyperparameters", "Epochs / Trees", "Weighting / Policy"],
                    [
                        ["Perceptron (OvR)", "ROBUST_FALLBACK, eta0=0.01, penalty='l2', alpha=1e-4, seed=42", "20 epochs", "P_IDENTITY (Raw scores)"],
                        ["LightGBM (Trial #15)", f"lr={t15['learning_rate']:.4f}, depth={int(t15['max_depth'])}, leaves={int(t15['num_leaves'])}, min_child={int(t15['min_child_samples'])}, sub={t15['subsample']}, col={t15['colsample_bytree']}", "400 iter (1,600 trees)", "sample_weight (w0.25), P_IDENTITY"],
                        ["TabNet (T19-B_MEDIUM)", "n_d=16, n_a=16, n_steps=3, gamma=1.3, lambda_sparse=1e-3, cat_emb_dim=2, sparsemax, Adam lr=0.02", "15 epochs (25,684 params)", "weights=0 + CrossEntropyLoss(w0.25)"],
                    ], nt_a08, font_pt=12.5)
    _rec("A08", "Appendix Frozen Hyperparameters", "TASK-17–19", "FROZEN_MODELS", "configs/final_test_candidate_registry.json", "APPENDIX_TABLE", False, nt_a08)

    # A09: Resource Usage Audit
    nt_a09 = _app_note("Verified Resource & Runtime Audit", "TASK-21–24")
    r_rows = [[str(r["task"]), str(r["measured_wall_seconds"]), str(r["peak_ram_mib"]), str(r["scope"])[:48]] for _, r in res_df.head(10).iterrows()]
    add_table_slide(prs, "Appendix: Verified Runtime & Peak RAM Ledger", "Appendix — Resources", "A09 / A16", "TASK-13–24", "RESOURCE_AUDIT",
                    "Measured single-run wall times and OS peak RAM (overlapping/aborted runs are never artificially summed).",
                    ["Task", "Wall Time (s)", "Peak RAM (MiB)", "Measured Scope"], r_rows, nt_a09,
                    footnote="TASK-22 Peak RAM corrected to NOT_MEASURED (Erratum #10); TASK-23 valid Peak RAM = 769.34 MiB.", font_pt=12.0)
    _rec("A09", "Appendix Resource Audit", "TASK-24", "RESOURCE_AUDIT", "reports/final/FINAL_RESOURCE_USAGE.csv", "APPENDIX_TABLE", False, nt_a09)

    # A10: All 10 Locked TEST Candidates Bar Chart
    nt_a10 = _app_note("All 10 Registered Candidates Macro F1", "TASK-21")
    add_figure_slide(prs, "Appendix: All 10 Registered Candidates on Locked TEST", "Appendix — Final TEST", "A10 / A16", "TASK-21", "FINAL_TEST_50K",
                     "Visual ranking of all 10 locked candidates distinguishing Primary CV-selected, Controlled Reference, and Secondary Dev roles.",
                     _fig("reports/figures/final_test/04_all_registered_candidates_macro_f1.png"),
                     "All 10 locked registered candidates Macro F1 on final TEST (TASK-21).", [], nt_a10)
    _rec("A10", "Appendix All 10 Candidates Chart", "TASK-21", "FINAL_TEST_50K", "reports/figures/final_test/04_all_registered_candidates_macro_f1.png", "APPENDIX_PNG", False, nt_a10)

    # A11: Complete 10-Candidate Final TEST Table
    nt_a11 = _app_note("Complete 10-Candidate TEST Metrics Table", "TASK-21")
    t10_rows = [[str(r["candidate_id"]), str(r["model_family"]), f"{r['macro_f1']:.4f}", f"{r['accuracy']:.4f}", f"{r['balanced_accuracy']:.4f}", f"{r['macro_ovr_roc_auc']:.4f}", f"{r['macro_average_precision']:.4f}", f"{r['macro_trapezoidal_pr_auc']:.4f}"] for _, r in t21_df.iterrows()]
    add_table_slide(prs, "Appendix: All 10 Locked TEST Candidates (Full Metrics)", "Appendix — Final TEST", "A11 / A16", "TASK-21", "FINAL_TEST_50K",
                    "Complete authoritative metrics for all 10 candidates; Dummy trapezoidal PR-AUC=0.6250 is a constant-score endpoint artifact.",
                    ["Candidate ID", "Family", "Macro F1", "Acc", "BalAcc", "ROC-AUC", "Macro AP", "Trap PR"], t10_rows, nt_a11, font_pt=11.0)
    _rec("A11", "Appendix All 10 Candidates Table", "TASK-21", "FINAL_TEST_50K", "reports/tables/final_test_model_metrics.csv", "APPENDIX_TABLE", False, nt_a11)

    # A12: Paired Row & Calendar-Week Block Bootstrap Intervals
    nt_a12 = _app_note("Paired Bootstrap 95% Uncertainty Intervals", "TASK-21")
    add_figure_slide(prs, "Appendix: Paired Row & Calendar-Week Block Bootstraps", "Appendix — Final TEST", "A12 / A16", "TASK-21", "FINAL_TEST_50K",
                     "1,000-replicate paired intervals confirm LightGBM > TabNet > Perceptron strictly > 0 under both row and weekly block resampling.",
                     _fig("reports/figures/final_test/12_paired_macro_f1_difference_intervals.png"),
                     "Paired Macro F1 difference 95% intervals (row-stratified & calendar-week block bootstraps, TASK-21).", [], nt_a12)
    _rec("A12", "Appendix Paired Bootstrap Intervals", "TASK-21", "FINAL_TEST_50K", "reports/figures/final_test/12_paired_macro_f1_difference_intervals.png", "APPENDIX_PNG", False, nt_a12)

    # A13: Severity 1 Score Distribution Shift (VAL -> TEST) & Source Shift
    nt_a13 = _app_note("Severity 1 Probability Shift & Ranking Collapse", "TASK-22")
    add_figure_slide(prs, "Appendix: Severity 1 Probability Shift (VAL -> TEST)", "Appendix — Error Analysis", "A13 / A16", "TASK-22", "VAL_VS_TEST",
                     "Log-density score shift confirms ranking degradation (LGBM AUC 0.708->0.433, TabNet 0.769->0.495) rather than mere threshold misplacement.",
                     _fig("reports/figures/error_analysis/11_severity1_score_distribution_shift.png"),
                     "Severity 1 probability distribution shift from VALIDATION to final TEST (TASK-22).", [], nt_a13)
    _rec("A13", "Appendix Sev1 Score Shift", "TASK-22", "VAL_VS_TEST", "reports/figures/error_analysis/11_severity1_score_distribution_shift.png", "APPENDIX_PNG", False, nt_a13)

    # A14: Common Bundle Permutation & Native TreeSHAP
    nt_a14 = _app_note("Native LightGBM Class-Specific TreeSHAP Summary", "TASK-23")
    add_figure_slide(prs, "Appendix: Class-Specific LightGBM TreeSHAP Summary", "Appendix — Explainability", "A14 / A16", "TASK-23", "VALIDATION_512",
                     "Signed-first grouped TreeSHAP (exact raw-margin additivity <= 3.20e-14): Month & Start_Lat dominate Sev1; State & Hour dominate Sev4.",
                     _fig("reports/figures/explainability/09_class_specific_shap_summary.png"),
                     "Primary LightGBM class-specific TreeSHAP summary on VALIDATION uniform n=512 (TASK-23).", [], nt_a14)
    _rec("A14", "Appendix LightGBM TreeSHAP", "TASK-23", "VALIDATION_512", "reports/figures/explainability/09_class_specific_shap_summary.png", "APPENDIX_PNG", False, nt_a14)

    # A15: Academic Compliance Matrix Summary
    nt_a15 = _app_note("18-Requirement Academic Compliance Audit", "TASK-24")
    c_rows = [[str(r["requirement_id"]), str(r["category"]), str(r["compliance_status"]), str(r["source_task"]), str(r["limitation"])[:46]] for _, r in comp_df.head(12).iterrows()]
    add_table_slide(prs, "Appendix: Academic Compliance Audit (15 PASS / 1 COND / 2 PEND)", "Appendix — Compliance", "A15 / A16", "TASK-24", "AUDIT",
                    "15/18 PASS, 1 CONDITIONAL (REQ-04 5% 29-vs-35 denominator), 2 PENDING_ORAL_DEFENSE (REQ-17/18); 0 FAIL.",
                    ["Req ID", "Category", "Status", "Task", "Key Limitation / Note"], c_rows, nt_a15,
                    footnote="Full 18-row matrix in reports/final/ACADEMIC_COMPLIANCE_MATRIX.csv; instructor rubric scores are never self-assigned.", font_pt=11.0)
    _rec("A15", "Appendix Compliance Matrix", "TASK-24", "AUDIT", "reports/final/ACADEMIC_COMPLIANCE_MATRIX.csv", "APPENDIX_TABLE", False, nt_a15)

    # A16: Verified References & Cross-Task Errata Summary
    nt_a16 = _app_note("Verified References & Errata Ledger", "TASK-24")
    add_two_column_slide(
        prs, "Appendix: Verified References & Errata Summary", "Appendix — Governance", "A16 / A16", "TASK-24", "GOVERNANCE",
        "All bibliographic references verified and all 12 cross-task reporting errata reconciled transparently without editing old logs.",
        "Verified Core References",
        [
            "Moosavi et al. (2019). A Countrywide Traffic Accident Dataset. arXiv:1906.05409.",
            "Chawla et al. (2002). SMOTE. JAIR 16, 321–357.",
            "Xu et al. (2019). CTGAN. NeurIPS 2019.",
            "Ke et al. (2017). LightGBM. NeurIPS 2017 | Akiba et al. (2019). Optuna. KDD.",
            "Arik & Pfister (2021). TabNet. AAAI 2021 | Lundberg & Lee (2017). SHAP. NeurIPS.",
        ],
        "Key Verified Errata (VERIFIED_ERRATA.md)",
        [
            "TASK-21: Dummy trapezoidal PR-AUC=0.625 is a constant-score endpoint artifact (AP=0.25).",
            "TASK-21: REF_P17_01 Sev1 recall = 12/944 (0.0127 > 0.01); No-Weather LGBM = best real-only.",
            "TASK-22: Peak RAM 0.0 MiB corrected to NOT_MEASURED; locked table count = 14 CSVs.",
            "TASK-23: Geography gain 46.45% = Start_Lng(16.43) + Start_Lat(15.25) + State(13.39) + TZ(1.38).",
        ],
        nt_a16,
    )
    _rec("A16", "Appendix References & Errata", "TASK-24", "GOVERNANCE", "reports/final/VERIFIED_ERRATA.md", "APPENDIX_SLIDE", False, nt_a16)

    return prs, assets, notes_log
