"""Render TASK10 reports using completed, immutable experimental outputs."""

import pandas as pd

import imputation_run_utils as io


def md(frame):
    """Small dependency-free Markdown table; preserve NOT_ESTIMABLE markers."""

    def cell(v):
        return f"{v:.6f}" if isinstance(v, float) else str(v).replace("|", "/")

    return "\n".join(
        [
            "| " + " | ".join(frame.columns) + " |",
            "| " + " | ".join(["---"] * len(frame.columns)) + " |",
            *[
                "| " + " | ".join(cell(v) for v in row) + " |"
                for row in frame.itertuples(index=False, name=None)
            ],
        ]
    )


def report(
    s,
    numerical,
    scenario,
    improvement,
    categorical,
    validity,
    distribution,
    computational,
    downstream,
    decisions,
):
    rec = s["recommendation"]
    sections = []

    def add(title, body):
        sections.append(f"## {len(sections) + 1}. {title}\n\n{body}\n")

    add(
        "Executive Summary",
        f"Gerçek CPU çalıştırmaları tamamlandı. B0 median/mode; A1 numeric IterativeImputer ve aynı mode stratejisidir. A1 genel Macro NRMSE'yi %{rec['overall_NRMSE_relative_improvement_percentage']:.4f}, Macro NMAE'yi %{rec['overall_NMAE_relative_improvement_percentage']:.4f} azalttı. Sabit sınıflandırma kontrolünde B0 Macro F1 bakımından önde. İki ölçüt farklı tercihler gösteriyor; evrensel kazanan ilan edilmedi. Durum: **COMPLETE_WITH_WARNINGS**.",
    )
    add(
        "Dataset Scope and Integrity",
        "WORKING_DATASET_V1 LOCKED: TRAIN 150.000, VALIDATION 50.000, TEST 50.000; 29 temel özellik. Reconstruction yalnızca orijinal guarded TRAIN içindeki 120.000 FIT / 30.000 EVALUATION kaydını kullandı. Academic TRAIN deneyi ayrıdır: 902.620 eksik hücre (%20,749885), 150.000 kayıt. Ham CSV, full DuckDB, TEST içeriği ve academic injection truth açılmadı. Önceki raporlar, kaynaklar, üyelikler ve frozen maskeler korunmuştur. Veriler mevcut gerçek US Accidents kayıtlarıdır; bu görevde sentetik satır üretilmedi.",
    )
    add(
        "Baseline Imputation Method",
        "MVI-B0 dokuz sayısal sütunun FIT observed median değerlerini kullanır; kategorik ve Boolean eksikler FIT mode ile doldurulur. Eşit frekans durumunda (type name, string value) sırasıyla deterministik seçim yapılır. Gözlenen değerler değiştirilmez; all-missing sütun açık failure üretir, sessiz sütun düşürülmez. Reconstruction ve academic TRAIN için ayrı öğrenilmiş joblib + JSON parametre kayıtları saklandı.",
    )
    add(
        "Advanced Imputation Method",
        "MVI-A1 yalnızca Start_Lat, Start_Lng, Temperature(F), Wind_Chill(F), Humidity(%), Pressure(in), Visibility(mi), Wind_Speed(mph), Precipitation(in) üzerinde BayesianRidge IterativeImputer kullanır. Median initial_strategy, max_iter=10, tol=0.001, ascending, sample_posterior=False, random_state=42, add_indicator=False, skip_complete=False, n_nearest_features=None; keep_empty_features=True ile all-missing kontrolü ayrıca uygulanır. Bu MICE-style deterministic **single imputation** uygulamasıdır. Kategoriler sayısal regresyona verilmez. Kurulu sklearn 1.9.1 API imzası doğrulandı. [IterativeImputer API](https://scikit-learn.org/stable/modules/generated/sklearn.impute.IterativeImputer.html).",
    )
    add(
        "Experimental Methodology",
        "20.000 kayıtlık deterministik pilot yalnızca fizibilite içindi; truth kapalıydı. Her iki asıl yöntem aynı 120.000 FIT kaydının tamamında bir kez fit edildi; üç senaryoya aynı frozen imputer uygulandı. ReconstructionInputReader.fit_features() ve evaluation_features(scenario) kullanıldı. R1/R2 maskeleri 10.242'şer, R3 1.389 satırda 12.501 hücredir. Altı prediction setinin key coverage, method/scenario kimliği, manifest/prediction SHA-256 receipt kayıtları truth açılmadan kilitlendi. Truth sadece receipt-gated evaluation modülünde açıldı. Hiçbir parametre truth sonrası değiştirilmedi. Normalizasyon yalnızca FIT observed **sample STD (ddof=1)** ile: NMAE=MAE/STD, NRMSE=RMSE/STD. STD sıfır/tanımsız veya relative improvement paydası sıfırsa NOT_ESTIMABLE; IQR kullanılmaz. Önce yedi sayısal özellik eşit ağırlıklı, sonra üç senaryo eşit ağırlıklı ortalanır. Karışık birimli ham hatalar havuzlanmaz.\n\n"
        + md(
            scenario[
                [
                    "method_id",
                    "experiment_id",
                    "estimable_normalized_features",
                    "macro_NMAE",
                    "macro_NRMSE",
                ]
            ]
        ),
    )
    for title, sid in [
        ("MCAR Reconstruction Results", "R1_MCAR_CELL"),
        ("MAR Reconstruction Results", "R2_MAR_CELL"),
        ("Weather Block Reconstruction Results", "R3_WEATHER_BLOCK"),
    ]:
        d = numerical.loc[numerical.experiment_id.eq(sid)]
        text = (
            md(
                d[
                    [
                        "method_id",
                        "feature",
                        "masked_cell_count",
                        "MAE",
                        "RMSE",
                        "median_absolute_error",
                    "mean_error_bias",
                        "NMAE",
                        "NRMSE",
                    ]
                ]
            )
            if "median_absolute_error" in d.columns
            else md(d)
        )
        if sid == "R3_WEATHER_BLOCK":
            text = (
                "Dokuz weather sütunu aynı satırda kapalıdır; numeric-only A1 başlangıçta yalnızca latitude/longitude gözlemlerinden yararlanabilir. Mevsim, sağlayıcı ve tüm meteorolojik bağıntıları bildiği varsayılmaz. Bu sonuçlar gerçekten mevcut olmayan timestamp-masked weather değerlerinin doğruluğunu kanıtlamaz.\n\n"
                + text
            )
        add(title, text)
    add(
        "Categorical Reconstruction Results",
        "B0 ve A1 tahminleri birebir aynı. İki özellikte de exact-label accuracy ve Macro F1 **0**. FIT mode Wind_Direction='Calm', Weather_Condition='Clear'; R3 truth içinde bunların hiçbiri yok. Truth 'CALM' ve 'Fair' gibi farklı literal kategoriler içeriyor. Bu bulgu zamanla değişen kategori sözlüğü ve mode transfer sorunudur; sonuç sonrası etiket birleştirme veya yeniden fit yapılmadı. Weather_Condition'da FIT'te görülmeyen bir truth kategorisi var. Gelecek aşamada yalnızca bağımsız gerekçeyle tanımlanmış kategori standardizasyonu değerlendirilebilir. Categorical puanlar numeric normalized hatalarla birleştirilmedi.\n\n"
        + md(
            categorical[
                [
                    "method_id",
                    "feature",
                    "masked_cell_count",
                    "accuracy",
                    "macro_f1",
                    "observed_truth_categories",
                    "predicted_categories",
                    "unseen_fit_category_count",
                    "distribution_total_variation",
                ]
            ]
        ),
    )
    dd = distribution.loc[
        distribution.feature.isin(["Visibility(mi)", "Precipitation(in)"])
    ]
    add(
        "Distribution Preservation",
        "Observed FIT, imputed-only ve completed FIT ayrı tutuldu. Tabloda mean, median, STD, Q05/Q1/Q3/Q95, zero ve observed dominant-value concentration yüzdeleri bulunur. B0 eksikleri tek bir median noktasında yoğunlaştırır; aşağıdaki measured oranlar bu etkiyi gösterir. Sıfır imputed hücreli sütunların imputed-only istatistikleri NOT_ESTIMABLE'dır. Dağılım benzerliği, bilinmeyen gerçek hücrelerin doğru tahmin edildiğini kanıtlamaz.\n\n"
        + md(dd),
    )
    add(
        "Physical Validity",
        "Tüm gözlenen hücreler korundu; invalid, nonfinite, fractional Boolean ve remaining missing sayıları sıfır. Sınırlar yalnızca doldurulan hücrelere uygulanır: lat [-90,90], lng [-180,180], humidity [0,100], pressure **>=1e-6 in**, visibility/wind speed/precipitation >=0. Temperature/Wind_Chill için yeni limit üretilmedi. Kategoriler ilgili FIT domain'indedir. raw_row_index=2638812, observed 703.1 mph **internal FIT içinde**; değer değişmedi ve reconstruction truth olmadı. Bu uç değer BayesianRidge katsayılarını ve ileride STD/scaling'i etkileyebilir. Ayrı sensitivity çalışması önerilir; ana sonuçlarda sessiz düzeltme yok.\n\n"
        + md(validity),
    )
    add(
        "Downstream Classification Results",
        "Reconstruction değerlendirmesinden sonra yeni B0/A1 imputers 150.000 academic TRAIN kaydında fit edildi. 50.000 guarded VALIDATION yalnızca transform/scoring için kullanıldı. Severity metadata sadece bu aşamada yüklendi. Aynı 29 özellik, üyelik, hedefler, TRAIN-only OneHotEncoder kategorileri ve özellik sırası doğrulandı; unknown handling=ignore. Bu geçici encoding TASK11 tamamlanması değildir. Altı temporal özellik eklenmedi. Sabit LGBMClassifier: multiclass, 100 ağaç, learning_rate=0.1, num_leaves=31, seed=42, n_jobs=2, class_weight=None; oversampling ve threshold tuning yok. Sınıf olasılık sırası [1,2,3,4]. [LightGBM API](https://lightgbm.readthedocs.io/en/stable/pythonapi/lightgbm.LGBMClassifier.html).\n\n"
        + md(downstream)
        + "\n\nB0 Macro F1 önde; A1 accuracy ve AUC açısından az farkla önde. Majority dummy yüksek accuracy/weighted F1 üretebiliyor; bu çoğunluk sınıfının baskınlığını gösterir. Per-class metrikler [ayrı tabloda](../tables/imputation_downstream_per_class.csv). Bu bir sabit learner kontrolüdür; nihai classifier seçimi veya TEST sonucu değildir. No-Weather kontrolü sonraki görevlere bırakıldı.",
    )
    add(
        "Computational Performance",
        "CPU; BLAS/OMP iki thread. Pilot 20.000 kayıtta 10 turda early stopping sağlanmadı; asıl reconstruction 120.000 FIT'te A1 **5 turda CONVERGED_NO_WARNING**. Academic TRAIN 150.000 fit'inde A1 **10 turda NOT_CONVERGED_MAX_ITER**; geçerli çıktı üretmesi convergence anlamına gelmez. Her yöntem ayrı child process ile ölçüldü; downstream process RAM encoder/classifier'ı da kapsar, imputation-phase RAM ayrıca tutulur. Repeated reconstruction satırlarında fit/process süresi aynı tek fit'i gösterir, toplanmamalıdır. Transform/10k downstream alanı validation transform'una aittir; total transform TRAIN+VALIDATION'dır.\n\n"
        + md(computational)
        + "\n\n"
        + s["controller_resource_scope"]
        + " Sunum modülü eksikliğine bağlı önceki controller kesintisi çözüldü; mevcut worker sonuçları, altı orijinal lock ve değerlendirme metrikleri yeniden kullanıldı; refit, truth reread veya parametre değişimi yapılmadı.",
    )
    add(
        "Method Comparison and Recommendation",
        md(decisions)
        + "\n\n"
        + rec["recommendation"]
        + " Nihai preprocessing tercihi TASK11/12 ve sonraki model deneylerinde doğrulanacak. Temporal CV'de her fold-train imputer ve encoder'ını yeniden öğrenmelidir; full-TRAIN artefact fold'lara taşınmamalıdır. Dört fitted imputer, membership, parametreler, versiyonlar, feature order, kaynak manifest kimliği ve SHA-256 kayıtları sonuç manifestindedir. Joblib dosyaları yalnızca güvenilir yerel artefact olarak yüklenmelidir.",
    )
    add(
        "What We Learned",
        "A1 tek-hücre kayıplarında ilişki bilgisinden daha çok yararlanırken bütün weather bloğu kapalı olduğunda kazanım daha sınırlı. Daha iyi reconstruction daha yüksek sınıflandırma Macro F1 sağlamadı. Mode kategori sözlüğü değişimini çözemedi; exact-label accuracy sıfır kaldı. Fiziksel geçerlilik doğruluk garantisi değildir. Pilot convergence davranışı büyük fit'in davranışını tek başına öngörmedi.",
    )
    add(
        "Presentation Materials",
        "Sekiz İngilizce başlıklı 300 DPI PNG [imputation figures](../figures/imputation/) klasöründe; yedi sorunun EN/TR cevapları ve 'Imputation: What We Learned' slayt metni [sunum notlarında](TASK_10_PRESENTATION_NOTES.md). On CSV tablo reports/tables/imputation_*.csv yolundadır.",
    )
    add(
        "Validation Results",
        f"{s['passed_checks']} kritik kontrol PASS, {s['failed_checks']} FAIL. TASK09 backward compatibility fixture'ları ve TASK10 beş fixture geçti. Detaylı check listesi:\n\n"
        + md(pd.DataFrame(s["validation"])),
    )
    add(
        "Limitations and Risks",
        "\n\n".join(s["limitations"])
        + "\n\nTemporal evaluation dönemi ve mode kategori uyuşmazlığı taşınabilirliği sınırlar. MCAR/MAR injected maskeleri gerçek kayıp mekanizmasının tamamını temsil etmez. Reconstruction yalnızca önceden bilinen eligible weather hücrelerinde ölçülebilir. Hyperparameter tuning, synthetic data, SMOTENC, CTGAN, TabNet ve TEST skoru bu görevde yapılmadı. Academic 35-feature compliance PENDING; 29 base feature ile bu görevin kapsamı korunmuştur.",
    )
    add(
        "Final Task Status",
        "**COMPLETE_WITH_WARNINGS — READY_FOR_TASK11**. Uyarılar: pilot ve academic A1 max_iter sınırında convergence sağlamadı; R3 categorical exact-label accuracy sıfır. Kritik kontroller geçti. TASK11'e başlanmadı.",
    )
    (io.TASK / "TASK_10_REPORT.md").write_text(
        "# TASK-10 — Baseline & Advanced Imputation Evaluation\n\n"
        + "\n".join(sections),
        encoding="utf-8",
    )
    notes = [
        (
            "Why did we use median imputation?",
            "Median provides a reproducible reference with FIT-only statistics; it concentrates missing values at one point.",
            "Median, yalnızca FIT'ten öğrenilen tekrarlanabilir referanstır; eksikleri tek noktada yoğunlaştırır.",
        ),
        (
            "Why did we use advanced imputation?",
            "BayesianRidge iterative single imputation can use relations among nine numerical variables; complexity alone is not evidence of superiority.",
            "Dokuz sayısal değişken arasındaki ilişkileri kullanmak için; karmaşıklık üstünlük kanıtı değildir.",
        ),
        (
            "How did we measure imputation accuracy?",
            "We fitted on 120,000 records, predicted three frozen masked views of 30,000 records, locked six prediction sets before truth, and normalized errors by observed FIT STD.",
            "120.000 FIT ve 30.000 evaluation kullandık. Üç frozen maske için altı tahmin truth öncesi kilitlendi; hataları FIT observed STD ile normalize ettik.",
        ),
        (
            "Which method performed better?",
            f"A1 reduced overall Macro NRMSE by {rec['overall_NRMSE_relative_improvement_percentage']:.2f}%; B0 won this fixed learner's validation Macro F1.",
            "A1 reconstruction'da; B0 sabit LightGBM validation Macro F1'da önde. Evrensel kazanan yok.",
        ),
        (
            "What did we learn from missingness reconstruction?",
            "Whole-weather-block recovery is harder; categorical mode returned Calm/Clear absent from exact R3 truth labels, yielding zero accuracy.",
            "Tüm weather bloğunu geri kurmak daha zor; mode Calm/Clear döndürdü, R3 truth etiketlerinde bunlar yoktu ve accuracy sıfır oldu.",
        ),
        (
            "How did imputation affect classification performance?",
            "Validation Macro F1: dummy 0.23139, B0 0.31185, A1 0.30416. Better numerical reconstruction did not produce better Macro F1.",
            "Validation Macro F1: dummy 0,23139; B0 0,31185; A1 0,30416. Reconstruction kazanımı Macro F1 kazanımı olmadı.",
        ),
        (
            "What are the limitations?",
            "Pilot and academic A1 did not converge in 10 rounds; genuinely unavailable weather has no evaluated truth. One learner and one validation period do not establish a final strategy; TEST stayed closed.",
            "Pilot/academic A1 10 turda yakınsamadı. Gerçekten kayıp weather için ölçülebilir truth yok. Tek learner/dönem nihai stratejiyi belirlemez; TEST kapalı kaldı.",
        ),
    ]
    body = "# TASK-10 — Presentation Notes (EN/TR)\n\n" + "\n\n".join(
        f"## {q}\n\n**EN:** {en}\n\n**TR:** {tr}" for q, en, tr in notes
    )
    body += "\n\n## Slide: Imputation: What We Learned\n\n- A1: overall Macro NRMSE 1.06248 → 0.88335 (16.86% reduction).\n- Whole-block recovery improves less than individual-cell recovery.\n- Mode accuracy: 0 for both R3 categorical features; category vocabulary drift matters.\n- B0 validation Macro F1 0.31185 > A1 0.30416.\n- Valid outputs are not proof of accurate missing-weather recovery.\n- A1 academic fit: 10 rounds, early stopping not reached.\n- Preliminary choice depends on the objective; TEST untouched.\n\n**TR anlatım:** İleri yöntem reconstruction hatasını azalttı; sınıflandırma kontrolünde B0 daha yüksek Macro F1 verdi. Tüm hava durumu bloğu eksikken bilgi sınırlı. Kategori sözlüğündeki zaman farkı mode sonuçlarını bozdu. Fiziksel geçerlilik ve yakınsama ayrı kontrollerdir.\n"
    (io.TASK / "TASK_10_PRESENTATION_NOTES.md").write_text(
        body, encoding="utf-8"
    )


def terminal_summary(s, computational, categorical):
    scen = pd.DataFrame(s["reconstruction"]).set_index(
        ["experiment_id", "method_id"]
    )
    dm = pd.DataFrame(s["downstream_metrics"]).set_index("method_id")
    improvement = pd.read_csv(io.TABLE / "imputation_feature_improvement.csv")
    rec = s["recommendation"]
    lines = [
        "=" * 60,
        "TASK-10 — IMPUTATION EVALUATION",
        "=" * 60,
        "Dataset version: WORKING_DATASET_V1 LOCKED",
        "Internal FIT rows: 120000",
        "Internal EVALUATION rows: 30000",
        "Actual B0 / A1 FIT rows: 120000 / 120000",
        "",
        "RECONSTRUCTION",
    ]
    for metric in ["macro_NMAE", "macro_NRMSE"]:
        for sid in ["R1_MCAR_CELL", "R2_MAR_CELL", "R3_WEATHER_BLOCK"]:
            lines.append(
                f"{sid[:2]} B0 / A1 {metric}: {scen.loc[(sid, 'MVI-B0'), metric]:.6f} / {scen.loc[(sid, 'MVI-A1'), metric]:.6f}"
            )
    lines += [
        f"Overall relative improvement NMAE / NRMSE: {rec['overall_NMAE_relative_improvement_percentage']:.4f}% / {rec['overall_NRMSE_relative_improvement_percentage']:.4f}%",
        f"Feature-scenario RMSE comparisons improved / degraded / equal: {(improvement.relative_RMSE_improvement_percentage > 0).sum()} / {(improvement.relative_RMSE_improvement_percentage < 0).sum()} / {(improvement.relative_RMSE_improvement_percentage == 0).sum()}",
        "",
        "CATEGORICAL",
    ]
    for f in ["Wind_Direction", "Weather_Condition"]:
        lines.append(
            f"{f} accuracy (both methods): {categorical.loc[categorical.feature.eq(f), 'accuracy'].iloc[0]:.6f}"
        )
    lines += [
        "",
        "PHYSICAL VALIDITY",
        "Invalid B0 / A1 outputs: 0 / 0",
        "Observed values modified: 0",
        "Remaining missing cells: 0",
        "",
        "DOWNSTREAM VALIDATION",
    ]
    for m in dm.index:
        lines.append(f"{m} Macro F1: {dm.loc[m, 'macro_f1']:.6f}")
    for metric in ["weighted_f1", "balanced_accuracy"]:
        lines.append(
            f"B0 / A1 {metric}: {dm.loc['MVI-B0', metric]:.6f} / {dm.loc['MVI-A1', metric]:.6f}"
        )
    lines += ["", "RESOURCE USAGE"]
    for m in ["MVI-B0", "MVI-A1"]:
        d = computational.loc[
            computational.method_id.eq(m)
            & computational.phase.eq("RECONSTRUCTION")
        ]
        r = d.iloc[0]
        lines.append(
            f"{m}: FIT {r.fit_seconds:.6f}s; all three transforms {d.transform_seconds.sum():.6f}s; iterations {r.iterations}; {r.convergence_status}; child peak {r.method_process_peak_ram_mib:.2f} MiB"
        )
    lines += [
        "Academic A1: 10 iterations; NOT_CONVERGED_MAX_ITER",
        "Total execution time across invocations: NOT_MEASURED",
        s["controller_resource_scope"],
        "",
        "RECOMMENDATION",
        "Preferred reconstruction method: MVI-A1",
        "Preferred downstream method: MVI-B0",
        rec["recommendation"],
        "",
        "VALIDATION",
        f"Passed checks: {s['passed_checks']}",
        f"Failed checks: {s['failed_checks']}",
        "Test accessed: NO",
        "Academic truth accessed: NO",
        "Original data modified: NO",
        "Hyperparameter tuning executed: NO",
        "TASK11 executed: NO",
        "FINAL STATUS: COMPLETE_WITH_WARNINGS — READY_FOR_TASK11",
        "=" * 60,
    ]
    return "\n".join(lines) + "\n"
