"""Slide specifications and aggregate evidence for the final presentation."""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TITLE = ("US Traffic Accident Severity Prediction: A Comparative Study of Missing "
         "Value Imputation, Synthetic Data Generation, Machine Learning and Temporal Generalization")
TABLE = "reports/tables/"
FIG = "reports/figures/"
FINAL = "reports/final/"

def rows(name):
    with (ROOT / (TABLE + name + ".csv")).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def pick(name, key, val):
    return next(r for r in rows(name) if r[key] == val)

def f(x, n=4):
    try:
        return format(float(x), f".{n}f")
    except ValueError:
        return x

def grid(name, fields, subset=None):
    return [[r[k] for k in fields] for r in (rows(name) if subset is None else subset)]

def spec(title, task, scope, summary, tr, question, limit, *sources, **content):
    return dict(title=title, task=task, scope=scope, summary=summary,
                talk=tr, question=question, limit=limit, sources=list(sources), **content)

def saved_table(headers, data, widths=None):
    return dict(headers=headers, rows=data, widths=widths)

def pic(name, caption):
    return (FIG+name+".png", caption)

def main_slides():
    raw = {r["Severity"]:int(r["count"]) for r in rows("severity_distribution")}
    counts = {(r["partition"],r["severity_class"]):int(r["count"]) for r in rows("final_test_dataset_summary")}
    classrows = [[part]+[f"{counts[part,str(i)]:,}" for i in range(1,5)] for part in ("TRAIN","VALIDATION","TEST")]
    dictionary = {x["attribute_name"]:x for x in rows("attribute_dictionary")}
    weather = [("Temperature(F)","Temperature","°F"),("Humidity(%)","Humidity","%"),("Visibility(mi)","Visibility","mi"),("Wind_Speed(mph)","Wind speed","mph"),("Precipitation(in)","Precipitation","in"),("Weather_Condition","Weather condition","category")]
    desc = {x["statistic"]:x for x in rows("working_train_describe")}
    nums = ["Temperature(F)","Humidity(%)","Visibility(mi)","Wind_Speed(mph)","Precipitation(in)"]
    sample_fields = ["State","Severity","Temperature(F)","Visibility(mi)","Weather_Condition","Traffic_Signal"]
    examples = [[r[x] or "Missing" for x in sample_fields] for r in rows("working_train_head10")[:4]]
    preprocessing = [x for x in rows("presentation_preprocessing_examples") if x["raw_row_index"]=="62" and x["method_id"]=="MVI-B0"]
    prep = {x["feature"]:x for x in preprocessing}
    scale = prep["Start_Lat"]
    iqrs = {x["feature"]:x for x in rows("train_iqr_summary")}
    def iqrrow(k):
        r=iqrs[k]
        return [k]+[f(r[x],3) for x in ["Q1","Q3","IQR","lower_fence","upper_fence"]]+[f"{int(r['total_outlier_count']):,}"]
    pm=pick("perceptron_validation_metrics","experiment_id","P17-06_ROS")
    pt=pick("perceptron_resource_usage","experiment_id","P17-06_ROS")
    lt=pick("lightgbm_resource_usage","experiment_id","L18-01_REAL_B0")
    tt=pick("tabnet_resource_usage","experiment_id","T19-01_REAL_B0")
    trial=pick("lightgbm_optuna_trials","trial_number","15")
    m=rows("final_test_model_metrics")
    validation_runs = [
        ("Perceptron", "perceptron_validation_metrics", "P17-01_REAL_B0", "P17-02_SQRT_WEIGHT", "P17-04_SMOTENC", "P17-05_CTGAN", "P17-06_ROS"),
        ("LightGBM", "lightgbm_validation_metrics", "L18-01_REAL_B0", "L18-02_WEIGHT_025", "L18-06_SMOTENC", "L18-07_CTGAN", "L18-08_ROS"),
        ("TabNet", "tabnet_validation_metrics", "T19-01_REAL_B0", "T19-02_WEIGHT_025", "T19-04_SMOTENC", "T19-05_CTGAN", "T19-06_ROS"),
    ]
    strategies=[]
    for family, file, *ids in validation_runs:
        index={r["experiment_id"]:r for r in rows(file)}
        strategies.append([family]+[f(index[i]["macro_f1"]) for i in ids])
    weighted=rows("imbalance_validation_metrics")
    return [
spec(TITLE,"TASK-01, 24","PROJECT","Comparative tabular machine learning study",
 "Merhaba. Bu çalışmada gerçekleşmiş ABD trafik kazalarının yol akışına etkisini ölçen dört sınıfı tahmin ettik. Sunumu veri hazırlığı, deney tasarımı ve zamansal genelleme bulguları üzerinden anlatın.",
 "Çalışmanın temel araştırma sorusu nedir?", "Kimlik ve dönem alanlarını ekip doğrulanmış bilgilerle doldurmalı.",FINAL+"FINAL_ACADEMIC_REPORT_EN.md", cover=True),
spec("Project motivation and problem definition","TASK-01, 04, 24","TARGET","How much traffic disruption follows a reported incident?",
 "İlk sınıf en düşük, dördüncü sınıf en yüksek trafik etkisini ifade eder. 2 ve 3 aradaki sıralı düzeylerdir. Model dört sınıfı ayrı ayrı tahmin eder.",
 "Severity 4 ölümcül kaza anlamına mı gelir?", "Etiket trafik etkisini ölçer. Kaza oluşumu, yaralanma ve ölüm bu çalışmanın hedefleri dışında kalır.",FINAL+"FINAL_ACADEMIC_REPORT_EN.md",
 columns=[("Research setting",["Retrospective traffic management research","Predict the reported traffic-flow impact of a recorded incident"]),("Prediction target",["Severity 1 = lowest reported impact","Severity 2 and 3 = intermediate impact","Severity 4 = highest reported impact","Scope excludes crash occurrence, injury and fatality prediction"])]),
spec("Research objectives, scope and constraints","TASK-04, 24","STUDY DESIGN","Compare methods under a fixed chronological evaluation design.",
 "Soruların her biri için aynı zaman protokolünün neden önemli olduğunu anlatın. CPU bütçesi örnekleme büyüklüğünü ve arama kapsamını sınırladı.",
 "Ödevin minimum veri ölçütleri nasıl karşılandı?", "Eksiklik ölçütü 29 taban özellik için geçerli ve 35 özellikli görünümde koşulludur.",FINAL+"ACADEMIC_COMPLIANCE_MATRIX.csv",
 columns=[("Research comparisons",["Median/mode vs iterative imputation","SMOTENC vs CTGAN and a random oversampling control","Perceptron, LightGBM and TabNet across time"]),("Study boundaries",["250,000 working rows and four target classes","35 primary predictors and a 26-feature weather-free control","CPU feasibility, bounded searches and chronological holdouts"])]),
spec("Dataset source and collection process","TASK-01, 02, 24","RAW RELEASE","US Accidents, March 2023 release",
 "Kaggle’daki Mart 2023 sürümü ile Moosavi ve arkadaşlarının 2019 metodoloji makalesini ayırın. Trafik akışları API üzerinden toplanır ve hava ile ilgi noktası gibi bağlamla birleştirilir.",
 "Bu kayıtlar el ile tek tek girildi mi?", "Makale koleksiyon yöntemini ve eski veri sürümünü açıklıyor. Sürüm büyüklüğü yerel dosya denetiminden geliyor.","configs/working_dataset_manifest.json",
 links=[("US Accidents · Kaggle dataset","https://www.kaggle.com/datasets/sobhanmoosavi/us-accidents"),("Moosavi et al. (2019) · A Countrywide Traffic Accident Dataset","https://arxiv.org/abs/1906.05409")],
 columns=[("Collection",["Streaming traffic APIs aggregate reported incidents","Location, time, weather and nearby road features provide context"]),("Release used here",["March 2023 local CSV, 2.85 GiB","7,728,394 rows across 46 columns","Recorded events span 2016 to March 2023"])]),
spec("Dataset overview and real TRAIN examples","TASK-01, 06","RAW → TRAIN SAMPLE","7,728,394 raw records became a locked 250,000-row working dataset.",
 "Tabloda kilitli TRAIN örnek dosyasının ilk dört gerçek kaydı yer alıyor. Sayısal hava ölçüleri ile nominal durum ve Boolean göstergeyi işaret edin.",
 "Görülen hava ölçüleri doğrudan modele mi verildi?", "Tablo guard öncesi örneklerdir. Model kullanılabilirliği ayrı timestamp kontrolü ile ele alır.",TABLE+"working_train_head10.csv",
 table=saved_table(["State","Severity","Temp. °F","Visibility mi","Weather condition","Traffic signal"],examples,[1,1,1.3,1.5,3,1.7]), bottom="Recorded TRAIN values before the weather guard. Identifier and address fields are omitted."),
spec("Attributes and data types","TASK-02, 04, 11","SCHEMA","The raw schema combines incident context, metadata and a four-class target.",
 "Türün hangi dönüşümü belirlediğini örnekleyin. Örneğin nominal State kodu sıralı ölçüm değildir ve Start_Time doğrudan modele girmez.",
 "35 model özelliği ile 46 ham sütun arasındaki ilişki nedir?", "Bazı ham alanlar yalnız denetim, hedef veya türetme için kullanılır. Tam sözlük ekte.",TABLE+"attribute_dictionary.csv","configs/feature_policy.json",
 table=saved_table(["Logical type","Example","Purpose"],[["Numerical","Start_Lat, Visibility","Location and weather measurements"],["Nominal","State, Wind_Direction","Context categories"],["Boolean","Junction, Traffic_Signal","Road or nearby infrastructure indicators"],["Datetime","Start_Time, Weather_Timestamp","Time derivation and availability audit"],["Identifier / text","ID, Description","Record reference and incident narrative"],["Target","Severity 1–4","Reported traffic-flow impact"]])),
spec("Variable values and missingness","TASK-02, 06","RAW / WORKING TRAIN","Weather fields combine continuous values with a nominal condition vocabulary.",
 "Ham veri eksiklik oranı ile örneklenmiş TRAIN gözlenen aralığını iki ayrı sütun olarak okuyun. Veri türü uygun birim, range ve kategori sayısı sağlar.",
 "Ham doğal eksiklik ile guard sonrası eksiklik neden farklı?", "Aralıklar ham kayıt değerleridir. Fiziksel geçerlilik eşikleri değildir.",TABLE+"attribute_dictionary.csv",TABLE+"working_train_describe.csv",
 table=saved_table(["Attribute","Unit","Observed range in working TRAIN","Raw natural missing"],[[name,unit, f"{f(desc['min'][k],2)} to {f(desc['max'][k],2)}" if k in desc["min"] else dictionary[k]["unique_count"]+" raw categories",f(dictionary[k]["missing_percentage"],2)+"%"] for k,name,unit in weather],[2.3,1.1,3.5,2.4])),
spec("Recorded Python describe() output","TASK-06","WORKING TRAIN","pandas describe() excerpt from the recorded 150,000-row TRAIN run.",
 "Count değerlerinin eksik olmayan gözlemleri saydığını, ortalama ve çeyreklerin bu gözlemler üzerinden hesaplandığını söyleyin. Ölçümleri terminal çıktısından seçilmiş sütunlar olarak sunun.",
 "Count neden her sütunda 150.000 değil?", "Bu, kayıtlı çıktının dizgilenmiş görünümüdür. Canlı ekran görüntüsü değildir.",TABLE+"working_train_describe.txt",TABLE+"working_train_describe.csv",
 terminal=[["Statistic","Temp °F","Humidity %","Vis. mi","Wind mph","Rain in"]]+[[s]+[f(desc[s][k],2) for k in nums] for s in ("count","mean","std","min","25%","50%","75%","max")]),
spec("Original class distribution","TASK-03, 06, 21","RAW / WORKING PARTITIONS","Severity 2 dominates, and class prevalence changes across periods.",
 "Ham dağılım ile örneklem dönemlerini yan yana okuyun. TRAIN’de çoğunluk/azınlık yaklaşık 161:1 iken TEST’te Severity 2 %91,686.",
 "Yüksek accuracy tek başına neden yeterli değil?", "Sınıf oranları tarih aralıklarına bağlıdır. Bu tablo nüfus düzeyinde risk karşılaştırması değildir.",TABLE+"severity_distribution.csv",TABLE+"final_test_dataset_summary.csv",
 table=saved_table(["Population","Severity 1","Severity 2","Severity 3","Severity 4"],[["Raw release"]+[f"{raw[str(i)]:,}" for i in range(1,5)]]+classrows),bottom=f"Majority-to-minority ratio: raw {max(raw.values())/min(raw.values()):.1f}:1 and working TRAIN 161.1:1."),
spec("Numerical and categorical distributions","TASK-03, 07","DEVELOPMENT EDA","Point masses and skew complicate both outlier detection and imputation.",
 "Histogram yüzeyinde asimetriyi, Visibility 10 mil ve Precipitation sıfır çevresindeki yığılmayı gösterin. Nominal kategorilerin frekans dağılımı kategori sözlüğüne yön verir.",
 "Sıfır yağış eksik ölçüm sayılır mı?", "Ölçülen sıfır geçerli olabilir. Histogramlar geliştirme örneğini temsil eder.",TABLE+"numerical_distribution_summary.csv",TABLE+"categorical_distribution_summary.csv",
 figures=[pic("eda/numerical_histograms_central","Central numerical histograms"),pic("eda/top_categorical_values","Representative category frequencies")]),
spec("Duplicate and validity analysis","TASK-05, 07","RAW AUDIT / DEVELOPMENT","Candidate incident matches and confirmed record identity require different evidence.",
 "Tam kayıt eşitliği sıfır kopya buldu. Aynı zaman ve koordinat gibi alanlara dayanan aday eşleşmelerde ise etiket anlaşmazlıkları vardı. Bunları silme kararı olarak okumayın.",
 "410.466 grubun hepsi aynı olay mı?", "Gevşek tam eşleştirme ölçülmedi. Üç fiziksel ihlal ham denetimde, guarded geliştirme dönüşümü ise ayrı kapsamda.", "reports/tasks/TASK_05_TERMINAL.txt",
 table=saved_table(["Raw audit check","Measured result","Treatment"],[["Exact duplicate groups","0","Full record equality"],["Potential repeated incidents","410,466 strict groups","Review candidates"],["Conflicting labels in potential groups","21,364 groups","Keep separate from confirmed identity"],["Hard-invalid numeric cells","3","Cell-level rules"],["Suspicious numeric rules","249 rule hits","Review and preserve audit trail"]],[3.5,2.5,4])),
spec("IQR and outlier detection","TASK-07, 13","GUARDED TRAIN","IQR flags identify distribution tails and require a separate validity check.",
 "Rüzgâr hızında 10,4 eksi 4,6 eşittir 5,8 mph. Alt sınır −4,1, üst sınır 19,1 mph. Görüş ve yağışta sıfır IQR, merkezden sapmayı işaretler.",
 "IQR değeriniz kaç ve neden aykırı kayıtları otomatik silmediniz?", "Uç değerlerin doğru ya da Severity 4 kaynaklı olduğu doğrulanmadı. 703,1 mph yalnız sentetik donor havuzundan çıkarıldı.",TABLE+"train_iqr_summary.csv","reports/tasks/TASK_13_REPORT.md",
 table=saved_table(["Feature","Q1","Q3","IQR","Lower fence","Upper fence","Flagged"],[iqrrow(k) for k in ("Wind_Speed(mph)","Pressure(in)","Visibility(mi)","Precipitation(in)")],[2.8,1,1,1,1.4,1.4,1.3]),bottom="IQR = Q3 − Q1. Fences = Q1 − 1.5 × IQR and Q3 + 1.5 × IQR."),
spec("Zero and near-zero variance","TASK-05, 07","TRAIN AUDIT","Constant fields add no contrast. Rare road indicators can still vary.",
 "Country ve Turning_Loop TRAIN’de sabitti. Bump ve Roundabout gibi nadir Boolean alanları potansiyel sinyal olarak koruduk.",
 "Az görülen göstergeleri niçin eleyip atmadınız?", "Seyreklik tek başına bir tahmin katkısı kanıtı değildir.",TABLE+"zero_variance_summary.csv",TABLE+"near_zero_variance_summary.csv",
 columns=[("Excluded constants",["Country","Turning_Loop","A constant field cannot distinguish observations within TRAIN"]),("Retained rare indicators",["Bump, Roundabout and Traffic_Calming","Keep interpretable road context for controlled evaluation","Review variance on the authorised training scope"])]),
spec("Leakage prevention and feature selection","TASK-04, 07, 12","FEATURE POLICY","29 base predictors and six time features follow a recorded-time availability policy.",
 "Excluded 17 ham sütundan yalnız ID tekil tanımlayıcıdır. Severity hedef, Source tanısal alan ve Start_Time türetme kaynağıdır. Kaza sonu ve metin alanları dolaylı sonuç bilgisi taşıyabilir.",
 "Weather_Timestamp olaydan önceyse hava kesin kullanılabilir mi?", "Timestamp yayın gecikmesini kanıtlamaz. Sıfır satır örtüşmesi bütün sızıntı risklerini kapatmaz.","configs/feature_policy.json","configs/guarded_dataset_manifest.json",
 columns=[("Predictor eligibility",["Exclude End_Time, End_Lat, End_Lng and Distance","Exclude Description and ID. Use Source for diagnostics","Derive six time features from Start_Time"]),("Weather availability",["Mask nine weather fields when timestamp follows the start or is unknown","Preserve natural missingness and masking provenance","Use an independently fitted No-Weather comparator"])]),
spec("Deterministic sampling strategy","TASK-06","WORKING DATASET","A fixed sample makes CPU experiments feasible while preserving chronology.",
 "Önce dönemlerin uygun havuzları oluşturulur. Her dönem içinde NumPy PCG64 seed 42 ile yerine koymadan eşit olasılıklı seçim yapılır. Dönem akışına dokunulmaz.",
 "250.000 satır ham verinin bütün dağılımlarını aynen temsil eder mi?", "Örnek oranları dönem içi popülasyonla kontrol edildi. Nadir olayların temsili yine sınırlı.", "configs/working_dataset_manifest.json",TABLE+"working_dataset_class_distribution.csv",
 flow=["7.73M raw records","Define eligible chronological pools","Sample without replacement • seed 42","Lock 250K working rows"],bottom="Sampling supports CPU feasibility. Rare-class support remains limited in early periods."),
spec("Temporal split and cross-validation","TASK-06, 12, 21","TRAIN → VALIDATION → TEST","Evaluate later periods and fit each CV fold on its own historical rows.",
 "Rastgele karışım gelecekteki etiket ve kaynak karışımını eğitime taşıyabilirdi. Satırları tarih sırası ile ayırdık. Fold 2 evaluation’da Severity 1 yalnız iki kayıt.",
 "Erken CV dönemindeki azınlık puanları ne kadar kararlı?", "Salt kronoloji ilişkili olay ve yayın zamanı gibi bütün riskleri garanti altına almaz.", "configs/temporal_cv_manifest.json",TABLE+"final_test_dataset_summary.csv",
 table=saved_table(["Split","Start_Time interval [start, end)","Rows","S1","S2","S3","S4"],[[r[0],interval,n]+r[1:] for r,interval,n in zip(classrows,["2016-01-01 to 2020-05-01","2020-05-01 to 2022-01-01","2022-01-01 to 2023-04-01"],["150,000","50,000","50,000"])],[1.7,3.8,1.2,.8,1,1,.9]),bottom="Expanding TRAIN folds (fit/evaluation): 60k/30k, 90k/30k and 120k/30k."),
spec("End-to-end preprocessing pipeline","TASK-07, 12, 20, 21","FIT / TRANSFORM","Learning and augmentation stay inside the authorised training scope.",
 "Şemayı yukarıdan aşağı okuyun. Ham kalite ve deterministik hazırlıktan sonra dönemlerin rolü tanımlanır. Fold değerlendirme satırları yalnız frozen dönüşümden geçer.",
 "Sentetik veri hangi noktada üretilir?", "Üretilen kayıtlar yalnız training dalına eklenir. Zamansal ayrım tüm sızıntı biçimlerine karşı garanti değildir.","src/unified_preprocessing.py",
 figures=[pic("pipeline/end_to_end_preprocessing_pipeline","Recorded TASK-12 pipeline")],flow=["Quality and prep","Chronological split","Fit imputer & encoders on TRAIN","TRAIN augmentation","Classifier & evaluation"]),
spec("Missing value analysis","TASK-07–09, 11","ACADEMIC TRAIN / GUARDED VALIDATION","Natural gaps, timing masks and experimental injection are separate causes.",
 "TRAIN toplam eksiklikte 902.620 hücreye ulaşır. Yüzdeleri 29 taban sütun ve ilgili satır sayısının çarpımına bölerek okuyun.",
 "Timestamp maskeleme neden doğal eksiklikten ayrı tutuldu?", "Eksiklik nedenleri birbirinin yerine kullanılmaz.",TABLE+"engineered_missingness_compliance.csv",TABLE+"injection_missingness_reconciliation.csv",
 table=saved_table(["Cause","Academic TRAIN","Guarded VALIDATION"],[["Natural","211,695","12,918"],["Invalid-to-missing","0","0"],["Timestamp guard","566,379","217,679"],["Controlled injection","124,546","0"],["Total • 29 base features","902,620 (20.750%)","230,597 (15.903%)"]]),bottom="The guard masks post-start or unknown weather timestamps before model fitting."),
spec("Missingness heatmap","TASK-08","GUARDED DEVELOPMENT","Weather fields often become missing together after timestamp masking.",
 "Renkleri eksiklik göstergelerinin korelasyonu olarak okuyun. Hava alanlarının beraber maskelenmesi blok yapısı oluşturur.",
 "Bu şekil weather değerlerinin kendi arasındaki korelasyonu mu gösteriyor?", "Matris değerleri değil, eksik olma göstergelerini karşılaştırır.","reports/tasks/TASK_08_REPORT.md",figures=[pic("missingness/guarded_missingness_correlation_heatmap","Guarded missingness indicator correlation")],mandatory="1a"),
spec("Missingness dendrogram","TASK-08","DEVELOPMENT","Hierarchical clustering groups features that share missingness patterns.",
 "Birbirine yakın dalların birlikte eksik olma benzerliğini gösterdiğini anlatın. Doğal eksiklik ve guarded görünüm arasında hava bloğunun güçlenmesini karşılaştırın.",
 "Bu kümeler MAR ya da MNAR kanıtı mı?", "Gözlemsel desen, gerçek eksiklik mekanizmasını tek başına belirlemez.","reports/tasks/TASK_08_REPORT.md",figures=[pic("missingness/missingness_dendrogram","Natural and guarded missingness structure")],mandatory="1b"),
spec("Controlled missing value injection","TASK-09, 11, 24","WORKING DATASET","The 5% requirement depends on the denominator.",
 "237.954 doğal ve 124.546 kontrollü TRAIN eksik hücresi toplam 362.500 eder. Bu toplam 29 sütunla %5 eder. Altı zaman özelliği eksiksiz varsayılırsa 35 sütunla %4,142857.",
 "Neden uygunluk koşullu olarak raporlanıyor?", "Timestamp guard hücreleri akademik sayaca dahil edilmedi. Enjeksiyon yalnız TRAIN’de yapıldı.","configs/injection_experiment_manifest.json",TABLE+"engineered_missingness_compliance.csv",
 table=saved_table(["Accounting view","Missing cells","All cells","Share"],[["29 base features","362,500","7,250,000","5.00%"],["35 engineered features","362,500","8,750,000","4.142857%"]]),bottom="237,954 natural + 124,546 injected cells. Engineered denominator uses complete cyclical features."),
spec("Baseline and advanced imputation","TASK-09–11","RECONSTRUCTION / ACADEMIC TRAIN","B0 fills from TRAIN summaries. A1 predicts numeric gaps from other features.",
 "B0 sayısalda medyan ve kategoride mod, A1 sayısalda BayesianRidge zincirli tekli doldurma uygular. Örnek satırdaki eksik rüzgâr yönü B0 moduyla dolmuştur.",
 "Üç reconstruction maskesinin farkı ne?", "Yapay maskelerde gözlenen referans geri tahmin edilir. Gerçekten eksik hava değerleri doğrulanamaz.",TABLE+"presentation_preprocessing_examples.csv",TABLE+"imputation_scenario_comparison.csv",
 columns=[("Methods",["B0: median for numerical and mode for categorical fields","A1: BayesianRidge IterativeImputer for numerical fields","TRAIN row 62: missing Wind_Direction becomes Calm in B0"]),("Reconstruction benchmark",["R1: MCAR-style cell masks","R2: MAR-style cell masks","R3: nine weather fields masked as a block"])]),
spec("Imputation results and lessons learned","TASK-10","RECONSTRUCTION / VALIDATION CONTROL","A1 reduced reconstruction errors. B0 scored higher in the classifier control.",
 "Normalized hataları FIT standart sapması ölçeğinde karşılaştırın. Sınıflandırma için ayrı validation kontrolünü gösterin. A1 akademik TRAIN’de on turda yakınsama uyarısı verdi.",
 "Neden daha düşük hata daha iyi Macro F1 üretmedi?", "Bu karşılaştırma sabit downstream learner’a bağlıdır.",TABLE+"imputation_scenario_comparison.csv",TABLE+"imputation_downstream_metrics.csv",
 table=saved_table(["Scope and metric","B0","A1"],[["Reconstruction • Macro NMAE","0.705266","0.579826"],["Reconstruction • Macro NRMSE","1.062483","0.883349"],["VALIDATION • LightGBM Macro F1","0.311848","0.304160"]]),bottom="A1 academic TRAIN fit reached max_iter = 10 with a convergence warning."),
spec("Categorical encoding with real examples","TASK-11, 12","FITTED TRAIN VOCABULARY","Use one-hot indicators for sparse learners and category IDs for embeddings.",
 "Gerçek TRAIN örneğinde OH için State_OH kanalı bir olur. Table’daki TabNet indeksleri yalnız TRAIN sözlüğünden gelir ve nominal sıralama anlamı taşımaz.",
 "VALIDATION’da görülmemiş kategoriye ne olur?", "OHE alana ait blok sıfır olur. TabNet ID 0 ayrılmıştır ve embedding’in eğitimde öğrenilmiş olması zorunlu değildir.",TABLE+"presentation_preprocessing_examples.csv","configs/model_representation_manifest.json",
 table=saved_table(["TRAIN row 62 field","Before / completed","Sparse encoding","TabNet input"],[[k,prep[k]["before"]+" / "+prep[k]["after_imputation"],prep[k]["onehot_active_column"]+" = 1",str(int(float(prep[k]["tabnet_category_id"])))] for k in ("State","Weather_Condition")]+[["Traffic_Signal","False","0","0"],["Unseen nominal level","Outside TRAIN vocabulary","All-zero block","0 (unknown)"]],[2.5,3,3,2])),
spec("Scaling with a numerical example","TASK-11, 12","B0 TRAIN FIT","Scaling changes units for Perceptron and TabNet. LightGBM retains original units.",
 "Start_Lat örneğinin gerçek satırdan geldiğini gösterin. StandardScaler popülasyon standart sapmasını, RobustScaler medyan ve IQR’ı kullanır. Taban imputation sonrası yedi hava sütununda fallback uygulandı.",
 "IQR sıfır olduğunda ne yapıyorsunuz?", "B0/A1 istatistikleri ayrı fit edilir. Tam sabit bir sütunun paydası bir olur.",TABLE+"presentation_preprocessing_examples.csv",TABLE+"scaling_statistics.csv",TABLE+"zero_iqr_scaling_policy.csv",
 table=saved_table(["TRAIN row 62","Original","Standard","Robust"],[["Start_Lat (degrees)",f(scale["after_imputation"],5),f(scale["standard_value"],5),f(scale["robust_fallback_value"],5)],["Scaling formula","x","(x − mean) / SD","(x − median) / IQR"]]),
 bottom="TRAIN center and scale: mean 36.51798, SD 4.89742. Median 35.87086, IQR 6.72016. Zero IQR uses the standard fallback."),
spec("Cyclical time and model representations","TASK-11, 12","FULL TRAIN REPRESENTATIONS","Six bounded features preserve the wraparound of hours, weekdays and months.",
 "23 ve 0 saatlerinin birbirine yakınlığını birim çemberde anlatın. Ay bileşeni 1–12 olduğu için x−1 kullanılır. Gerçek değerler tekrar ölçeklenmez.",
 "35 özellik neden bazı modellerde 182 sütun oluyor?", "Fold sözlüklerinin genişliği değişebilir. 182 full TRAIN’e aittir.","configs/model_representation_manifest.json",TABLE+"model_representation_summary.csv",
 table=saved_table(["Representation","Primary","No-Weather","Numerical inputs"],[["Pre-encoding","35","26","29 / 20 base + 6 cyclical"],["Perceptron CSR","182","81","Scaled"],["LightGBM CSR","182","81","Original units"],["TabNet dense","35","26","Scaled and nominal IDs"]]),
 bottom="sin(2πx/P), cos(2πx/P), with P = 24, 7, 12. Month uses x = month − 1."),
spec("Class imbalance and augmentation budgets","TASK-13–16, 20","TRAIN AND FOLD TRAIN","Fixed class budgets enable like-for-like augmentation comparisons.",
 "TRAIN sınıfları sırasıyla 631, 101.674, 43.079 ve 4.616. Severity 1 ve 4 için artış bütçesini önceden belirledik. ROS aynı ek sayı ile basit kontrol.",
 "Neden çoğunlukla tam eşit yapmadınız?", "Sentetik satırlar bağımsız gerçek gözlem sayısını artırmaz.","configs/synthetic_augmentation_budget.json",TABLE+"smotenc_class_distribution.csv",
 table=saved_table(["Fit scope","Real rows","Add S1","Add S4","Augmented"],[["Full TRAIN","150,000","2,524","9,232","161,756"],["Fold 1","60,000","100","4,060","64,160"],["Fold 2","90,000","120","5,686","95,806"],["Fold 3","120,000","128","7,588","127,716"]]),bottom="Severity 2 and 3 are unchanged. Random oversampling uses the same class-specific budget."),
spec("SMOTENC methodology","TASK-13","TRAIN / FOLD TRAIN","Mixed-type neighbours provide numerical interpolants and categorical support.",
 "k=5 komşu kullanıldı. Sayısal alanlar aradeğerle üretilir, nominal ve Boolean değerler komşu kategori desteğinden seçilir. Donor eğitim satırıdır, üretilen satır ayrı kimliklidir.",
 "Neden standart SMOTE kullanmadınız?", "Coğrafi ilişkiler interpolasyonla bozulabilir. Tam eşleşmeler ayrı raporlandı.","configs/smotenc_generation_manifest.json",TABLE+"smotenc_generation_summary.csv",
 figures=[pic("smotenc/smotenc_synthetic_generation_methodology","Verified generation workflow")],bottom="11,756 full-TRAIN synthetic records met the fixed class budgets."),
spec("CTGAN architecture and training","TASK-14, 14A","GENERATOR TRAIN","Conditional generation used capped CPU fits and a checkpoint sampling extension.",
 "Generator gürültü ile kategori koşulunu birleştirir. Discriminator gerçek ve üretilen örnekleri ayırt etmeyi öğrenir. 50 epoch, 30.000 satır tavanı ve tam TRAIN fit için 421,0037 saniye.",
 "909 satırlık açık nasıl kapatıldı?", "TASK14A aynı checkpoint’ten koşullu yeniden örnekledi. Generator yeniden eğitilmedi ve etiket üzerine yazılmadı.",TABLE+"ctgan_resource_usage.csv","configs/ctgan_sampling_recovery_manifest.json",
 figures=[pic("ctgan/ctgan_loss_by_epoch","Measured generator and discriminator losses")],
 side=["Generator + discriminator with a discrete class condition","30,000-row cap and 50 epochs","Full TRAIN fit: 421.00 s on CPU","909 S1 rows recovered from frozen checkpoints"]),
spec("Real vs. synthetic distributions","TASK-15","FULL TRAIN CLASS-MACRO FIDELITY","SMOTENC had smaller marginal distribution discrepancies under the common reference.",
 "KDE ve histogramların gerçek sınıf referanslarıyla aynı ölçekli karşılaştırma yaptığını açıklayın. KS, normalize Wasserstein ve TVD düşük olduğunda ilgili fark küçüktür.",
 "Daha yakın dağılım sınıflandırmada kazanç garantisi mi?", "Bu tablo marjinal fidelity’yi ölçer. Utility ayrı deneydir.",TABLE+"synthetic_fidelity_comparison.csv",
 figures=[pic("synthetic_fidelity/01_real_vs_synthetic_numerical_kde_histogram","Shared eligible real TRAIN reference")],
 side=["SMOTENC / CTGAN Extended","KS  0.02893 / 0.51419","Wasserstein (norm.)\n0.04136 / 0.25982","Categorical TVD  0.04206 / 0.10048"],mandatory="2"),
spec("Absolute correlation difference matrix","TASK-15","FULL TRAIN STRUCTURE","Pairwise Pearson structure was closer to real TRAIN for SMOTENC.",
 "Her hücrede gerçek ve sentetik Pearson katsayılarının mutlak farkını okuyun. Küçük değer bu projeksiyon için daha yakın doğrusal ilişki anlamına gelir.",
 "Düşük korelasyon farkı geografik tutarlılığı kanıtlar mı?", "Pearson doğrusal ikili ilişkileri ölçer. Coğrafi destek uyarıları ve ikili olmayan ilişkiler ayrı.",TABLE+"synthetic_fidelity_comparison.csv",
 figures=[pic("synthetic_fidelity/02_absolute_correlation_difference_matrix","Absolute differences against eligible TRAIN")],
 bottom="Mean absolute Pearson difference: SMOTENC 0.02681 and CTGAN Extended 0.09315.",mandatory="3"),
spec("Synthetic utility, TSTR and TRTR","TASK-16","OUTER VALIDATION","Fixed LightGBM utility depends on whether synthetic records replace or augment real TRAIN.",
 "TSTR sentetik eğitim ve gerçek VALIDATION, TRTR gerçek eğitim ve gerçek VALIDATION demek. Ana TSTR gerçek TRAIN’den dondurulmuş preprocessing’i kullanır.",
 "8.000 satırlık TSTR ile 2.524 satırlık eşleşmiş deney neden ayrı?", "Örnek büyüklüğü ve sınıf bütçesi farklıdır. Synthetic-only preprocessing duyarlılığı ayrı ekte.",TABLE+"utility_classification_metrics.csv",TABLE+"utility_matched_size_comparison.csv",
 table=saved_table(["Comparison","Real","SMOTENC","CTGAN","ROS"],[["Balanced 2,524 rows","0.205031","0.222750","0.191790","—"],["Synthetic-only 8,000","—","0.242698","0.170989","—"],["Full TRAIN ± augmentation","0.304781","0.312788","0.301158","0.310250"]]),bottom="All cells are VALIDATION Macro F1. Full augmentation uses 161,756 training records."),
spec("Perceptron architecture","TASK-17","MODEL DESIGN","Four one-vs-rest linear scores share a 182-column input.",
 "Her sınıf için ağırlıklı toplam ve bias hesaplanır. İhlal gözlenince öğrenme oranı ile ağırlık güncellenir ve dört skorun argmax’ı tahmin olur.",
 "Perceptron skoru neden probability değildir?", "Doğrusal karar yüzeyleri karmaşık etkileşimleri doğrudan modelleyemez.", "src/perceptron_evaluation.py",
 flow=["182 sparse columns","Four affine scores • wₖᵀx + bₖ","Mistake-driven updates in TRAIN","Argmax over four scores"],bottom="OvR learning uses the labelled training records. Decision margins support ranking metrics."),
spec("Perceptron training and selection","TASK-17","TEMPORAL CV / VALIDATION","The selected configuration used robust scaling, L2 and 20 epochs.",
 "12 ayar ve beş checkpoint 60 adaydır. ROBUST_FALLBACK, eta0=0,01, L2 ve alpha=0,0001 ayarını seçtik. ROS varyantı ortalama CV Macro F1 0,295338 üretti.",
 "Epoch seçimi TEST bilgisine dayandı mı?", "Öğrenme eğrisi kapsamını belirtin. Ham skorlar kalibre probability değildir.",TABLE+"perceptron_resource_usage.csv",TABLE+"perceptron_validation_metrics.csv",
 figures=[pic("perceptron/02_epoch_learning_curves","Recorded epoch histories")],side=["12 configs × 5 checkpoints","eta0 0.01, L2, alpha 0.0001","P17-06 ROS: CV F1 0.295338",f"VALIDATION F1 {pm['macro_f1']}",f"Full fit {pt['fit_seconds']} s"]),
spec("LightGBM architecture","TASK-18","MODEL DESIGN","Gradient boosting builds an additive multiclass predictor.",
 "Her aşamada önceki skorların multiclass loss gradyanları yeni ağaçları yönlendirir. Leaf-wise büyüme en fazla kazancı sunan yaprağı böler.",
 "400 iterasyon neden 1.600 ağaç ediyor?", "Dört sınıflı objective için iterasyon başına dört ağaç bulunur. Yaprak/derinlik sınırları kapasiteyi kontrol eder.","src/lgbm_optuna_utils.py",
 flow=["Sparse inputs in original units","Multiclass loss gradients","Leaf-wise trees by gain","Add scores and apply softmax"],bottom="Regularisation and bounded tree size constrain the fitted ensemble."),
spec("Optuna hyperparameter optimization","TASK-18","EXPANDING TEMPORAL CV","Thirty TPE trials raised mean CV Macro F1 from 0.348129 to 0.366768.",
 "TPE önceki trial sonuçlarıyla aday ayarları önerir. Hedef üç tarihsel fold’un ortalama Macro F1 değeridir. Arama temel B0 gerçek veri kolunda yapıldı.",
 "Arama uzayı hangi parametreleri kapsıyordu?", "CPU sınırı 30 trial. Sonuç, denenmiş uzayın içindeki seçimi gösterir.",TABLE+"lightgbm_optuna_trials.csv","src/lgbm_optuna_utils.py",
 figures=[pic("lightgbm/02_optuna_optimization_history","Recorded trial history")],side=["100–600 boosting rounds","Learning rate 0.01–0.20 (log scale)","Depth, leaves and child samples","Row/column subsampling and regularisation"]),
spec("LightGBM training and selected settings","TASK-18","TRIAL 15 / FULL TRAIN","The selected 400-round multiclass ensemble contains 1,600 trees.",
 "Tam hassasiyette ayarlar trial tablosunda. Tam TRAIN real B0 fit süresini gösterin ve bunun arama boyunca toplam süre olmadığını söyleyin.",
 "Hangi regularization değerleri donduruldu?", "Grafik kaydedilmiş checkpoint performansını gösterir. Sonuçlar yeni tuning için kullanılmadı.",TABLE+"lightgbm_optuna_trials.csv",TABLE+"lightgbm_resource_usage.csv",
 figures=[pic("lightgbm/04_boosting_iteration_learning_curves","Recorded boosting curves")],side=[f"Learning rate {f(trial['learning_rate'],8)}","Depth 6, leaves 28, min child 10",f"L1 {f(trial['reg_alpha'],8)}  /  L2 {f(trial['reg_lambda'],8)}","Rows 0.8, columns 0.8, frequency 1",f"Real B0 full fit {lt['fit_seconds']} s"]),
spec("TabNet architecture and attention","TASK-19, 23","MODEL DESIGN","Sequential sparse masks select features at each decision step.",
 "Nominal alanlar embedding tablosuna girer. Attentive transformer sparsemax ile maskeyi üretir. Feature transformer maskeli girdiyi işler ve karar katkıları toplanır.",
 "Maskenin sıfır olması ne ifade eder?", "Maskeler modelin bağlamsal seçimini gösterir. Nedensel mekanizma kanıtı değildir.","src/tabnet_utils.py",
 flow=["35 features + embeddings","Attentive transformer • sparsemax mask","Feature transformer • selected inputs","3 decision steps • aggregate logits"],bottom="A prior updates attention across steps. Each step can select a different subset of features."),
spec("TabNet training and architecture selection","TASK-19","TEMPORAL CV / FULL TRAIN","Medium scored 0.277907 in architecture CV versus 0.275217 for Compact.",
 "Compact 8/8, Medium 16/16, ikisi de üç karar adımı. Seçilen Medium 15 epoch ve full TRAIN 25.684 parametre. CPU üzerinde ölçülen fit’i pilot projeksiyonundan ayırın.",
 "İki mimari denemesi kapsamlı HPO sayılır mı?", "Fold embedding sözlüğü küçük olduğu için Medium fold parametresi 25.664.",TABLE+"tabnet_architecture_comparison.csv",TABLE+"tabnet_resource_usage.csv",
 figures=[pic("tabnet/03_epoch_learning_curves","Measured CPU epoch histories")],side=["Medium: n_d 16, n_a 16, n_steps 3","15 epochs and 25,684 full-TRAIN parameters","3-fold Medium fit: 297.85 s",f"Real B0 full-TRAIN fit: {tt['fit_seconds']} s"]),
spec("Class weighting and augmentation","TASK-17–20","OUTER VALIDATION","Imbalance interventions have different effects across model families.",
 "VALIDATION Macro F1 değerlerini kıyaslayın. LightGBM’de küçük farklar görülüyor. TabNet SMOTENC 0,3322 ile kendi real-only kolunun üzerinde. Weighted kombinasyon sonuçlarını da okuyun.",
 "Ağırlık nasıl hesaplandı ve birleşik yöntemde ne zaman uygulandı?", "Ağırlıklar ilgili eğitim sayılarından bulunur. Kombinasyon etkileri gözlemseldir.",TABLE+"perceptron_validation_metrics.csv",TABLE+"lightgbm_validation_metrics.csv",TABLE+"tabnet_validation_metrics.csv",TABLE+"imbalance_validation_metrics.csv",
 table=saved_table(["Family","Real","Weight","SMOTENC","CTGAN","ROS","SMOTENC+w","ROS+w"],[r+[f(next(x["macro_f1"] for x in weighted if x["model_family"]==r[0] and x["strategy"]==s)) if r[0]!="Perceptron" else "—" for s in ("SMOTENC_W025","ROS_W025")] for r in strategies],[1.8,1,1,1.35,1,1,1.45,1.25]),bottom="w_c ∝ (N / (K × n_c))^γ, normalised to mean sample weight 1. Combined branches use γ = 0.25."),
spec("Decision policy and minority protection","TASK-20","OOF SEARCH / VALIDATION CHECK","Higher minority recall can bring many more false alarms and lower Macro F1.",
 "540 kombinasyondan 15 non-identity alternatif koruma kurallarını geçti. Bir TabNet SMOTENC örneğinde 57 ek doğru pozitif, 2.888 ek yanlış pozitif ile birlikte geldi.",
 "Nihai adayların argmax kararları neden değişmedi?", "Politika OOF seçiminde de kullanıldığı için bağımsız nested CV tahmini değildir.",TABLE+"decision_policy_validation_comparison.csv","reports/tasks/TASK_20_REPORT.md",
 table=saved_table(["TabNet SMOTENC on VALIDATION","Identity","Alternative"],[["Severity 1 true positives","37","94"],["Severity 1 false positives","200","3,088"],["Macro F1","0.3322","0.3026"]]),bottom="540 policies evaluated. Fifteen alternatives passed admissibility. All primary candidates retained identity argmax."),
spec("Final locked TEST protocol","TASK-20, 21","LOCKED TEST","The final evaluation scored ten registered candidates on 50,000 later records.",
 "CV primary üç aday, beş kontrollü referans ve iki ikincil geliştirme referansı içerir. Önce prediction dosyaları checksum ile kilitlendi, ardından etiketler puanlama için açıldı.",
 "TEST sonrasında en yüksek ölçülen skoru seçerek final model ilan ettiniz mi?", "Birincil seçim rolü ve gözlenen TEST liderliği ayrı sonuçlardır.","configs/final_test_candidate_registry.json","configs/final_test_evaluation_manifest.json",TABLE+"final_test_dataset_summary.csv",
 columns=[("Locked evaluation",["3 primary CV-selected candidates","5 controlled references","2 secondary development references","Prediction lock precedes label scoring"]),("TEST class support",["Severity 1: 944", "Severity 2: 45,843","Severity 3: 1,991","Severity 4: 1,222"])]),
spec("Comprehensive TEST performance","TASK-21, 22","LOCKED TEST • n = 50,000","LightGBM led the three primary CV-selected candidates on Macro F1.",
 "Macro F1 sınıf başına eşit ağırlık verir. Dummy yüksek accuracy elde eder çünkü neredeyse tüm kayıtlar Severity 2’dir. Üç liderlik kapsamını birbirine karıştırmayın.",
 "Overall en yüksek görülen model ile primary kazanan neden farklı?", "TEST liderliği gözlenen sıralamadır. Yeni model seçimi veya tuning değildir.",TABLE+"final_test_model_metrics.csv",FINAL+"VERIFIED_ERRATA.md",
 table=saved_table(["Primary family","Macro F1","Accuracy","Bal. acc.","Weighted F1","Macro ROC","Macro AP"],[[r["model_family"],f(r["macro_f1"],6)]+[f(r[k]) for k in ("accuracy","balanced_accuracy","weighted_f1","macro_ovr_roc_auc","macro_average_precision")] for r in m[:3]],[2.1,1.5,1.2,1.2,1.5,1.5,1.2]),
 bottom="Registered best: LightGBM ROS 0.278932. Real-only best: No-Weather LightGBM 0.273161. Dummy: 0.239157 Macro F1, 91.686% accuracy."),
spec("Combined multiclass ROC curves","TASK-21, 22","LOCKED TEST","OvR ROC evaluates ranking across thresholds for each class.",
 "Her sınıf için diğer üç sınıfı negatif olarak alın. Perceptron ham karar skoru verir, LightGBM ve TabNet probability skorları verir. ROC sıralama ölçüsüdür.",
 "Severity 1 için iyi ortalama AUC, iyi sınıf ayrımı garantisi mi?", "Severity 1 sıralaması zamanla bozuldu. ROC kalibrasyonu ölçmez.",TABLE+"final_test_per_class_metrics.csv",
 figures=[pic("final_test/06_combined_multiclass_ovr_roc_curves","Locked TEST one-vs-rest ROC")],mandatory="5a"),
spec("Combined precision–recall curves","TASK-21, 22","LOCKED TEST","Precision–recall makes false alarms visible when positives are rare.",
 "Precision ve recall değişimini eşik boyunca okuyun. Average Precision basamaklı özet, trapezoidal PR-AUC eğriyi doğrusal bağlayarak alan hesaplar.",
 "Dummy neden trapezoidal ölçütte 0,625?", "Sabit skorda uç noktaların geometrisi yapay alan oluşturur. Dummy Macro AP 0,25.",TABLE+"final_test_model_metrics.csv",FINAL+"VERIFIED_ERRATA.md",
 figures=[pic("final_test/07_combined_precision_recall_curves","Locked TEST precision–recall")],mandatory="5b"),
spec("Normalized confusion matrices","TASK-21","LOCKED TEST","Row-normalized errors expose missed minority cases across the three primary models.",
 "Her satır gerçek sınıfa koşulludur. Ortak renk ölçeği ile diyagonal recall’ı kıyaslayın. S1 sıkça S2’ye gider ve S4’te de önemli kaçırma vardır.",
 "Matris yüzdeleri kaç vakaya karşılık geliyor?", "Destek sayıları sınıfa göre farklıdır. Tam precision, recall ve F1 tabloları ekte.",TABLE+"final_test_per_class_metrics.csv",
 figures=[pic("final_test/08_three_model_normalized_confusion_matrix_grid","Three primary models on the same row-normalized scale")],mandatory="6"),
spec("Error analysis and temporal shift","TASK-22","TRAIN / VALIDATION / LOCKED TEST","Later records differ sharply in class mix and source composition.",
 "Etiket TVD ve Source1 payı ölçülmüş farktır. Severity 1 ROC-AUC değerlerinin düşüşünü validation’dan TEST’e okuyun. Kaynak karışımının bu düşüşe neden olduğu kanıtlanmadı.",
 "Kaynak değişimi nedensel olarak kanıtlandı mı?", "9.162 ortak hatanın nedenleri gözlemsel. Hipotezler ayrıca doğrulanmalı.",TABLE+"temporal_label_distribution_shift.csv","reports/tasks/TASK_22_REPORT.md",
 figures=[pic("error_analysis/02_temporal_class_distribution_shift","Recorded label shift")],side=["TRAIN → TEST label TVD 0.2537","Source1 27.4633% → 88.122%","Severity 1 ROC-AUC","LightGBM 0.708 → 0.433","TabNet 0.769 → 0.495","9,162 all-three-incorrect records"]),
spec("GBDT importance and TabNet masking","TASK-23","GUARDED VALIDATION","Geography dominates LightGBM gain and grouped permutation diagnostics.",
 "Gain payı Start_Lng, Start_Lat, State ve Timezone’dan gelir. Mask sparsity değerleri üç adımın ortalamasını ayrı ayrı açıklar. TreeSHAP raw margin toplamsallığını doğruladı.",
 "Gain, SHAP ve attention aynı ölçü mü?", "Bu analiz VALIDATION’da yapıldı. Önem ölçüleri nedensellik ya da operasyonel güvenlik kanıtı değildir.",TABLE+"lightgbm_grouped_feature_importance.csv",TABLE+"feature_bundle_permutation_importance.csv","reports/tasks/TASK_23_REPORT.md",
 figures=[pic("explainability/06_gbdt_feature_importance_vs_tabnet_masking","Shared feature order, different interpretation scales")],
 side=["Geographic gain 46.45%","Longitude 16.43%, latitude 15.25%","State 13.39%, timezone 1.38%","Mask sparsity 91.7%, 92.5%, 89.5%","TreeSHAP max error ≤ 3.20 × 10⁻¹⁴"],mandatory="4"),
spec("Business implications and scientific limits","TASK-22–24","RETROSPECTIVE RESEARCH","The evidence supports retrospective analysis and feasibility research.",
 "Çalışma trafik etkisi araştırması, kalite denetimi ve zaman içindeki performans takibi için kullanılabilir. Gerçek operasyonel kararları destekleyecek güvenilirlik ölçülmedi.",
 "Bu model canlı trafik yönetimi veya dispatch için hazır mı?", "En güçlü sınırlamalar azınlık sıralaması, kaynak kayması, kalibrasyon ve gerçek zamanlı hava erişimidir.",FINAL+"FINAL_ACADEMIC_REPORT_EN.md",FINAL+"ACADEMIC_COMPLIANCE_MATRIX.csv",
 columns=[("Research applications",["Retrospective traffic-impact analysis","Comparative ML benchmarking","Decision-support feasibility studies"]),("Limits on use",["Extreme imbalance and source/temporal drift","Uncalibrated scores and minority ranking collapse","Missingness and weather publication uncertainty","Conditional academic missingness compliance"])],bottom="Deployment readiness: NOT_READY_FOR_OPERATIONAL_DEPLOYMENT."),
spec("Conclusion and future work","TASK-10, 15–16, 19, 21–24","FINAL SCIENTIFIC CONCLUSIONS","Model ranking and data interventions depend on the evaluation scope.",
 "Primary CV-seçimli modellerde LightGBM önde. Tüm kayıtlı adaylarda unweighted ROS en yüksek gözlenen Macro F1. TabNet’in SMOTENC geliştirme kazanımı yöntemlerin aynı etkiyi göstermediğini anlatıyor.",
 "Sonraki araştırmada en kritik iyileştirme nedir?", "MVI, fidelity ve utility farklı soruları yanıtlar. Zaman kayması canlı kullanım çıkarımını sınırlar.",TABLE+"final_test_model_metrics.csv",TABLE+"feature_bundle_permutation_importance.csv",FINAL+"FINAL_ACADEMIC_REPORT_EN.md",
 columns=[("What the study found",["Primary LightGBM 0.268774. Registered LightGBM ROS 0.278932.","SMOTENC helped TabNet in the tested comparisons","A1 improved reconstruction. Geography led permutation diagnostics."]),("Future research",["Source-aware validation and label provenance","Richer road and traffic features","Future chronological validation and calibration"])],bottom="Questions & Answers"),
]

def appendices():
    d=rows("attribute_dictionary")
    output=[]
    for idx in range(4):
        part=d[idx*12:(idx+1)*12]
        output.append(spec(f"Raw attribute dictionary ({idx+1}/4)","TASK-02, 04","RAW SCHEMA","All 46 source fields, with natural missingness from the raw audit.",
             "Sorulan ham alanın tanımını, ölçüm türünü ve eksik yüzdesini bu sözlükten gösterin. Model rolü final feature policy’de ayrıca doğrulanır.",
             "Bu alan hangi türde ve hangi bağlamı ölçüyor?", "Bazı açıklamalar mevcut sütun adları ve değerlerinden çıkarılmıştır.",TABLE+"attribute_dictionary.csv",
             table=saved_table(["Raw field","Type","Description","Missing %"],[[r["attribute_name"],r["logical_data_type"],r["description_en"],f(r["missing_percentage"],2)] for r in part],[2.1,1.35,6.5,1.2])))
    desc=rows("working_train_describe")
    nums=["Start_Lat","Start_Lng","Distance(mi)","Wind_Chill(F)","Pressure(in)"]
    output.append(spec("Numerical descriptive statistics","TASK-06","GUARD-PRECEDING TRAIN","Additional columns from the recorded pandas output.",
        "Ana slaytta yer almayan sürekli değişkenleri gösterin. Distance gibi alanların ham istatistikte bulunması modelde kullanıldıkları anlamına gelmez.",
        "Guard öncesi istatistik neden ayrıca veriliyor?", "Ham özellik özetidir. Training için yetkilendirilmiş feature listesinden ayrıdır.",TABLE+"working_train_describe.txt",TABLE+"working_train_describe.csv",
        terminal=[["Statistic","Start latitude","Start longitude","Distance mi","Wind chill °F","Pressure in"]]+[[r["statistic"]]+[f(r[c],3) for c in nums] for r in desc]))
    output.append(spec("Full TRAIN IQR results","TASK-07","GUARDED TRAIN","The nine numerical features use fences estimated from guarded TRAIN only.",
        "Alt ve üst çitleri tek tek okuyabilirsiniz. Visibility ve precipitation eşiğinin çakıştığını vurgulayın.",
        "Sıfır IQR olan alanlar sabit midir?", "IQR sıfır olsa da gözlenen uçlar değişebilir.",TABLE+"train_iqr_summary.csv",
        table=saved_table(["Feature","Q1","Q3","IQR","Lower","Upper","Flags"],[[r["feature"]]+[f(r[x],3) for x in ["Q1","Q3","IQR","lower_fence","upper_fence"]]+[r["total_outlier_count"]] for r in rows("train_iqr_summary")],[2.5,1.2,1.2,1.2,1.2,1.2,1])))
    output.append(spec("Imputation reconstruction by scenario","TASK-09, 10","INTERNAL RECONSTRUCTION","Each masked view compares B0 and A1 on the same eligible cells.",
        "R1 tek hücre uniform, R2 enleme bağlı ağırlıklı, R3 dokuz alan blok maske. Aynı frozen imputer üç senaryoda kullanıldı.",
        "Macro normalized hata nasıl hesaplandı?", "FIT observed STD ile normalize edilir. Yedi sütun ortalaması sonra üç senaryo ortalaması alınır.",TABLE+"imputation_scenario_comparison.csv",
        table=saved_table(["Method","Scenario","Numerical features","Macro NMAE","Macro NRMSE"],[[r["method_id"],r["experiment_id"].replace("OVERALL_EQUAL_SCENARIO_WEIGHT","Overall"),r["numerical_features"],f(r["macro_NMAE"],6),f(r["macro_NRMSE"],6)] for r in rows("imputation_scenario_comparison")],[1.5,3.25,2,1.7,1.7])))
    cv=json.loads((ROOT/"configs/temporal_cv_manifest.json").read_text(encoding="utf-8"))
    output.append(spec("Temporal fold membership and support","TASK-12","TRAIN ONLY","Dated boundaries and exact per-class training / evaluation supports.",
        "Üyelik dosyalarını CV manifestinden açarak salt okunur olarak gösterin. Tarih ve sınıf sayısını bu tabloda doğrulayın.",
        "Eşit timestamp sınırı nasıl ele alındı?", "Aynı timestamp iki tarafa ayrılmadı. Nadir S1 desteği özellikle ilk iki evaluation fold’unda düşük.","configs/temporal_cv_manifest.json",TABLE+"temporal_cv_fold_summary.csv",
        table=saved_table(["Fold","Fit end (inclusive)","Evaluation dates","Fit S1 / S2 / S3 / S4","Eval. S1 / S2 / S3 / S4"],
           [[r["fold_id"],r["fit_end"],r["evaluation_start"][:10]+" to "+r["evaluation_end"][:10]," / ".join(map(str,r["fit_class_counts"].values()))," / ".join(map(str,r["evaluation_class_counts"].values()))] for r in cv["folds"]],[1,2.35,3,2.5,2.5]),bottom="The frozen CV manifest records exact chronological membership files and their SHA-256 checksums."))
    output.append(spec("CTGAN checkpoint recovery by scope","TASK-14, 14A","GENERATOR TRAIN","A bounded sampling extension filled the 909-row Severity 1 gap.",
        "Full TRAIN için açık 570 idi. Üç fold’daki 96, 117 ve 126 açıkla birlikte toplam 909 oldu. Aynı checkpoint kullanıldı.",
        "Severity etiketi sonradan değiştirildi mi?", "Yalnız koşulu sağlayan ve geçerlikten geçen adaylar kabul edildi.",TABLE+"ctgan_recovery_summary.csv","configs/ctgan_sampling_recovery_manifest.json",
        table=saved_table(["Scope","Original S1","Recovered","Final S1","Final synthetic"],grid("ctgan_recovery_summary",["scope","original_sev1_rows","recovery_accepted","extended_sev1_rows","extended_total_synthetic"]))))
    util=rows("utility_classification_metrics")
    output.append(spec("Full TSTR and TRTR utility results","TASK-16","OUTER VALIDATION","The fixed LightGBM utility study evaluates every branch on the same real holdout.",
        "Balanced satırları 2.524 ve tam synthetic-only satırları 8.000 olarak okuyun. Son iki satır synthetic-only preprocessor duyarlılığıdır.",
        "Fidelity ile utility sıraları aynı olmak zorunda mı?", "Ana TSTR frozen real preprocessing kullanır.",TABLE+"utility_classification_metrics.csv",
        table=saved_table(["Experiment","Train rows","Macro F1","Bal. acc.","Macro AP"],[[r["experiment_id"].replace("RANDOM_OVERSAMPLING","ROS"),r["train_rows"],r["macro_f1"],r["balanced_accuracy"],r["macro_average_precision"]] for r in util],[5,1.4,1.3,1.3,1.3])))
    output.append(spec("Exact selected model settings","TASK-17–19","DEVELOPMENT SELECTION","Final training used locked model-family settings.",
        "Tam LightGBM trial ayarının küçültülmüş hassasiyetle ana sunumda, yüksek hassasiyetle burada yer aldığını belirtin.",
        "Model genişliği ile epoch sayısı nasıl seçildi?", "TabNet karşılaştırması iki önceden tanımlanmış mimariyi kapsar.","configs/perceptron_experiment_manifest.json","configs/lightgbm_experiment_manifest.json","configs/tabnet_experiment_manifest.json",TABLE+"lightgbm_optuna_trials.csv",
        table=saved_table(["Family","Selection","Frozen settings"],[
            ["Perceptron","P17-06 ROS","ROBUST_FALLBACK, eta0 0.01, L2, alpha 0.0001, 20 epochs"],
            ["LightGBM","Trial 15","400 rounds, lr 0.16058864706314954, depth 6, leaves 28, min child 10"],
            ["LightGBM","Trial 15","L1 0.010223451506475783, L2 0.024734656925457756, min split gain 0"],
            ["LightGBM","Trial 15","Subsample 0.8, subsample_freq 1, colsample_bytree 0.8"],
            ["TabNet","Medium","n_d 16, n_a 16, n_steps 3, sparsemax, 15 epochs"]],[1.6,2.25,7.75])))
    res=rows("final_test_resource_usage")
    output.append(spec("Training and inference resource audit","TASK-14, 17–23","CPU • HISTORICAL RUNS","Fit, historical stage runtime and inference describe different scopes.",
        "Sürelerin hepsinin nerede ölçüldüğünü belirtin. Full real B0 fit sürelerini primary TEST inference ile karıştırmayın.",
        "Proje toplam çalışma süresi nedir?", "Çakışan aşamalar ve yarıda kesilen koşular için toplam ölçülmedi. TASK22 RAM NOT_MEASURED.",FINAL+"FINAL_RESOURCE_USAGE.csv",TABLE+"final_test_resource_usage.csv",TABLE+"perceptron_resource_usage.csv",TABLE+"lightgbm_resource_usage.csv",TABLE+"tabnet_resource_usage.csv",
        table=saved_table(["Family","Real B0 full fit (s)","Primary TEST inference (s)","TRAIN stage run (s)"],
          [[fam,pick(fn,"experiment_id",rid)["fit_seconds"],next(x["seconds"] for x in res if x["stage"]=="TEST_INFERENCE" and x["candidate_id"].startswith(pre)),stage] for fam,fn,rid,pre,stage in [
             ("Perceptron","perceptron_resource_usage","P17-01_REAL_B0","PRIM_PERC","176.86"),("LightGBM","lightgbm_resource_usage","L18-01_REAL_B0","PRIM_LGBM","1,550.56"),("TabNet","tabnet_resource_usage","T19-01_REAL_B0","PRIM_TABN","3,655.99")]]),
        bottom="Historical locked TEST run: 47.25 s and 878.65 MiB peak process RAM across 10 candidates and paired bootstraps."))
    m=rows("final_test_model_metrics")
    short=["Primary Perceptron","Primary LightGBM","Primary TabNet","Majority Dummy","Real Perceptron","Real LightGBM","Real TabNet","No-Weather LightGBM","LightGBM ROS","TabNet SMOTENC"]
    for n, keys in enumerate([("macro_f1","accuracy","balanced_accuracy","macro_precision","macro_recall","weighted_f1"),("macro_ovr_roc_auc","weighted_ovr_roc_auc","macro_average_precision","macro_trapezoidal_pr_auc","multiclass_log_loss","zero_predicted_classes")]):
        output.append(spec(f"All ten TEST candidates ({n+1}/2)","TASK-21, 22","LOCKED TEST","All recorded summary metrics for the frozen candidate registry.",
             "Primary, controlled ve secondary candidate kimlikleri tam tabloda kayıtlı. Burada kısa etiketleri ve metrikleri birebir eşleştirin.",
             "Dummy PR-AUC ve AP neden birbirinden uzak?", "Sabit score trapezoid uç-nokta etkisi Macro PR-AUC 0,625 üretir. AP 0,25.",TABLE+"final_test_model_metrics.csv",FINAL+"VERIFIED_ERRATA.md",
             table=saved_table(["Candidate"]+list((["Macro F1","Accuracy","Bal. acc.","Macro P","Macro R","Wtd. F1"],["Macro ROC","Wtd. ROC","Macro AP","Trap. PR","Log loss","Zero classes"])[n]),
                 [[label]+[("N/A" if r[k]=="NOT_APPLICABLE" else f(r[k],6)) for k in keys] for label,r in zip(short,m)],[2.65,1.3,1.3,1.3,1.3,1.25,1.4]),
             bottom="First three rows are CV-selected primaries. Rows 4–8 are controlled references. Rows 9–10 are secondary development references."))
    r=rows("final_test_per_class_metrics")[:12]
    output.append(spec("Primary TEST per-class metrics","TASK-21","LOCKED TEST","Rare-class precision, recall and F1 remain low across the primary candidates.",
        "Severity 1 ve 4 hücrelerine odaklanın. Support gerçek sınıf sayısıdır. TP ve recall bağını gösterin.",
        "Nadir sınıflarda en düşük recall hangi durumda?", "Tam on aday ve bütün per-class ölçüler CSV’de yer alır.",TABLE+"final_test_per_class_metrics.csv",
        table=saved_table(["Family","Severity","Support","Precision","Recall","F1","ROC-AUC"],[[x["model_family"],x["severity_class"],x["support"]]+[f(x[k]) for k in ["precision","recall","f1","ovr_roc_auc"]] for x in r],[2,1.15,1.4,1.35,1.35,1.35,1.5])))
    comparisons=rows("final_test_paired_comparisons")
    output.append(spec("Paired bootstrap intervals","TASK-21, 22","LOCKED TEST","Paired resampling quantifies uncertainty in registered score differences.",
        "Aynı örneklem çekiminde iki modelin farkını ölçün. Satır-stratified ve haftalık blok resampling’in farkı bağımlılığı korumayla ilgilidir.",
        "No-Weather farkı kesin yükseliş mi?", "Haftalık blok aralığı sıfırı kapsıyor. Karşılaştırmalar yeni optimum aramak için kullanılmadı.",TABLE+"final_test_paired_comparisons.csv",
        table=saved_table(["Contrast (Macro F1)","Delta","Row 95% CI","Week block 95% CI"],
           [[x["comparison_label"].replace("Primary ","").replace("Sec ","").replace("w0.25","w.25"),f(x["observed_delta_macro_f1"],6),
             f(x["row_ci95_low"],5)+" to "+f(x["row_ci95_high"],5),f(x["block_ci95_low"],5)+" to "+f(x["block_ci95_high"],5)] for x in comparisons],[5,1.4,2.35,2.6]),
        bottom="1,000 paired replicates and 64 calendar weeks. Intervals compare predictions produced under the locked protocol."))
    output.append(spec("Error and explainability diagnostics","TASK-22, 23","TEST ERROR / VALIDATION EXPLANATIONS","Shared errors and grouped permutation answer distinct questions.",
        "Solda kilitli TEST’te üç modelin örtüşen hataları, sağda VALIDATION’da feature bundle permutation sonucu. Analiz kapsamlarını ayırın.",
        "Coğrafyanın permutation düşüşü neyi ölçer?", "Permutation ilişkili feature gruplarına ve seçilen veri dönemine duyarlıdır. TreeSHAP toplamsallığı margin ölçeğinde doğrulandı.",TABLE+"feature_bundle_permutation_importance.csv",TABLE+"lightgbm_shap_importance.csv",
        figures=[pic("error_analysis/12_model_agreement_and_shared_errors","TEST agreement"),pic("explainability/08_feature_bundle_importance","VALIDATION grouped permutation")],
        bottom="TreeSHAP sums matched raw margins within 3.20 × 10⁻¹⁴. Class-specific SHAP appears in the linked evidence registry."))
    output.append(spec("Compliance, reproducibility and errata","TASK-24, 25","DELIVERY AND DEFENSE","Fifteen rubric items pass, one is conditional and two await the oral defense.",
        "Eksiklik paydasını, Word raporu düzeltme notlarını ve donmuş aday manifestini gerektiğinde açın. Kod savunması için gerçek işlevleri rehberden seçin.",
        "Sonuçlar hangi dosyalardan tekrar doğrulanabilir?", "Canlı savunma, öğretim elemanı onayı ve not bu teslimle ölçülmedi.",FINAL+"ACADEMIC_COMPLIANCE_MATRIX.csv",FINAL+"VERIFIED_ERRATA.md",FINAL+"REPRODUCIBILITY_GUIDE.md",FINAL+"ORAL_DEFENSE_QA_EN_TR.md",
        columns=[("Rubric and reproducibility",["15 PASS, 1 CONDITIONAL, 2 PENDING_ORAL_DEFENSE","Verify frozen registry, predictions and report checksums","Use the 45-item bilingual defense bank and task manifests"]),("Verified reporting corrections",["One raw ID column. Seventeen raw columns sit outside the base predictor set.","TRAIN Severity 2 = 101,674 and Severity 3 = 43,079","IQR flags need validity evidence. Zero row overlap tests membership only."])],
        links=[("Original dataset paper","https://arxiv.org/abs/1906.05409"),("US Accidents release","https://www.kaggle.com/datasets/sobhanmoosavi/us-accidents")]))
    assert len(output)==18
    return output
