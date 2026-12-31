# TASK-23 Presentation Notes & Oral Defense Q&A (EN / TR)

## English Slide Notes — "What the Models Look At"
- **Core Message:** Both LightGBM and TabNet rely heavily on **geography (`Start_Lat`, `Start_Lng`, `State`)** and **roadway context (`Traffic_Signal`, `Crossing`)**, but **LightGBM spreads gain across many features while TabNet's sparsemax masks select very few active features per decision step** (~S0:91.7%(2.9 active), S1:92.5%(2.6 active), S2:89.5%(3.7 active)).
- **Key Visual:** [06_gbdt_feature_importance_vs_tabnet_masking.png](../figures/explainability/06_gbdt_feature_importance_vs_tabnet_masking.png) ("GBDT Feature Importance vs. TabNet Sequential Attention Masks").
- **Bundle Takeaway:** Permuting **Geography** causes the largest Macro F1 drop across models, whereas permuting all 9 **Weather** features has a much smaller effect — matching our No-Weather LightGBM control result.

## Türkçe Sunum Notları — "Modeller Neye Bakıyor?"
- **Ana Mesaj:** LightGBM ve TabNet birlikte **coğrafi konum (`Start_Lat`, `Start_Lng`, `State`)** ve **yol niteliklerine (`Traffic_Signal`, `Crossing`)** dayanır; ancak **LightGBM önemini birçok özelliğe yayarken TabNet her karar adımında çok az sayıda özelliği seçer** (yüksek sparsemax seyrekliği).
- **Görsel:** [06_gbdt_feature_importance_vs_tabnet_masking.png](../figures/explainability/06_gbdt_feature_importance_vs_tabnet_masking.png) ve [08_feature_bundle_importance.png](../figures/explainability/08_feature_bundle_importance.png).
- **Yorum Sınırı:** Özellik önemi ve SHAP değerleri nedensellik (causality) değildir; tüm açıklamalar TEST sızıntısını önlemek için yalnızca kilitli VALIDATION üzerinde hesaplanmıştır.

## Sözlü Savunma Soruları ve Kısa Cevaplar (Oral Defense Q&A)
1. **Soru: Neden SHAP ve permutation analizini TEST yerine VALIDATION üzerinde yaptınız?**  
   *Cevap:* TASK-21'de kilitlenen TEST seti yalnızca tek seferlik nihai değerlendirme içindir. TEST üzerinde yeni inference veya özellik permütasyonu yapılmayarak veri sızıntısı ve post-hoc yanlılık önlenmiştir.
2. **Soru: LightGBM Gain ile TabNet Attention Mask doğrudan aynı birimde karşılaştırılabilir mi?**  
   *Cevap:* Hayır. Gain ağaç bölünmelerindeki kayıp azalmasını, TabNet maskeleri ise adım bazlı sparsemax seçim ağırlıklarını ölçer. Bu yüzden ortak performans-temelli kıyaslama için **grouped Macro F1 permutation importance** ekledik.
3. **Soru: Hava durumu özellikleri neden beklenenden daha az etkili çıktı?**  
   *Cevap:* Kaza sonrası kaydedilen (`AFTER_START`) veya zaman damgası bilinmeyen hava verileri sızıntıyı önlemek için maskelendiğinden gözlemlenen hava verisi eksiktir; ayrıca coğrafi/yol özellikleri trafik etkisi üzerinde daha baskın sinyal taşımaktadır. Bu nedensel bir kanıt değil, kontrollü gözlemdir.
