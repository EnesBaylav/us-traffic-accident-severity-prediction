# TASK-22 Presentation Notes — Error Analysis, Temporal Shift & Conclusions

## Slide 1: Error Analysis — Where Models Fail on Locked TEST
- Primary LightGBM (`0.2688`) beats TabNet (`0.2565`) and Perceptron (`0.1764`), yet **all three models miss >98% of Severity 1** traffic-impact records (`n=944`) and share `9,162` (`18.3%`) common errors.
- Dominant errors are majority-class spillover (`2->3`, `2->4`) and minority collapse into Severity 2 (`1->2`, `3->2`, `4->2`).
- Use [01_top_misclassification_pairs.png](../figures/error_analysis/01_top_misclassification_pairs.png) and [12_model_agreement_and_shared_errors.png](../figures/error_analysis/12_model_agreement_and_shared_errors.png).

## Slide 2: Temporal & Source Distribution Shift (2016–2023)
- Label distribution shifts sharply from TRAIN to TEST (TVD=0.2537 (JSD_base2=0.3050); Sev2 67.8%->91.7%, Sev3 28.7%->4.0%, Sev1 0.42%->1.89%), alongside major Source mix shift (TRAIN={'Source1': 27.4633, 'Source2': 70.9247, 'Source3': 1.612} -> TEST={'Source1': 88.122, 'Source2': 11.058, 'Source3': 0.82}).
- Severity 1 ranking degrades from VALIDATION to TEST (Sev1 ROC-AUC VAL->TEST: LGBM 0.708->0.433, TabNet 0.769->0.495), proving that **ranking failure under temporal shift** — not just argmax thresholding — drives Severity 1 collapse.
- Use [02_temporal_class_distribution_shift.png](../figures/error_analysis/02_temporal_class_distribution_shift.png), [05_source_specific_error_analysis.png](../figures/error_analysis/05_source_specific_error_analysis.png), and [11_severity1_score_distribution_shift.png](../figures/error_analysis/11_severity1_score_distribution_shift.png).

## Slide 3: Reliability, Contextual Errors & Business Conclusion
- Uncalibrated probabilities show overconfidence on minority errors; No-Weather LightGBM (`0.2732`) matches/slightly edges Weather LightGBM (`0.2691`) under heavy timestamp masking.
- **Business Takeaway:** Suitable for retrospective transportation analytics and research benchmarking ONLY — **NOT ready for operational deployment** or safety-critical dispatch.
- Use [07_weather_missingness_and_classification_errors.png](../figures/error_analysis/07_weather_missingness_and_classification_errors.png) and [10_reliability_diagrams.png](../figures/error_analysis/10_reliability_diagrams.png).
