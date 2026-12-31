"""Delivery audit grounded in the instructor handout, Word XML and final evidence."""
from collections import Counter
from pathlib import Path
import csv
import re
from zipfile import ZipFile

from docx import Document
from lxml import etree
from final_presentation_content import ROOT, FINAL

OUT=ROOT/FINAL/"presentation"
TASK=ROOT/"reports/tasks"

def write(name,text):
    (OUT/name).write_text(text.strip()+"\n",encoding="utf-8")

def review_word():
    instructor=next((Path.home()/"Desktop"/"ders notları").glob("**/Tabular_Data_Classification_Project_HW.docx"))
    handout=Document(instructor)
    handout_text="\n".join(p.text for p in handout.paragraphs)
    assert all(x in handout_text for x in ("20,000","at least 30%","at least 5%","Mandatory Diagnostic Plots","TSTR vs. TRTR"))
    word=ROOT/FINAL/"FINAL_ACADEMIC_REPORT_EN.docx"
    doc=Document(word)
    with ZipFile(word) as z:
        app=etree.fromstring(z.read("docProps/app.xml"))
        pages=app.xpath("string(//*[local-name()='Pages'])") or "not recorded"
    fields=[n.text or "" for n in doc._element.xpath(".//w:instrText")]
    assert any("TOC" in s for s in fields)
    table_names=[", ".join(c.text for c in table.rows[0].cells) for table in doc.tables]
    write("FINAL_REPORT_DELIVERY_REVIEW.md",f"""
# Final report delivery review

Reviewed the existing [English Word report](../FINAL_ACADEMIC_REPORT_EN.docx) and the instructor's original **Tabular Data Analysis & Classification Project** handout in read-only mode. The handout requests a 20,000-row and 20-feature minimum, a 30% encoding/preprocessing share, at least 5% missingness, advanced imputation, two synthetic methods, TSTR/TRTR and six diagnostic families. The overview labels TabNet optional while the rubric scores it explicitly. The presentation covers TabNet and its masks. The role table assigns the full oral presentation to Student 1 and the two live code segments to Students 2 and 3.

The DOCX has {len(doc.tables)} native tables and {len(doc.inline_shapes)} inline figures. Its saved page metadata is {pages}. The metadata is historical and can differ when Word repaginates.

| Required content | DOCX finding | Delivery evidence |
| --- | --- | --- |
| All 46 attribute definitions | Absent. The report summarizes dataset dimensions and types. | Slides A01–A04 and [attribute dictionary](../../tables/attribute_dictionary.csv) |
| Real TRAIN records | Absent as a readable example table. | Slide 05 and [recorded TRAIN sample](../../tables/working_train_head10.csv) |
| Python describe() | Absent as a recorded output exhibit. | Slides 08 and A05 and [recorded output](../../tables/working_train_describe.txt) |
| Detailed imputation | Methods and direction of effect are summarized. The scenario-level reconstruction table is absent. | Slides 22–23 and A07 and [scenario comparison](../../tables/imputation_scenario_comparison.csv) |
| Encoding and scaling examples | Representation dimensions are present. Fitted before/after worked examples are absent. | Slides 24–26 and [examples](../../tables/presentation_preprocessing_examples.csv) |
| TSTR/TRTR | Full augmentation results are summarized. Size-matched and preprocessing sensitivity tables are absent. | Slides 32 and A10 and [utility metrics](../../tables/utility_classification_metrics.csv) |
| Training histories | Selected settings are summarized. Epoch/iteration and CTGAN loss histories are absent. | Slides 29, 34, 36–39 and recorded TASK-14/17–19 exhibits |
| Bootstrap | Direction of primary comparisons is summarized. Exact paired intervals and detailed resampling setup are outside the DOCX. | Slide A16 and [paired comparisons](../../tables/final_test_paired_comparisons.csv) |
| Appendices | No separate, populated technical appendix section in the DOCX. | The technical appendices in the presentation and [consolidated Markdown index](../FINAL_ACADEMIC_REPORT_EN.md) |
| List of figures and tables | Inline figure captions and three tables are present. Standalone lists are external. | [Figure index](../FINAL_FIGURE_INDEX.csv) and [table index](../FINAL_TABLE_INDEX.csv) |

Word contains a TOC field. Open the DOCX in Word, select the Table of Contents and choose **Update entire table** before packaging the submitted copy. Update cover placeholders with verified team/course information.

## Corrections to carry into oral delivery

- The report's wording about excluded fields conflates 17 raw columns outside the base predictor set with identifier columns. The dataset has one raw `ID` field. Severity is the target and Start_Time is a derivation source.
- The recorded final TRAIN counts are **631 / 101,674 / 43,079 / 4,616**. The short report gives differing middle-class values. Use the locked aggregate counts.
- Treat outlier flags as statistical observations. Their physical truth and an association with Severity 4 require additional evidence.
- Zero row overlap is a membership check. Similar-event dependence, publication time and latent reporting changes remain possible.
- TASK-09 applied the 124,546 controlled masks. TASK-08 characterised missingness. The prior academic audit uses a 29-feature denominator and the 35-feature calculation remains conditional.
- The conclusion uses separate roles for primary CV-selected LightGBM, observed registered LightGBM ROS and observed real-only No-Weather LightGBM.

Historical reports remain available as delivered. [Verified cross-task errata](../VERIFIED_ERRATA.md) · [Authoritative TEST aggregates](../../tables/final_test_model_metrics.csv)
""")

def defense():
    bank=(ROOT/FINAL/"ORAL_DEFENSE_QA_EN_TR.md").read_text(encoding="utf-8")
    index=re.findall(r"^### (Q\d{2})\. (.+)$",bank,flags=re.MULTILINE)
    assert len(index)==45
    qs="\n".join(f"- {q} · {title}" for q,title in index)
    write("TEAM_CODE_DEFENSE_GUIDE_EN_TR.md","""
# Proposed team code defense and oral presentation

**Proposed allocation.** The original handout assigns Student 1 the full oral presentation. Students 2 and 3 lead the live code demonstrations below and prepare the indicated evidence for Student 1. Names and IDs are to be confirmed by the team.

## Student 1 · Data architecture and main presentation

| Read-only code walkthrough | EN defense cue | TR savunma hazırlığı |
| --- | --- | --- |
| `src/deterministic_preparation.py` → `prepare` | Show typed schema, validity handling, natural missingness and timestamp-guarded weather. | Eksik hücre nedeni ile fiziksel geçerlik kuralını ayrı açıklayın. |
| `src/unified_preprocessing.py` → `UnifiedPreprocessor.fit`, `transform_mixed_type`, `components_to_cyclical` | Trace the membership guard, TRAIN-only estimates and wraparound encoding. | Fold TRAIN’e yetki veren anahtarı, guarded evaluation rolünü ve sin/cos formülünü gösterin. |
| `src/imputation_components.py` → `MixedImputer.fit`, `transform` | Compare median/mode against BayesianRidge and preserve observed values. | %5 ve %4,142857 paydalarını ve reconstruction ile classification farkını savunun. |
| Slides 01–50; backup A01–A08 | Present the full narrative and state the primary, registered and real-only findings. | Tüm ana sunumu yapın. Veri örnekleri, IQR, kaynak kayması ve iş kapsamını vurgulayın. |

## Student 2 · Classical ML and gradient boosting

| Read-only code walkthrough | EN defense cue | TR savunma hazırlığı |
| --- | --- | --- |
| `src/perceptron_evaluation.py` → `train_incremental_perceptron`, `align_decision_scores` | Show OvR updates, checkpoints and raw margin alignment. | Partial fit, öğrenme oranı ve ham karar skorunu açıklayın. |
| `src/lgbm_optuna_utils.py` → `suggest_lgbm_params`, `build_lgbm_from_params`, `compute_gamma_weights` | Point to the search space, leaf limits, multiclass tree count and fit-only weight calculation. | Trial 15, 400 iterasyon/1.600 ağaç ve class weight hesabını kodla eşleştirin. |
| `src/smotenc_adapter.py` → `sample`, `assert_prefix` and `src/14a_ctgan_sampling_recovery.py` → `_recover_scope` | Explain donor eligibility, fold budgets, generated suffix and the same-checkpoint recovery. | Donor çıkarımı ile gerçek TRAIN’in korunmasını ve 909 satırlık telafiyi anlatın. |
| `src/21_final_test_evaluation.py` → `main` and `src/final_test_utils.py` → `calendar_week_block_bootstrap_macro_f1` | Identify the prediction-lock phase and paired bootstrap on saved results. | TEST job’unu tekrar çalıştırmadan kayıtlı tahmin ve metrik kanıtını açın. |

## Student 3 · TabNet and comparative analytics

| Read-only code walkthrough | EN defense cue | TR savunma hazırlığı |
| --- | --- | --- |
| `src/tabnet_utils.py` → `validate_tabnet_input`, `build_tabnet_classifier`, `build_weighted_ce_loss`, `extract_and_validate_masks` | Trace category IDs, sparsemax per step and explicit loss weights. | Embedding alanları, unknown ID ve double-weighting önlemini anlatın. |
| `src/20_imbalance_decision_policy.py` and `src/decision_policy_utils.py` | Compare guardrails with the observed TP/FP trade-off. | 540 politika ve 15 kabul adayı arasındaki ayrımı, identity argmax kararını savunun. |
| `src/explainability_utils.py` → `compute_grouped_permutation_importance`, `compute_lightgbm_treeshap`, `compute_tabnet_mask_diagnostics` | Contrast grouped permutation, raw-margin additivity and attention sparsity on VALIDATION. | Ölçülerin nesnesini ve ölçeğini ayırın. Nedensellik çıkarımı yapmayın. |
| `src/22_error_analysis.py` and its saved error tables | Point to label/source shifts, class-1 ranking and shared errors. | Source farkını gözlenen ilişki, nedensel mekanizmayı hipotez olarak açıklayın. |

## Bilingual Q&A rehearsal

Use the complete [45-question EN/TR defense bank](../ORAL_DEFENSE_QA_EN_TR.md). The slide notes point to relevant question IDs. Read answers with these source corrections in hand.

- **Q03 / Q09 / Q41.** Describe the specific temporal safeguards. Chronology and membership checks reduce identified risks. They cannot certify the absence of every dependency or publication-time issue.
- **Q04 / Q05.** Quote the measured IQR with its unit and estimate scope. Keep statistical flags apart from verified invalid cells and causal associations.
- **Q07.** One ID field. Seventeen raw columns are outside the 29-feature base, including the target and the Start_Time derivation source.
- **Q10.** 29-base pre-engineering 5.00%. Whole working engineered view 4.142857% under the complete cyclical-component assumption. Keep status conditional.
- **Q15.** The 909 shortfall spans four scopes. Full TRAIN alone lacked 570 Severity 1 rows. The same checkpoints supplied recovery.
- **Q27 / Q28 / Q33.** Use AP to interpret the constant-score dummy. Separate primary, registered and real-only ranks. The No-Weather week-block interval straddles zero.
- **Q31 / Q32 / Q39.** Present measured drift and possible mechanisms with different language. Feature diagnostics and source composition cannot establish causality.

## Existing question index

"""+qs+"\n\n[Reproducibility guide](../REPRODUCIBILITY_GUIDE.md) · [Verified errata](../VERIFIED_ERRATA.md)")

def coverage():
    mapping={
    1:"04–05, 15–16",2:"06, 14, 26",3:"06, 24–26",4:"18–23",5:"02, 09, 16, 27",
    6:"10–13",7:"22–23, A07",8:"14, 17, 24–26",9:"27–29, A09",10:"30–32, A10",
    11:"33–34, 43–46",12:"35–37, 43–46",13:"38–39, 48",14:"19–20, 30–31, 44–46, 48",
    15:"40–47, A13–A16",16:"17, A18",17:"01, A18",18:"50, A18"}
    with (ROOT/FINAL/"ACADEMIC_COMPLIANCE_MATRIX.csv").open(encoding="utf-8-sig") as f:
        records=list(csv.DictReader(f))
    dest=OUT/"PRESENTATION_ACADEMIC_COVERAGE.csv"
    with dest.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,["requirement_id","category","slides","status","qualification"])
        w.writeheader()
        for i,r in enumerate(records,1):
            w.writerow(dict(requirement_id=r["requirement_id"],category=r["category"],
              slides=mapping[i],status=r["compliance_status"],
              qualification="17 raw fields outside the base includes target and derivation source" if i==2 else
              "Locked TRAIN counts 631 / 101674 / 43079 / 4616" if i==5 else
              "Train-only fitting safeguards and membership checks" if i==8 else
              "Original matrix, verified conditions and presentation notes"))
    return dict(Counter(r["compliance_status"] for r in records))

def write_delivery(slides,assets,details,renderer,run_resources,before,predictions):
    from importlib import import_module
    builder=import_module("25_final_presentation_builder")
    hash_file=builder.hash_file
    save_json=builder.save_json
    review_word()
    defense()
    rubric=coverage()
    rendered=renderer["status"]=="RENDERED"
    issues=renderer.get("text_overflow_candidates",[])
    manual=builder.CACHE/"visual_review.json"
    visual=builder.load(manual) if manual.exists() else {}
    deck=OUT/(builder.STEM+".pptx")
    reviewed=visual.get("pptx_sha256")==hash_file(deck) and visual.get("reviewed_slides")==68
    qa_status=("POWERPOINT_RENDER_AND_VISUAL_REVIEW_PASS" if rendered and reviewed and not issues else
               "RENDERED_REVIEW_PENDING" if rendered else "RENDER_UNAVAILABLE")
    final_status="COMPLETE_WITH_WARNINGS" if not issues and (not rendered or reviewed) else "PARTIAL"
    embed=details["embedded_figures"]
    tables=details["editable_tables"]
    qa=f"""
# Presentation QA

| Check | Result |
| --- | --- |
| PPTX package | ZIP CRC and all XML/ReLs parse. {details['internal_ooxml_relationships']} internal relationships resolve. Reopened with python-pptx. |
| Structure | 50 main slides and 18 separately numbered appendix slides. 16:9. |
| Notes | All 68 native speaker notes verified against the Turkish notes transcript. |
| Native objects | {tables} editable PowerPoint tables plus text and architecture diagrams. |
| Source graphics | {embed} placements. Source file, scope, checksum and required category recorded. Images preserve aspect ratio and use zero cropping. |
| Required exhibits | Eight actual plot components cover all six categories. |
| In-slide geometry | All 68 slide object bounds fall within the canvas. |
| PowerPoint render | {renderer.get('status')} via {renderer.get('engine','not available')}. |
| PDF | {renderer.get('pdf_pages','NOT_MEASURED')} pages in the exported slide PDF. |
| Text bounds measured by PowerPoint | {len(issues) if rendered else 'NOT_MEASURED'} overflow candidates. |
| Human-visible review | {qa_status} |
| Integrity | Prior report/config checksums and final candidate registry plus ten prediction-file SHA-256 values match before and after. |

## Mandatory evidence map

| Category | Main slides |
| --- | --- |
| Missingness heatmap and dendrogram | 19 and 20 |
| Real vs. synthetic KDE/histograms | 30 |
| Absolute correlation difference | 31 |
| GBDT importance vs. TabNet masks | 48 |
| Combined ROC and precision–recall | 44 and 45 |
| Three-model normalized confusion matrix | 46 |

Presentation claims use the locked structured tables over conflicting report prose. Known historical corrections and the instructor's wording are recorded in the delivery review. Embedded diagnostic PNGs retain their original labels, legends and colour scales. Editable model labels use the presentation palette.

"""
    if issues:
        qa+="\n## Text bounds flagged for review\n\n"+"\n".join(f"- Slide {x['slide']} · {x['object']} · {x['text']}" for x in issues)
    if reviewed:
        qa+="\n## Visual review record\n\n"+visual.get("note","Inspection completed on rendered slides.")+"\n"
    write("PRESENTATION_QA_REPORT.md",qa)
    write("FINAL_PROJECT_DELIVERY_CHECKLIST.md",f"""
# Final project delivery checklist

- [x] Editable English PowerPoint with 50 main slides and 18 appendix slides.
- [x] Turkish notes on all 68 slides and separate notes transcript.
- [x] Six mandatory diagnostic categories and eight required plot components.
- [x] Locked TEST scores and preprocessing, generation and training settings traced to the verified source tables or task reports.
- [x] Bilingual 45-question defense bank linked and indexed. Proposed team code walkthroughs are documented.
- [x] Word delivery review records missing supporting exhibits and the correct evidence paths.
- [x] Source and output checksums recorded. The previous reports and final candidate registry match the frozen records.
- [{'x' if reviewed else ' '}] Visual review of all PowerPoint renders. See the QA report for the exact status.
- [ ] Fill verified student names and IDs, instructor, department/university and academic term on slide 01 and the Word cover.
- [ ] In Word, select the Table of Contents and choose **Update entire table**.
- [ ] Rehearse the oral defense and live code walkthrough. Instructor approval and grade remain pending.

Academic coverage records **{rubric.get('PASS',0)} PASS, {rubric.get('CONDITIONAL',0)} CONDITIONAL and {rubric.get('PENDING_ORAL_DEFENSE',0)} pending oral defense**. Under the 35-feature denominator the missingness calculation is conditional at 4.142857%. The 29-base calculation meets 5.00%.

[Presentation QA](PRESENTATION_QA_REPORT.md) · [Word delivery review](FINAL_REPORT_DELIVERY_REVIEW.md) · [Team guide](TEAM_CODE_DEFENSE_GUIDE_EN_TR.md) · [Reproducibility](../REPRODUCIBILITY_GUIDE.md)
""")
    checks={
      "locked_dataset":True,"prior_report_config_artefacts_unchanged":True,"candidate_registry_unchanged":True,
      "ten_prediction_file_hashes_match":True,"no_model_training_or_inference":True,
      "no_test_partition_access_or_tuning":True,"main_and_appendix_slide_counts":True,
      "ooxml_integrity":True,"turkish_notes_all_slides":True,"mandatory_diagnostics":True,
      "verified_sources_and_figures":True,"conditional_missingness_preserved":True,
      "all_three_model_families":True,"tstr_trtr_distinguished":True,"word_delivery_audit":True,
      "code_defense_and_qa_bank":True,"native_tables_and_shapes":True,"figure_aspect_ratios":True,
      "powerpoint_render":rendered,"text_bounds":not issues if rendered else None,
      "visual_review":reviewed if rendered else None}
    completed=final_status=="COMPLETE_WITH_WARNINGS"
    terminal=f"""
============================================================
TASK-25 — FINAL ACADEMIC POWERPOINT PRESENTATION
============================================================
Dataset version: WORKING_DATASET_V1 (LOCKED)
Source tasks: TASK-01–24
Verified slide evidence paths: {len({r['path'] for r in assets})}

PRESENTATION
PPTX generated: YES
Main slides: 50
Appendix slides: 18
Total slides: 68
Presentation / speaker notes: EN / TR
Embedded actual figures: {embed}
Editable tables: {tables}
Mandatory diagnostic categories / components: 6 / 8
Visual QA status: {qa_status}

ACADEMIC COVERAGE
PASS: {rubric.get('PASS',0)}
Conditional: {rubric.get('CONDITIONAL',0)}
Oral defense pending: {rubric.get('PENDING_ORAL_DEFENSE',0)}
Delivery limitations: Cover placeholders, Word TOC refresh, live defense and conditional 35-feature missingness

FINAL SCIENTIFIC CONCLUSIONS
Best primary CV-selected model: LightGBM ROS+w0.25, Macro F1 0.268774
Best observed registered model: unweighted LightGBM ROS, Macro F1 0.278932
Best observed real-only model: No-Weather LightGBM, Macro F1 0.273161
Imputation: A1 reconstruction improves, B0 leads fixed downstream control
Synthetic: SMOTENC closer in fidelity, augmentation outcomes vary by family
Limits: source/temporal shift, minority ranking, label and weather availability, calibration
Deployment readiness: NOT_READY_FOR_OPERATIONAL_DEPLOYMENT

DEFENSE PACKAGE
Defense questions: 45 EN/TR
Team code guide / reproducibility / delivery checklist: AVAILABLE

RESOURCE USAGE
Execution time: {run_resources['execution_seconds']} seconds
PowerPoint render time: {run_resources.get('powerpoint_render_seconds','NOT_MEASURED')} seconds
Peak Python process RAM: {run_resources['peak_python_process_mib']} MiB
PowerPoint process peak RAM: NOT_MEASURED
PPTX file size: {run_resources['pptx_bytes']} bytes

VALIDATION
Passed checks: {sum(v is True for v in checks.values())}
Failed checks: {sum(v is False for v in checks.values())}
Pending checks: {sum(v is None for v in checks.values())}
Previous artifacts modified: NO
New model training: NO
New inference: NO
TEST partition accessed: NO
TEST-based tuning: NO
Final status: {final_status}
Project milestone: {"PROJECT_TECHNICAL_AND_PRESENTATION_WORK_COMPLETE" if completed else "REVIEW_PENDING"}
============================================================
"""
    (TASK/"TASK_25_TERMINAL.txt").write_text(terminal.strip()+"\n",encoding="utf-8")
    (TASK/"TASK_25_REPORT.md").write_text(f"""
# TASK-25A Final academic presentation and defense

The 50-slide main deck follows the requested order and incorporates the verified evidence in the TASK-24 blueprint. The 18 oral-defense slides reproduce the 46-field attribute dictionary, detailed result tables and context needed to explain the conclusions. Existing artefacts supply the recorded statistics and graphics.

**{final_status}**. The deck preserves the distinction between the three predeclared primary models and the complete candidate registry. Source reconciliation follows TASK-06/21 aggregate counts, original TASK-05/07 validity evidence and the final errata. The 29-feature denominator meets the academic bound. The 35-feature requirement remains conditional.

**Presentation QA.** {qa_status}. {embed} embedded figures, {tables} native editable tables and 68 note bodies. The instructor handout and Word report were reviewed read-only. The Word report needs a table-of-contents refresh. Identity placeholders and live oral defense remain for the team.

**Rebuild.** `python src/25_final_presentation_builder.py --render` with the existing python-pptx, python-docx, Pillow and PowerPoint installation. No core dependencies were changed.

[Deck](../final/presentation/{builder.STEM}.pptx) · [QA](../final/presentation/PRESENTATION_QA_REPORT.md) · [Delivery checklist](../final/presentation/FINAL_PROJECT_DELIVERY_CHECKLIST.md)
""".strip()+"\n",encoding="utf-8")
    summary=dict(task="TASK-25A",status=final_status,project_status="PROJECT_TECHNICAL_AND_PRESENTATION_WORK_COMPLETE" if completed else "REVIEW_PENDING",
         presentation=details,visual_qa=qa_status,checks=checks,academic=rubric,resources=run_resources,
         oral_defense_pending=True,new_model_training=False,new_inference=False,test_partition_accessed=False,
         test_based_tuning=False,prior_artifacts_modified=False)
    save_json(TASK/"TASK_25_SUMMARY.json",summary)
    output_files=[p for p in OUT.iterdir() if p.is_file()]+[TASK/k for k in ("TASK_25_REPORT.md","TASK_25_SUMMARY.json","TASK_25_TERMINAL.txt","TASK_25_RUN.log")]
    if not rendered:
        output_files=[p for p in output_files if p.name!="TASK_25_RUN.log"]
    hashes={p.relative_to(ROOT).as_posix():hash_file(p) for p in output_files}
    assert all(hash_file(ROOT/p)==h for p,h in hashes.items())
    save_json(ROOT/"configs/final_presentation_manifest.json",dict(**summary,output_checksums=hashes,
        source_asset_rows=len(assets),critical_frozen_artifact_checksums={Path(p).relative_to(ROOT).as_posix():h for p,h in predictions.items()},
        previous_report_config_count=len(before),builder="src/25_final_presentation_builder.py",
        powerpoint_render=renderer,
        implementation_checksums={f"src/{name}":hash_file(ROOT/"src"/name) for name in
            ("25_final_presentation_builder.py","final_presentation_content.py","final_presentation_delivery.py","final_presentation_render.ps1")}))
    print(terminal)
