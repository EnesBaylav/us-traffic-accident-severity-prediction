"""Regenerate the academic defense deck with a distinct editable layout."""
from argparse import ArgumentParser
from importlib import import_module
import re
import time

from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches
from final_presentation_content import ROOT, TITLE, main_slides, appendices

original = import_module("25_final_presentation_builder")
OUT = ROOT / "reports/final/presentation/rebuilt"
CACHE = ROOT / ".cache/task25_rebuilt"
STEM = "US_TRAFFIC_ACCIDENT_SEVERITY_FINAL_PRESENTATION_EN_REBUILT"
W, H = original.W, original.H
NAVY, INK, TEAL, BLUE, MUTE, LINE, WHITE, PALE, ORANGE = (
    original.NAVY, original.INK, original.TEAL, original.BLUE,
    original.MUTE, original.LINE, original.WHITE, original.PALE, original.ORANGE
)
txt, rect, image = original.txt, original.rect, original.image
GROUPS = [(5,"01","DATA"),(13,"02","QUALITY"),(23,"03","PREPARATION"),
          (32,"04","SYNTHETIC DATA"),(41,"05","MODELS"),(46,"06","FINAL TEST"),
          (50,"07","INTERPRETATION")]


def marker(slide, index, source):
    """Use a small navigation rail separate from data exhibits."""
    phase = next(((n,label) for end,n,label in GROUPS if index <= end), ("A","APPENDIX"))
    number = f"{index:02d}" if index <= 50 else f"A{index-50:02d}"
    rect(slide, .00, 0, .085, H, TEAL)
    rect(slide, .58, 7.01, 12.17, .012, LINE)
    txt(slide,.59,7.12,11.2,.25,f"{source['task']}   /   {source['scope']}",10,MUTE)
    txt(slide,12.05,7.09,.68,.27,number,12,NAVY,True,PP_ALIGN.RIGHT)
    if index > 1:
        txt(slide,.60,.25,5.0,.25,f"{phase[0]}  /  {phase[1]}",11,TEAL,True)
        for i in range(7):
            rect(slide,10.53+i*.315,.31,.235,.035,
                 TEAL if phase[0]==f"{i+1:02d}" else LINE)


def cover(slide):
    rect(slide,.59,.55,12.15,.53,NAVY)
    txt(slide,.80,.68,11.65,.26,"DATA SCIENCE  /  FINAL PROJECT",13,WHITE,True)
    txt(slide,.59,1.45,12.0,.82,"US Traffic Accident Severity Prediction",34,NAVY,True)
    txt(slide,.60,2.42,11.75,1.18,
        "A Comparative Study of Missing Value Imputation, Synthetic Data Generation, Machine Learning and Temporal Generalization",
        25,INK)
    rect(slide,.60,4.09,12.12,.035,TEAL)
    txt(slide,.60,4.42,5.8,1.83,
        "[Department / University]\nCourse: Data Science\nInstructor: [Name]\nAcademic term: [Term]",18)
    txt(slide,7.20,4.42,5.42,1.83,
        "[Student 1 Name / ID]\n[Student 2 Name / ID]\n[Student 3 Name / ID]",18)


def bullets(slide,x,y,width,items,step=.82,size=18):
    for index,item in enumerate(items):
        position=y+index*step
        rect(slide,x,position+.125,.083,.083,TEAL)
        txt(slide,x+.205,position,width-.23,step-.025,item,size)


def two_columns(slide,source):
    panels=source["columns"]
    for index,(heading,items) in enumerate(panels):
        x=.60+index*6.17
        rect(slide,x,2.14,5.94,.56,PALE)
        txt(slide,x+.16,2.245,5.57,.38,heading,20,NAVY,True)
        lines = [
            item.replace("Mask nine weather fields when timestamp follows the start or is unknown",
                         "Mask nine weather fields if the timestamp\nfollows the start or is unknown")
            for item in items
        ]
        bullets(slide,x+.15,2.94,5.73,lines,step=.83 if len(lines)>3 else .94,size=18)


def machine_flow(slide,values,top=2.65,compact=False):
    column=12.13/len(values)
    height=.69 if compact else 1.56
    for j,value in enumerate(values):
        xpos=.60+j*column
        rect(slide,xpos,top,column-.23,height,PALE)
        rect(slide,xpos,top,column-.23,.042,TEAL)
        if not compact:
            txt(slide,xpos+.13,top+.18,column-.5,.26,f"{j+1:02d}",12,TEAL,True)
        txt(slide,xpos+.13,top+(.16 if compact else .57),column-.51,
            .48 if compact else .88,value,13 if compact else 17,NAVY,True)
        if j<len(values)-1:
            arrow=slide.shapes.add_shape(MSO_SHAPE.CHEVRON,Inches(xpos+column-.19),
                  Inches(top+height/2-.08),Inches(.145),Inches(.16))
            arrow.fill.solid()
            arrow.fill.fore_color.rgb=original.color(TEAL)
            arrow.line.fill.background()


def result_flags(slide,index):
    entries={
      21:[("5.00%","29-feature denominator"),("4.142857%","35-feature conditional rate")],
      23:[("0.883349","A1 reconstruction NRMSE"),("0.311848","B0 validation Macro F1")],
      32:[("0.312788","SMOTENC augmentation"),("0.310250","Matched ROS control")],
      43:[("0.268774","Primary LightGBM"),("0.278932","Registered LightGBM ROS"),("0.273161","Real-only No-Weather")],
    }.get(index,())
    if not entries:
        return
    col=11.96/len(entries)
    for i,(value,label) in enumerate(entries):
        x=.68+col*i
        rect(slide,x,4.70,col-.17,1.30,PALE)
        txt(slide,x+.19,4.85,col-.48,.54,value,26,TEAL,True)
        txt(slide,x+.19,5.49,col-.43,.39,label,15,NAVY)


def figure_layout(slide,index,source):
    figures=source["figures"]
    annotations=source.get("side")
    if index == 47:
        annotations = [line.replace("Source1 ", "Source 1\n", 1) for line in annotations]
    if index in [19,20,31,44,45]:
        annotations={
          19:["The strongest co-missingness appears within weather fields.",
              "The guard masks multiple fields when the observation time is unsuitable."],
          20:["Read leaf proximity as similarity between missing-data patterns.",
              "Comparing natural and guarded views exposes weather-block dependence."],
          31:["SMOTENC: 0.02681 mean absolute Pearson difference.",
              "CTGAN Extended mean difference: 0.09315."],
          44:["Read each panel as one class versus the rest.",
              "Perceptron supplies raw margins. The tree and deep models supply probabilities."],
          45:["At rare-class prevalence, even modest false-positive rates can depress precision.",
              "Average Precision and trapezoidal PR-AUC use different summaries."],
        }[index]
    plot_w=8.78 if annotations else 12.14
    top=1.90
    bottom=5.64 if source.get("flow") else (6.35 if source.get("bottom") else 6.79)
    for j,(path,caption) in enumerate(figures):
        width=plot_w/len(figures)
        reserve=.29 if len(figures)>1 else .03
        image(slide,ROOT/path,.60+j*width,top,width-.11,bottom-top-reserve)
        if len(figures)>1:
            txt(slide,.64+j*width,bottom-.25,width-.19,.26,caption,11,MUTE,False,PP_ALIGN.CENTER)
    if annotations:
        rect(slide,9.56,2.12,3.17,3.98 if len(annotations)<5 else 4.37,PALE)
        txt(slide,9.72,2.27,2.85,.34,"Reading the evidence",15,TEAL,True)
        bullets(slide,9.72,2.78,2.86,annotations,
                step=.56 if len(annotations)>5 else (.71 if len(annotations)>3 else 1.18),
                size=13.5 if len(annotations)>3 else 16)
    if source.get("flow"):
        machine_flow(slide,source["flow"],top=5.76,compact=True)


def render_slide(slide,index,source):
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb=original.color(WHITE)
    marker(slide,index,source)
    if source.get("cover"):
        cover(slide)
        return
    txt(slide,.59,.65,12.14,.59,source["title"],32,NAVY,True)
    txt(slide,.60,1.35,12.13,.50,source["summary"],17,MUTE)
    if source.get("figures"):
        figure_layout(slide,index,source)
    elif source.get("table"):
        original.table(slide,source["table"],top=2.02)
        result_flags(slide,index)
    elif source.get("terminal"):
        original.recorded_console(slide,source["terminal"])
    elif source.get("columns"):
        two_columns(slide,source)
    elif source.get("flow"):
        machine_flow(slide,source["flow"])
    for i,(label,url) in enumerate(source.get("links",[])):
        link=txt(slide,.63,6.12+i*.28,11.88,.25,label,12,BLUE,True)
        link.text_frame.paragraphs[0].runs[0].hyperlink.address=url
    if source.get("bottom"):
        top=6.50 if source.get("figures") else 6.42
        height=.45 if source.get("figures") else .52
        if index==50:
            rect(slide,.61,6.20,12.08,.60,NAVY)
            txt(slide,.81,6.33,11.6,.34,source["bottom"],17,WHITE,True)
        else:
            txt(slide,.62,top,12.18,height,source["bottom"],12 if source.get("figures") else 14,
                ORANGE if index==49 else NAVY,True)


def specifications():
    slides=main_slides()+appendices()
    assert len(slides)==68
    assert {s["mandatory"]:i for i,s in enumerate(slides,1) if "mandatory" in s}==original.REQ
    return slides


def build():
    started=time.perf_counter()
    OUT.mkdir(parents=True,exist_ok=True)
    CACHE.mkdir(parents=True,exist_ok=True)
    slides=specifications()
    prs=Presentation()
    prs.slide_width=Inches(W)
    prs.slide_height=Inches(H)
    prs.core_properties.title=TITLE
    prs.core_properties.subject="Rebuilt academic presentation"
    note_md=["# Türkçe konuşmacı notları",""]
    for i,spec in enumerate(slides,1):
        slide=prs.slides.add_slide(prs.slide_layouts[6])
        render_slide(slide,i,spec)
        note=original.notes(spec,i)
        slide.notes_slide.notes_text_frame.text=note
        number=f"{i:02d}" if i<=50 else f"A{i-50:02d}"
        note_md.extend([f"## {number} · {spec['title']}","",note,""])
    draft=CACHE/(STEM+".pptx")
    prs.save(draft)
    stats=original.verify_package(draft,slides)
    assert stats["embedded_figures"]==20 and stats["editable_tables"]==33
    draft.replace(OUT/(STEM+".pptx"))
    (OUT/"CONUSMACI_NOTLARI_TR.md").write_text("\n".join(note_md),encoding="utf-8")
    original.csv_write(OUT/"PRESENTATION_ASSET_REGISTRY.csv",original.asset_records(slides))
    original.save_json(CACHE/"build.json",dict(seconds=round(time.perf_counter()-started,3),**stats))
    print("Fresh PowerPoint created with 50 main slides and 18 appendix slides.")


def finalize():
    slides=specifications()
    deck=OUT/(STEM+".pptx")
    pdf=OUT/(STEM+".pdf")
    stats=original.verify_package(deck,slides)
    receipt=original.load(CACHE/"powerpoint_render.json")
    assert receipt["pptx_sha256"].lower()==original.hash_file(deck)
    assert receipt["slides"]==68 and not receipt["text_overflow_candidates"], receipt
    pages=len(re.findall(rb"/Type\s*/Page\b",pdf.read_bytes()))
    assert pages==68
    review=original.load(CACHE/"visual_review.json")
    assert review["pptx_sha256"]==original.hash_file(deck)
    for path,checksum in original.load(ROOT/"configs/final_presentation_manifest.json")["output_checksums"].items():
        assert original.hash_file(ROOT/path)==checksum, path
    report=f"""# Rebuilt presentation QA

A new PowerPoint package was generated from the verified slide specifications and project artefacts.

- 50 main slides and 18 separately numbered appendix slides in 16:9.
- 68 native Turkish speaker notes. The standalone transcript matches the deck.
- {stats['editable_tables']} editable tables, native text and editable method diagrams.
- {stats['embedded_figures']} original image placements. Six mandatory categories contain eight plot components.
- No image cropping or aspect ratio changes. Source paths, scopes and checksums are in the accompanying registry.
- PowerPoint rendered all 68 slides and reported zero text-bound violations.
- ZIP integrity, all XML parts and {stats['internal_ooxml_relationships']} internal relationships passed.
- The slide PDF contains {pages} pages.

{review['note']}

Original report and presentation output hashes agree with the frozen delivery manifest. The source project findings and locked experimental scopes continue to apply.
"""
    (OUT/"PRESENTATION_QA_REPORT.md").write_text(report,encoding="utf-8")
    files={p.name:original.hash_file(p) for p in OUT.iterdir()
           if p.is_file() and p.name!="rebuilt_presentation_manifest.json"}
    original.save_json(OUT/"rebuilt_presentation_manifest.json",dict(main_slides=50,appendix_slides=18,
        speaker_notes=68,mandatory_plot_categories=6,mandatory_plot_components=8,
        output_sha256=files,powerpoint_render=receipt,qa_status="PASS"))
    print("Rebuilt delivery verified: 68 PDF pages, 68 notes and zero PowerPoint text-bound violations.")


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("--finalize",action="store_true")
    arguments=parser.parse_args()
    (finalize if arguments.finalize else build)()
