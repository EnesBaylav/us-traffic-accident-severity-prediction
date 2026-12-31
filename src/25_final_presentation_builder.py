"""Build the final academic PPTX from existing report artifacts."""
from collections import Counter
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import argparse
import csv
import json
import logging
import posixpath
import re
import subprocess
import time
import zipfile
from urllib.parse import unquote

from PIL import Image, ImageDraw, ImageFont
from docx import Document
from lxml import etree
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN
from pptx.util import Inches, Pt
import psutil

from final_presentation_content import ROOT, FINAL, TITLE, appendices, main_slides

OUT = ROOT / FINAL / "presentation"
TASK = ROOT / "reports/tasks"
CACHE = ROOT / ".cache/task25"
STEM = "US_TRAFFIC_ACCIDENT_SEVERITY_FINAL_PRESENTATION_EN"
NAVY, INK, TEAL, BLUE, MUTE, LINE, WHITE, PALE, ORANGE = (
    "132C46", "233D55", "0C7478", "25628D", "526A80", "D9E4ED", "FFFFFF", "F1F6FA", "9F561F"
)
MODEL = {"Perceptron":"25628D","LightGBM":"0C7478","TabNet":"7455A4","Majority Dummy":"526A80"}
W, H = 13.333333, 7.5
REQ = {"1a":19,"1b":20,"2":30,"3":31,"4":48,"5a":44,"5b":45,"6":46}
QMAP = [1,1,10,2,7,7,5,4,26,4,8,5,4,6,2,3,41,10,10,10,10,11,11,13,5,12,18,20,15,14,14,16,21,21,22,23,22,24,24,17,25,30,28,31,27,26,32,36,40,45]
SECTIONS = [(5,"Introduction & dataset"),(13,"Exploratory analysis & quality"),(23,"Preparation & imputation"),
            (32,"Feature engineering & synthetic data"),(41,"Model engineering & training"),
            (46,"Locked TEST results"),(50,"Errors, explainability & conclusions")]

def hash_file(path):
    h=sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b""):
            h.update(chunk)
    return h.hexdigest()

def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

def save_json(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")

def csv_write(path,rows):
    with path.open("w",encoding="utf-8-sig",newline="") as file:
        writer=csv.DictWriter(file,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def color(code):
    return RGBColor.from_string(code)

def rect(slide,x,y,w,h,fill):
    sh=slide.shapes.add_shape(MSO_SHAPE.RECTANGLE,Inches(x),Inches(y),Inches(w),Inches(h))
    sh.fill.solid()
    sh.fill.fore_color.rgb=color(fill)
    sh.line.fill.background()
    return sh

def format_frame(tf,value,size,code=INK,bold=False,margin=0,align=None,font="Arial"):
    tf.clear()
    tf.word_wrap=True
    tf.auto_size=MSO_AUTO_SIZE.NONE
    tf.margin_left=tf.margin_right=Inches(margin)
    tf.margin_top=tf.margin_bottom=Inches(margin)
    for i,line in enumerate(str(value).split("\n")):
        p=tf.paragraphs[0] if i==0 else tf.add_paragraph()
        p.text=line
        p.font.name=font
        p.font.size=Pt(size)
        p.font.color.rgb=color(code)
        p.font.bold=bold
        p.space_before=p.space_after=Pt(0)
        if align is not None:
            p.alignment=align
    return tf

def txt(slide,x,y,w,h,value,size=20,code=INK,bold=False,align=None,font="Arial"):
    shape=slide.shapes.add_textbox(Inches(x),Inches(y),Inches(w),Inches(h))
    format_frame(shape.text_frame,value,size,code,bold,align=align,font=font)
    return shape

def table(slide, data, top=2.02, max_height=4.37, size=14):
    headers, records = data["headers"],data["rows"]
    n=len(records)+1
    width=12.12
    height=min(max_height,max(1.05,n*(.50 if n<=7 else .36)))
    if n<=6 and any(len(str(c))>75 for row in records for c in row):
        height=max(height,n*.63)
    sh=slide.shapes.add_table(n,len(headers),Inches(.61),Inches(top),Inches(width),Inches(height))
    tbl=sh.table
    weights=data.get("widths") or [1]*len(headers)
    for j,v in enumerate(weights):
        tbl.columns[j].width=Inches(width*v/sum(weights))
    for row_index,record in enumerate([headers]+records):
        for j,value in enumerate(record):
            cell=tbl.cell(row_index,j)
            cell.fill.solid()
            cell.fill.fore_color.rgb=color(NAVY if row_index==0 else (WHITE if row_index%2 else PALE))
            cell.vertical_anchor=MSO_ANCHOR.MIDDLE
            format_frame(cell.text_frame,value,size,WHITE if row_index==0 else MODEL.get(str(value),INK),
                         row_index==0 or str(value) in MODEL,.047,
                         PP_ALIGN.LEFT if j==0 or re.search(r"[A-Za-z]",str(value)) else PP_ALIGN.RIGHT)
    return sh

def image(slide,path,x,y,w,h):
    with Image.open(path) as im:
        aspect=im.width/im.height
    iw,ih=w,min(h,w/aspect)
    iw=ih*aspect
    return slide.shapes.add_picture(str(path),Inches(x+(w-iw)/2),Inches(y+(h-ih)/2),Inches(iw),Inches(ih))

def points(slide,x,y,w,items,step=.87,size=20):
    for i,item in enumerate(items):
        rect(slide,x,y+i*step+.13,.07,.21,TEAL)
        txt(slide,x+.22,y+i*step,w-.24,step-.055,item,size)

def flow(slide,values,top=3.0,height=1.18,small=False):
    step=12.1/len(values)
    for i,value in enumerate(values):
        x=.62+i*step
        sh=rect(slide,x,top,step-.23,height,PALE if i%2==0 else "E4F1F2")
        tf=format_frame(sh.text_frame,value,14 if small else 18,NAVY,True,.10,PP_ALIGN.CENTER)
        tf.vertical_anchor=MSO_ANCHOR.MIDDLE
        if i+1<len(values):
            arrow=slide.shapes.add_shape(MSO_SHAPE.CHEVRON,Inches(x+step-.20),Inches(top+height/2-.085),Inches(.15),Inches(.17))
            arrow.fill.solid()
            arrow.fill.fore_color.rgb=color(TEAL)
            arrow.line.fill.background()

def recorded_console(slide,lines):
    # Native text version of the archived output, formatted as an output pane.
    rect(slide,.62,1.99,12.08,4.54,NAVY)
    txt(slide,.87,2.16,11.55,.32,"RECORDED PYTHON DESCRIBE() OUTPUT  /  SELECTED COLUMNS",13,"A8DADD",True)
    text="\n".join("".join(str(item).rjust(17) if j else str(item).ljust(12)
                          for j,item in enumerate(row)) for row in lines)
    txt(slide,.86,2.63,11.62,3.54,text,14,WHITE,font="Consolas")

def cover(slide):
    rect(slide,0,0,.15,H,TEAL)
    txt(slide,.70,.66,11.9,.28,"DATA SCIENCE  /  FINAL ACADEMIC PROJECT",14,TEAL,True)
    txt(slide,.69,1.31,12,1.36,"US Traffic Accident Severity Prediction",33,NAVY,True)
    txt(slide,.71,2.29,11.8,1.39,
        "A Comparative Study of Missing Value Imputation, Synthetic Data Generation, Machine Learning and Temporal Generalization",24,INK)
    rect(slide,.72,4.00,11.9,.013,LINE)
    txt(slide,.72,4.28,6.65,1.88,
        "[Department / University]\nCourse: Data Science\nInstructor: [Name]\nAcademic term: [Term]",18)
    txt(slide,7.45,4.28,5.13,1.88,
        "[Student 1 Name / ID]\n[Student 2 Name / ID]\n[Student 3 Name / ID]",18)

def section(index):
    return "Appendix / oral defense" if index>50 else next(s for end,s in SECTIONS if index<=end)

def footer(slide,index,s):
    rect(slide,.60,6.98,12.12,.011,LINE)
    caption=f"{s['task']}    /    {s['scope']}"
    txt(slide,.62,7.08,11.31,.22,caption,10,MUTE)
    txt(slide,11.95,7.04,.75,.3,f"{index:02d}" if index<=50 else f"A{index-50:02d}",11,NAVY,True,PP_ALIGN.RIGHT)

def render_layout(slide,index,s):
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb=color(WHITE)
    if s.get("cover"):
        cover(slide)
        footer(slide,index,s)
        return
    txt(slide,.62,.31,12.08,.24,section(index).upper(),11,TEAL,True)
    txt(slide,.61,.67,12.09,.57,s["title"],31,NAVY,True)
    txt(slide,.62,1.37,12.08,.53,s["summary"],17,MUTE)
    figs=s.get("figures",[])
    if figs:
        top=1.93 if not s.get("mandatory") else 1.85
        height=3.76 if s.get("flow") else (4.35 if s.get("bottom") else 4.82)
        side=s.get("side")
        width=8.94 if side else 12.12
        each=width/len(figs)
        for j,(path,caption) in enumerate(figs):
            image(slide,ROOT/path,.62+j*each,top,each-.12,height-.24)
            if len(figs)>1:
                txt(slide,.66+j*each,top+height-.12,each-.15,.24,caption,11,MUTE,False,PP_ALIGN.CENTER)
        if side:
            rect(slide,9.64,2.09,.022,4.37,LINE)
            points(slide,9.82,2.20,2.90,side,step=.73 if len(side)>5 else .84,size=15)
    if "table" in s:
        table(slide,s["table"])
    if "terminal" in s:
        recorded_console(slide,s["terminal"])
    if "columns" in s:
        for j,(heading,items) in enumerate(s["columns"]):
            x=.62+j*6.14
            txt(slide,x,2.14,5.77,.39,heading,22,NAVY,True)
            rect(slide,x,2.64,5.75,.012,LINE)
            points(slide,x,2.81,5.7,items,step=.78 if len(items)>3 or s.get("links") else 1.01)
    if "flow" in s:
        flow(slide,s["flow"],5.91 if figs else 2.90, .67 if figs else 1.28,bool(figs))
    if "links" in s:
        for i,(label,url) in enumerate(s["links"]):
            sh=txt(slide,.64,6.11+i*.29,12,.25,label,13,BLUE,True)
            sh.text_frame.paragraphs[0].runs[0].hyperlink.address=url
    if "bottom" in s:
        txt(slide,.64,6.60 if figs else 6.39,12.05,.37 if figs else .56,s["bottom"],12 if figs else 14,ORANGE if index==49 else NAVY,True)
    footer(slide,index,s)

def asset_records(slides):
    with (ROOT/FINAL/"FINAL_FIGURE_INDEX.csv").open(encoding="utf-8-sig") as handle:
        indexed={r["path"]:r for r in csv.DictReader(handle)}
    with (ROOT/FINAL/"FINAL_TABLE_INDEX.csv").open(encoding="utf-8-sig") as handle:
        indexed.update({r["path"]:r for r in csv.DictReader(handle)})
    records=[]
    for i,s in enumerate(slides,1):
        label=str(i) if i<=50 else f"A{i-50:02d}"
        paths=[(p,"Embedded project PNG",c) for p,c in s.get("figures",[])]
        paths.extend((p,"Source evidence","") for p in s["sources"])
        for path,kind,caption in paths:
            file=ROOT/path
            recorded=indexed.get(path)
            digest=hash_file(file)
            if recorded and recorded.get("sha256"):
                assert recorded["sha256"]==digest,path
            with Image.open(file) if file.suffix==".png" else BytesIO() as image_file:
                dpi=image_file.info.get("dpi",()) if file.suffix==".png" else ()
            records.append(dict(slide=label,slide_title=s["title"],asset_type=kind,
                source_task=recorded["source_task"] if recorded else s["task"],
                scope=recorded["scope"] if recorded else s["scope"],
                required_category=s.get("mandatory","") if kind.startswith("Embedded") else "",
                path=path,sha256=digest,dpi=f"{dpi[0]:.0f}" if dpi else "",caption=caption))
    return records

def notes(s,index):
    source_lines=s["sources"]+[p for p,_ in s.get("figures",[])]
    source_lines += [url for _,url in s.get("links",[])]
    q=f" Savunma bankası Q{QMAP[index-1]:02d}." if index<=50 else ""
    return ("Anlatım\n"+s["talk"]+"\n\nOlası soru\n"+s["question"]+q+
       "\n\nYorum sınırı\n"+s["limit"]+"\n\nKaynaklar • "+s["task"]+"\n"+"\n".join(source_lines))

def verify_package(deck,slides):
    presentation=Presentation(deck)
    assert len(presentation.slides)==68
    assert abs(presentation.slide_width/presentation.slide_height - 16/9)<.00001
    with zipfile.ZipFile(deck) as package:
        assert package.testzip() is None
        parts=set(package.namelist())
        relationships=0
        for member in parts:
            if member.endswith((".xml",".rels")):
                parsed=etree.fromstring(package.read(member))
                if member.endswith(".rels"):
                    parent="" if member=="_rels/.rels" else member.rsplit("/_rels/",1)[0]
                    for rel in parsed:
                        if rel.get("TargetMode")=="External":
                            continue
                        target=unquote(rel.get("Target")).split("#",1)[0]
                        resolved=posixpath.normpath(posixpath.join(parent,target)).lstrip("/")
                        assert resolved in parts,(member,resolved)
                        relationships+=1
    counts=Counter()
    bounds=[]
    for i,slide in enumerate(presentation.slides,1):
        assert slide.notes_slide.notes_text_frame.text==notes(slides[i-1],i)
        number=f"{i:02d}" if i<=50 else f"A{i-50:02d}"
        assert any(sh.has_text_frame and sh.text==number for sh in slide.shapes)
        for sh in slide.shapes:
            if sh.has_table:
                counts["editable_tables"]+=1
            if sh.shape_type==13:
                counts["embedded_figures"]+=1
                assert not any((sh.crop_bottom,sh.crop_left,sh.crop_right,sh.crop_top))
                with Image.open(BytesIO(sh.image.blob)) as im:
                    assert abs(sh.width/sh.height-im.width/im.height)<.001
            if sh.left<0 or sh.top<0 or sh.left+sh.width>presentation.slide_width+20 or sh.top+sh.height>presentation.slide_height+20:
                bounds.append((i,sh.name))
    assert not bounds,bounds
    return dict(counts,internal_ooxml_relationships=relationships)

def snapshot_predictions():
    registry=ROOT/"configs/final_test_candidate_registry.json"
    manifest=load(ROOT/"configs/final_test_evaluation_manifest.json")
    assert hash_file(registry)==manifest["registry_sha256"]
    entries={str(registry):hash_file(registry)}
    for record in manifest["locked_prediction_artifacts"].values():
        path=ROOT/record["path"]
        # Verify opaque artifact bytes only. Never parse or read the TEST partition.
        entries[str(path)]=hash_file(path)
        assert entries[str(path)]==record["sha256"]
    return entries

def protect_sources():
    paths=list((ROOT/"reports").rglob("*"))+list((ROOT/"configs").glob("*.json"))
    return {str(p):hash_file(p) for p in paths
            if p.is_file() and not p.is_relative_to(OUT) and not p.name.startswith("TASK_25")
            and p.name!="final_presentation_manifest.json"}

def render(deck):
    receipt=CACHE/"powerpoint_render.json"
    images=CACHE/"slides"
    pdf=OUT/(STEM+".pdf")
    before=time.perf_counter()
    p=subprocess.run(["powershell","-NoProfile","-ExecutionPolicy","Bypass","-File",
        str(ROOT/"src/final_presentation_render.ps1"),"-Deck",str(deck),"-Images",str(images),
        "-Pdf",str(pdf),"-Receipt",str(receipt)],capture_output=True,text=True,errors="replace",timeout=240)
    if p.returncode or not receipt.exists():
        logging.error("PowerPoint render failed: %s",p.stderr)
        return dict(engine="Microsoft PowerPoint COM",status="FAILED",details=p.stderr)
    data=load(receipt)
    data["status"]="RENDERED"
    data["seconds"]=round(time.perf_counter()-before,3)
    assert data["slides"]==68
    return data

def contact_sheets():
    # Private review sheets. The final PDF is the delivered preview.
    paths=sorted((CACHE/"slides").glob("Slide*.PNG"))
    assert len(paths)==68
    font=ImageFont.truetype("C:/Windows/Fonts/arial.ttf",18)
    for page in range(6):
        sheet=Image.new("RGB",(1500,1190),"#DFE8F0")
        draw=ImageDraw.Draw(sheet)
        for j,p in enumerate(paths[12*page:12*(page+1)]):
            x,y=(j%3)*500,(j//3)*297
            with Image.open(p) as im:
                im.thumbnail((490,275),Image.Resampling.LANCZOS)
                sheet.paste(im,(x+5,y+6))
            number=int(p.stem[5:])
            draw.text((x+9,y+276),str(number) if number<=50 else f"A{number-50:02d}",fill="#132C46",font=font)
        sheet.save(CACHE/f"contact_{page+1}.jpg",quality=89)

def build(use_renderer):
    from final_presentation_delivery import write_delivery
    started=time.perf_counter()
    OUT.mkdir(parents=True,exist_ok=True)
    CACHE.mkdir(parents=True,exist_ok=True)
    logging.basicConfig(level=logging.INFO,format="%(asctime)s %(message)s",
        handlers=[logging.StreamHandler(),logging.FileHandler(TASK/"TASK_25_RUN.log",mode="w",encoding="utf-8")])
    logging.info("TASK-25A presentation-only build")
    assert load(ROOT/"configs/working_dataset_manifest.json")["lock_status"]=="LOCKED"
    assert load(ROOT/"configs/final_academic_report_manifest.json")["ready_for_task25"]
    assert len(re.findall(r"^### Slide \d\d", (ROOT/FINAL/"TASK25_PRESENTATION_BLUEPRINT.md").read_text(encoding="utf-8"), re.MULTILINE))==50
    before=protect_sources()
    predictions=snapshot_predictions()
    slides=main_slides()+appendices()
    assert len(slides)==68
    assets=asset_records(slides)
    assert {s.get("mandatory"):i for i,s in enumerate(slides,1) if s.get("mandatory")}==REQ
    presentation=Presentation()
    presentation.slide_width=Inches(W)
    presentation.slide_height=Inches(H)
    presentation.core_properties.title=TITLE
    presentation.core_properties.subject="Final academic presentation and oral defense"
    presentation.core_properties.author="Data Science project team"
    md=["# Final presentation speaker notes (TR)", ""]
    for i,s in enumerate(slides,1):
        slide=presentation.slides.add_slide(presentation.slide_layouts[6])
        render_layout(slide,i,s)
        slide.notes_slide.notes_text_frame.text=notes(s,i)
        md.extend([f"## {i:02d} · {s['title']}" if i<=50 else f"## A{i-50:02d} · {s['title']}","",notes(s,i),""])
    deck=OUT/(STEM+".pptx")
    temporary=CACHE/(STEM+".pptx")
    presentation.save(temporary)
    detail=verify_package(temporary,slides)
    temporary.replace(deck)
    (OUT/"FINAL_PRESENTATION_SLIDE_NOTES_TR.md").write_text("\n".join(md),encoding="utf-8")
    csv_write(OUT/"PRESENTATION_ASSET_REGISTRY.csv",assets)
    renderer=render(deck) if use_renderer else dict(status="NOT_REQUESTED")
    if renderer["status"]=="RENDERED":
        contact_sheets()
    detail.update(main_slides=50,appendix_slides=18,total_slides=68,notes_present=68,
                  mandatory_plot_components=len(REQ),mandatory_categories=6)
    assert before==protect_sources()
    assert predictions==snapshot_predictions()
    resources=dict(execution_seconds=round(time.perf_counter()-started,3),
        peak_python_process_mib=round(getattr(psutil.Process().memory_info(),"peak_wset",0)/1048576,2),
        powerpoint_peak_ram="NOT_MEASURED",pptx_bytes=deck.stat().st_size)
    write_delivery(slides,assets,detail,renderer,resources,before,predictions)
    logging.info("PPTX, 50 main + 18 appendix, native notes and delivery files verified")

def finalize_render():
    """Record a separately executed PowerPoint render against the exact deck."""
    from final_presentation_delivery import write_delivery
    start=time.perf_counter()
    slides=main_slides()+appendices()
    deck=OUT/(STEM+".pptx")
    renderer=load(CACHE/"powerpoint_render.json")
    assert renderer["pptx_sha256"].lower()==hash_file(deck)
    assert renderer["slides"]==68
    renderer["status"]="RENDERED"
    if renderer["pdf"]=="EXPORTED":
        pdf=OUT/(STEM+".pdf")
        renderer["pdf_pages"]=len(re.findall(rb"/Type\s*/Page\b",pdf.read_bytes()))
        assert renderer["pdf_pages"]==68
    details=verify_package(deck,slides)
    details.update(main_slides=50,appendix_slides=18,total_slides=68,notes_present=68,
                   mandatory_plot_components=len(REQ),mandatory_categories=6)
    assets=asset_records(slides)
    frozen=protect_sources()
    predictions=snapshot_predictions()
    previous=load(TASK/"TASK_25_SUMMARY.json")
    resources=dict(previous["resources"])
    resources["powerpoint_render_seconds"]=round(renderer["seconds"],3)
    resources["finalization_seconds"]=round(time.perf_counter()-start,3)
    resources["measurement_scope"]="Python build and PowerPoint render measured separately. PowerPoint peak memory was not sampled."
    assert frozen==protect_sources()
    assert predictions==snapshot_predictions()
    with (TASK/"TASK_25_RUN.log").open("a",encoding="utf-8") as log:
        log.write(f"PowerPoint rendered {renderer['slides']} slides in {renderer['seconds']:.3f}s. "
                  f"Overflow findings: {len(renderer['text_overflow_candidates'])}. PowerPoint PDF: {renderer['pdf']}.\n")
    write_delivery(slides,assets,details,renderer,resources,frozen,predictions)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--render",action="store_true")
    parser.add_argument("--finalize-render",action="store_true")
    arguments=parser.parse_args()
    if arguments.finalize_render:
        finalize_render()
    else:
        build(arguments.render)
