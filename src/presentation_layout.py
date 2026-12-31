"""Modern academic 16:9 PowerPoint layout helpers, recorded describe() renderer, and OOXML/layout QA for TASK-25."""

from __future__ import annotations

import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

SLIDE_W = Inches(13.333)
SLIDE_H = Inches(7.500)

NAVY = RGBColor(27, 54, 93)        # #1B365D Headings
BLUE = RGBColor(31, 120, 180)      # #1F78B4 LightGBM / Primary accent
TEAL = RGBColor(27, 158, 119)      # #1B9E77 TabNet / Secondary accent
PURPLE = RGBColor(123, 50, 148)    # #7B3294 Perceptron
ORANGE = RGBColor(217, 95, 2)      # #D95F02 Warning / Caution
SLATE = RGBColor(51, 65, 85)       # #334155 Body text
MUTED = RGBColor(100, 116, 139)    # #64748B Captions / Footer
LIGHT_BG = RGBColor(248, 250, 252) # #F8FAFC Card fill
PALE_BLUE = RGBColor(239, 246, 255)
PALE_WARN = RGBColor(255, 247, 237)
WHITE = RGBColor(255, 255, 255)
BORDER = RGBColor(203, 213, 225)


def create_presentation() -> Presentation:
    prs = Presentation()
    prs.slide_width = SLIDE_W
    prs.slide_height = SLIDE_H
    return prs


def _add_notes(slide, notes_tr: str) -> None:
    ns = slide.notes_slide
    tf = ns.notes_text_frame
    tf.text = notes_tr.strip()


def _add_chrome(slide, title: str, section_tag: str, slide_label: str, source_task: str, scope: str) -> None:
    # Subtle top accent bar
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.0), Inches(0.0), SLIDE_W, Inches(0.08))
    bar.fill.solid()
    bar.fill.fore_color.rgb = NAVY
    bar.line.fill.background()

    # Section pill
    pill = slide.shapes.add_textbox(Inches(0.55), Inches(0.18), Inches(7.0), Inches(0.28))
    p_tf = pill.text_frame
    p_tf.word_wrap = True
    p_tf.margin_left = p_tf.margin_top = p_tf.margin_right = p_tf.margin_bottom = 0
    pr = p_tf.paragraphs[0].add_run()
    pr.text = f"{section_tag.upper()}  |  SCOPE: {scope}"
    pr.font.name = "Calibri"
    pr.font.size = Pt(11)
    pr.font.bold = True
    pr.font.color.rgb = BLUE

    # Title (28 pt bold Navy)
    tb = slide.shapes.add_textbox(Inches(0.55), Inches(0.42), Inches(12.2), Inches(0.62))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_top = tf.margin_right = tf.margin_bottom = 0
    r = tf.paragraphs[0].add_run()
    r.text = title
    r.font.name = "Calibri"
    r.font.size = Pt(28)
    r.font.bold = True
    r.font.color.rgb = NAVY

    # Thin divider line
    line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.55), Inches(1.06), Inches(12.23), Inches(0.02))
    line.fill.solid()
    line.fill.fore_color.rgb = BORDER
    line.line.fill.background()

    # Footer bar
    fline = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.55), Inches(7.05), Inches(12.23), Inches(0.015))
    fline.fill.solid()
    fline.fill.fore_color.rgb = BORDER
    fline.line.fill.background()

    ft_l = slide.shapes.add_textbox(Inches(0.55), Inches(7.10), Inches(9.5), Inches(0.30))
    fl_tf = ft_l.text_frame
    fl_tf.margin_left = fl_tf.margin_top = fl_tf.margin_right = fl_tf.margin_bottom = 0
    fr = fl_tf.paragraphs[0].add_run()
    fr.text = f"US Traffic Accident Severity Prediction  •  Source: {source_task}  •  WORKING_DATASET_V1 (LOCKED)"
    fr.font.name = "Calibri"
    fr.font.size = Pt(10.5)
    fr.font.color.rgb = MUTED

    ft_r = slide.shapes.add_textbox(Inches(10.4), Inches(7.10), Inches(2.38), Inches(0.30))
    fr_tf = ft_r.text_frame
    fr_tf.margin_left = fr_tf.margin_top = fr_tf.margin_right = fr_tf.margin_bottom = 0
    fr_p = fr_tf.paragraphs[0]
    fr_p.alignment = PP_ALIGN.RIGHT
    fr2 = fr_p.add_run()
    fr2.text = slide_label
    fr2.font.name = "Calibri"
    fr2.font.size = Pt(10.5)
    fr2.font.bold = True
    fr2.font.color.rgb = NAVY


def _add_key_message_box(slide, message: str, top: float = 1.18, warn: bool = False) -> None:
    box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.55), Inches(top), Inches(12.23), Inches(0.56))
    box.fill.solid()
    box.fill.fore_color.rgb = PALE_WARN if warn else PALE_BLUE
    box.line.color.rgb = ORANGE if warn else BLUE
    box.line.width = Pt(1.2)
    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = Inches(0.16)
    tf.margin_right = Inches(0.16)
    tf.margin_top = Inches(0.04)
    tf.margin_bottom = Inches(0.04)
    r = tf.paragraphs[0].add_run()
    r.text = message
    r.font.name = "Calibri"
    r.font.size = Pt(15.5)
    r.font.bold = True
    r.font.color.rgb = ORANGE if warn else NAVY


def _place_picture_fit(slide, img_path: Path, left: float, top: float, max_w: float, max_h: float) -> tuple[float, float]:
    """Insert image preserving exact pixel aspect ratio, centered inside (left, top, max_w, max_h)."""
    with Image.open(img_path) as im:
        px_w, px_h = im.size
    ratio = px_w / float(px_h)
    box_ratio = max_w / float(max_h)
    if ratio >= box_ratio:
        w = max_w
        h = max_w / ratio
    else:
        h = max_h
        w = max_h * ratio
    x = left + (max_w - w) / 2.0
    y = top + (max_h - h) / 2.0
    slide.shapes.add_picture(str(img_path), Inches(x), Inches(y), width=Inches(w), height=Inches(h))
    return w, h


def add_title_slide(prs: Presentation, title: str, subtitle: str, metadata_lines: Sequence[str], notes_tr: str) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    # Navy left vertical accent panel
    band = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.0), Inches(0.0), Inches(0.45), SLIDE_H)
    band.fill.solid()
    band.fill.fore_color.rgb = NAVY
    band.line.fill.background()

    accent = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.45), Inches(0.0), Inches(0.10), SLIDE_H)
    accent.fill.solid()
    accent.fill.fore_color.rgb = TEAL
    accent.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(1.0), Inches(1.05), Inches(11.6), Inches(2.2))
    tf = tb.text_frame
    tf.word_wrap = True
    r = tf.paragraphs[0].add_run()
    r.text = title
    r.font.name = "Calibri"
    r.font.size = Pt(32)
    r.font.bold = True
    r.font.color.rgb = NAVY

    sb = slide.shapes.add_textbox(Inches(1.0), Inches(3.25), Inches(11.4), Inches(0.95))
    stf = sb.text_frame
    stf.word_wrap = True
    sr = stf.paragraphs[0].add_run()
    sr.text = subtitle
    sr.font.name = "Calibri"
    sr.font.size = Pt(18)
    sr.font.color.rgb = BLUE

    card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(1.0), Inches(4.35), Inches(11.4), Inches(2.35))
    card.fill.solid()
    card.fill.fore_color.rgb = LIGHT_BG
    card.line.color.rgb = BORDER
    ctf = card.text_frame
    ctf.word_wrap = True
    ctf.margin_left = Inches(0.25)
    ctf.margin_top = Inches(0.18)
    for i, ml in enumerate(metadata_lines):
        p = ctf.paragraphs[0] if i == 0 else ctf.add_paragraph()
        p.space_after = Pt(5)
        mr = p.add_run()
        mr.text = ml
        mr.font.name = "Calibri"
        mr.font.size = Pt(15)
        mr.font.color.rgb = SLATE

    ft = slide.shapes.add_textbox(Inches(10.6), Inches(7.05), Inches(2.2), Inches(0.30))
    fp = ft.text_frame.paragraphs[0]
    fp.alignment = PP_ALIGN.RIGHT
    fr = fp.add_run()
    fr.text = "01 / 50"
    fr.font.name = "Calibri"
    fr.font.size = Pt(11)
    fr.font.bold = True
    fr.font.color.rgb = NAVY
    _add_notes(slide, notes_tr)


def add_bullets_slide(
    prs: Presentation,
    title: str,
    section: str,
    slide_label: str,
    source_task: str,
    scope: str,
    key_message: str,
    bullets: Sequence[str],
    notes_tr: str,
    callout: str | None = None,
    warn_banner: bool = False,
) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _add_chrome(slide, title, section, slide_label, source_task, scope)
    _add_key_message_box(slide, key_message, top=1.18, warn=warn_banner)

    body_h = 4.25 if callout else 4.95
    tb = slide.shapes.add_textbox(Inches(0.65), Inches(1.90), Inches(12.0), Inches(body_h))
    tf = tb.text_frame
    tf.word_wrap = True
    font_sz = 18.5 if len(bullets) <= 6 else 16.5
    for i, b in enumerate(bullets):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(10 if len(bullets) <= 6 else 7)
        r = p.add_run()
        r.text = f"•  {b}"
        r.font.name = "Calibri"
        r.font.size = Pt(font_sz)
        r.font.color.rgb = SLATE

    if callout:
        cbox = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.55), Inches(6.22), Inches(12.23), Inches(0.70))
        cbox.fill.solid()
        cbox.fill.fore_color.rgb = PALE_WARN
        cbox.line.color.rgb = ORANGE
        cbox.line.width = Pt(1.0)
        ctf = cbox.text_frame
        ctf.word_wrap = True
        ctf.vertical_anchor = MSO_ANCHOR.MIDDLE
        ctf.margin_left = Inches(0.15)
        cr = ctf.paragraphs[0].add_run()
        cr.text = callout
        cr.font.name = "Calibri"
        cr.font.size = Pt(14)
        cr.font.bold = True
        cr.font.color.rgb = SLATE

    _add_notes(slide, notes_tr)


def add_two_column_slide(
    prs: Presentation,
    title: str,
    section: str,
    slide_label: str,
    source_task: str,
    scope: str,
    key_message: str,
    left_title: str,
    left_bullets: Sequence[str],
    right_title: str,
    right_bullets: Sequence[str],
    notes_tr: str,
    left_color: RGBColor = BLUE,
    right_color: RGBColor = TEAL,
) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _add_chrome(slide, title, section, slide_label, source_task, scope)
    _add_key_message_box(slide, key_message, top=1.18)

    for col_x, c_title, c_bullets, accent in [
        (0.55, left_title, left_bullets, left_color),
        (6.82, right_title, right_bullets, right_color),
    ]:
        card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(col_x), Inches(1.90), Inches(5.96), Inches(4.95))
        card.fill.solid()
        card.fill.fore_color.rgb = LIGHT_BG
        card.line.color.rgb = BORDER

        hdr = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(col_x), Inches(1.90), Inches(5.96), Inches(0.48))
        hdr.fill.solid()
        hdr.fill.fore_color.rgb = accent
        hdr.line.fill.background()
        htf = hdr.text_frame
        htf.vertical_anchor = MSO_ANCHOR.MIDDLE
        htf.margin_left = Inches(0.15)
        hr = htf.paragraphs[0].add_run()
        hr.text = c_title
        hr.font.name = "Calibri"
        hr.font.size = Pt(17)
        hr.font.bold = True
        hr.font.color.rgb = WHITE

        tb = slide.shapes.add_textbox(Inches(col_x + 0.16), Inches(2.48), Inches(5.64), Inches(4.25))
        tf = tb.text_frame
        tf.word_wrap = True
        fsz = 16.0 if len(c_bullets) <= 6 else 14.5
        for i, b in enumerate(c_bullets):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.space_after = Pt(8)
            r = p.add_run()
            r.text = f"•  {b}"
            r.font.name = "Calibri"
            r.font.size = Pt(fsz)
            r.font.color.rgb = SLATE

    _add_notes(slide, notes_tr)


def add_figure_slide(
    prs: Presentation,
    title: str,
    section: str,
    slide_label: str,
    source_task: str,
    scope: str,
    key_message: str,
    img_path: Path,
    caption: str,
    side_bullets: Sequence[str],
    notes_tr: str,
    img_width_ratio: float = 0.67,
) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _add_chrome(slide, title, section, slide_label, source_task, scope)
    _add_key_message_box(slide, key_message, top=1.18)

    if side_bullets:
        img_w = 12.23 * img_width_ratio
        _place_picture_fit(slide, img_path, left=0.55, top=1.86, max_w=img_w, max_h=4.68)

        cap_tb = slide.shapes.add_textbox(Inches(0.55), Inches(6.58), Inches(img_w), Inches(0.38))
        ctf = cap_tb.text_frame
        ctf.word_wrap = True
        ctf.margin_left = ctf.margin_top = 0
        cr = ctf.paragraphs[0].add_run()
        cr.text = caption
        cr.font.name = "Calibri"
        cr.font.size = Pt(10.5)
        cr.font.italic = True
        cr.font.color.rgb = MUTED

        rx = 0.55 + img_w + 0.22
        rw = 12.78 - rx
        panel = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(rx), Inches(1.86), Inches(rw), Inches(4.95))
        panel.fill.solid()
        panel.fill.fore_color.rgb = LIGHT_BG
        panel.line.color.rgb = BORDER

        ptf = panel.text_frame
        ptf.word_wrap = True
        ptf.margin_left = Inches(0.14)
        ptf.margin_right = Inches(0.14)
        ptf.margin_top = Inches(0.14)
        fsz = 14.5 if len(side_bullets) <= 5 else 13.5
        for i, b in enumerate(side_bullets):
            p = ptf.paragraphs[0] if i == 0 else ptf.add_paragraph()
            p.space_after = Pt(8)
            r = p.add_run()
            r.text = f"• {b}"
            r.font.name = "Calibri"
            r.font.size = Pt(fsz)
            r.font.color.rgb = SLATE
    else:
        _place_picture_fit(slide, img_path, left=0.55, top=1.86, max_w=12.23, max_h=4.72)
        cap_tb = slide.shapes.add_textbox(Inches(0.55), Inches(6.62), Inches(12.23), Inches(0.35))
        ctf = cap_tb.text_frame
        ctf.word_wrap = True
        ctf.paragraphs[0].alignment = PP_ALIGN.CENTER
        cr = ctf.paragraphs[0].add_run()
        cr.text = caption
        cr.font.name = "Calibri"
        cr.font.size = Pt(11)
        cr.font.italic = True
        cr.font.color.rgb = MUTED

    _add_notes(slide, notes_tr)


def add_table_slide(
    prs: Presentation,
    title: str,
    section: str,
    slide_label: str,
    source_task: str,
    scope: str,
    key_message: str,
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    notes_tr: str,
    footnote: str | None = None,
    font_pt: float = 13.5,
) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _add_chrome(slide, title, section, slide_label, source_task, scope)
    _add_key_message_box(slide, key_message, top=1.18)

    n_rows = 1 + len(rows)
    n_cols = len(headers)
    max_h = 4.45 if footnote else 4.95
    tbl_h = min(max_h, 0.42 * n_rows)
    tbl_shape = slide.shapes.add_table(n_rows, n_cols, Inches(0.55), Inches(1.88), Inches(12.23), Inches(tbl_h))
    tbl = tbl_shape.table

    for j, h in enumerate(headers):
        cell = tbl.cell(0, j)
        cell.fill.solid()
        cell.fill.fore_color.rgb = NAVY
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = str(h)
        r.font.name = "Calibri"
        r.font.size = Pt(font_pt)
        r.font.bold = True
        r.font.color.rgb = WHITE

    for i, rvals in enumerate(rows, start=1):
        bg = LIGHT_BG if i % 2 == 1 else WHITE
        for j, val in enumerate(rvals):
            cell = tbl.cell(i, j)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
            r = p.add_run()
            r.text = str(val)
            r.font.name = "Calibri"
            r.font.size = Pt(font_pt)
            r.font.color.rgb = SLATE

    if footnote:
        fb = slide.shapes.add_textbox(Inches(0.55), Inches(6.48), Inches(12.23), Inches(0.48))
        ftf = fb.text_frame
        ftf.word_wrap = True
        fr = ftf.paragraphs[0].add_run()
        fr.text = footnote
        fr.font.name = "Calibri"
        fr.font.size = Pt(12)
        fr.font.italic = True
        fr.font.color.rgb = MUTED

    _add_notes(slide, notes_tr)


def render_recorded_describe_png(txt_path: Path, out_png: Path) -> Path:
    """Render TASK-06 working_train_describe.txt as a clean dark-notebook image (labeled Recorded Output, NOT live screenshot)."""
    raw_text = txt_path.read_text(encoding="utf-8").strip()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(13.5, 4.4))
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#0f172a")
    ax.axis("off")
    header = ">>> # Recorded Python pandas describe() Output (Source: TASK-06 reports/tables/working_train_describe.txt)"
    ax.text(0.015, 0.92, header, color="#38bdf8", fontfamily="monospace", fontsize=9.5, fontweight="bold", va="top")
    ax.text(0.015, 0.81, raw_text, color="#e2e8f0", fontfamily="monospace", fontsize=7.6, va="top")
    fig.savefig(out_png, dpi=300, bbox_inches="tight", facecolor="#0f172a")
    plt.close(fig)
    return out_png


def run_pptx_ooxml_and_layout_qa(pptx_path: Path, expected_main: int = 50, expected_appendix: int = 16) -> dict:
    """Perform OOXML package integrity, slide count, notes presence, bounding-box overflow, and aspect-ratio QA."""
    xml_ok = True
    xml_parts = 0
    with zipfile.ZipFile(pptx_path, "r") as z:
        for name in z.namelist():
            if name.endswith(".xml") or name.endswith(".rels"):
                ET.fromstring(z.read(name))
                xml_parts += 1

    prs = Presentation(str(pptx_path))
    total_slides = len(prs.slides)
    empty_notes = []
    out_of_bounds = []
    aspect_issues = []
    embedded_images = 0
    editable_tables = 0
    w_emu = int(prs.slide_width)
    h_emu = int(prs.slide_height)

    for s_idx, slide in enumerate(prs.slides, start=1):
        notes_txt = slide.notes_slide.notes_text_frame.text.strip() if slide.has_notes_slide else ""
        if len(notes_txt) < 20:
            empty_notes.append(s_idx)
        for sh in slide.shapes:
            if sh.left < -50000 or sh.top < -50000 or (sh.left + sh.width) > (w_emu + 50000) or (sh.top + sh.height) > (h_emu + 50000):
                out_of_bounds.append((s_idx, sh.name))
            if sh.has_table:
                editable_tables += 1
            if sh.shape_type == 13:  # PICTURE
                embedded_images += 1
                img_w, img_h = sh.image.size
                nat_ratio = img_w / float(img_h)
                box_ratio = sh.width / float(sh.height)
                if abs(nat_ratio - box_ratio) / nat_ratio > 0.03:
                    aspect_issues.append((s_idx, sh.name, round(nat_ratio, 3), round(box_ratio, 3)))

    return dict(
        ooxml_xml_parts_parsed=xml_parts,
        ooxml_well_formed=xml_ok,
        total_slides=total_slides,
        expected_total=expected_main + expected_appendix,
        slide_count_exact=(total_slides == expected_main + expected_appendix),
        empty_notes_slides=empty_notes,
        all_slides_have_turkish_notes=(len(empty_notes) == 0),
        out_of_bounds_shapes=out_of_bounds,
        zero_out_of_bounds=(len(out_of_bounds) == 0),
        embedded_images=embedded_images,
        editable_tables=editable_tables,
        aspect_ratio_issues=aspect_issues,
        zero_aspect_distortion=(len(aspect_issues) == 0),
    )
