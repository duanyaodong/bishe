# -*- coding: utf-8 -*-
"""docx_kit —— 中文技术文档排版小工具（标题/正文/表格/代码块/提示框）"""
from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

CN = "宋体"
CN_H = "黑体"
EN = "Times New Roman"
MONO = "Consolas"

_num_counter = [0]


def _rfonts(run, ascii_font, ea_font):
    run.font.name = ascii_font
    rPr = run._element.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.append(rFonts)
    rFonts.set(qn("w:ascii"), ascii_font)
    rFonts.set(qn("w:hAnsi"), ascii_font)
    rFonts.set(qn("w:eastAsia"), ea_font)


def _rfonts_style(style, ascii_font, ea_font):
    rPr = style.element.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.append(rFonts)
    rFonts.set(qn("w:ascii"), ascii_font)
    rFonts.set(qn("w:hAnsi"), ascii_font)
    rFonts.set(qn("w:eastAsia"), ea_font)


def shade(par, fill="F2F2F2"):
    pPr = par._p.get_or_add_pPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    pPr.append(shd)


def border_left(par, color="BF8F00", size=18):
    pPr = par._p.get_or_add_pPr()
    pbdr = OxmlElement("w:pBdr")
    left = OxmlElement("w:left")
    left.set(qn("w:val"), "single")
    left.set(qn("w:sz"), str(size))
    left.set(qn("w:space"), "6")
    left.set(qn("w:color"), color)
    pbdr.append(left)
    pPr.append(pbdr)


def setup(doc):
    for sec in doc.sections:
        sec.left_margin = Cm(2.0)
        sec.right_margin = Cm(2.0)
        sec.top_margin = Cm(2.2)
        sec.bottom_margin = Cm(2.2)
    st = doc.styles["Normal"]
    st.font.name = EN
    st.font.size = Pt(10.5)
    _rfonts_style(st, EN, CN)
    st.paragraph_format.space_after = Pt(4)
    st.paragraph_format.line_spacing = 1.25
    for name, size, before, after in (("Heading 1", 15.5, 14, 6),
                                      ("Heading 2", 12.5, 10, 4),
                                      ("Heading 3", 11, 8, 3)):
        s = doc.styles[name]
        s.font.name = EN
        s.font.size = Pt(size)
        s.font.bold = True
        s.font.color.rgb = RGBColor(0, 0, 0)
        _rfonts_style(s, EN, CN_H)
        s.paragraph_format.space_before = Pt(before)
        s.paragraph_format.space_after = Pt(after)


def h1(doc, text):
    _num_counter[0] = 0
    doc.add_heading(text, level=1)


def h2(doc, text):
    _num_counter[0] = 0
    doc.add_heading(text, level=2)


def h3(doc, text):
    _num_counter[0] = 0
    doc.add_heading(text, level=3)


def p(doc, text, bold=False, italic=False):
    par = doc.add_paragraph()
    run = par.add_run(text)
    run.bold = bold
    run.italic = italic
    _rfonts(run, EN, CN)
    return par


def bullet(doc, text, bold_prefix=None):
    if bold_prefix:
        par = doc.add_paragraph()
        par.paragraph_format.left_indent = Cm(0.9)
        par.paragraph_format.first_line_indent = Cm(-0.9)
        par.paragraph_format.space_after = Pt(2)
        r1 = par.add_run(bold_prefix)
        r1.bold = True
        _rfonts(r1, EN, CN)
    else:
        par = doc.add_paragraph(style="List Bullet")
        par.paragraph_format.space_after = Pt(2)
    run = par.add_run(text)
    _rfonts(run, EN, CN)
    return par


def num(doc, text):
    _num_counter[0] += 1
    par = doc.add_paragraph()
    par.paragraph_format.left_indent = Cm(0.9)
    par.paragraph_format.first_line_indent = Cm(-0.9)
    par.paragraph_format.space_after = Pt(2)
    r1 = par.add_run("%d. " % _num_counter[0])
    r1.bold = True
    _rfonts(r1, EN, CN)
    run = par.add_run(text)
    _rfonts(run, EN, CN)
    return par


def code(doc, text):
    par = doc.add_paragraph()
    par.paragraph_format.left_indent = Cm(0.5)
    par.paragraph_format.space_before = Pt(2)
    par.paragraph_format.space_after = Pt(6)
    par.paragraph_format.line_spacing = 1.0
    par.paragraph_format.keep_together = True
    shade(par)
    run = par.add_run(text)
    run.font.size = Pt(8.5)
    _rfonts(run, MONO, MONO)
    return par


def table(doc, header, rows, widths=None, font_size=9):
    avail = 16.6
    if widths:
        s = float(sum(widths))
        if s > avail:
            widths = [w * avail / s for w in widths]
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    layout = OxmlElement("w:tblLayout")
    layout.set(qn("w:type"), "fixed")
    t._tbl.tblPr.append(layout)
    if widths:
        for i, w in enumerate(widths):
            t.columns[i].width = Cm(w)
    trPr = t.rows[0]._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:tblHeader"))
    hdr = t.rows[0].cells
    for i, h in enumerate(header):
        hdr[i].text = ""
        par = hdr[i].paragraphs[0]
        run = par.add_run(h)
        run.bold = True
        run.font.size = Pt(font_size)
        _rfonts(run, EN, CN)
        shd = OxmlElement("w:shd")
        shd.set(qn("w:val"), "clear")
        shd.set(qn("w:fill"), "E7E6E6")
        hdr[i]._tc.get_or_add_tcPr().append(shd)
        par.paragraph_format.space_after = Pt(1)
        if widths:
            hdr[i].width = Cm(widths[i])
    for row in rows:
        tr = t.add_row()
        tr._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
        cells = tr.cells
        for i, val in enumerate(row):
            cells[i].text = ""
            par = cells[i].paragraphs[0]
            run = par.add_run(str(val))
            run.font.size = Pt(font_size)
            _rfonts(run, EN, CN)
            par.paragraph_format.space_after = Pt(1)
            par.paragraph_format.line_spacing = 1.1
            if widths:
                cells[i].width = Cm(widths[i])
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return t


def note(doc, text):
    par = doc.add_paragraph()
    run = par.add_run(text)
    run.font.size = Pt(9.5)
    run.italic = True
    _rfonts(run, EN, CN)
    return par


def flag(doc, text):
    """标出与用户原思路不一致的地方"""
    par = doc.add_paragraph()
    par.paragraph_format.left_indent = Cm(0.4)
    par.paragraph_format.space_before = Pt(4)
    par.paragraph_format.space_after = Pt(6)
    shade(par, "FFF2CC")
    border_left(par)
    r1 = par.add_run("⚠ 与你原思路不一致：")
    r1.bold = True
    r1.font.size = Pt(9.5)
    _rfonts(r1, EN, CN)
    r2 = par.add_run(text)
    r2.font.size = Pt(9.5)
    _rfonts(r2, EN, CN)
    return par


def agree(doc, text):
    """标出与你思路一致/沿用"""
    par = doc.add_paragraph()
    par.paragraph_format.left_indent = Cm(0.4)
    par.paragraph_format.space_before = Pt(2)
    par.paragraph_format.space_after = Pt(4)
    r1 = par.add_run("✓ 沿用你的思路：")
    r1.bold = True
    r1.font.size = Pt(9.5)
    _rfonts(r1, EN, CN)
    r2 = par.add_run(text)
    r2.font.size = Pt(9.5)
    _rfonts(r2, EN, CN)
    return par
