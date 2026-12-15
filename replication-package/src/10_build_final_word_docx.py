"""
Convert paper/BIST_Tail_Risk_Connectedness_ML_JMP.md into a publication-grade
Word manuscript (paper/BIST_Tail_Risk_Connectedness_ML_JMP_v2.docx) following
Part E of FINAL_GUIDE.md and strict manuscript typography standards:
  - A4 Portrait (210 x 297 mm) default with A4 Landscape (297 x 210 mm) sections
    for wide tables (Table 2, Tables A2-A3, Table A8)
  - Times New Roman 10 pt throughout (no outline levels / collapse arrows),
    1.5 line spacing, justified body, pure black text (#000000), Word curly
    apostrophes (’), zero bold numbers in prose
  - Content-fitted proportional table column widths so text-heavy columns receive
    appropriately wider space and aligned sibling panels share column widths
  - All 11 display equations rendered as exact native editable Word OMML
  - Math-aware table parsing (preserving $|\\lambda|$ and $|\\text{SHAP}|$) and
    horizontally merged Panel A of Table 11
  - Complete APA 7th Reference bookmarks (all 74 works) and blue hyperlinks
    (#0563C1) for in-text citations, tables, and figures
"""

from __future__ import annotations

import itertools
import math
import pathlib
import re
import unicodedata
from typing import Dict, List, Optional, Tuple

from docx import Document
from docx.enum.section import WD_ORIENT, WD_SECTION
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Mm, Pt, RGBColor
from PIL import Image

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
MD_PATH = PROJECT_ROOT / "paper" / "BIST_Tail_Risk_Connectedness_ML_JMP.md"
DOCX_PATH = PROJECT_ROOT / "paper" / "BIST_Tail_Risk_Connectedness_ML_JMP_Final.docx"

FONT_NAME = "Times New Roman"
MATH_FONT = "Cambria Math"
TEXT_COLOR = RGBColor(0x00, 0x00, 0x00)
BLUE_HEX = "0563C1"

W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
M_NS = "http://schemas.openxmlformats.org/officeDocument/2006/math"

# A4 Page Geometry
PORTRAIT_W_MM = 210.0
PORTRAIT_H_MM = 297.0
PORTRAIT_MARGIN_IN = 0.85
PORTRAIT_PRINT_W_IN = (PORTRAIT_W_MM / 25.4) - 2.0 * PORTRAIT_MARGIN_IN  # 6.568 in

LAND_MARGIN_TB_IN = 0.45
LAND_MARGIN_LR_IN = 0.45
LAND_PRINT_W_IN = (PORTRAIT_H_MM / 25.4) - 2.0 * LAND_MARGIN_LR_IN  # 10.793 in


# ---------------------------------------------------------------------------
# XML Page, Margin, Footer & Table Helpers
# ---------------------------------------------------------------------------

def configure_portrait_a4(sec) -> None:
    sec.orientation = WD_ORIENT.PORTRAIT
    sec.page_width = Mm(PORTRAIT_W_MM)
    sec.page_height = Mm(PORTRAIT_H_MM)
    sec.top_margin = Inches(PORTRAIT_MARGIN_IN)
    sec.bottom_margin = Inches(PORTRAIT_MARGIN_IN)
    sec.left_margin = Inches(PORTRAIT_MARGIN_IN)
    sec.right_margin = Inches(PORTRAIT_MARGIN_IN)
    sec.different_first_page_header_footer = False
    add_basic_page_number_footer(sec)


def configure_landscape_a4(sec) -> None:
    sec.orientation = WD_ORIENT.LANDSCAPE
    sec.page_width = Mm(PORTRAIT_H_MM)
    sec.page_height = Mm(PORTRAIT_W_MM)
    sec.top_margin = Inches(LAND_MARGIN_TB_IN)
    sec.bottom_margin = Inches(LAND_MARGIN_TB_IN)
    sec.left_margin = Inches(LAND_MARGIN_LR_IN)
    sec.right_margin = Inches(LAND_MARGIN_LR_IN)
    sec.different_first_page_header_footer = False
    add_basic_page_number_footer(sec)


def add_basic_page_number_footer(section) -> None:
    footer = section.footer
    footer.is_linked_to_previous = False
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)
    for el in list(p._p):
        if not el.tag.endswith("pPr"):
            p._p.remove(el)

    rpr = (
        f'<w:rPr><w:rFonts w:ascii="{FONT_NAME}" w:hAnsi="{FONT_NAME}"/>'
        f'<w:color w:val="000000"/><w:sz w:val="18"/></w:rPr>'
    )
    for snippet in [
        f'<w:r {nsdecls("w")}>{rpr}<w:fldChar w:fldCharType="begin"/></w:r>',
        f'<w:r {nsdecls("w")}>{rpr}<w:instrText xml:space="preserve"> PAGE </w:instrText></w:r>',
        f'<w:r {nsdecls("w")}>{rpr}<w:fldChar w:fldCharType="separate"/></w:r>',
        f'<w:r {nsdecls("w")}>{rpr}<w:fldChar w:fldCharType="end"/></w:r>',
    ]:
        p._p.append(parse_xml(snippet))


def set_cell_margins(cell, top=32, bottom=32, left=48, right=48) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    for old in tcPr.findall(qn("w:tcMar")):
        tcPr.remove(old)
    tcMar = OxmlElement("w:tcMar")
    for side, val in [("top", top), ("bottom", bottom), ("left", left), ("right", right)]:
        node = OxmlElement(f"w:{side}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def set_cell_borders(cell, top=None, bottom=None, left="nil", right="nil") -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    for old in tcPr.findall(qn("w:tcBorders")):
        tcPr.remove(old)
    tcBorders = OxmlElement("w:tcBorders")
    for side, spec in [("top", top), ("bottom", bottom), ("left", left), ("right", right)]:
        el = OxmlElement(f"w:{side}")
        if spec is None or spec == "nil":
            el.set(qn("w:val"), "nil")
        else:
            sz, color = spec
            el.set(qn("w:val"), "single")
            el.set(qn("w:sz"), str(sz))
            el.set(qn("w:space"), "0")
            el.set(qn("w:color"), color)
        tcBorders.append(el)
    tcPr.append(tcBorders)


def set_cell_width_dxa(cell, dxa: int) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    for old in tcPr.findall(qn("w:tcW")):
        tcPr.remove(old)
    tcW = OxmlElement("w:tcW")
    tcW.set(qn("w:w"), str(dxa))
    tcW.set(qn("w:type"), "dxa")
    tcPr.append(tcW)


def set_table_fixed_grid(tbl, col_widths_in: List[float]) -> List[int]:
    dxa_list = [max(180, int(round(w * 1440.0))) for w in col_widths_in]
    total_dxa = sum(dxa_list)

    tblPr = tbl._tbl.tblPr
    for tag in ("w:tblW", "w:tblLayout", "w:tblCellMar"):
        for old in tblPr.findall(qn(tag)):
            tblPr.remove(old)

    tblW = OxmlElement("w:tblW")
    tblW.set(qn("w:w"), str(total_dxa))
    tblW.set(qn("w:type"), "dxa")
    tblPr.append(tblW)

    tblLayout = OxmlElement("w:tblLayout")
    tblLayout.set(qn("w:type"), "fixed")
    tblPr.append(tblLayout)

    for old in tbl._tbl.findall(qn("w:tblGrid")):
        tbl._tbl.remove(old)
    tblGrid = OxmlElement("w:tblGrid")
    for dxa in dxa_list:
        gc = OxmlElement("w:gridCol")
        gc.set(qn("w:w"), str(dxa))
        tblGrid.append(gc)
    tblPr.addnext(tblGrid)
    return dxa_list


def set_row_cant_split(row) -> None:
    trPr = row._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:cantSplit"))


def set_row_header(row) -> None:
    trPr = row._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:tblHeader"))


# ---------------------------------------------------------------------------
# Typography, Escaping, and Plain Text Cleaning
# ---------------------------------------------------------------------------

LATEX_MAP = {
    r"\Delta": "\u0394",
    r"\Phi": "\u03a6",
    r"\Psi": "\u03a8",
    r"\Sigma": "\u03a3",
    r"\Theta": "\u0398",
    r"\Omega": "\u03a9",
    r"\alpha": "\u03b1",
    r"\beta": "\u03b2",
    r"\gamma": "\u03b3",
    r"\delta": "\u03b4",
    r"\varepsilon": "\u03b5",
    r"\epsilon": "\u03b5",
    r"\theta": "\u03b8",
    r"\lambda": "\u03bb",
    r"\mu": "\u03bc",
    r"\rho": "\u03c1",
    r"\sigma": "\u03c3",
    r"\tau": "\u03c4",
    r"\psi": "\u03c8",
    r"\le": "\u2264",
    r"\ge": "\u2265",
    r"\neq": "\u2260",
    r"\times": "\u00d7",
    r"\pm": "\u00b1",
    r"\mid": "|",
    r"\in": "\u2208",
    r"\dots": "\u2026",
    r"\sum": "\u2211",
    r"\ln": "ln",
    r"\operatorname{diag}": "diag",
    r"\mathbb{I}": "I",
    r"\%": "%",
}


def to_word_apostrophe(s: str) -> str:
    """Convert ASCII straight quotes and apostrophes in prose to Word smart quotes, leaving URLs untouched."""
    if not s or ("'" not in s and '"' not in s):
        return s
    parts = re.split(r"(https?://\S+)", s)
    out: List[str] = []
    for part in parts:
        if part.startswith("http"):
            out.append(part)
        else:
            p_conv = part.replace("'", "\u2019")
            p_conv = re.sub(r'(^|[\s(\[{])"', lambda m: m.group(1) + "\u201c", p_conv)
            p_conv = p_conv.replace('"', "\u201d")
            out.append(p_conv)
    return "".join(out)


def unescape_md_stars(s: str) -> str:
    return s.replace(r"\*", "*")


def strip_positive_plus(s: str) -> str:
    """Remove leading '+' before positive numbers while keeping algebraic expressions intact."""
    return re.sub(r"(?<![A-Za-z0-9^_+\-t])\+([0-9]+(?:\.[0-9]+)?%?)", r"\1", s)


# ---------------------------------------------------------------------------
# Native Word OMML Equation Builders
# ---------------------------------------------------------------------------

def _mr(text: str, upright: bool = False, sz_half: int = 20) -> str:
    sty = '<m:rPr><m:sty m:val="p"/></m:rPr>' if upright else ""
    escaped = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return (
        f"<m:r>{sty}"
        f'<w:rPr><w:rFonts w:ascii="{MATH_FONT}" w:hAnsi="{MATH_FONT}"/>'
        f'<w:color w:val="000000"/><w:sz w:val="{sz_half}"/></w:rPr>'
        f"<m:t>{escaped}</m:t></m:r>"
    )


def _msub(base_xml: str, sub_xml: str) -> str:
    return f"<m:sSub><m:e>{base_xml}</m:e><m:sub>{sub_xml}</m:sub></m:sSub>"


def _msup(base_xml: str, sup_xml: str) -> str:
    return f"<m:sSup><m:e>{base_xml}</m:e><m:sup>{sup_xml}</m:sup></m:sSup>"


def _msubsup(base_xml: str, sub_xml: str, sup_xml: str) -> str:
    return f"<m:sSubSup><m:e>{base_xml}</m:e><m:sub>{sub_xml}</m:sub><m:sup>{sup_xml}</m:sup></m:sSubSup>"


def _mfrac(num_xml: str, den_xml: str, no_bar: bool = False) -> str:
    pr = '<m:fPr><m:type m:val="noBar"/></m:fPr>' if no_bar else ""
    return f"<m:f>{pr}<m:num>{num_xml}</m:num><m:den>{den_xml}</m:den></m:f>"


def _mparen(inner_xml: str, beg: str = "(", end: str = ")") -> str:
    return (
        f'<m:d><m:dPr><m:begChr m:val="{beg}"/><m:endChr m:val="{end}"/></m:dPr>'
        f"<m:e>{inner_xml}</m:e></m:d>"
    )


def _macc(inner_xml: str, chr_val: str = "\u0302") -> str:
    return f'<m:acc><m:accPr><m:chr m:val="{chr_val}"/></m:accPr><m:e>{inner_xml}</m:e></m:acc>'


def _mbar(inner_xml: str) -> str:
    return f'<m:bar><m:barPr><m:pos m:val="top"/></m:barPr><m:e>{inner_xml}</m:e></m:bar>'


def _msum(sub_xml: str, sup_xml: Optional[str], body_xml: str) -> str:
    if sup_xml is not None:
        return (
            '<m:nary><m:naryPr><m:chr m:val="\u2211"/></m:naryPr>'
            f"<m:sub>{sub_xml}</m:sub><m:sup>{sup_xml}</m:sup><m:e>{body_xml}</m:e></m:nary>"
        )
    return (
        '<m:nary><m:naryPr><m:chr m:val="\u2211"/><m:supHide m:val="1"/></m:naryPr>'
        f"<m:sub>{sub_xml}</m:sub><m:sup/><m:e>{body_xml}</m:e></m:nary>"
    )


def _mbinom(top_txt: str, bot_txt: str, sz_half: int = 20) -> str:
    return _mparen(_mfrac(_mr(top_txt, upright=True, sz_half=sz_half), _mr(bot_txt, upright=True, sz_half=sz_half), no_bar=True))


def build_display_omml_xml(eq_num: str) -> str:
    s = 20  # 10 pt
    if eq_num == "1":
        inner = (
            _msub(_mr("y"), _mr("t"))
            + _mr(" = ")
            + _mr("\u03bc")
            + _mparen(_mr("\u03c4"))
            + _mr(" + ")
            + _msum(
                _mr("k=1"),
                _mr("p"),
                _msub(_mr("\u03a6", upright=True), _mr("k"))
                + _mparen(_mr("\u03c4"))
                + _msub(_mr("y"), _mr("t\u2212k")),
            )
            + _mr(" + ")
            + _msub(_mr("u"), _mr("t"))
            + _mparen(_mr("\u03c4"))
            + _mr(",    ", upright=True)
            + _msub(_mr("Q"), _mr("\u03c4"))
            + _mparen(
                _msub(_mr("u"), _mr("t"))
                + _mparen(_mr("\u03c4"))
                + _mr(" | ")
                + _msub(_mr("\u03a9", upright=True), _mr("t\u22121"))
            )
            + _mr(" = 0.")
        )
    elif eq_num == "2a":
        s = 19  # 9.5 pt so double fraction fits cleanly on one line
        num1 = (
            _msubsup(_macc(_mr("\u03c3", sz_half=s)), _mr("jj", sz_half=s), _mr("\u22121", sz_half=s))
            + _mparen(_mr("\u03c4", sz_half=s))
            + _msum(
                _mr("h=0", sz_half=s),
                _mr("H\u22121", sz_half=s),
                _msup(
                    _mparen(
                        _msubsup(_mr("e", sz_half=s), _mr("i", sz_half=s), _mr("\u2032", sz_half=s))
                        + _msub(_macc(_mr("\u03a8", upright=True, sz_half=s)), _mr("h", sz_half=s))
                        + _mparen(_mr("\u03c4", sz_half=s))
                        + _macc(_mr("\u03a3", upright=True, sz_half=s))
                        + _mparen(_mr("\u03c4", sz_half=s))
                        + _msub(_mr("e", sz_half=s), _mr("j", sz_half=s))
                    ),
                    _mr("2", sz_half=s),
                ),
            )
        )
        den1 = _msum(
            _mr("h=0", sz_half=s),
            _mr("H\u22121", sz_half=s),
            _msubsup(_mr("e", sz_half=s), _mr("i", sz_half=s), _mr("\u2032", sz_half=s))
            + _msub(_macc(_mr("\u03a8", upright=True, sz_half=s)), _mr("h", sz_half=s))
            + _mparen(_mr("\u03c4", sz_half=s))
            + _macc(_mr("\u03a3", upright=True, sz_half=s))
            + _mparen(_mr("\u03c4", sz_half=s))
            + _msub(_macc(_mr("\u03a8", upright=True, sz_half=s)), _mr("h", sz_half=s))
            + _msup(_mparen(_mr("\u03c4", sz_half=s)), _mr("\u2032", sz_half=s))
            + _msub(_mr("e", sz_half=s), _mr("i", sz_half=s)),
        )
        inner = (
            _msubsup(_mr("\u03b8", sz_half=s), _mr("ij", sz_half=s), _mr("H", sz_half=s))
            + _mparen(_mr("\u03c4", sz_half=s))
            + _mr(" = ", sz_half=s)
            + _mfrac(num1, den1)
            + _mr(",    ", upright=True, sz_half=s)
            + _msubsup(_macc(_mr("\u03b8", sz_half=s), "\u0303"), _mr("ij", sz_half=s), _mr("H", sz_half=s))
            + _mparen(_mr("\u03c4", sz_half=s))
            + _mr(" = ", sz_half=s)
            + _mfrac(
                _msubsup(_mr("\u03b8", sz_half=s), _mr("ij", sz_half=s), _mr("H", sz_half=s)) + _mparen(_mr("\u03c4", sz_half=s)),
                _msum(
                    _mr("k=1", sz_half=s),
                    _mr("N", sz_half=s),
                    _msubsup(_mr("\u03b8", sz_half=s), _mr("ik", sz_half=s), _mr("H", sz_half=s)) + _mparen(_mr("\u03c4", sz_half=s)),
                ),
            )
            + _mr(",", sz_half=s)
        )
    elif eq_num == "3":
        s = 19
        th_ij = _msubsup(_macc(_mr("\u03b8", sz_half=s), "\u0303"), _mr("ij,w", sz_half=s), _mr("H", sz_half=s)) + _mparen(_mr("\u03c4", sz_half=s))
        th_ji = _msubsup(_macc(_mr("\u03b8", sz_half=s), "\u0303"), _mr("ji,w", sz_half=s), _mr("H", sz_half=s)) + _mparen(_mr("\u03c4", sz_half=s))
        inner = (
            _msub(_mr("TCI", upright=True, sz_half=s), _mr("w", sz_half=s))
            + _mparen(_mr("\u03c4", sz_half=s))
            + _mr(" = ", sz_half=s)
            + _mfrac(_mr("100", upright=True, sz_half=s), _mr("N", sz_half=s))
            + _msum(_mr("i\u2260j", sz_half=s), None, th_ij)
            + _mr(",   ", upright=True, sz_half=s)
            + _msub(_mr("TO", upright=True, sz_half=s), _mr("i,w", sz_half=s))
            + _mparen(_mr("\u03c4", sz_half=s))
            + _mr(" = 100", sz_half=s)
            + _msum(_mr("j\u2260i", sz_half=s), None, th_ji)
            + _mr(",   ", upright=True, sz_half=s)
            + _msub(_mr("FROM", upright=True, sz_half=s), _mr("i,w", sz_half=s))
            + _mparen(_mr("\u03c4", sz_half=s))
            + _mr(" = 100", sz_half=s)
            + _msum(_mr("j\u2260i", sz_half=s), None, th_ij)
            + _mr(",", sz_half=s)
        )
    elif eq_num == "2b":
        inner = (
            _msub(_macc(_mr("\u03a3", upright=True)), _mr("tw", upright=True))
            + _mparen(_mr("\u03c4"))
            + _mr(" = ")
            + _mfrac(_mr("W \u2212 1"), _mr("W \u2212 N \u2212 2"))
            + _mr(" ")
            + _msubsup(_macc(_mr("U"), "\u0303"), _mr("w"), _mr("\u2032"))
            + _mparen(_mr("\u03c4"))
            + _mr(" diag", upright=True)
            + _mparen(_macc(_mr("w"), "\u0303"))
            + _msub(_macc(_mr("U"), "\u0303"), _mr("w"))
            + _mparen(_mr("\u03c4"))
            + _mr(".")
        )
    elif eq_num == "4a":
        inner = (
            _msubsup(_mr("\u0394CoVaR", upright=True), _mr("i | S, w"), _mr("0.05", upright=True))
            + _mr(" = \u2212")
            + _msubsup(_macc(_mr("\u03b2")), _mr("i,w"), _mr("S"))
            + _mparen(_mr("0.05", upright=True))
            + _mparen(
                _msub(_mr("Q"), _mr("0.05", upright=True))
                + _mparen(_msubsup(_mr("r"), _mr("w"), _mr("S,\u2212i")))
                + _mr(" \u2212 ")
                + _msub(_mr("Q"), _mr("0.50", upright=True))
                + _mparen(_msubsup(_mr("r"), _mr("w"), _mr("S,\u2212i"))),
                beg="[",
                end="]",
            )
            + _mr(",")
        )
    elif eq_num == "4b":
        inner = (
            _msubsup(_mr("\u0394CoVaR", upright=True), _mr("i | S, w"), _mr("0.05, std", upright=True))
            + _mr(" = ")
            + _mfrac(
                _msubsup(_mr("\u0394CoVaR", upright=True), _mr("i | S, w"), _mr("0.05", upright=True)),
                _msub(_macc(_mr("\u03c3")), _mr("i,w")),
            )
            + _mr(".")
        )
    elif eq_num == "5a":
        inner = (
            _msub(_mr("Y"), _mr("i,t"))
            + _mr(" = ")
            + _msub(_mr("\u03b1"), _mr("i"))
            + _mr(" + ")
            + _msub(_mr("\u03bb"), _mr("t"))
            + _mr(" + ")
            + _msum(
                _mr("r\u2208{Tight, Post}", upright=True),
                None,
                _msub(_mr("\u03b2"), _mr("r"))
                + _mparen(
                    _msub(_mr("\ud835\udd40", upright=True), _mr("i\u2208Treat", upright=True))
                    + _mr(" \u00d7 ")
                    + _msub(_mr("\ud835\udd40", upright=True), _mr("t\u2208r", upright=True))
                ),
            )
            + _mr(" + ")
            + _msub(_mr("\u03b5"), _mr("i,t"))
            + _mr(",")
        )
    elif eq_num == "5b":
        s = 18  # 9 pt so long Eq (5b) fits cleanly across A4 Portrait width
        inner = (
            _msubsup(_mr("Y", sz_half=s), _mr("i,t", sz_half=s), _mr("q=0.05", sz_half=s))
            + _mr(" = ", sz_half=s)
            + _msub(_mr("\u03b1", sz_half=s), _mr("i", sz_half=s))
            + _mr(" + ", sz_half=s)
            + _msub(_mr("\u03bb", sz_half=s), _mr("t", sz_half=s))
            + _mr(" + ", sz_half=s)
            + _msum(
                _mr("g\u2208{Corp, NonBank}", upright=True, sz_half=s),
                None,
                _msum(
                    _mr("r\u2208{Tight, Post}", upright=True, sz_half=s),
                    None,
                    _msub(_mr("\u03b2", sz_half=s), _mr("g,r", sz_half=s))
                    + _mparen(
                        _msub(_mr("\ud835\udd40", upright=True, sz_half=s), _mr("i\u2208g", sz_half=s))
                        + _mr(" \u00d7 ", sz_half=s)
                        + _msub(_mr("\ud835\udd40", upright=True, sz_half=s), _mr("t\u2208r", sz_half=s))
                    ),
                ),
            )
            + _mr(" + ", sz_half=s)
            + _msup(_mr("\u03b3", sz_half=s), _mr("\u2032", sz_half=s))
            + _mparen(
                _msub(_mr("Z", sz_half=s), _mr("i,t\u22121", sz_half=s))
                + _mr(" \u00d7 ", sz_half=s)
                + _msub(_mr("\ud835\udd40", upright=True, sz_half=s), _mr("t\u2208Tight", upright=True, sz_half=s))
            )
            + _mr(" + ", sz_half=s)
            + _mr("\u03b4 ", sz_half=s)
            + _msub(_mr("IAS29_NonBank", upright=True, sz_half=s), _mr("i,t", sz_half=s))
            + _mr(" + ", sz_half=s)
            + _msub(_mr("\u03b5", sz_half=s), _mr("i,t", sz_half=s))
            + _mr(".", sz_half=s)
        )
    elif eq_num == "5c":
        inner = (
            _msub(_mr("Y"), _mr("i,t"))
            + _mr(" = ")
            + _msub(_mr("\u03b1"), _mr("i"))
            + _mr(" + ")
            + _msub(_mr("\u03bb"), _mr("t"))
            + _mr(" + ")
            + _msup(_mr("\u03b2"), _mr("\u2032"))
            + _msubsup(_mr("X"), _mr("i,t"), _mr("TSPB", upright=True))
            + _mr(" + ")
            + _msub(_mr("\u03b5"), _mr("i,t"))
            + _mr(",")
        )
    elif eq_num == "5d":
        inner = (
            _msub(_mr("G"), _mr("t"))
            + _mr(" = a + ")
            + _msub(_mr("b"), _mr("1"))
            + _mr(" ln ", upright=True)
            + _msub(_mbar(_mr("N")), _mr("t"))
            + _mr(" + ")
            + _msub(_mr("b"), _mr("2"))
            + _msub(_mbar(_mr("O")), _mr("t"))
            + _mr(" + ct + ")
            + _msub(_mr("e"), _mr("t"))
            + _mr(",")
        )
    elif eq_num == "6":
        s = 19
        inner = (
            _msub(_mr("\u0394", upright=True, sz_half=s), _mr("h", sz_half=s))
            + _msubsup(_mr("Y", sz_half=s), _mr("i,t+h", sz_half=s), _mr("q=0.05", sz_half=s))
            + _mr(" = ", sz_half=s)
            + _msub(_mr("\u03b1", sz_half=s), _mr("i,h", sz_half=s))
            + _mr(" + ", sz_half=s)
            + _msub(_mr("\u03b2", sz_half=s), _mr("g,h", sz_half=s))
            + _mr("\u0394", upright=True, sz_half=s)
            + _msubsup(_mr("R", sz_half=s), _mr("t", sz_half=s), _mr("CBRT", upright=True, sz_half=s))
            + _mr(" + ", sz_half=s)
            + _msub(_mr("\u03c8", sz_half=s), _mr("1,h", sz_half=s))
            + _msubsup(_mr("CPI", upright=True, sz_half=s), _mr("t", sz_half=s), _mr("YoY", upright=True, sz_half=s))
            + _mr(" + ", sz_half=s)
            + _msub(_mr("\u03c8", sz_half=s), _mr("2,h", sz_half=s))
            + _msubsup(_mr("Vol", upright=True, sz_half=s), _mr("t", sz_half=s), _mr("USDTRY", upright=True, sz_half=s))
            + _mr(" + ", sz_half=s)
            + _msub(_mr("\u03c8", sz_half=s), _mr("3,h", sz_half=s))
            + _msubsup(_mr("Y", sz_half=s), _mr("i,t\u22121", sz_half=s), _mr("q=0.05", sz_half=s))
            + _mr(" + ", sz_half=s)
            + _msub(_mr("u", sz_half=s), _mr("i,t+h", sz_half=s))
            + _mr(",", sz_half=s)
        )
    else:
        raise ValueError(f"Unsupported equation number: {eq_num}")

    return (
        f'<m:oMathPara xmlns:m="{M_NS}" xmlns:w="{W_NS}">'
        f"<m:oMath>{inner}</m:oMath></m:oMathPara>"
    )


def render_display_equation(doc: Document, eq_num: str, printable_w_in: float) -> None:
    tbl = doc.add_table(rows=1, cols=2)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    w_eq = round(printable_w_in * 0.90, 3)
    w_tag = round(printable_w_in - w_eq, 3)
    dxa_list = set_table_fixed_grid(tbl, [w_eq, w_tag])
    set_row_cant_split(tbl.rows[0])

    c0, c1 = tbl.rows[0].cells[0], tbl.rows[0].cells[1]
    set_cell_width_dxa(c0, dxa_list[0])
    set_cell_width_dxa(c1, dxa_list[1])
    set_cell_margins(c0, top=40, bottom=40, left=0, right=0)
    set_cell_margins(c1, top=40, bottom=40, left=0, right=0)
    set_cell_borders(c0, top=None, bottom=None, left="nil", right="nil")
    set_cell_borders(c1, top=None, bottom=None, left="nil", right="nil")
    c0.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
    c1.vertical_alignment = WD_ALIGN_VERTICAL.CENTER

    p_eq = c0.paragraphs[0]
    p_eq.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_eq.paragraph_format.space_before = Pt(3)
    p_eq.paragraph_format.space_after = Pt(3)
    p_eq.paragraph_format.line_spacing = 1.15
    p_eq._p.append(parse_xml(build_display_omml_xml(eq_num)))

    p_tag = c1.paragraphs[0]
    p_tag.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    p_tag.paragraph_format.space_before = Pt(3)
    p_tag.paragraph_format.space_after = Pt(3)
    p_tag.paragraph_format.line_spacing = 1.15
    _emit_styled_run(p_tag, f"({eq_num})", font_size=10.0, color=TEXT_COLOR)


# ---------------------------------------------------------------------------
# Styled Run & Inline Math Renderers
# ---------------------------------------------------------------------------

UPRIGHT_WORDS = {
    "NET", "TO", "FROM", "TCI", "RMSE", "MAE", "OOS", "QVAR", "SHAP",
    "CoVaR", "SD", "SE", "MKT", "SMB", "Bank", "Corp", "CBRT", "TSPB",
    "Surprise", "Non", "Other", "Own", "Corporates", "Banks", "Others",
    "USD", "TRY", "diag", "ln", "max", "corr",
}


def _emit_styled_run(
    p,
    text: str,
    *,
    bold: bool = False,
    italic: bool = False,
    superscript: bool = False,
    subscript: bool = False,
    font_size: float = 10.0,
    color: RGBColor = TEXT_COLOR,
) -> None:
    if not text:
        return
    r = p.add_run(text)
    r.font.name = FONT_NAME
    r.font.size = Pt(font_size)
    r.font.color.rgb = color
    r.bold = bold
    r.italic = italic
    r.font.superscript = superscript
    r.font.subscript = subscript


def _clean_latex_base(math_str: str) -> str:
    s = math_str.strip()
    s = s.replace(r"\!", "")
    s = s.replace(r"\overline{\text{NET}}", "NET\u0304")
    s = s.replace(r"\bar{N}", "N\u0304")
    s = s.replace(r"\bar{O}", "O\u0304")
    s = s.replace(r"\tilde{\theta}", "\u03b8\u0303")
    s = s.replace(r"\tilde{\Theta}", "\u0398\u0303")
    s = s.replace(r"\tilde{U}", "U\u0303")
    s = s.replace(r"\tilde{w}", "w\u0303")
    s = s.replace(r"\hat{\Phi}", "\u03a6\u0302")
    s = s.replace(r"\hat{\Psi}", "\u03a8\u0302")
    s = s.replace(r"\hat{\Sigma}", "\u03a3\u0302")
    s = s.replace(r"\hat{\beta}", "\u03b2\u0302")
    s = s.replace(r"\hat{\sigma}", "\u03c3\u0302")
    s = re.sub(r"\\sqrt\{([^}]*)\}", "\u221a" + r"\1", s)
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = s.replace(r"\{", "{").replace(r"\}", "}")
    for k, v in LATEX_MAP.items():
        s = s.replace(k, v)
    s = s.replace(r"\,", " ").replace(r"\;", " ").replace(r"\ ", " ")
    s = s.replace("'", "\u2032")
    s = re.sub(r"\s+", " ", s).strip()
    return strip_positive_plus(s)


def _render_inline_omml_special(p, math_str: str, font_size: float = 10.0) -> bool:
    """Render special inline LaTeX constructs (binomials, hats/tildes with indices) as native inline OMML."""
    sz_h = max(14, int(round(font_size * 2)))
    m_bin = re.fullmatch(r"\\binom\{([^}]+)\}\{([^}]+)\}(.*)", math_str.strip())
    if m_bin:
        n_s, k_s, tail = m_bin.group(1), m_bin.group(2), m_bin.group(3).strip()
        inner = _mbinom(n_s, k_s, sz_half=sz_h)
        if tail:
            inner += _mr(" " + _clean_latex_base(tail), upright=True, sz_half=sz_h)
        xml = f'<m:oMath xmlns:m="{M_NS}" xmlns:w="{W_NS}">{inner}</m:oMath>'
        p._p.append(parse_xml(xml))
        return True
    return False


def _render_math_runs(
    p,
    math_str: str,
    *,
    bold: bool = False,
    font_size: float = 10.0,
    color: RGBColor = TEXT_COLOR,
) -> None:
    if _render_inline_omml_special(p, math_str, font_size=font_size):
        return
    s = _clean_latex_base(math_str)
    i = 0
    n = len(s)
    buf: List[str] = []

    def flush_buf() -> None:
        if buf:
            tok = "".join(buf)
            buf.clear()
            for part in re.findall(r"[A-Za-z]+|[^A-Za-z]+", tok):
                is_upright = part in UPRIGHT_WORDS or len(part) > 2
                if re.fullmatch(r"[A-Za-z]+", part) and not is_upright:
                    _emit_styled_run(p, part, bold=bold, italic=True, font_size=font_size, color=color)
                else:
                    _emit_styled_run(p, part, bold=bold, italic=False, font_size=font_size, color=color)

    while i < n:
        ch = s[i]
        if ch in ("_", "^") and i + 1 < n:
            flush_buf()
            is_sup = ch == "^"
            i += 1
            if s[i] == "{":
                depth = 1
                j = i + 1
                while j < n and depth > 0:
                    if s[j] == "{":
                        depth += 1
                    elif s[j] == "}":
                        depth -= 1
                    j += 1
                inner = s[i + 1 : j - 1]
                i = j
            else:
                inner = s[i]
                i += 1
            is_it = bool(re.fullmatch(r"[a-z]", inner))
            _emit_styled_run(
                p,
                inner,
                bold=bold,
                italic=is_it,
                superscript=is_sup,
                subscript=not is_sup,
                font_size=font_size,
                color=color,
            )
        elif ch in ("{", "}"):
            i += 1
        else:
            buf.append(ch)
            i += 1
    flush_buf()


# ---------------------------------------------------------------------------
# Reference Bookmarks & Internal Blue Hyperlinks
# ---------------------------------------------------------------------------

def _norm_author_key(s: str) -> str:
    s = re.sub(r"(?:\u2019s|'s)$", "", s.strip())
    s_ascii = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode("ascii")
    return re.sub(r"[^a-z]", "", s_ascii.lower())


ORG_PREFIXES = [
    "Bloomberg HT",
    "Capital Markets Board of Türkiye",
    "Gedik Yatırım",
    "Habertürk",
    "Securities Finance Times",
    "Turkish Capital Markets Association",
    "Türkiye İş Bankası",
    "World Bank",
]


def _extract_ref_key(ref_line: str) -> Optional[Tuple[str, str]]:
    author_raw = None
    for org in ORG_PREFIXES:
        if ref_line.startswith(org):
            author_raw = org
            break
    if author_raw is None:
        author_raw = ref_line.split(",")[0].strip()
    ym = re.search(r"\((\d{4}[a-z]?|n\.d\.)", ref_line)
    if not ym:
        return None
    return (_norm_author_key(author_raw), ym.group(1))


def build_bookmark_registry(lines: List[str]) -> Dict[Tuple[str, str], str]:
    reg: Dict[Tuple[str, str], str] = {}
    in_refs = False
    for line in lines:
        st = line.strip()
        if st == "## References":
            in_refs = True
            continue
        if st.startswith("## Appendix"):
            break
        if in_refs and st and st != "---":
            key = _extract_ref_key(st)
            if key:
                bm = f"ref_{key[0]}_{re.sub(r'[^a-z0-9]', '', key[1])}"
                reg[key] = bm
    return reg


_BM_IDS = itertools.count(1)


def wrap_paragraph_bookmark(p, bm_name: str) -> None:
    bm_id = str(next(_BM_IDS))
    start_el = parse_xml(f'<w:bookmarkStart {nsdecls("w")} w:id="{bm_id}" w:name="{bm_name}"/>')
    end_el = parse_xml(f'<w:bookmarkEnd {nsdecls("w")} w:id="{bm_id}"/>')
    pPr = p._p.pPr
    if pPr is not None:
        pPr.addnext(start_el)
    else:
        p._p.insert(0, start_el)
    p._p.append(end_el)


def _add_internal_hyperlink(
    p,
    anchor: str,
    text: str,
    *,
    bold: bool = False,
    italic: bool = False,
    font_size: float = 10.0,
) -> None:
    sz_half = int(round(font_size * 2))
    b_tag = "<w:b/>" if bold else ""
    i_tag = "<w:i/>" if italic else ""
    escaped = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    hl_xml = (
        f'<w:hyperlink {nsdecls("w")} w:anchor="{anchor}" w:history="1">'
        f"  <w:r>"
        f"    <w:rPr>"
        f'      <w:rFonts w:ascii="{FONT_NAME}" w:hAnsi="{FONT_NAME}"/>'
        f"      {b_tag}{i_tag}"
        f'      <w:color w:val="{BLUE_HEX}"/>'
        f'      <w:sz w:val="{sz_half}"/>'
        f"    </w:rPr>"
        f'    <w:t xml:space="preserve">{escaped}</w:t>'
        f"  </w:r>"
        f"</w:hyperlink>"
    )
    p._p.append(parse_xml(hl_xml))


_U_UP = r"A-Z\u00c0-\u00de\u0100-\u017f"
_U_LO = r"a-z\u00df-\u00ff\u0100-\u017f"
_U_AL = _U_UP + _U_LO
_SINGLE_SUR = rf"[{_U_UP}][{_U_AL}\u2019'\-]+"
ORG_REGEX = (
    r"Capital\s+Markets\s+Board\s+of\s+T\u00fcrkiye|"
    r"Turkish\s+Capital\s+Markets\s+Association|"
    r"T\u00fcrkiye\s+\u0130\u015f\s+Bankas\u0131|"
    r"Securities\s+Finance\s+Times|"
    r"Bloomberg\s+HT|Gedik\s+Yat\u0131r\u0131m|World\s+Bank|Habert\u00fcrk"
)
AUTHOR_EXPR = rf"(?:{ORG_REGEX}|Montiel\s+Olea|{_SINGLE_SUR})"
YEAR_TOKEN = r"(?:(?:19|20)\d{2}[a-z]?|n\.d\.)"
PAREN_CITE_ITEM = (
    rf"{AUTHOR_EXPR}"
    rf"(?:\s+(?:&|and)\s+{AUTHOR_EXPR}|\s+et\s+al\.)?"
    rf",\s*{YEAR_TOKEN}(?:,\s*{YEAR_TOKEN})*"
)
NARR_AUTHOR = rf"(?:{ORG_REGEX}|Montiel\s+Olea|(?!TWFE\b)[{_U_UP}][{_U_AL}\u2019'\-]*[{_U_LO}][{_U_AL}\u2019'\-]*)"


def _lookup_bm(author_expr: str, year_str: str, ref_reg: Dict[Tuple[str, str], str]) -> Optional[str]:
    clean = re.sub(r"\s+et\s+al\.?$", "", author_expr.strip())
    first = re.split(r"\s+(?:&|and)\s+", clean)[0].strip()
    key = (_norm_author_key(first), year_str.strip())
    if key in ref_reg:
        return ref_reg[key]
    for (rk, ry), bm in ref_reg.items():
        if ry == year_str.strip() and rk.startswith(_norm_author_key(first)):
            return bm
    return None


def _emit_paren_cite_group(
    p,
    group_text: str,
    *,
    bold: bool,
    italic: bool,
    font_size: float,
    ref_reg: Dict[Tuple[str, str], str],
) -> None:
    item_pat = re.compile(PAREN_CITE_ITEM)
    matches = list(item_pat.finditer(group_text))
    if not matches or not any(_lookup_bm(m.group(0).split(",")[0], re.findall(YEAR_TOKEN, m.group(0))[0], ref_reg) for m in matches):
        _emit_styled_run(p, group_text, bold=bold, italic=italic, font_size=font_size, color=TEXT_COLOR)
        return
    pos = 0
    for m in matches:
        if m.start() > pos:
            _emit_styled_run(p, group_text[pos : m.start()], bold=bold, italic=italic, font_size=font_size, color=TEXT_COLOR)
        item_str = m.group(0)
        parts = [x.strip() for x in item_str.split(",")]
        auth_part = parts[0]
        yrs = [y for y in parts[1:] if re.fullmatch(YEAR_TOKEN, y)]
        first_bm = _lookup_bm(auth_part, yrs[0], ref_reg) if yrs else None
        if len(yrs) == 1 and first_bm:
            _add_internal_hyperlink(p, first_bm, item_str, bold=bold, italic=italic, font_size=font_size)
        elif len(yrs) > 1 and first_bm:
            _add_internal_hyperlink(p, first_bm, f"{auth_part}, ", bold=bold, italic=italic, font_size=font_size)
            for idx_y, y in enumerate(yrs):
                bm_y = _lookup_bm(auth_part, y, ref_reg) or first_bm
                _add_internal_hyperlink(p, bm_y, y, bold=bold, italic=italic, font_size=font_size)
                if idx_y < len(yrs) - 1:
                    _emit_styled_run(p, ", ", bold=bold, italic=italic, font_size=font_size, color=TEXT_COLOR)
        else:
            _emit_styled_run(p, item_str, bold=bold, italic=italic, font_size=font_size, color=TEXT_COLOR)
        pos = m.end()
    if pos < len(group_text):
        _emit_styled_run(p, group_text[pos:], bold=bold, italic=italic, font_size=font_size, color=TEXT_COLOR)


def _emit_plain_with_links(
    p,
    text: str,
    *,
    bold: bool,
    italic: bool,
    font_size: float,
    color: RGBColor,
    ref_reg: Optional[Dict[Tuple[str, str], str]],
) -> None:
    if not text:
        return
    if ref_reg is None:
        _emit_styled_run(p, text, bold=bold, italic=italic, font_size=font_size, color=color)
        return

    link_re = re.compile(
        rf"(?P<paren>\([^()]*?{PAREN_CITE_ITEM}[^()]*?\))"
        rf"|(?P<narr>{NARR_AUTHOR}(?:\s+(?:&|and)\s+{NARR_AUTHOR}|\s+et\s+al\.)?(?:\u2019s|'s)?\s*\({YEAR_TOKEN}\))"
        rf"|(?P<tblfig>\b(?:Tables?|Figures?)\s+(?:A?\d+)(?:\s*(?:-|and)\s*(?:A?\d+))?)"
        rf"|(?P<barecite>{PAREN_CITE_ITEM})"
    )

    pos = 0
    for m in link_re.finditer(text):
        if m.start() > pos:
            _emit_styled_run(p, text[pos : m.start()], bold=bold, italic=italic, font_size=font_size, color=color)
        if m.group("paren"):
            _emit_paren_cite_group(p, m.group("paren"), bold=bold, italic=italic, font_size=font_size, ref_reg=ref_reg)
        elif m.group("barecite"):
            _emit_paren_cite_group(p, m.group("barecite"), bold=bold, italic=italic, font_size=font_size, ref_reg=ref_reg)
        elif m.group("narr"):
            narr_str = m.group("narr")
            ym = re.search(rf"\(({YEAR_TOKEN})\)$", narr_str)
            auth = narr_str[: ym.start()].strip() if ym else ""
            yr = ym.group(1) if ym else ""
            bm = _lookup_bm(auth, yr, ref_reg) if ym else None
            if bm:
                _add_internal_hyperlink(p, bm, narr_str, bold=bold, italic=italic, font_size=font_size)
            else:
                _emit_styled_run(p, narr_str, bold=bold, italic=italic, font_size=font_size, color=color)
        elif m.group("tblfig"):
            tf = m.group("tblfig")
            is_tbl = tf.lower().startswith("table")
            num_pat = re.compile(r"\b(A?\d+)\b")
            sub_pos = 0
            for nm in num_pat.finditer(tf):
                if nm.start() > sub_pos:
                    _emit_styled_run(p, tf[sub_pos : nm.start()], bold=bold, italic=italic, font_size=font_size, color=color)
                anchor = f"{'tbl' if is_tbl else 'fig'}_{nm.group(1)}"
                _add_internal_hyperlink(p, anchor, nm.group(1), bold=bold, italic=italic, font_size=font_size)
                sub_pos = nm.end()
            if sub_pos < len(tf):
                _emit_styled_run(p, tf[sub_pos:], bold=bold, italic=italic, font_size=font_size, color=color)
        pos = m.end()

    if pos < len(text):
        _emit_styled_run(p, text[pos:], bold=bold, italic=italic, font_size=font_size, color=color)


def append_formatted_text(
    p,
    text: str,
    *,
    base_bold: bool = False,
    base_italic: bool = False,
    font_size: float = 10.0,
    color: RGBColor = TEXT_COLOR,
    ref_reg: Optional[Dict[Tuple[str, str], str]] = None,
) -> None:
    """Parse **bold**, *italic*, `code`, and $inline math$ into styled runs & hyperlinks."""
    if not text:
        return
    clean_text = strip_positive_plus(text)
    # Match escaped \*+ first so significance stars (* p < 0.10, ** p < 0.05) never trigger bold/italic
    tok_pat = re.compile(r"(\\\*+|\*\*[^*\n]+?\*\*|`[^`]+?`|\$[^$\n]+?\$|(?<!\*)\*[^*$\n]+?\*(?!\*))")
    pos = 0
    for m in tok_pat.finditer(clean_text):
        if m.start() > pos:
            plain = to_word_apostrophe(clean_text[pos : m.start()])
            _emit_plain_with_links(p, plain, bold=base_bold, italic=base_italic, font_size=font_size, color=color, ref_reg=ref_reg)
        tok = m.group(0)
        if tok.startswith(r"\*"):
            _emit_styled_run(p, tok.replace(r"\*", "*"), bold=base_bold, italic=base_italic, font_size=font_size, color=color)
        elif tok.startswith("**") and tok.endswith("**"):
            inner = tok[2:-2]
            append_formatted_text(p, inner, base_bold=True, base_italic=base_italic, font_size=font_size, color=color, ref_reg=ref_reg)
        elif tok.startswith("*") and tok.endswith("*"):
            inner = to_word_apostrophe(tok[1:-1])
            _emit_plain_with_links(p, inner, bold=base_bold, italic=True, font_size=font_size, color=color, ref_reg=ref_reg)
        elif tok.startswith("`") and tok.endswith("`"):
            inner = tok[1:-1]
            _emit_styled_run(p, inner, bold=base_bold, italic=base_italic, font_size=font_size, color=color)
        elif tok.startswith("$") and tok.endswith("$"):
            _render_math_runs(p, tok[1:-1], bold=base_bold, font_size=font_size, color=color)
        pos = m.end()
    if pos < len(clean_text):
        plain = to_word_apostrophe(clean_text[pos:])
        _emit_plain_with_links(p, plain, bold=base_bold, italic=base_italic, font_size=font_size, color=color, ref_reg=ref_reg)


# ---------------------------------------------------------------------------
# Math-Aware Table Parsing & Dynamic Content-Fitted Width Allocation
# ---------------------------------------------------------------------------

def split_md_row(line: str) -> Tuple[List[str], bool]:
    """Split a Markdown pipe row on '|' OUTSIDE $...$ math spans."""
    s = line.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|"):
        s = s[:-1]

    raw_cells: List[str] = []
    cur: List[str] = []
    in_math = False
    i = 0
    while i < len(s):
        ch = s[i]
        if ch == "\\" and i + 1 < len(s):
            cur.append(ch)
            cur.append(s[i + 1])
            i += 2
            continue
        if ch == "$":
            in_math = not in_math
            cur.append(ch)
        elif ch == "|" and not in_math:
            raw_cells.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
        i += 1
    raw_cells.append("".join(cur).strip())

    # Separator check (| :--- | :---: |)
    is_sep = all(bool(re.fullmatch(r":?-{2,}:?", c.replace(" ", ""))) for c in raw_cells if c != "")
    if is_sep:
        aligns = []
        for c in raw_cells:
            cs = c.replace(" ", "")
            if cs.startswith(":") and cs.endswith(":"):
                aligns.append(WD_ALIGN_PARAGRAPH.CENTER)
            elif cs.endswith(":"):
                aligns.append(WD_ALIGN_PARAGRAPH.RIGHT)
            else:
                aligns.append(WD_ALIGN_PARAGRAPH.LEFT)
        return aligns, True

    return raw_cells, False


def parse_md_table(lines: List[str], start_idx: int) -> Tuple[List[List[str]], List, int]:
    rows: List[List[str]] = []
    aligns: List = []
    i = start_idx
    n = len(lines)
    while i < n and lines[i].strip().startswith("|"):
        parsed, is_sep = split_md_row(lines[i])
        if is_sep:
            aligns = parsed
        else:
            rows.append(parsed)
        i += 1
    n_cols = len(rows[0]) if rows else 0
    if not aligns:
        aligns = [WD_ALIGN_PARAGRAPH.LEFT] + [WD_ALIGN_PARAGRAPH.CENTER] * max(0, n_cols - 1)
    elif len(aligns) < n_cols:
        aligns.extend([WD_ALIGN_PARAGRAPH.CENTER] * (n_cols - len(aligns)))
    for r in rows:
        while len(r) < n_cols:
            r.append("")
    return rows, aligns[:n_cols], i


def cell_visible_text(cell_str: str) -> str:
    s = unescape_md_stars(cell_str).strip()
    s = re.sub(r"\*\*([^*]+)\*\*", r"\1", s)
    s = re.sub(r"`([^`]+)`", r"\1", s)
    def _clean_m(m):
        return _clean_latex_base(m.group(1))
    s = re.sub(r"\$([^$\n]+)\$", _clean_m, s)
    s = re.sub(r"[{}]", "", s)
    return s


def compute_content_col_widths(
    row_blocks: List[List[List[str]]],
    total_width_in: float,
    font_size: float,
    pad_dxa_lr: int = 44,
    merged_trailing_empty: bool = False,
) -> List[float]:
    """Allocate proportional column widths based on actual text lengths and unbroken tokens."""
    n_cols = len(row_blocks[0][0])

    # Special dense 36x36 matrix (Table A3) on Landscape A4
    if n_cols >= 30:
        w0 = 0.62
        w_last = 0.56
        w_mid = (total_width_in - w0 - w_last) / (n_cols - 2)
        return [w0] + [w_mid] * (n_cols - 2) + [w_last]

    if merged_trailing_empty:
        return [round(total_width_in * 0.56, 3), round(total_width_in * 0.44, 3)]

    all_rows = [r for blk in row_blocks for r in blk]
    pad_in = (2.0 * pad_dxa_lr) / 1440.0
    char_w_in = (font_size * 0.44) / 72.0  # true proportional avg char width in TNR

    weights: List[float] = []
    min_widths: List[float] = []

    for c in range(n_cols):
        hdr_lengths = []
        body_lengths = []
        longest_tokens = []
        for blk in row_blocks:
            h_txt = cell_visible_text(blk[0][c])
            if h_txt:
                hdr_lengths.append(len(h_txt))
                longest_tokens.extend(h_txt.split())
            for r in blk[1:]:
                b_txt = cell_visible_text(r[c])
                if b_txt:
                    body_lengths.append(len(b_txt))
                    # Avoid letting multi-word descriptions force single huge minimum,
                    # only protect individual unbroken tokens (dates, numbers, tickers, variable codes)
                    longest_tokens.extend(t for t in b_txt.split() if len(t) <= 22)

        # 95th-percentile body length + capped header contribution so text-heavy cols expand naturally
        body_sorted = sorted(body_lengths) if body_lengths else [4]
        p95_idx = min(len(body_sorted) - 1, int(math.floor(0.95 * len(body_sorted))))
        body_rep = body_sorted[p95_idx]
        hdr_rep = min(max(hdr_lengths) if hdr_lengths else 4, 24)
        max_hdr_word = max((len(t) for blk in row_blocks for t in cell_visible_text(blk[0][c]).split()), default=3)

        # Target desired width proportional to column text density
        eff_chars = max(body_rep, hdr_rep * 0.85, float(max_hdr_word))
        eff_chars = min(eff_chars, 95.0)

        max_tok = max((len(t) for t in longest_tokens), default=4)
        floor_chars = max(min(max_tok + 0.5, 11.5), 3.5)
        floor_in = floor_chars * char_w_in + pad_in

        min_widths.append(floor_in)
        weights.append(max(floor_chars, eff_chars))

    # Iterative proportional fit respecting floor widths and summing exactly to total_width_in
    sum_floors = sum(min_widths)
    if sum_floors >= total_width_in * 0.97:
        scale = total_width_in / sum_floors
        return [round(w * scale, 4) for w in min_widths]

    widths = list(min_widths)
    remaining = total_width_in - sum_floors
    # Distribute remaining width proportional to excess desired width above floor
    excess_weights = [max(0.20, (w * char_w_in + pad_in - mf) ** 1.15) for w, mf in zip(weights, min_widths)]
    tot_ex = sum(excess_weights)
    if tot_ex > 0:
        widths = [mf + remaining * (ew / tot_ex) for mf, ew in zip(min_widths, excess_weights)]
    else:
        widths = [mf + remaining / n_cols for mf in min_widths]

    # Exact normalization check
    drift = total_width_in - sum(widths)
    widths[0] += drift
    return [round(w, 4) for w in widths]


def add_journal_table(
    doc: Document,
    rows: List[List[str]],
    aligns: List,
    *,
    col_widths_in: List[float],
    font_size: float = 9.0,
    compact: bool = False,
    merge_panel_a: bool = False,
    ref_reg: Optional[Dict[Tuple[str, str], str]] = None,
) -> None:
    if not rows:
        return
    n_rows = len(rows)
    n_cols = len(rows[0])
    tbl = doc.add_table(rows=n_rows, cols=n_cols)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER

    if merge_panel_a and n_cols == 5:
        grid_widths = col_widths_in
    else:
        grid_widths = col_widths_in

    dxa_list = set_table_fixed_grid(tbl, grid_widths)
    pad_lr = 6 if n_cols >= 30 else (28 if compact else 44)
    pad_tb = 12 if n_cols >= 30 else (24 if compact else 32)
    cell_font = 4.7 if n_cols >= 30 else font_size

    for r_idx, row_vals in enumerate(rows):
        row = tbl.rows[r_idx]
        set_row_cant_split(row)
        is_hdr = r_idx == 0
        is_bottom = r_idx == n_rows - 1
        if is_hdr:
            set_row_header(row)

        if merge_panel_a and n_cols == 5:
            # Merge columns 1..4 into a single second column cleanly
            c0 = row.cells[0]
            c1 = row.cells[1]
            c1.merge(row.cells[4])
            target_cells = [(c0, row_vals[0], dxa_list[0], aligns[0]), (c1, row_vals[1], sum(dxa_list[1:]), aligns[1])]
        else:
            target_cells = [(row.cells[c_idx], row_vals[c_idx], dxa_list[c_idx], aligns[c_idx]) for c_idx in range(n_cols)]

        for c_pos, (cell, raw_val, cell_dxa, al) in enumerate(target_cells):
            set_cell_width_dxa(cell, cell_dxa)
            set_cell_margins(cell, top=pad_tb, bottom=pad_tb, left=pad_lr, right=pad_lr)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER

            top_b = (12, "000000") if is_hdr else None
            bot_b = (6, "000000") if is_hdr else ((12, "000000") if is_bottom else None)
            if is_hdr and is_bottom:
                bot_b = (12, "000000")
            set_cell_borders(cell, top=top_b, bottom=bot_b, left="nil", right="nil")

            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if c_pos == 0 else al
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.0 if n_cols >= 30 else 1.08

            append_formatted_text(
                p,
                raw_val,
                base_bold=is_hdr,
                font_size=cell_font,
                color=TEXT_COLOR,
                ref_reg=ref_reg if not is_hdr else None,
            )


def _blocks_compatible(blk_a: List[List[str]], blk_b: List[List[str]]) -> bool:
    if len(blk_a[0]) != len(blk_b[0]):
        return False
    # Align widths across stacked panels only when they share identical data columns (e.g. Table 4 A-C, Table 11 B-C)
    return blk_a[0][1:] == blk_b[0][1:]


def _collect_table_group_widths(
    lines: List[str],
    start_i: int,
    total_width_in: float,
    font_size: float,
    pad_dxa_lr: int,
) -> Dict[int, List[float]]:
    """Pre-scan consecutive panels belonging to the same numbered table so compatible panels align."""
    panels: List[Tuple[int, List[List[str]]]] = []
    j = start_i
    n = len(lines)
    while j < n:
        st = lines[j].strip()
        if not st:
            j += 1
            continue
        if st.startswith("|"):
            rows, _, nxt_j = parse_md_table(lines, j)
            panels.append((j, rows))
            j = nxt_j
        else:
            break

    # Group contiguous panels with identical column counts (excluding Panel A of Table 11)
    width_by_line: Dict[int, List[float]] = {}
    groups: List[List[Tuple[int, List[List[str]]]]] = []
    for p_idx, p_rows in panels:
        if groups and _blocks_compatible(groups[-1][-1][1], p_rows):
            groups[-1].append((p_idx, p_rows))
        else:
            groups.append([(p_idx, p_rows)])

    for grp in groups:
        merged_a = len(grp[0][1][0]) == 5 and all(all(c == "" for c in r[2:]) for r in grp[0][1])
        w_vec = compute_content_col_widths(
            [g[1] for g in grp],
            total_width_in=total_width_in,
            font_size=font_size,
            pad_dxa_lr=pad_dxa_lr,
            merged_trailing_empty=merged_a,
        )
        for p_idx, _ in grp:
            width_by_line[p_idx] = w_vec
    return width_by_line


# ---------------------------------------------------------------------------
# Main Document Builder
# ---------------------------------------------------------------------------

def build_docx() -> None:
    txt = MD_PATH.read_text(encoding="utf-8")
    lines = txt.splitlines()
    ref_reg = build_bookmark_registry(lines)

    doc = Document()
    configure_portrait_a4(doc.sections[0])

    normal_style = doc.styles["Normal"]
    normal_style.font.name = FONT_NAME
    normal_style.font.size = Pt(10.0)
    normal_style.font.color.rgb = TEXT_COLOR

    i = 0
    n = len(lines)
    in_references = False
    in_landscape = False
    landscape_close_after_note = False
    cur_table_widths: Dict[int, List[float]] = {}
    cur_table_font = 9.0
    cur_table_compact = False
    title_footnote: Optional[str] = None

    while i < n:
        stripped = lines[i].strip()

        if not stripped:
            i += 1
            continue

        # Horizontal rule: after cover page -> emit author footnote + page break
        if stripped == "---":
            if i < 20:
                if title_footnote:
                    p_fn = doc.add_paragraph()
                    p_fn.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
                    p_fn.paragraph_format.space_before = Pt(22)
                    p_fn.paragraph_format.space_after = Pt(0)
                    p_fn.paragraph_format.line_spacing = 1.15
                    pPr = p_fn._p.get_or_add_pPr()
                    pPr.append(
                        parse_xml(
                            f'<w:pBdr xmlns:w="{W_NS}">'
                            f'<w:top w:val="single" w:sz="4" w:space="4" w:color="000000"/>'
                            f"</w:pBdr>"
                        )
                    )
                    _emit_styled_run(p_fn, "*", font_size=9.0, color=TEXT_COLOR, superscript=True)
                    append_formatted_text(p_fn, " " + title_footnote, font_size=9.0, color=TEXT_COLOR)
                    title_footnote = None
                doc.add_page_break()
            i += 1
            continue

        # Main Title (# ...)
        if stripped.startswith("# ") and not stripped.startswith("## "):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(20)
            p.paragraph_format.space_after = Pt(10)
            p.paragraph_format.line_spacing = 1.5
            append_formatted_text(p, stripped[2:].strip(), base_bold=True, font_size=10.0, color=TEXT_COLOR)
            i += 1
            continue

        # Cover metadata lines
        if i < 12 and stripped in {"**Job Market Paper**", "**December 2026**"}:
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(4 if "Paper" in stripped else 12)
            p.paragraph_format.line_spacing = 1.5
            append_formatted_text(p, stripped, font_size=10.0, color=TEXT_COLOR)
            i += 1
            continue

        if i < 12 and stripped == "Salim Saidy*":
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.space_after = Pt(4)
            p.paragraph_format.line_spacing = 1.5
            _emit_styled_run(p, "Salim Saidy", font_size=10.0, color=TEXT_COLOR)
            _emit_styled_run(p, "*", font_size=10.0, color=TEXT_COLOR, superscript=True)
            i += 1
            continue

        if i < 15 and stripped.startswith("*PhD Candidate,"):
            title_footnote = stripped[1:].strip()
            i += 1
            continue

        # Section Heading (## ...) — Normal style so Word shows zero collapse arrows
        if stripped.startswith("## "):
            hdr_txt = stripped[3:].strip()
            in_references = hdr_txt == "References"
            if hdr_txt == "Abstract":
                p = doc.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.space_before = Pt(6)
                p.paragraph_format.space_after = Pt(6)
                p.paragraph_format.line_spacing = 1.5
                append_formatted_text(p, hdr_txt, base_bold=True, font_size=10.0, color=TEXT_COLOR)
            else:
                if hdr_txt.startswith("Appendix"):
                    doc.add_page_break()
                p = doc.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT
                p.paragraph_format.space_before = Pt(12)
                p.paragraph_format.space_after = Pt(4)
                p.paragraph_format.line_spacing = 1.5
                p.paragraph_format.keep_with_next = True
                append_formatted_text(p, hdr_txt, base_bold=True, font_size=10.0, color=TEXT_COLOR)
            i += 1
            continue

        # Subsection Heading (### ...)
        if stripped.startswith("### "):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_before = Pt(10)
            p.paragraph_format.space_after = Pt(4)
            p.paragraph_format.line_spacing = 1.5
            p.paragraph_format.keep_with_next = True
            append_formatted_text(p, stripped[4:].strip(), base_bold=True, font_size=10.0, color=TEXT_COLOR)
            i += 1
            continue

        # Keywords / JEL Classification
        if stripped.startswith("**Keywords:**") or stripped.startswith("**JEL Classification:**"):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p.paragraph_format.space_before = Pt(4)
            p.paragraph_format.space_after = Pt(4)
            p.paragraph_format.line_spacing = 1.5
            append_formatted_text(p, stripped, font_size=10.0, color=TEXT_COLOR)
            i += 1
            continue

        # Research Questions (> ...) rendered as plain justified 10 pt paragraphs (keep label bold, un-italicize statement)
        if stripped.startswith("> "):
            q_txt = stripped[2:].strip()
            q_txt = re.sub(r"(?<!\*)\*([^*$\n]+?)\*(?!\*)", r"\1", q_txt)
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p.paragraph_format.space_before = Pt(6)
            p.paragraph_format.space_after = Pt(6)
            p.paragraph_format.line_spacing = 1.5
            append_formatted_text(p, q_txt, font_size=10.0, color=TEXT_COLOR, ref_reg=ref_reg)
            i += 1
            continue

        # Display Equations ($$ ... $$) -> Native Word OMML Equations
        if stripped.startswith("$$"):
            eq_block = stripped
            while not eq_block.endswith("$$") and i + 1 < n:
                i += 1
                eq_block += " " + lines[i].strip()
            m_tag = re.search(r"\\tag\{(\d+[a-z]?)\}", eq_block)
            if m_tag:
                printable_w = LAND_PRINT_W_IN if in_landscape else PORTRAIT_PRINT_W_IN
                render_display_equation(doc, m_tag.group(1), printable_w_in=printable_w)
            i += 1
            continue

        # Figures (![Figure X: ...](relpath))
        m_img = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)$", stripped)
        if m_img:
            cap_txt, rel_path = m_img.group(1), m_img.group(2)
            img_path = (MD_PATH.parent / rel_path).resolve()
            if img_path.exists():
                px_w, px_h = Image.open(img_path).size
                img_w_in = 6.25
                img_h_in = img_w_in * (px_h / px_w)
                if img_h_in > 7.60:
                    img_h_in = 7.60
                    img_w_in = img_h_in * (px_w / px_h)

                p_img = doc.add_paragraph()
                p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p_img.paragraph_format.space_before = Pt(8)
                p_img.paragraph_format.space_after = Pt(3)
                p_img.paragraph_format.keep_with_next = True
                p_img.add_run().add_picture(str(img_path), width=Inches(img_w_in), height=Inches(img_h_in))

                # Check if a *Note: immediately follows the figure
                has_next_note = (i + 2 < n and lines[i + 1].strip() == "" and lines[i + 2].strip().startswith("*Note:")) or (
                    i + 1 < n and lines[i + 1].strip().startswith("*Note:")
                )

                p_cap = doc.add_paragraph()
                p_cap.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
                p_cap.paragraph_format.space_before = Pt(0)
                p_cap.paragraph_format.space_after = Pt(2 if has_next_note else 8)
                p_cap.paragraph_format.line_spacing = 1.5
                if has_next_note:
                    p_cap.paragraph_format.keep_with_next = True

                if ":" in cap_txt:
                    prefix, rest = cap_txt.split(":", 1)
                    append_formatted_text(p_cap, prefix + ":", base_bold=True, font_size=10.0, color=TEXT_COLOR)
                    append_formatted_text(p_cap, rest, base_bold=False, font_size=10.0, color=TEXT_COLOR)
                else:
                    append_formatted_text(p_cap, cap_txt, base_bold=False, font_size=10.0, color=TEXT_COLOR)

                m_fnum = re.match(r"Figure\s+(A?\d+):", cap_txt)
                if m_fnum:
                    wrap_paragraph_bookmark(p_img, f"fig_{m_fnum.group(1)}")
            i += 1
            continue

        # Table Titles (**Table X: ...**)
        if stripped.startswith("**Table "):
            m_tnum = re.match(r"\*\*Table\s+(A?\d+):", stripped)
            tid = m_tnum.group(1) if m_tnum else ""

            # Landscape sections for wide >=10-col tables (Table 2, Tables A2-A3, Table A8)
            if tid in {"2", "A2", "A8"} and not in_landscape:
                in_landscape = True
                sec_land = doc.add_section(WD_SECTION.NEW_PAGE)
                configure_landscape_a4(sec_land)
            elif tid == "A3":
                doc.add_page_break()  # Start 38-col full matrix cleanly on its own single Landscape A4 page
            if tid in {"2", "A3", "A8"}:
                landscape_close_after_note = True
            elif tid == "A2":
                landscape_close_after_note = False  # Keep Landscape through Table A3

            # Compute shared proportional column widths across sibling panels of this table
            avail_w = LAND_PRINT_W_IN if in_landscape else PORTRAIT_PRINT_W_IN
            first_pipe = i + 1
            while first_pipe < n and not lines[first_pipe].strip().startswith("|"):
                first_pipe += 1
            sample_rows, _, _ = parse_md_table(lines, first_pipe)
            max_cols_in_tbl = 0
            k_scan = first_pipe
            while k_scan < n and (not lines[k_scan].strip() or lines[k_scan].strip().startswith("|")):
                if lines[k_scan].strip().startswith("|"):
                    r_tmp, _ = split_md_row(lines[k_scan])
                    max_cols_in_tbl = max(max_cols_in_tbl, len(r_tmp))
                k_scan += 1

            if max_cols_in_tbl >= 30:
                cur_table_font, cur_table_compact, pad_lr = 4.7, True, 6
            elif max_cols_in_tbl >= 7:
                cur_table_font, cur_table_compact, pad_lr = 8.0, True, 28
            elif tid in {"A1", "A7"}:
                cur_table_font, cur_table_compact, pad_lr = 8.5, True, 32
            else:
                cur_table_font, cur_table_compact, pad_lr = 8.5, False, 40

            cur_table_widths = _collect_table_group_widths(
                lines, first_pipe, total_width_in=avail_w, font_size=cur_table_font, pad_dxa_lr=pad_lr
            )

            raw_tbl_title = stripped[2:-2] if stripped.endswith("**") else stripped[2:]
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p.paragraph_format.space_before = Pt(10)
            p.paragraph_format.space_after = Pt(4)
            p.paragraph_format.line_spacing = 1.5
            p.paragraph_format.keep_with_next = True
            if ":" in raw_tbl_title:
                prefix, rest = raw_tbl_title.split(":", 1)
                append_formatted_text(p, prefix + ":", base_bold=True, font_size=10.0, color=TEXT_COLOR)
                append_formatted_text(p, rest, base_bold=False, font_size=10.0, color=TEXT_COLOR)
            else:
                append_formatted_text(p, raw_tbl_title, base_bold=False, font_size=10.0, color=TEXT_COLOR)
            if tid:
                wrap_paragraph_bookmark(p, f"tbl_{tid}")
            i += 1
            continue

        # Markdown Table Block (| ... |)
        if stripped.startswith("|"):
            tbl_rows, aligns, next_i = parse_md_table(lines, i)
            n_cols = len(tbl_rows[0])
            is_merged_a = n_cols == 5 and all(all(c == "" for c in r[2:]) for r in tbl_rows)
            col_w = cur_table_widths.get(i)
            if col_w is None:
                avail_w = LAND_PRINT_W_IN if in_landscape else PORTRAIT_PRINT_W_IN
                col_w = compute_content_col_widths(
                    [tbl_rows], total_width_in=avail_w, font_size=cur_table_font, merged_trailing_empty=is_merged_a
                )
            add_journal_table(
                doc,
                tbl_rows,
                aligns,
                col_widths_in=col_w,
                font_size=cur_table_font,
                compact=cur_table_compact,
                merge_panel_a=is_merged_a,
                ref_reg=ref_reg,
            )
            # Add tiny spacer between stacked multi-panel blocks of the same table
            nxt_nonempty = next_i
            while nxt_nonempty < n and not lines[nxt_nonempty].strip():
                nxt_nonempty += 1
            if nxt_nonempty < n and lines[nxt_nonempty].strip().startswith("|"):
                p_sp = doc.add_paragraph()
                p_sp.paragraph_format.space_before = Pt(0)
                p_sp.paragraph_format.space_after = Pt(3)
                p_sp.paragraph_format.line_spacing = 1.0
            i = next_i
            continue

        # Table & Figure Notes (*Note: ...*) -> ONLY "Note:" is italic 9pt; rest normal upright 9pt
        if stripped.startswith("*Note:"):
            note_txt = stripped[1:-1] if (stripped.startswith("*") and stripped.endswith("*")) else stripped
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p.paragraph_format.space_before = Pt(3)
            p.paragraph_format.space_after = Pt(10)
            p.paragraph_format.line_spacing = 1.35
            _emit_styled_run(p, "Note:", italic=True, font_size=9.0, color=TEXT_COLOR)
            rest_note = note_txt[5:] if note_txt.startswith("Note:") else note_txt
            append_formatted_text(p, rest_note, base_italic=False, font_size=9.0, color=TEXT_COLOR, ref_reg=ref_reg)

            if in_landscape and landscape_close_after_note:
                in_landscape = False
                landscape_close_after_note = False
                sec_port = doc.add_section(WD_SECTION.NEW_PAGE)
                configure_portrait_a4(sec_port)
            i += 1
            continue

        # Reference list entries (APA hanging indent + bookmarks)
        if in_references:
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p.paragraph_format.left_indent = Inches(0.35)
            p.paragraph_format.first_line_indent = Inches(-0.35)
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(4)
            p.paragraph_format.line_spacing = 1.5
            append_formatted_text(p, stripped, font_size=10.0, color=TEXT_COLOR, ref_reg=None)
            ref_key = _extract_ref_key(stripped)
            if ref_key:
                bm = f"ref_{ref_key[0]}_{re.sub(r'[^a-z0-9]', '', ref_key[1])}"
                wrap_paragraph_bookmark(p, bm)
            i += 1
            continue

        # Abstract body (lines < 20)
        if i < 20:
            abs_txt = re.sub(r"\*\*([^*]+)\*\*", r"\1", stripped)
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.space_after = Pt(6)
            p.paragraph_format.line_spacing = 1.5
            append_formatted_text(p, abs_txt, font_size=10.0, color=TEXT_COLOR, ref_reg=ref_reg)
            i += 1
            continue

        # Regular Body Paragraphs: strip bold numbers/emphasis while keeping genuine italic terms
        body_txt = re.sub(r"\*\*([^*]+)\*\*", r"\1", stripped)
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(6)
        p.paragraph_format.line_spacing = 1.5
        append_formatted_text(p, body_txt, font_size=10.0, color=TEXT_COLOR, ref_reg=ref_reg)
        i += 1

    DOCX_PATH.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(DOCX_PATH))
    print(f"Successfully built: {DOCX_PATH} ({DOCX_PATH.stat().st_size:,} bytes)")


if __name__ == "__main__":
    build_docx()
