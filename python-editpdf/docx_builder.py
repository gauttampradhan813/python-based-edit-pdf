from pathlib import Path
from typing import Any
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt


_ALIGN_MAP = {
    "left": WD_ALIGN_PARAGRAPH.LEFT,
    "center": WD_ALIGN_PARAGRAPH.CENTER,
    "right": WD_ALIGN_PARAGRAPH.RIGHT,
    "justify": WD_ALIGN_PARAGRAPH.JUSTIFY,
}


def _set_cell_shading(cell: Any, fill_hex: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill_hex)
    tc_pr.append(shd)


def _set_table_borders(table: Any, color_hex: str = "808080", sz: str = "4") -> None:
    tbl_pr = table._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for side in ("top", "left", "bottom", "right", "insideH", "insideV"):
        el = OxmlElement(f"w:{side}")
        el.set(qn("w:val"), "single")
        el.set(qn("w:sz"), sz)
        el.set(qn("w:space"), "0")
        el.set(qn("w:color"), color_hex)
        borders.append(el)
    tbl_pr.append(borders)


class DocxBuilder:
    """Builds an editable Word (.docx) document from structured page block dicts."""

    def __init__(self) -> None:
        self.doc = Document()
        self._configure_default_margins()
        self._added_headers: set[str] = set()
        self._added_footers: set[str] = set()

    def _configure_default_margins(self) -> None:
        for section in self.doc.sections:
            section.top_margin = Inches(0.8)
            section.bottom_margin = Inches(0.8)
            section.left_margin = Inches(0.85)
            section.right_margin = Inches(0.85)

    def _usable_width_inches(self) -> float:
        section = self.doc.sections[0]
        usable = section.page_width.inches - section.left_margin.inches - section.right_margin.inches
        return max(3.0, usable)

    def _apply_headers_and_footers(self, page_data: dict[str, Any]) -> None:
        section = self.doc.sections[0]

        for h_text in page_data.get("headers") or []:
            clean_h = str(h_text).strip()
            if clean_h and clean_h not in self._added_headers:
                self._added_headers.add(clean_h)
                hp = section.header.paragraphs[0] if len(self._added_headers) == 1 else section.header.add_paragraph()
                hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
                hrun = hp.add_run(clean_h)
                hrun.font.size = Pt(9.0)

        for f_text in page_data.get("footers") or []:
            clean_f = str(f_text).strip()
            if clean_f and clean_f not in self._added_footers:
                self._added_footers.add(clean_f)
                fp = section.footer.paragraphs[0] if len(self._added_footers) == 1 else section.footer.add_paragraph()
                fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
                frun = fp.add_run(clean_f)
                frun.font.size = Pt(9.0)

    def _add_table_block(self, blk: dict[str, Any]) -> None:
        num_rows = int(blk.get("rows") or 0)
        num_cols = int(blk.get("cols") or 0)
        cells = blk.get("cells") or []
        if num_rows <= 0 or num_cols <= 0 or not cells:
            return

        table = self.doc.add_table(rows=num_rows, cols=num_cols)
        _set_table_borders(table)

        for c in cells:
            r = int(c.get("row", 0))
            col = int(c.get("col", 0))
            colspan = max(1, int(c.get("colspan", 1)))
            rowspan = max(1, int(c.get("rowspan", 1)))
            end_r = min(num_rows - 1, r + rowspan - 1)
            end_c = min(num_cols - 1, col + colspan - 1)
            if r < num_rows and col < num_cols and (end_r > r or end_c > col):
                table.cell(r, col).merge(table.cell(end_r, end_c))

        for c in cells:
            r = int(c.get("row", 0))
            col = int(c.get("col", 0))
            if r >= num_rows or col >= num_cols:
                continue
            cell = table.cell(r, col)
            is_header = bool(c.get("is_header", r == 0))
            cell_text = str(c.get("text") or "").strip()

            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.space_after = Pt(2)
            run = p.add_run(cell_text)
            run.font.size = Pt(10.0)
            if is_header:
                run.bold = True
                _set_cell_shading(cell, "D9E1F2")

        spacer = self.doc.add_paragraph()
        spacer.paragraph_format.space_before = Pt(0)
        spacer.paragraph_format.space_after = Pt(4)

    def add_page_blocks(self, page_data: dict[str, Any], add_page_break_after: bool = False) -> None:
        """Append blocks for a single page into the Word document."""
        self._apply_headers_and_footers(page_data)
        blocks = page_data.get("blocks") or []

        for blk in blocks:
            btype = blk.get("type", "paragraph")

            if btype == "table":
                self._add_table_block(blk)
                continue

            if btype == "image":
                img_path = blk.get("image_path")
                if img_path and Path(img_path).exists():
                    p = self.doc.add_paragraph()
                    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    p.paragraph_format.space_before = Pt(4)
                    p.paragraph_format.space_after = Pt(6)
                    run = p.add_run()
                    max_w = min(5.5, self._usable_width_inches())
                    run.add_picture(str(img_path), width=Inches(max_w))
                continue

            text = str(blk.get("text") or "").strip()
            if not text:
                continue

            font_size = float(blk.get("font_size") or 11.0)
            bold = bool(blk.get("bold", False))
            align_str = str(blk.get("align") or "left").lower()
            wd_align = _ALIGN_MAP.get(align_str, WD_ALIGN_PARAGRAPH.LEFT)

            if btype == "title":
                p = self.doc.add_paragraph(style="Title")
                p.alignment = wd_align
                run = p.add_run(text)
                run.bold = True
                run.font.size = Pt(max(18.0, font_size))
                p.paragraph_format.space_before = Pt(0)
                p.paragraph_format.space_after = Pt(8)

            elif btype == "heading":
                p = self.doc.add_paragraph(style="Heading 1")
                p.alignment = wd_align
                run = p.add_run(text)
                run.bold = True
                run.font.size = Pt(max(13.0, font_size))
                p.paragraph_format.space_before = Pt(6)
                p.paragraph_format.space_after = Pt(4)

            else:
                p = self.doc.add_paragraph(style="Normal")
                p.alignment = wd_align
                run = p.add_run(text)
                run.bold = bold
                run.font.size = Pt(font_size)
                p.paragraph_format.space_before = Pt(1)
                p.paragraph_format.space_after = Pt(4)

        if add_page_break_after:
            self.doc.add_page_break()

    def save(self, output_path: str | Path) -> Path:
        out_file = Path(output_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        self.doc.save(str(out_file))
        return out_file