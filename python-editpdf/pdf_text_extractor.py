from pathlib import Path
from typing import Any
import fitz  # PyMuPDF


class PdfBboxTextExtractor:
    """Extracts clean PDF text matching each pixel bounding box using PyMuPDF."""

    def __init__(self, pdf_path: str | Path, dpi: int = 200) -> None:
        self.pdf_path = Path(pdf_path)
        if not self.pdf_path.exists():
            raise FileNotFoundError(f"PDF not found: {self.pdf_path}")
        self.dpi = dpi
        self.doc = fitz.open(self.pdf_path)

    def __enter__(self) -> "PdfBboxTextExtractor":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def close(self) -> None:
        if self.doc and not self.doc.is_closed:
            self.doc.close()

    def px_bbox_to_pdf_rect(
        self, bbox: list[int] | tuple[int, int, int, int], pad_pt: float = 0.0
    ) -> fitz.Rect:
        """Convert [x1, y1, x2, y2] in PNG pixels at self.dpi to a fitz.Rect in PDF points."""
        scale = 72.0 / float(self.dpi)
        x1, y1, x2, y2 = [float(v) for v in bbox]
        return fitz.Rect(
            x1 * scale - pad_pt,
            y1 * scale - pad_pt,
            x2 * scale + pad_pt,
            y2 * scale + pad_pt,
        )

    @staticmethod
    def _vertical_overlap_ratio(a: fitz.Rect, b: fitz.Rect) -> float:
        """Fraction of rectangle `a`'s height that overlaps rectangle `b` vertically."""
        inter_h = max(0.0, min(a.y1, b.y1) - max(a.y0, b.y0))
        h_a = max(1e-6, a.y1 - a.y0)
        return inter_h / h_a

    def extract_text_in_bbox(
        self,
        page_number: int,
        bbox: list[int] | tuple[int, int, int, int] | None,
        min_v_overlap: float = 0.55,
    ) -> str:
        """Extract PDF text lines/words belonging inside a pixel bbox without line bleed."""
        if not bbox or len(bbox) != 4:
            return ""
        if page_number < 1 or page_number > len(self.doc):
            raise ValueError(
                f"Page {page_number} out of range for {self.pdf_path.name} (total pages: {len(self.doc)})"
            )

        page = self.doc[page_number - 1]
        target = self.px_bbox_to_pdf_rect(bbox, pad_pt=0.0) & page.rect
        if target.is_empty:
            return ""

        search_rect = fitz.Rect(
            target.x0 - 2.0,
            target.y0 - 2.0,
            target.x1 + 2.0,
            target.y1 + 2.0,
        ) & page.rect

        # Words tuple format: (x0, y0, x1, y1, "word", block_no, line_no, word_no)
        words = page.get_text("words", clip=search_rect) or []
        kept_words: list[tuple[int, int, float, float, str]] = []

        for w in words:
            if len(w) < 5:
                continue
            w_rect = fitz.Rect(w[0], w[1], w[2], w[3])
            word_str = str(w[4]).strip()
            if not word_str:
                continue

            center_x = (w_rect.x0 + w_rect.x1) * 0.5
            center_y = (w_rect.y0 + w_rect.y1) * 0.5
            v_overlap = self._vertical_overlap_ratio(w_rect, target)

            inside_x = (target.x0 - 1.0) <= center_x <= (target.x1 + 1.0)
            inside_y = ((target.y0 - 0.5) <= center_y <= (target.y1 + 0.5)) and (
                v_overlap >= min_v_overlap
            )

            if inside_x and inside_y:
                block_no = int(w[5]) if len(w) > 5 else 0
                line_no = int(w[6]) if len(w) > 6 else 0
                kept_words.append((block_no, line_no, w_rect.y0, w_rect.x0, word_str))

        if not kept_words:
            return ""

        kept_words.sort(key=lambda item: (item[0], item[1], round(item[2], 1), item[3]))
        return " ".join(item[4] for item in kept_words).strip()

    def enrich_blocks(
        self, page_number: int, blocks: list[dict[str, Any]], min_v_overlap: float = 0.55
    ) -> list[dict[str, Any]]:
        """Attach pdf_text and set final corrected text (preferring exact PDF text when non-empty)."""
        enriched: list[dict[str, Any]] = []
        for blk in blocks:
            item = dict(blk)
            mirage_text = str(item.get("text") or "").strip()
            pdf_text = self.extract_text_in_bbox(
                page_number=page_number, bbox=item.get("bbox"), min_v_overlap=min_v_overlap
            )
            item["mirage_text"] = mirage_text
            item["pdf_text"] = pdf_text
            item["text"] = pdf_text if pdf_text else mirage_text
            item["text_source"] = "pdf" if pdf_text else ("mirage" if mirage_text else "none")
            enriched.append(item)
        return enriched