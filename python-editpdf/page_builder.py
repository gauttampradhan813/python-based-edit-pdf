from pathlib import Path
from typing import Any
from PIL import Image
import fitz  # PyMuPDF

from pdf_reader import render_page_to_png
from mirage_vision import MirageVisionAnalyzer
from pdf_text_extractor import PdfBboxTextExtractor
from table_extractor import extract_tables_on_page


def _bbox_area(bbox: list[int] | tuple[int, int, int, int]) -> int:
    x1, y1, x2, y2 = bbox
    return max(0, x2 - x1) * max(0, y2 - y1)


def _intersection_area(
    a: list[int] | tuple[int, int, int, int],
    b: list[int] | tuple[int, int, int, int],
) -> int:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    return max(0, ix2 - ix1) * max(0, iy2 - iy1)


def _is_header_or_footer(
    raw_type: str,
    bbox: list[int],
    page_height_px: int,
    text: str,
) -> str | None:
    """Return 'header', 'footer', or None if the block belongs in main page flow."""
    rt = (raw_type or "").strip().lower()
    if "footer" in rt or rt == "page_number":
        return "footer"
    if rt == "header":
        return "header"

    clean = " ".join(text.split()).strip().lower()
    y1, y2 = bbox[1], bbox[3]

    # Bottom 7% margin with short footer/page-number text
    if y1 > page_height_px * 0.93 and len(clean) <= 80:
        if any(k in clean for k in ("page ", "confidential", "copyright", "©")) or clean.isdigit():
            return "footer"

    # Top 6% margin with short running header text
    if y2 < page_height_px * 0.06 and len(clean) <= 80 and not clean.endswith("."):
        return "header"

    return None


def _has_two_column_layout(blocks: list[dict[str, Any]], page_width_px: int) -> float | None:
    """Return split x-coordinate if blocks clearly form a two-column layout, else None."""
    mid_x = page_width_px * 0.5
    left_blocks = []
    right_blocks = []

    for b in blocks:
        if b.get("type") == "title":
            continue
        bbox = b.get("bbox")
        if not bbox or len(bbox) != 4:
            continue
        w = bbox[2] - bbox[0]
        # Ignore full-width blocks spanning across the middle
        if w > page_width_px * 0.65 and bbox[0] < mid_x * 0.7 and bbox[2] > mid_x * 1.3:
            continue
        cx = (bbox[0] + bbox[2]) * 0.5
        if bbox[2] < mid_x + page_width_px * 0.04 and cx < mid_x:
            left_blocks.append(bbox)
        elif bbox[0] > mid_x - page_width_px * 0.04 and cx > mid_x:
            right_blocks.append(bbox)

    if len(left_blocks) >= 2 and len(right_blocks) >= 2:
        max_left_x2 = max(bb[2] for bb in left_blocks)
        min_right_x1 = min(bb[0] for bb in right_blocks)
        if min_right_x1 - max_left_x2 >= page_width_px * 0.03:
            return (max_left_x2 + min_right_x1) * 0.5
        return float(mid_x)

    return None


def _order_blocks_reading_order(
    blocks: list[dict[str, Any]], page_width_px: int
) -> list[dict[str, Any]]:
    """Order blocks top-to-bottom, using left-then-right order when two columns are detected."""
    split_x = _has_two_column_layout(blocks, page_width_px)
    if split_x is None:
        return sorted(
            blocks,
            key=lambda b: (
                b["bbox"][1] // 20,
                b["bbox"][0],
                _bbox_area(b["bbox"]),
            ),
        )

    full_width: list[dict[str, Any]] = []
    left_col: list[dict[str, Any]] = []
    right_col: list[dict[str, Any]] = []

    for b in blocks:
        bb = b["bbox"]
        w = bb[2] - bb[0]
        if b.get("type") == "title" or (w > page_width_px * 0.68 and bb[0] < split_x < bb[2]):
            full_width.append(b)
        else:
            cx = (bb[0] + bb[2]) * 0.5
            if cx <= split_x:
                left_col.append(b)
            else:
                right_col.append(b)

    full_width.sort(key=lambda b: (b["bbox"][1], b["bbox"][0]))
    left_col.sort(key=lambda b: (b["bbox"][1] // 18, b["bbox"][0], _bbox_area(b["bbox"])))
    right_col.sort(key=lambda b: (b["bbox"][1] // 18, b["bbox"][0], _bbox_area(b["bbox"])))

    ordered: list[dict[str, Any]] = []
    body_col_blocks = left_col + right_col
    first_body_y = min((b["bbox"][1] for b in body_col_blocks), default=999999)

    for fw in full_width:
        if fw["bbox"][1] < first_body_y:
            ordered.append(fw)

    ordered.extend(left_col)
    ordered.extend(right_col)

    for fw in full_width:
        if fw["bbox"][1] >= first_body_y:
            ordered.append(fw)

    return ordered


def _estimate_font_meta(
    pdf_doc: fitz.Document,
    page_number: int,
    dpi: int,
    bbox: list[int],
    block_type: str,
    text: str,
    page_width_px: int,
) -> tuple[float, bool, str]:
    """Return (font_size_pt, bold, align) from PDF spans inside bbox with sensible defaults."""
    scale = 72.0 / float(dpi)
    rect = fitz.Rect(
        bbox[0] * scale,
        bbox[1] * scale,
        bbox[2] * scale,
        bbox[3] * scale,
    ) & pdf_doc[page_number - 1].rect

    sizes: list[float] = []
    bold_hits = 0
    total_hits = 0

    if not rect.is_empty:
        page_dict = pdf_doc[page_number - 1].get_text("dict", clip=rect)
        for b in page_dict.get("blocks", []):
            if b.get("type") != 0:
                continue
            for line in b.get("lines", []):
                for span in line.get("spans", []):
                    s_text = (span.get("text") or "").strip()
                    if not s_text:
                        continue
                    total_hits += 1
                    sz = float(span.get("size") or 11.0)
                    sizes.append(round(sz, 1))
                    flags = int(span.get("flags") or 0)
                    font_name = str(span.get("font") or "").lower()
                    if (flags & 16) or "bold" in font_name or "black" in font_name:
                        bold_hits += 1

    if sizes:
        font_size = max(sizes) if block_type in ("title", "heading") else max(set(sizes), key=sizes.count)
        bold = (bold_hits / max(1, total_hits)) >= 0.5
    else:
        defaults = {"title": 20.0, "heading": 14.0, "paragraph": 11.0}
        font_size = defaults.get(block_type, 11.0)
        bold = block_type in ("title", "heading")

    center_x = (bbox[0] + bbox[2]) * 0.5
    if block_type == "title" and abs(center_x - page_width_px * 0.5) < page_width_px * 0.14:
        align = "center"
    elif bbox[0] > page_width_px * 0.55 and len(text) < 40:
        align = "right"
    else:
        align = "left"

    return font_size, bold, align


def _classify_block_type(
    raw_type: str,
    text: str,
    bbox: list[int],
    page_width_px: int,
    page_height_px: int,
) -> str:
    """Refine block type to title, heading, paragraph, table, or image."""
    if raw_type in ("image", "table"):
        return raw_type
    if raw_type == "title":
        return "title"
    if raw_type == "heading":
        return "heading"

    clean = " ".join(text.split()).strip()
    if not clean:
        return "paragraph"

    is_top_region = bbox[1] < page_height_px * 0.22
    is_centered = abs(((bbox[0] + bbox[2]) * 0.5) - (page_width_px * 0.5)) < page_width_px * 0.15
    word_count = len(clean.split())

    if is_top_region and is_centered and 2 <= word_count <= 10 and not clean.endswith("."):
        return "title"
    if word_count <= 6 and not clean.endswith((".", ",", ";", ":")) and clean.istitle():
        return "heading"
    return "paragraph"


def _crop_image_block(
    page_png_path: Path,
    bbox: list[int],
    page_number: int,
    block_idx: int,
    temp_dir: Path,
) -> str | None:
    """Crop an image block from the rendered page PNG and save to temp_dir."""
    temp_dir.mkdir(parents=True, exist_ok=True)
    out_path = temp_dir / f"page_{page_number}_img_{block_idx}.png"
    with Image.open(page_png_path) as im:
        cropped = im.crop((bbox[0], bbox[1], bbox[2], bbox[3]))
        if cropped.width < 8 or cropped.height < 8:
            return None
        cropped.save(out_path)
    return str(out_path)


def build_page_structure(
    pdf_path: str | Path,
    page_number: int,
    analyzer: MirageVisionAnalyzer,
    extractor: PdfBboxTextExtractor,
    dpi: int = 200,
    temp_dir: str | Path = "temp",
) -> dict[str, Any]:
    """Process one PDF page into structured blocks, headers, and footers."""
    temp_path = Path(temp_dir)
    png_path = render_page_to_png(
        pdf_path=pdf_path,
        page_number=page_number,
        dpi=dpi,
        output_path=temp_path / f"{Path(pdf_path).stem}_page_{page_number}_{dpi}dpi.png",
    )

    vision_out = analyzer.analyze_page_image(png_path)
    page_w = int(vision_out["image_size"]["width"])
    page_h = int(vision_out["image_size"]["height"])
    page_area = max(1, page_w * page_h)

    enriched_raw = extractor.enrich_blocks(page_number=page_number, blocks=vision_out["blocks"])

    extracted_tables = extract_tables_on_page(
        pdf_doc=extractor.doc,
        page_number=page_number,
        blocks=enriched_raw,
        dpi=dpi,
        page_width_px=page_w,
        page_height_px=page_h,
    )
    table_bboxes = [t["bbox"] for t in extracted_tables if t.get("bbox")]

    headers: list[str] = []
    footers: list[str] = []
    candidate_blocks: list[dict[str, Any]] = []

    for blk in enriched_raw:
        if str(blk.get("type") or "").lower() == "table":
            continue
        bbox = blk.get("bbox")
        if not bbox or len(bbox) != 4:
            continue
        area = _bbox_area(bbox)
        if area <= 0 or (area / page_area) > 0.80:
            continue

        in_table = False
        for t_bbox in table_bboxes:
            inter = _intersection_area(bbox, t_bbox)
            if area > 0 and (inter / area) >= 0.65:
                in_table = True
                break
        if in_table:
            continue

        raw_t = str(blk.get("type") or "paragraph")
        clean_txt = " ".join(str(blk.get("text") or "").split()).strip()
        hf_role = _is_header_or_footer(raw_t, bbox, page_h, clean_txt)
        if hf_role == "header" and clean_txt:
            low = clean_txt.lower()
            if not any(low in h.lower() for h in headers):
                headers = [h for h in headers if h.lower() not in low]
                headers.append(clean_txt)
            continue
        if hf_role == "footer" and clean_txt:
            low = clean_txt.lower()
            if not any(low in f.lower() for f in footers):
                footers = [f for f in footers if f.lower() not in low]
                footers.append(clean_txt)
            continue

        candidate_blocks.append(blk)

    for tbl in extracted_tables:
        candidate_blocks.append(tbl)

    ordered_candidates = _order_blocks_reading_order(candidate_blocks, page_w)

    kept_blocks: list[dict[str, Any]] = []
    for blk in ordered_candidates:
        bbox = blk["bbox"]
        if blk.get("type") == "table":
            kept_blocks.append(blk)
            continue

        text = " ".join(str(blk.get("text") or "").split()).strip()
        blk_type = _classify_block_type(
            raw_type=str(blk.get("type") or "paragraph"),
            text=text,
            bbox=bbox,
            page_width_px=page_w,
            page_height_px=page_h,
        )

        if blk_type != "image" and not text:
            continue

        duplicate = False
        for existing in kept_blocks:
            if existing.get("type") == "table":
                continue
            ex_bbox = existing["bbox"]
            inter = _intersection_area(bbox, ex_bbox)
            min_area = max(1, min(_bbox_area(bbox), _bbox_area(ex_bbox)))
            if (inter / min_area) > 0.70 and existing.get("text") == text:
                duplicate = True
                break
        if duplicate:
            continue

        if blk_type == "image":
            img_file = _crop_image_block(
                page_png_path=png_path,
                bbox=bbox,
                page_number=page_number,
                block_idx=len(kept_blocks) + 1,
                temp_dir=temp_path,
            )
            if not img_file:
                continue
            kept_blocks.append(
                {
                    "type": "image",
                    "bbox": bbox,
                    "image_path": img_file,
                }
            )
        else:
            font_size, bold, align = _estimate_font_meta(
                pdf_doc=extractor.doc,
                page_number=page_number,
                dpi=dpi,
                bbox=bbox,
                block_type=blk_type,
                text=text,
                page_width_px=page_w,
            )
            kept_blocks.append(
                {
                    "type": blk_type,
                    "bbox": bbox,
                    "text": text,
                    "font_size": font_size,
                    "bold": bold,
                    "align": align,
                }
            )

    return {
        "page": page_number,
        "page_width_px": page_w,
        "page_height_px": page_h,
        "headers": headers,
        "footers": footers,
        "blocks": kept_blocks,
    }