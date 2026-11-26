"""
main.py — PDF-to-Word CPU Rebuilder: Python Vision Pipeline

PHASE 1 ENTRY POINT

Flow:
  1. Render each PDF page to PNG at 200 DPI using PyMuPDF
  2. Run DocLayout-YOLO ONNX (CPU only) to detect layout boxes
  3. Extract exact text from PDF inside each detected box using PyMuPDF
  4. Output structured JSON file(s) for the Rust rebuilder to consume

USAGE:
  python main.py --pdf input.pdf --out ../shared/output --pages 1-3
  python main.py --pdf input.pdf --out ../shared/output  # all pages
  python main.py --setup   # download models only

CONSTRAINTS:
  - CPU only. No GPU. No cloud API. Offline after setup.
  - batch_size = 1 (one page at a time to keep RAM low)
  - If YOLO confidence < 0.70 for any block, SmolDocling fallback is triggered
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Optional

# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("pdf2word")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
RENDER_DPI = 200          # PDF → PNG render resolution
CONF_FALLBACK = 0.70      # below this → SmolDocling fallback
MODEL_DIR = Path(__file__).parent / "models"
MODEL_YOLO_PATH = MODEL_DIR / "doclayout_yolo.onnx"

# ---------------------------------------------------------------------------
# Step 1: Render PDF page to PIL Image
# ---------------------------------------------------------------------------

def render_pdf_page(pdf_path: str, page_num: int, dpi: int = RENDER_DPI):
    """
    Render a single PDF page (0-indexed) to a PIL Image at given DPI.
    Returns (pil_image, page_width_pts, page_height_pts).
    """
    try:
        import fitz  # PyMuPDF
    except ImportError:
        raise ImportError("PyMuPDF not installed. Run: pip install PyMuPDF")
    from PIL import Image
    import io

    doc = fitz.open(pdf_path)
    page = doc[page_num]
    
    # Page dimensions in points (1 pt = 1/72 inch)
    rect = page.rect
    pw_pts, ph_pts = rect.width, rect.height
    
    # Render at target DPI
    zoom = dpi / 72.0
    mat = fitz.Matrix(zoom, zoom)
    pix = page.get_pixmap(matrix=mat, alpha=False)
    
    # Convert to PIL
    img_data = pix.tobytes("png")
    pil_img = Image.open(io.BytesIO(img_data)).convert("RGB")
    
    doc.close()
    logger.debug(f"Rendered page {page_num+1}: {pil_img.size[0]}x{pil_img.size[1]}px @ {dpi}DPI")
    return pil_img, pw_pts, ph_pts


# ---------------------------------------------------------------------------
# Step 2: Extract images embedded in PDF page within a bbox
# ---------------------------------------------------------------------------

def extract_images_in_bbox(
    pdf_path: str,
    page_num: int,
    bbox_pts: list[float],
    out_dir: Path,
    img_index: int,
) -> Optional[str]:
    """
    Extract the first embedded image found within bbox (in point coords) on the page.
    Saves it to out_dir and returns the relative path, or None if no image found.
    """
    try:
        import fitz
    except ImportError:
        return None
    
    doc = fitz.open(pdf_path)
    page = doc[page_num]
    x0, y0, x1, y1 = bbox_pts
    clip_rect = fitz.Rect(x0, y0, x1, y1)
    
    saved_path = None
    img_list = page.get_images(full=True)
    
    for img_info in img_list:
        xref = img_info[0]
        # Get image bounding box on page
        img_rects = page.get_image_rects(xref)
        if not img_rects:
            continue
        for img_rect in img_rects:
            if clip_rect.intersects(img_rect):
                # Extract and save
                base_image = doc.extract_image(xref)
                img_bytes = base_image["image"]
                ext = base_image["ext"]
                img_filename = f"page{page_num+1}_img{img_index}.{ext}"
                img_path = out_dir / "temp" / img_filename
                img_path.parent.mkdir(parents=True, exist_ok=True)
                img_path.write_bytes(img_bytes)
                saved_path = str(img_path)
                break
        if saved_path:
            break
    
    doc.close()
    return saved_path


# ---------------------------------------------------------------------------
# Step 3: Extract text from PDF within a bbox
# ---------------------------------------------------------------------------

def extract_text_in_bbox(
    pdf_path: str,
    page_num: int,
    bbox_pixels: list[float],
    page_img_w: int,
    page_img_h: int,
    page_pts_w: float,
    page_pts_h: float,
) -> dict:
    """
    Extract text from the PDF page within a bounding box.
    
    bbox_pixels: [x1, y1, x2, y2] in pixel coordinates of rendered image
    Converts to PDF point coordinates, then extracts text using PyMuPDF.
    
    Returns dict with:
      text: str
      font_size: float (approximate dominant font size)
      bold: bool
      italic: bool
      align: "left" | "center" | "right"
    """
    try:
        import fitz
    except ImportError:
        raise ImportError("PyMuPDF not installed.")
    
    # Convert pixel coords to point coords
    px1, py1, px2, py2 = bbox_pixels
    scale_x = page_pts_w / page_img_w
    scale_y = page_pts_h / page_img_h
    
    rx1 = px1 * scale_x
    ry1 = py1 * scale_y
    rx2 = px2 * scale_x
    ry2 = py2 * scale_y
    
    clip = fitz.Rect(rx1, ry1, rx2, ry2)
    
    doc = fitz.open(pdf_path)
    page = doc[page_num]
    
    # Extract text with detailed span info
    blocks = page.get_text("dict", clip=clip, flags=fitz.TEXT_PRESERVE_WHITESPACE)["blocks"]
    
    all_text_parts = []
    font_sizes = []
    bold_flags = []
    italic_flags = []
    line_x_coords = []  # for alignment detection
    
    for block in blocks:
        if block.get("type") != 0:  # 0 = text block
            continue
        for line in block.get("lines", []):
            line_text = ""
            for span in line.get("spans", []):
                text = span.get("text", "").strip()
                if text:
                    line_text += text + " "
                    font_sizes.append(span.get("size", 11))
                    flags = span.get("flags", 0)
                    # PyMuPDF flags: bit 4 = bold (16), bit 1 = italic (2)
                    bold_flags.append(bool(flags & 16))
                    italic_flags.append(bool(flags & 2))
            
            line_text = line_text.strip()
            if line_text:
                all_text_parts.append(line_text)
                # Use origin x for alignment detection
                if line.get("spans"):
                    line_x_coords.append(line["spans"][0].get("origin", [rx1, 0])[0])
    
    doc.close()
    
    full_text = "\n".join(all_text_parts)
    
    # Dominant font size (median)
    if font_sizes:
        font_sizes_sorted = sorted(font_sizes)
        dom_font_size = font_sizes_sorted[len(font_sizes_sorted) // 2]
    else:
        dom_font_size = 11.0
    
    # Dominant bold/italic
    is_bold   = bold_flags.count(True)   > len(bold_flags) // 2   if bold_flags   else False
    is_italic = italic_flags.count(True) > len(italic_flags) // 2 if italic_flags else False
    
    # Alignment heuristic
    align = detect_alignment(line_x_coords, rx1, rx2)
    
    return {
        "text": full_text,
        "font_size": round(dom_font_size, 1),
        "bold": is_bold,
        "italic": is_italic,
        "align": align,
    }


def detect_alignment(x_coords: list[float], box_left: float, box_right: float) -> str:
    """Heuristically detect text alignment from line start x-coordinates."""
    if not x_coords:
        return "left"
    
    box_mid = (box_left + box_right) / 2
    avg_x = sum(x_coords) / len(x_coords)
    box_width = box_right - box_left
    
    if box_width == 0:
        return "left"
    
    relative = (avg_x - box_left) / box_width
    
    if relative < 0.15:
        return "left"
    elif 0.35 < relative < 0.65:
        return "center"
    elif relative > 0.75:
        return "right"
    else:
        return "left"


# ---------------------------------------------------------------------------
# Step 4: Determine block type refinement from text properties
# ---------------------------------------------------------------------------

def refine_block_type(block_type: str, text_info: dict) -> str:
    """
    Refine YOLO block type using text properties from PyMuPDF.
    E.g., if YOLO says 'paragraph' but font_size > 18 and bold, upgrade to 'title'.
    """
    fs = text_info.get("font_size", 11)
    bold = text_info.get("bold", False)
    
    if block_type == "paragraph":
        if fs >= 20 and bold:
            return "title"
        elif fs >= 14 and bold:
            return "heading"
    elif block_type == "title":
        if fs < 12:
            return "paragraph"  # YOLO might have mislabeled
    
    return block_type


# ---------------------------------------------------------------------------
# Step 5: SmolDocling Fallback (Phase 1 stub — activated in Phase 2+)
# ---------------------------------------------------------------------------

class SmolDoclingFallback:
    """
    Stub for SmolDocling-256M fallback.
    In Phase 1 this just logs that fallback was requested.
    Full implementation in Phase 2.
    """
    
    def __init__(self):
        self._available = False
        logger.warning(
            "SmolDocling fallback: not yet implemented in Phase 1. "
            "Low-confidence blocks will keep YOLO predictions."
        )
    
    def analyze(self, pil_img, low_conf_blocks: list[dict]) -> list[dict]:
        """
        In Phase 1: return blocks unchanged.
        Phase 2+: run SmolDocling-256M ONNX on the image.
        """
        return low_conf_blocks


# ---------------------------------------------------------------------------
# Main processing pipeline
# ---------------------------------------------------------------------------

def process_page(
    pdf_path: str,
    page_num: int,
    total_pages: int,
    yolo_model,
    fallback_model: SmolDoclingFallback,
    out_dir: Path,
) -> dict:
    """
    Process a single PDF page and return the JSON block dict for that page.
    """
    t_page_start = time.time()
    logger.info(f"--- Page {page_num+1}/{total_pages} ---")
    
    # 1. Render page to image
    pil_img, pw_pts, ph_pts = render_pdf_page(pdf_path, page_num, dpi=RENDER_DPI)
    page_img_w, page_img_h = pil_img.size
    
    # Save rendered page image for debugging
    temp_dir = out_dir / "temp"
    temp_dir.mkdir(parents=True, exist_ok=True)
    page_img_path = temp_dir / f"page{page_num+1}_render.png"
    pil_img.save(str(page_img_path))
    logger.debug(f"Saved rendered page: {page_img_path}")
    
    # 2. Run DocLayout-YOLO
    t_yolo = time.time()
    yolo_blocks = yolo_model.detect(pil_img)
    logger.info(f"YOLO detected {len(yolo_blocks)} blocks in {time.time()-t_yolo:.2f}s")
    
    # 3. Handle low-confidence blocks with SmolDocling fallback
    low_conf = [b for b in yolo_blocks if b.get("low_confidence", False)]
    if low_conf:
        logger.info(f"  {len(low_conf)} low-confidence blocks → SmolDocling fallback")
        fixed = fallback_model.analyze(pil_img, low_conf)
        # Replace low-conf blocks with improved ones
        improved_map = {id(b): b for b in low_conf}
        yolo_blocks = [b for b in yolo_blocks if not b.get("low_confidence", False)] + fixed
    
    # 4. Sort in reading order
    from layout import sort_reading_order
    yolo_blocks = sort_reading_order(yolo_blocks, page_img_w)
    
    # 5. Extract text + font info from PDF for each block
    img_counter = 1
    final_blocks = []
    
    for block in yolo_blocks:
        btype = block["type"]
        bbox  = block["bbox"]  # pixel coords
        
        if btype == "image":
            # Extract embedded image from PDF
            bbox_pts = [
                bbox[0] * pw_pts / page_img_w,
                bbox[1] * ph_pts / page_img_h,
                bbox[2] * pw_pts / page_img_w,
                bbox[3] * ph_pts / page_img_h,
            ]
            img_path = extract_images_in_bbox(
                pdf_path, page_num, bbox_pts, out_dir, img_counter
            )
            if img_path is None:
                # Save a cropped portion of rendered page as fallback
                x1, y1, x2, y2 = bbox
                cropped = pil_img.crop((x1, y1, x2, y2))
                img_filename = f"page{page_num+1}_img{img_counter}.png"
                img_path = str(temp_dir / img_filename)
                cropped.save(img_path)
            
            final_blocks.append({
                "type": "image",
                "bbox": bbox,
                "image_path": img_path,
                "conf": block.get("conf", 1.0),
            })
            img_counter += 1
        
        elif btype == "table":
            # Phase 1: table detected but cells not yet analyzed (Phase 4)
            text_info = extract_text_in_bbox(
                pdf_path, page_num, bbox,
                page_img_w, page_img_h, pw_pts, ph_pts
            )
            final_blocks.append({
                "type": "table",
                "bbox": bbox,
                "rows": 0,   # TBD in Phase 4
                "cols": 0,
                "cells": [],
                "raw_text": text_info.get("text", ""),
                "conf": block.get("conf", 1.0),
            })
        
        else:
            # Text-based block: extract text info
            text_info = extract_text_in_bbox(
                pdf_path, page_num, bbox,
                page_img_w, page_img_h, pw_pts, ph_pts
            )
            
            if not text_info.get("text", "").strip():
                # Skip empty blocks
                logger.debug(f"Skipping empty {btype} block at {bbox}")
                continue
            
            # Refine block type using text properties
            refined_type = refine_block_type(btype, text_info)
            
            final_blocks.append({
                "type": refined_type,
                "bbox": bbox,
                "text": text_info["text"],
                "font_size": text_info["font_size"],
                "bold": text_info["bold"],
                "italic": text_info.get("italic", False),
                "align": text_info["align"],
                "conf": block.get("conf", 1.0),
            })
    
    t_page_elapsed = time.time() - t_page_start
    logger.info(
        f"Page {page_num+1}/{total_pages} done, "
        f"{len(final_blocks)} blocks found, "
        f"time {t_page_elapsed:.1f}s"
    )
    
    return {
        "page": page_num + 1,
        "width": page_img_w,
        "height": page_img_h,
        "width_pts": pw_pts,
        "height_pts": ph_pts,
        "blocks": final_blocks,
    }


def parse_page_range(spec: str, total_pages: int) -> list[int]:
    """Parse page range like '1-5' or '1,3,5' into 0-indexed list."""
    pages = []
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            start, end = part.split("-", 1)
            s = int(start.strip()) - 1
            e = int(end.strip()) - 1
            pages.extend(range(max(0, s), min(total_pages, e + 1)))
        else:
            p = int(part) - 1
            if 0 <= p < total_pages:
                pages.append(p)
    return sorted(set(pages))


# ---------------------------------------------------------------------------
# Model setup / download
# ---------------------------------------------------------------------------

def download_models():
    """
    Download DocLayout-YOLO ONNX model from HuggingFace Hub.
    Only runs during setup. After this, everything works offline.
    """
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        raise ImportError("huggingface_hub not installed. Run: pip install huggingface_hub")
    
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    
    yolo_target = MODEL_YOLO_PATH
    
    if yolo_target.exists():
        logger.info(f"DocLayout-YOLO model already exists: {yolo_target}")
    else:
        logger.info("Downloading DocLayout-YOLO ONNX model from HuggingFace...")
        logger.info("Source: wybxc/DocLayout-YOLO-DocStructBench-onnx")
        
        try:
            # Primary source: wybxc/DocLayout-YOLO-DocStructBench-onnx
            downloaded = hf_hub_download(
                repo_id="wybxc/DocLayout-YOLO-DocStructBench-onnx",
                filename="doclayout_yolo_docstructbench_imgsz1024.onnx",
                local_dir=str(MODEL_DIR),
            )
            # Rename to our expected name
            Path(downloaded).rename(yolo_target)
            logger.info(f"Downloaded: {yolo_target}")
        except Exception as e:
            logger.error(f"Primary download failed: {e}")
            logger.error(
                "\n=== MANUAL DOWNLOAD REQUIRED ===\n"
                "If automatic download fails, manually download the ONNX model:\n"
                "1. Go to: https://huggingface.co/wybxc/DocLayout-YOLO-DocStructBench-onnx\n"
                "2. Download: doclayout_yolo_docstructbench_imgsz1024.onnx\n"
                f"3. Save to: {yolo_target}\n"
                "================================="
            )
            raise
    
    logger.info("Model setup complete. You can now run offline.")


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="PDF-to-Word CPU Rebuilder — Python Vision (Phase 1)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --setup                           # Download models
  python main.py --pdf resume.pdf --out ../shared/output
  python main.py --pdf report.pdf --out ../shared/output --pages 1-3
  python main.py --pdf doc.pdf --out ../shared/output --pages 1,3,5
        """,
    )
    parser.add_argument("--pdf",   help="Input PDF file path")
    parser.add_argument("--out",   help="Output directory for JSON files", default="../shared/output")
    parser.add_argument("--pages", help="Page range, e.g. '1-5' or '1,3,5' (default: all)")
    parser.add_argument("--setup", action="store_true", help="Download models and exit")
    parser.add_argument("--dpi",   type=int, default=RENDER_DPI, help=f"Render DPI (default: {RENDER_DPI})")
    parser.add_argument("--debug", action="store_true", help="Enable debug logging")
    args = parser.parse_args()
    
    if args.debug:
        logging.getLogger().setLevel(logging.DEBUG)
    
    if args.setup:
        download_models()
        return
    
    if not args.pdf:
        parser.error("--pdf is required (or use --setup to download models)")
    
    pdf_path = Path(args.pdf)
    if not pdf_path.exists():
        logger.error(f"PDF not found: {pdf_path}")
        sys.exit(1)
    
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    # Check model exists
    if not MODEL_YOLO_PATH.exists():
        logger.error(
            f"DocLayout-YOLO model not found: {MODEL_YOLO_PATH}\n"
            "Run: python main.py --setup"
        )
        sys.exit(1)
    
    # Load models
    from layout import DocLayoutYOLO
    logger.info("Loading DocLayout-YOLO ONNX (CPU)...")
    yolo = DocLayoutYOLO(str(MODEL_YOLO_PATH))
    fallback = SmolDoclingFallback()
    
    # Open PDF to get page count
    try:
        import fitz
        doc = fitz.open(str(pdf_path))
        total_pages = doc.page_count
        doc.close()
    except Exception as e:
        logger.error(f"Cannot open PDF: {e}")
        sys.exit(1)
    
    logger.info(f"Processing '{pdf_path.name}' ({total_pages} pages)")
    
    # Parse page range
    if args.pages:
        page_indices = parse_page_range(args.pages, total_pages)
    else:
        page_indices = list(range(total_pages))
    
    logger.info(f"Pages to process: {[p+1 for p in page_indices]}")
    
    # Process pages (batch_size=1 to keep RAM low)
    t_total = time.time()
    all_pages = []
    
    for page_num in page_indices:
        try:
            page_data = process_page(
                str(pdf_path), page_num, total_pages,
                yolo, fallback, out_dir
            )
            all_pages.append(page_data)
            
            # Write individual page JSON
            page_json_path = out_dir / f"page_{page_num+1:04d}.json"
            with open(page_json_path, "w", encoding="utf-8") as f:
                json.dump(page_data, f, indent=2, ensure_ascii=False)
            logger.debug(f"Saved: {page_json_path}")
            
        except Exception as e:
            logger.error(f"Error processing page {page_num+1}: {e}", exc_info=True)
            continue
    
    # Write combined JSON
    stem = pdf_path.stem
    combined_path = out_dir / f"{stem}_layout.json"
    with open(combined_path, "w", encoding="utf-8") as f:
        json.dump({"source": str(pdf_path), "pages": all_pages}, f, indent=2, ensure_ascii=False)
    
    total_elapsed = time.time() - t_total
    total_blocks = sum(len(p["blocks"]) for p in all_pages)
    
    logger.info("=" * 60)
    logger.info(f"DONE: {len(all_pages)} pages, {total_blocks} blocks total")
    logger.info(f"Total time: {total_elapsed:.1f}s  ({total_elapsed/max(1,len(all_pages)):.1f}s/page)")
    logger.info(f"Output JSON: {combined_path}")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
