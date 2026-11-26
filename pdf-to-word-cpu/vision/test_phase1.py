"""
test_phase1.py — Phase 1 integration test.

This script tests the full Phase 1 pipeline:
  1. Renders a sample PDF page to PNG
  2. Runs DocLayout-YOLO ONNX (CPU) on the image
  3. Extracts text from PDF inside each detected box
  4. Writes sample.json

If the real model is not downloaded yet, it falls back to a MOCK MODE
that uses PyMuPDF text blocks directly (no YOLO), so you can test
the full pipeline even before the model is downloaded.

Usage:
  cd pdf-to-word-cpu/vision
  python test_phase1.py --pdf ../../sample.pdf
  python test_phase1.py --pdf ../../sample.pdf --mock   # skip YOLO, use PyMuPDF only
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("test_phase1")

MODEL_DIR  = Path(__file__).parent / "models"
MODEL_PATH = MODEL_DIR / "doclayout_yolo.onnx"
OUT_DIR    = Path(__file__).parent.parent / "shared" / "output"
OUT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# MOCK MODE: use PyMuPDF text blocks without YOLO
# ---------------------------------------------------------------------------

def mock_layout_from_pymupdf(pdf_path: str, page_num: int) -> list[dict]:
    """
    Extract layout blocks using PyMuPDF's built-in block detection.
    This is used as a fallback when the YOLO model is not downloaded.
    It's less accurate but good for testing the pipeline.
    """
    import fitz
    
    doc = fitz.open(pdf_path)
    page = doc[page_num]
    
    # Get image dimensions at 200 DPI
    zoom = 200 / 72.0
    mat = fitz.Matrix(zoom, zoom)
    pix = page.get_pixmap(matrix=mat, alpha=False)
    img_w, img_h = pix.width, pix.height
    
    # Scale factor: points -> pixels
    pw_pts = page.rect.width
    ph_pts = page.rect.height
    sx = img_w / pw_pts
    sy = img_h / ph_pts
    
    raw_blocks = page.get_text("dict", flags=fitz.TEXT_PRESERVE_WHITESPACE)["blocks"]
    doc.close()
    
    layout_blocks = []
    
    for block in raw_blocks:
        btype_num = block.get("type", -1)
        
        if btype_num == 0:  # text block
            # Collect lines + font info
            all_text = []
            font_sizes = []
            bold_flags = []
            
            for line in block.get("lines", []):
                line_text = ""
                for span in line.get("spans", []):
                    t = span.get("text", "").strip()
                    if t:
                        line_text += t + " "
                        font_sizes.append(span.get("size", 11))
                        flags = span.get("flags", 0)
                        bold_flags.append(bool(flags & 16))
                if line_text.strip():
                    all_text.append(line_text.strip())
            
            if not all_text:
                continue
            
            full_text = "\n".join(all_text)
            dom_fs = sorted(font_sizes)[len(font_sizes)//2] if font_sizes else 11.0
            is_bold = bold_flags.count(True) > len(bold_flags)//2 if bold_flags else False
            
            # Heuristic type assignment
            if dom_fs >= 20 and is_bold:
                btype = "title"
            elif dom_fs >= 14 and is_bold:
                btype = "heading"
            elif full_text.strip().startswith(("•", "-", "*")) or "\n" in full_text:
                btype = "list"
            else:
                btype = "paragraph"
            
            # Convert bbox from pts to pixels
            x0, y0, x1, y1 = block["bbox"]
            bbox_px = [
                round(x0 * sx), round(y0 * sy),
                round(x1 * sx), round(y1 * sy),
            ]
            
            layout_blocks.append({
                "type": btype,
                "bbox": bbox_px,
                "text": full_text,
                "font_size": round(dom_fs, 1),
                "bold": is_bold,
                "italic": False,
                "align": "left",
                "conf": 0.95,  # Mock confidence
            })
        
        elif btype_num == 1:  # image block
            x0, y0, x1, y1 = block["bbox"]
            bbox_px = [
                round(x0 * sx), round(y0 * sy),
                round(x1 * sx), round(y1 * sy),
            ]
            layout_blocks.append({
                "type": "image",
                "bbox": bbox_px,
                "image_path": None,
                "conf": 0.90,
            })
    
    return layout_blocks, img_w, img_h, pw_pts, ph_pts


# ---------------------------------------------------------------------------
# Real YOLO mode
# ---------------------------------------------------------------------------

def real_yolo_layout(pdf_path: str, page_num: int) -> tuple:
    """Run real DocLayout-YOLO ONNX on a rendered PDF page."""
    sys.path.insert(0, str(Path(__file__).parent))
    from layout import DocLayoutYOLO, sort_reading_order
    from main import render_pdf_page, extract_text_in_bbox, extract_images_in_bbox, refine_block_type
    
    logger.info("Loading DocLayout-YOLO ONNX model (CPU only)...")
    t0 = time.time()
    model = DocLayoutYOLO(str(MODEL_PATH))
    logger.info(f"Model loaded in {time.time()-t0:.2f}s")
    
    # Render page
    pil_img, pw_pts, ph_pts = render_pdf_page(pdf_path, page_num, dpi=200)
    img_w, img_h = pil_img.size
    
    # Save rendered image
    render_path = OUT_DIR / "temp" / f"page{page_num+1}_render.png"
    render_path.parent.mkdir(parents=True, exist_ok=True)
    pil_img.save(str(render_path))
    logger.info(f"Rendered page saved: {render_path}")
    
    # Detect layout
    t1 = time.time()
    yolo_blocks = model.detect(pil_img)
    logger.info(f"YOLO detected {len(yolo_blocks)} blocks in {time.time()-t1:.2f}s")
    
    # Sort reading order
    yolo_blocks = sort_reading_order(yolo_blocks, img_w)
    
    # Extract text from PDF for each block
    final_blocks = []
    img_counter = 1
    
    for block in yolo_blocks:
        btype = block["type"]
        bbox = block["bbox"]
        
        if btype == "image":
            bbox_pts = [
                bbox[0] * pw_pts / img_w,
                bbox[1] * ph_pts / img_h,
                bbox[2] * pw_pts / img_w,
                bbox[3] * ph_pts / img_h,
            ]
            img_path = extract_images_in_bbox(pdf_path, page_num, bbox_pts, OUT_DIR, img_counter)
            final_blocks.append({
                "type": "image",
                "bbox": bbox,
                "image_path": img_path,
                "conf": block.get("conf", 1.0),
            })
            img_counter += 1
        elif btype == "table":
            final_blocks.append({
                "type": "table",
                "bbox": bbox,
                "rows": 0, "cols": 0, "cells": [],
                "conf": block.get("conf", 1.0),
            })
        else:
            text_info = extract_text_in_bbox(
                pdf_path, page_num, bbox, img_w, img_h, pw_pts, ph_pts
            )
            if not text_info.get("text", "").strip():
                continue
            refined = refine_block_type(btype, text_info)
            final_blocks.append({
                "type": refined,
                "bbox": bbox,
                "text": text_info["text"],
                "font_size": text_info["font_size"],
                "bold": text_info["bold"],
                "italic": text_info.get("italic", False),
                "align": text_info["align"],
                "conf": block.get("conf", 1.0),
            })
    
    return final_blocks, img_w, img_h, pw_pts, ph_pts


# ---------------------------------------------------------------------------
# Main test
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Phase 1 test")
    parser.add_argument("--pdf",  required=True, help="Input PDF path")
    parser.add_argument("--page", type=int, default=1, help="Page number (1-indexed)")
    parser.add_argument("--mock", action="store_true",
                        help="Mock mode: use PyMuPDF blocks without YOLO model")
    parser.add_argument("--out",  default=str(OUT_DIR), help="Output directory")
    args = parser.parse_args()
    
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    pdf_path = args.pdf
    page_num = args.page - 1  # 0-indexed
    
    t_total = time.time()
    
    # Determine mode
    use_mock = args.mock or not MODEL_PATH.exists()
    
    if use_mock:
        if not args.mock:
            logger.warning(f"Model not found at {MODEL_PATH}")
            logger.warning("Running in MOCK MODE (PyMuPDF blocks, no YOLO)")
            logger.warning("Run 'python main.py --setup' to download the YOLO model")
        else:
            logger.info("MOCK MODE: Using PyMuPDF blocks (YOLO skipped)")
        
        blocks, img_w, img_h, pw_pts, ph_pts = mock_layout_from_pymupdf(pdf_path, page_num)
    else:
        logger.info("REAL MODE: Using DocLayout-YOLO ONNX (CPU)")
        blocks, img_w, img_h, pw_pts, ph_pts = real_yolo_layout(pdf_path, page_num)
    
    # Build output JSON
    page_data = {
        "page": page_num + 1,
        "width": img_w,
        "height": img_h,
        "width_pts": pw_pts,
        "height_pts": ph_pts,
        "blocks": blocks,
    }
    
    output_json = {
        "source": pdf_path,
        "mode": "mock" if use_mock else "yolo",
        "pages": [page_data],
    }
    
    # Write JSON
    stem = Path(pdf_path).stem
    json_path = out_dir / f"{stem}_layout.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(output_json, f, indent=2, ensure_ascii=False)
    
    elapsed = time.time() - t_total
    
    # Print summary
    print()
    print("=" * 60)
    print(f"✅ Phase 1 Test Complete")
    print(f"   Mode:   {'MOCK (PyMuPDF)' if use_mock else 'REAL (DocLayout-YOLO ONNX)'}")
    print(f"   PDF:    {pdf_path}")
    print(f"   Page:   {args.page}")
    print(f"   Blocks: {len(blocks)}")
    print(f"   Time:   {elapsed:.2f}s")
    print(f"   JSON:   {json_path}")
    print("=" * 60)
    print()
    
    # Print block summary
    from collections import Counter
    type_counts = Counter(b.get("type", "?") for b in blocks)
    print("Block type breakdown:")
    for btype, count in sorted(type_counts.items()):
        print(f"  {btype:<15} {count:>3}")
    print()
    
    # Print first 3 blocks preview
    print("First 3 blocks preview:")
    for i, block in enumerate(blocks[:3]):
        btype = block.get("type", "?")
        text  = block.get("text", "")[:60]
        bbox  = block.get("bbox", [])
        conf  = block.get("conf", 0.0)
        print(f"  [{i+1}] {btype:<12} conf={conf:.2f}  bbox={bbox}")
        if text:
            print(f"       text: '{text}...'")
    print()
    print(f"📄 Full JSON written to: {json_path}")
    print("Next: cargo run --manifest-path rebuilder/Cargo.toml -- --json shared/output/{}_layout.json output.docx".format(stem))


if __name__ == "__main__":
    main()
