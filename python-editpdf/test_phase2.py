import argparse
import time
from pathlib import Path

from pdf_reader import render_page_to_png
from mirage_vision import MirageVisionAnalyzer
from pdf_text_extractor import PdfBboxTextExtractor


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Phase 2 test: Mirage boxes + exact PyMuPDF text inside each bbox"
    )
    parser.add_argument("pdf_path", type=Path, help="Path to input PDF")
    parser.add_argument("--page", type=int, default=1, help="1-indexed page number (default: 1)")
    parser.add_argument("--dpi", type=int, default=200, help="Render DPI (default: 200)")
    args = parser.parse_args()

    t0 = time.perf_counter()
    png_path = render_page_to_png(args.pdf_path, page_number=args.page, dpi=args.dpi)
    t1 = time.perf_counter()

    analyzer = MirageVisionAnalyzer()
    t2 = time.perf_counter()
    vision_out = analyzer.analyze_page_image(png_path)
    t3 = time.perf_counter()

    with PdfBboxTextExtractor(args.pdf_path, dpi=args.dpi) as extractor:
        corrected_blocks = extractor.enrich_blocks(
            page_number=args.page, blocks=vision_out["blocks"]
        )
    t4 = time.perf_counter()

    print(f"PDF:          {args.pdf_path} (page {args.page}, {args.dpi} DPI)")
    print(f"PNG render:   {t1 - t0:.2f}s")
    print(f"Mirage init:  {t2 - t1:.2f}s")
    print(f"Mirage infer: {t3 - t2:.2f}s")
    print(f"PDF text ext: {t4 - t3:.2f}s")
    print(f"Total blocks: {len(corrected_blocks)}\n")

    for idx, blk in enumerate(corrected_blocks, start=1):
        changed = blk["mirage_text"] != blk["pdf_text"]
        print(
            f"[{idx}] type={blk['type']} | source={blk['text_source']} | "
            f"changed={changed} | bbox={blk['bbox']}"
        )
        print(f"     mirage : {blk['mirage_text']!r}")
        print(f"     pdf    : {blk['pdf_text']!r}")
        print(f"     final  : {blk['text']!r}")


if __name__ == "__main__":
    main()