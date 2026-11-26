import argparse
import json
import time
from pathlib import Path

from pdf_reader import render_page_to_png
from mirage_vision import MirageVisionAnalyzer


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 1 test: PDF page 1 -> PNG -> Mirage")
    parser.add_argument("pdf_path", type=Path, help="Path to sample resume PDF")
    parser.add_argument("--dpi", type=int, default=200, help="Render DPI (default: 200)")
    args = parser.parse_args()

    t0 = time.perf_counter()
    png_path = render_page_to_png(args.pdf_path, page_number=1, dpi=args.dpi)
    t1 = time.perf_counter()

    analyzer = MirageVisionAnalyzer()
    t2 = time.perf_counter()
    result = analyzer.analyze_page_image(png_path)
    t3 = time.perf_counter()

    print(f"PNG rendered: {png_path} ({t1 - t0:.2f}s)")
    print(f"Mirage init:  {t2 - t1:.2f}s")
    print(f"Mirage infer: {t3 - t2:.2f}s")
    print(f"Total blocks found: {result['block_count']}\n")

    for idx, blk in enumerate(result["blocks"], start=1):
        print(
            f"[{idx}] type={blk['type']} | label={blk['raw_label']} | "
            f"bbox={blk['bbox']} | text={blk['text']!r}"
        )

    print("\n--- Raw Mirage Output ---")
    print(json.dumps(result["raw"], indent=2, default=str))


if __name__ == "__main__":
    main()