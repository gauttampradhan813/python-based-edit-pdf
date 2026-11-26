import argparse
import time
from pathlib import Path
import fitz  # PyMuPDF

from mirage_vision import MirageVisionAnalyzer
from pdf_text_extractor import PdfBboxTextExtractor
from page_builder import build_page_structure
from docx_builder import DocxBuilder


def convert_pdf_to_docx(
    input_pdf: str | Path,
    output_docx: str | Path,
    dpi: int = 200,
) -> Path:
    pdf_file = Path(input_pdf)
    if not pdf_file.exists():
        raise FileNotFoundError(f"Input PDF not found: {pdf_file}")

    t_start = time.perf_counter()
    analyzer = MirageVisionAnalyzer()
    builder = DocxBuilder()

    with fitz.open(pdf_file) as doc, PdfBboxTextExtractor(pdf_file, dpi=dpi) as extractor:
        total_pages = len(doc)
        for page_num in range(1, total_pages + 1):
            t_page0 = time.perf_counter()
            page_data = build_page_structure(
                pdf_path=pdf_file,
                page_number=page_num,
                analyzer=analyzer,
                extractor=extractor,
                dpi=dpi,
                temp_dir="temp",
            )
            page_data["_dpi"] = dpi
            builder.add_page_blocks(
                page_data=page_data,
                add_page_break_after=(page_num < total_pages),
            )
            t_page1 = time.perf_counter()
            block_cnt = len(page_data.get("blocks") or [])
            print(
                f"Page {page_num}/{total_pages} done, {block_cnt} blocks found "
                f"({t_page1 - t_page0:.2f}s)"
            )

    saved_path = builder.save(output_docx)
    t_end = time.perf_counter()
    print(f"Saved editable Word file: {saved_path} (total: {t_end - t_start:.2f}s)")
    return saved_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert PDF to editable Word (.docx) using Mirage + PyMuPDF (CPU)"
    )
    parser.add_argument("input_pdf", type=Path, help="Path to source PDF (read-only)")
    parser.add_argument("output_docx", type=Path, help="Path to output .docx file")
    parser.add_argument("--dpi", type=int, default=200, help="Page render DPI (default: 200)")
    args = parser.parse_args()

    convert_pdf_to_docx(args.input_pdf, args.output_docx, dpi=args.dpi)


if __name__ == "__main__":
    main()