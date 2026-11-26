from pathlib import Path
import fitz  # PyMuPDF


def render_page_to_png(
    pdf_path: str | Path,
    page_number: int = 1,
    dpi: int = 200,
    output_path: str | Path | None = None,
) -> Path:
    """Render a 1-indexed PDF page to a PNG image at the specified DPI."""
    pdf_file = Path(pdf_path)
    if not pdf_file.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_file}")

    doc = fitz.open(pdf_file)
    try:
        if page_number < 1 or page_number > len(doc):
            raise ValueError(
                f"Page {page_number} out of range for {pdf_file.name} (total pages: {len(doc)})"
            )

        page = doc[page_number - 1]
        zoom = dpi / 72.0
        matrix = fitz.Matrix(zoom, zoom)
        pix = page.get_pixmap(matrix=matrix, alpha=False)

        if output_path is None:
            out_file = Path("temp") / f"{pdf_file.stem}_page_{page_number}_{dpi}dpi.png"
        else:
            out_file = Path(output_path)

        out_file.parent.mkdir(parents=True, exist_ok=True)
        pix.save(str(out_file))
        return out_file
    finally:
        doc.close()