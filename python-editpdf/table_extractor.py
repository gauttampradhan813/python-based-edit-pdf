from typing import Any
import fitz  # PyMuPDF


def _clean_cell_text(val: Any) -> str:
    if val is None:
        return ""
    lines = [
        " ".join(str(line).split())
        for line in str(val).splitlines()
        if str(line).strip()
    ]
    return " ".join(lines).strip()


def _bbox_to_pdf_rect(
    bbox: list[int] | tuple[int, int, int, int],
    dpi: int,
    page_rect: fitz.Rect,
    pad_x_pt: float = 60.0,
    pad_y_pt: float = 6.0,
) -> fitz.Rect:
    scale = 72.0 / float(dpi)
    x1, y1, x2, y2 = [float(v) for v in bbox]
    rect = fitz.Rect(
        x1 * scale - pad_x_pt,
        y1 * scale - pad_y_pt,
        x2 * scale + pad_x_pt,
        y2 * scale + pad_y_pt,
    )
    return rect & page_rect


def _cluster_edges(edges: list[float], tol: float = 2.0) -> list[float]:
    if not edges:
        return []
    clustered = [edges[0]]
    for e in edges[1:]:
        if abs(e - clustered[-1]) > tol:
            clustered.append(e)
    return clustered


def _detect_spans_from_fitz_cells(
    tab: Any, num_rows: int, num_cols: int
) -> dict[tuple[int, int], tuple[int, int]]:
    """Detect true (rowspan, colspan) from PyMuPDF cell rectangles without treating blank cells as merges."""
    spans: dict[tuple[int, int], tuple[int, int]] = {
        (r, c): (1, 1) for r in range(num_rows) for c in range(num_cols)
    }
    raw_cells = getattr(tab, "cells", None)
    if not raw_cells:
        return spans

    rects: list[fitz.Rect] = []
    stack = list(raw_cells)
    while stack:
        item = stack.pop(0)
        if item is None:
            continue
        if (
            isinstance(item, (list, tuple))
            and len(item) == 4
            and all(isinstance(v, (int, float)) for v in item)
        ):
            r_rect = fitz.Rect(item[0], item[1], item[2], item[3])
            if not r_rect.is_empty:
                rects.append(r_rect)
        elif isinstance(item, (list, tuple)):
            stack[0:0] = list(item)

    if not rects:
        return spans

    row_edges = sorted({round(r.y0, 1) for r in rects} | {round(r.y1, 1) for r in rects})
    col_edges = sorted({round(r.x0, 1) for r in rects} | {round(r.x1, 1) for r in rects})

    r_edges = _cluster_edges(row_edges)
    c_edges = _cluster_edges(col_edges)

    if len(r_edges) - 1 == num_rows and len(c_edges) - 1 == num_cols:
        for rect in rects:
            r_indices = [
                i
                for i in range(num_rows)
                if min(rect.y1, r_edges[i + 1]) - max(rect.y0, r_edges[i]) > 2.0
            ]
            c_indices = [
                j
                for j in range(num_cols)
                if min(rect.x1, c_edges[j + 1]) - max(rect.x0, c_edges[j]) > 2.0
            ]
            if r_indices and c_indices:
                r0, c0 = min(r_indices), min(c_indices)
                rspan = max(1, max(r_indices) - r0 + 1)
                cspan = max(1, max(c_indices) - c0 + 1)
                spans[(r0, c0)] = (rspan, cspan)

    return spans


def _cells_from_fitz_table(tab: Any, bbox_px: list[int]) -> dict[str, Any] | None:
    """Convert a PyMuPDF Table object into the project's structured table dict."""
    raw_rows = tab.extract() or []
    if not raw_rows:
        return None

    num_rows = len(raw_rows)
    num_cols = max((len(r) for r in raw_rows if isinstance(r, (list, tuple))), default=0)
    if num_rows == 0 or num_cols == 0:
        return None

    grid: list[list[str]] = []
    for r in raw_rows:
        row_list = list(r) if isinstance(r, (list, tuple)) else [r]
        if len(row_list) < num_cols:
            row_list.extend([None] * (num_cols - len(row_list)))
        grid.append([_clean_cell_text(c) for c in row_list[:num_cols]])

    span_map = _detect_spans_from_fitz_cells(tab, num_rows, num_cols)

    cells_out: list[dict[str, Any]] = []
    covered: set[tuple[int, int]] = set()

    for r in range(num_rows):
        for c in range(num_cols):
            if (r, c) in covered:
                continue
            rowspan, colspan = span_map.get((r, c), (1, 1))
            cell_text = grid[r][c]

            if not cell_text and (rowspan > 1 or colspan > 1):
                parts: list[str] = []
                for rr in range(r, min(num_rows, r + rowspan)):
                    for cc in range(c, min(num_cols, c + colspan)):
                        if grid[rr][cc] and grid[rr][cc] not in parts:
                            parts.append(grid[rr][cc])
                cell_text = " ".join(parts).strip()

            for rr in range(r, min(num_rows, r + rowspan)):
                for cc in range(c, min(num_cols, c + colspan)):
                    covered.add((rr, cc))

            cells_out.append(
                {
                    "row": r,
                    "col": c,
                    "text": cell_text,
                    "colspan": colspan,
                    "rowspan": rowspan,
                    "is_header": r == 0,
                }
            )

    if not any(item["text"] for item in cells_out):
        return None

    return {
        "type": "table",
        "bbox": bbox_px,
        "rows": num_rows,
        "cols": num_cols,
        "cells": cells_out,
    }


def extract_tables_on_page(
    pdf_doc: fitz.Document,
    page_number: int,
    blocks: list[dict[str, Any]],
    dpi: int = 200,
    page_width_px: int = 0,
    page_height_px: int = 0,
) -> list[dict[str, Any]]:
    """Extract structured tables inside or overlapping Mirage table blocks."""
    if page_number < 1 or page_number > len(pdf_doc):
        return []

    page = pdf_doc[page_number - 1]
    table_candidates = [
        b for b in blocks if str(b.get("type") or "").lower() == "table" and b.get("bbox")
    ]
    if not table_candidates:
        return []

    extracted_tables: list[dict[str, Any]] = []

    for cand in table_candidates:
        bbox_px = list(cand["bbox"])
        clip_rect = _bbox_to_pdf_rect(
            bbox_px,
            dpi=dpi,
            page_rect=page.rect,
            pad_x_pt=60.0,
            pad_y_pt=6.0,
        )
        if clip_rect.is_empty:
            continue

        finder = page.find_tables(clip=clip_rect)
        tables_found = list(getattr(finder, "tables", None) or [])

        if tables_found:
            for tab in tables_found:
                t_rect = fitz.Rect(tab.bbox) & page.rect
                t_bbox_px = [
                    max(0, int(round((t_rect.x0 / 72.0) * dpi)) - 6),
                    max(0, int(round((t_rect.y0 / 72.0) * dpi)) - 6),
                    min(page_width_px or 999999, int(round((t_rect.x1 / 72.0) * dpi)) + 6),
                    min(page_height_px or 999999, int(round((t_rect.y1 / 72.0) * dpi)) + 6),
                ]
                if t_bbox_px[2] <= t_bbox_px[0] or t_bbox_px[3] <= t_bbox_px[1]:
                    t_bbox_px = bbox_px
                built = _cells_from_fitz_table(tab, t_bbox_px)
                if built:
                    extracted_tables.append(built)
        else:
            words = page.get_text("words", clip=clip_rect) or []
            if len(words) >= 2:
                sorted_w = sorted(words, key=lambda w: (round(w[1] / 6.0), w[0]))
                row_buckets: list[list[tuple[float, float, str]]] = []
                for w in sorted_w:
                    w_y = float(w[1])
                    w_x = float(w[0])
                    w_txt = _clean_cell_text(w[4])
                    if not w_txt:
                        continue
                    if not row_buckets or abs(row_buckets[-1][0][0] - w_y) > 6.0:
                        row_buckets.append([(w_y, w_x, w_txt)])
                    else:
                        row_buckets[-1].append((w_y, w_x, w_txt))

                if len(row_buckets) >= 2:
                    all_x = sorted(x for rb in row_buckets for _, x, _ in rb)
                    col_anchors: list[float] = []
                    for x in all_x:
                        if not col_anchors or abs(x - col_anchors[-1]) > 24.0:
                            col_anchors.append(x)

                    num_r = len(row_buckets)
                    num_c = max(1, len(col_anchors))
                    cell_texts: dict[tuple[int, int], list[str]] = {}

                    for r_idx, rb in enumerate(row_buckets):
                        rb.sort(key=lambda item: item[1])
                        for _, x_pos, txt in rb:
                            c_idx = min(
                                range(num_c),
                                key=lambda ci: abs(x_pos - col_anchors[ci]),
                            )
                            cell_texts.setdefault((r_idx, c_idx), []).append(txt)

                    cells_list: list[dict[str, Any]] = []
                    for r_idx in range(num_r):
                        for c_idx in range(num_c):
                            joined = " ".join(cell_texts.get((r_idx, c_idx), [])).strip()
                            cells_list.append(
                                {
                                    "row": r_idx,
                                    "col": c_idx,
                                    "text": joined,
                                    "colspan": 1,
                                    "rowspan": 1,
                                    "is_header": r_idx == 0,
                                }
                            )

                    if any(c["text"] for c in cells_list):
                        extracted_tables.append(
                            {
                                "type": "table",
                                "bbox": bbox_px,
                                "rows": num_r,
                                "cols": num_c,
                                "cells": cells_list,
                            }
                        )

    return extracted_tables