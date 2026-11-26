# PDF-to-Word CPU Rebuilder

**Convert PDF → editable Word (.docx) entirely on CPU — no GPU, no cloud, no API key.**

Uses a **vision-first** approach: looks at each PDF page like a human, understands layout with coordinates, then rebuilds a brand-new Word file from scratch with real Word styles.

---

## Architecture

```
PDF Input
    │
    ▼
[Python / vision/]
  Step 1 ── PyMuPDF renders PDF page → PNG @ 200 DPI
  Step 2 ── DocLayout-YOLO (ONNX, CPU) detects layout boxes
  Step 3 ── PyMuPDF extracts exact text inside each box
  Step 4 ── Outputs structured JSON
    │
    ▼  shared/output/*.json
    │
[Rust / rebuilder/]
  Step 5 ── Reads JSON
  Step 6 ── Builds real .docx (no floating text boxes)
    │
    ▼
Word Output (.docx)
```

## Project Structure

```
pdf-to-word-cpu/
├── vision/                  ← Python: AI inference (CPU only)
│   ├── main.py              ← Main pipeline entry point
│   ├── layout.py            ← DocLayout-YOLO ONNX wrapper + NMS
│   ├── test_phase1.py       ← Phase 1 integration test
│   ├── requirements.txt     ← CPU-only pip packages
│   └── models/              ← ONNX model files (downloaded via --setup)
│       └── doclayout_yolo.onnx
│
├── rebuilder/               ← Rust: JSON → .docx builder
│   ├── Cargo.toml
│   └── src/
│       ├── main.rs          ← CLI entry point
│       ├── json_contract.rs ← Serde types (matches Python JSON output)
│       └── docx_builder.rs  ← Real Word builder (styles, tables, images)
│
├── shared/
│   ├── sample.json          ← Example JSON contract
│   ├── input/               ← Put your PDF files here
│   ├── output/              ← Python writes JSON here; Rust reads from here
│   └── temp/                ← Rendered page images + extracted sub-images
│
└── README.md
```

---

## Constraints (Hard Rules)

| Rule | Detail |
|------|--------|
| **CPU only** | No CUDA, no GPU, no cloud API |
| **Small models** | DocLayout-YOLO ONNX (~50MB), SmolDocling-256M fallback |
| **Offline** | Works with no internet after `--setup` |
| **Real Word output** | No floating text boxes — real Styles, Tables, Header/Footer |
| **Language split** | Python = AI inference only; Rust = everything else |

---

## Quick Start

### Prerequisites

- Python 3.10+
- Rust 1.75+ (`rustup` from https://rustup.rs)
- 8 GB RAM minimum

### Step 1 — Install Python dependencies

```powershell
cd pdf-to-word-cpu\vision
pip install -r requirements.txt
```

### Step 2 — Download models (one-time, needs internet)

```powershell
python main.py --setup
```

This downloads `doclayout_yolo.onnx` (~50 MB) from HuggingFace Hub.
After this step everything works **fully offline**.

### Step 3 — Convert a PDF

```powershell
# Run Python vision pipeline (PDF → JSON)
python vision\main.py --pdf shared\input\resume.pdf --out shared\output

# Run Rust rebuilder (JSON → .docx)
cd rebuilder
cargo run --release -- ..\shared\input\resume.pdf ..\shared\output\resume_output.docx
```

### One-liner test (no model needed — mock mode)

```powershell
cd vision
python test_phase1.py --pdf ..\shared\input\sample.pdf --mock
```

---

## CLI Reference

### Python Vision (`vision/main.py`)

```
python main.py --pdf <input.pdf> --out <output_dir> [options]

Options:
  --pdf PATH      Input PDF file
  --out DIR       Output directory for JSON (default: ../shared/output)
  --pages RANGE   Page range: "1-5" or "1,3,5" (default: all)
  --dpi N         Render DPI (default: 200)
  --setup         Download models and exit
  --debug         Verbose logging
```

### Rust Rebuilder (`rebuilder/`)

```
cargo run -- <INPUT_PDF> <OUTPUT_DOCX> [options]
cargo run -- --json <layout.json> <OUTPUT_DOCX> [options]

Options:
  --pages RANGE   Page range: "1-5" or "1,3,5"
  --json FILE     Use pre-built JSON directly
  --json-dir DIR  Directory to search for JSON (default: ../shared/output)
  -v, --verbose   Debug logging
```

---

## JSON Contract

Python writes → Rust reads. Format defined in `shared/sample.json`.

```json
{
  "source": "resume.pdf",
  "pages": [{
    "page": 1,
    "width": 2480,
    "height": 3508,
    "blocks": [
      { "type": "title",     "bbox": [200,150,2280,250], "text": "...", "font_size": 24, "bold": true,  "align": "center" },
      { "type": "heading",   "bbox": [200,400,800,470],  "text": "...", "font_size": 16, "bold": true,  "align": "left"   },
      { "type": "paragraph", "bbox": [200,500,2280,700], "text": "...", "font_size": 11, "bold": false, "align": "left"   },
      { "type": "table",     "bbox": [...], "rows": 3, "cols": 3, "cells": [...] },
      { "type": "image",     "bbox": [...], "image_path": "shared/temp/page1_img1.png" },
      { "type": "footer",    "bbox": [...], "text": "Page 1" }
    ]
  }]
}
```

**Supported block types:** `title` · `heading` · `paragraph` · `list` · `caption` · `table` · `image` · `figure` · `header` · `footer`

---

## Models

| Model | Size | Purpose | Provider |
|-------|------|---------|---------|
| DocLayout-YOLO (ONNX) | ~50 MB | Primary layout detection | CPUExecutionProvider |
| SmolDocling-256M (ONNX Q4) | ~128 MB | Fallback for low-confidence pages | CPUExecutionProvider |

> **SmolDocling** is only called when YOLO confidence < 0.70 on any block.
> Phase 1 ships a stub; full implementation is Phase 2.

---

## Build Phases

| Phase | Status | Description |
|-------|--------|-------------|
| **1** | ✅ Current | PDF→Image, YOLO layout detection, JSON output, Rust skeleton |
| **2** | 🔜 Next | Text extraction refinement + SmolDocling fallback |
| **3** | 🔜 | Rust rebuilder MVP: title, heading, paragraph, image |
| **4** | 🔜 | Tables with merged cells |
| **5** | 🔜 | Header/Footer sections, two-column fix, alignment polish |
| **6** | 🔜 | CLI polish, README, 10-PDF test suite |

---

## Acceptance Criteria

| Test | Target |
|------|--------|
| 1-page resume | < 8 seconds (CPU) |
| 10-page PDF | < 60 seconds (CPU) |
| Editable paragraphs | ✅ Click and type works |
| Real Word tables | ✅ Insert Row works |
| No floating text boxes | ✅ Zero text boxes in output |
| No API key | ✅ Fully offline after setup |

---

## Troubleshooting

**`Model not found` error:**
```powershell
python main.py --setup
```

**`onnxruntime-gpu` warning:**
Make sure only `onnxruntime` (not `onnxruntime-gpu`) is installed:
```powershell
pip uninstall onnxruntime-gpu -y
pip install onnxruntime
```

**Rust compile error on `docx-rs`:**
```powershell
cargo clean
cargo build
```

**Low block detection accuracy:**
Try increasing DPI: `--dpi 300` (uses more RAM but improves YOLO accuracy on small text).
