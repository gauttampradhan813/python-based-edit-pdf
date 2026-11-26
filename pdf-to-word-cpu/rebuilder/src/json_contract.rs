//! json_contract.rs — Serde types matching the Python JSON output contract.
//!
//! All fields match the JSON contract defined in shared/sample.json.
//! Rust reads these; Python writes them. Do NOT change field names without
//! updating main.py as well.

use serde::{Deserialize, Serialize};

// ---------------------------------------------------------------------------
// Top-level document structure (combined JSON output from Python)
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize, Serialize)]
pub struct Document {
    pub source: Option<String>,
    pub pages: Vec<PageLayout>,
}

// ---------------------------------------------------------------------------
// Per-page layout
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize, Serialize)]
pub struct PageLayout {
    pub page: u32,
    /// Page width in pixels (at render DPI)
    pub width: u32,
    /// Page height in pixels (at render DPI)
    pub height: u32,
    /// Page width in PDF points (1 pt = 1/72 inch)
    pub width_pts: Option<f64>,
    /// Page height in PDF points
    pub height_pts: Option<f64>,
    pub blocks: Vec<Block>,
}

// ---------------------------------------------------------------------------
// Block — one detected layout element
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize, Serialize)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum Block {
    Title(TextBlock),
    Heading(TextBlock),
    Paragraph(TextBlock),
    List(TextBlock),
    Caption(TextBlock),
    Header(TextBlock),
    Footer(TextBlock),
    Table(TableBlock),
    Image(ImageBlock),
    Figure(ImageBlock),
}

impl Block {
    /// Return the bounding box [x1, y1, x2, y2] in pixel coords.
    pub fn bbox(&self) -> &[u32; 4] {
        match self {
            Block::Title(b) | Block::Heading(b) | Block::Paragraph(b)
            | Block::List(b) | Block::Caption(b) | Block::Header(b)
            | Block::Footer(b) => &b.bbox,
            Block::Table(b)   => &b.bbox,
            Block::Image(b) | Block::Figure(b) => &b.bbox,
        }
    }
}

// ---------------------------------------------------------------------------
// TextBlock — covers title, heading, paragraph, list, header, footer, caption
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize, Serialize, Clone)]
pub struct TextBlock {
    /// Bounding box [x1, y1, x2, y2] in pixel coordinates
    pub bbox: [u32; 4],
    /// Extracted text content (from PyMuPDF, NOT vision model OCR)
    pub text: String,
    /// Dominant font size in points
    #[serde(default = "default_font_size")]
    pub font_size: f64,
    #[serde(default)]
    pub bold: bool,
    #[serde(default)]
    pub italic: bool,
    /// "left" | "center" | "right" | "justify"
    #[serde(default = "default_align")]
    pub align: String,
    /// YOLO detection confidence [0,1]
    #[serde(default)]
    pub conf: f64,
}

fn default_font_size() -> f64 { 11.0 }
fn default_align() -> String { "left".to_string() }

// ---------------------------------------------------------------------------
// TableBlock
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize, Serialize)]
pub struct TableBlock {
    pub bbox: [u32; 4],
    #[serde(default)]
    pub rows: u32,
    #[serde(default)]
    pub cols: u32,
    #[serde(default)]
    pub cells: Vec<TableCell>,
    /// Raw text dump from PDF (Phase 1 fallback when cells are empty)
    pub raw_text: Option<String>,
    #[serde(default)]
    pub conf: f64,
}

#[derive(Debug, Deserialize, Serialize, Clone)]
pub struct TableCell {
    pub row: u32,
    pub col: u32,
    pub text: String,
    #[serde(default = "default_one")]
    pub colspan: u32,
    #[serde(default = "default_one")]
    pub rowspan: u32,
    #[serde(default)]
    pub is_header: bool,
}

fn default_one() -> u32 { 1 }

// ---------------------------------------------------------------------------
// ImageBlock
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize, Serialize)]
pub struct ImageBlock {
    pub bbox: [u32; 4],
    /// Path to extracted image file (relative or absolute)
    pub image_path: Option<String>,
    #[serde(default)]
    pub conf: f64,
}
