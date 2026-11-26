//! docx_builder.rs — Builds a real Word (.docx) file from layout JSON.
//!
//! PHASE 1: Supports title, heading, paragraph, list, image.
//! PHASE 4: Tables with merged cells.
//! PHASE 5: Header/Footer, two-column, alignment, spacing.
//!
//! CONSTRAINTS:
//!   - NO floating text boxes allowed in output
//!   - Use real Word styles: Title, Heading1, Heading2, Normal, ListBullet
//!   - Real Word table with borders and header row shading
//!   - Real Word Header/Footer sections (not paragraphs)
//!   - Page break between PDF pages

use std::fs;
use std::path::Path;

use anyhow::{Context, Result};
use docx_rs::*;
use log::{info, warn, debug};

use crate::json_contract::{Block, Document, TableBlock, TextBlock, ImageBlock};

// ---------------------------------------------------------------------------
// Font size helpers
// ---------------------------------------------------------------------------

/// Convert point size (float) to half-points (docx-rs uses half-points for font size)
fn pts_to_half_pts(pts: f64) -> usize {
    (pts * 2.0).round() as usize
}

/// Map block type + font_size to a Word heading level (1 or 2)
fn heading_level(font_size: f64) -> usize {
    if font_size >= 18.0 { 1 } else { 2 }
}

// ---------------------------------------------------------------------------
// Alignment helper
// ---------------------------------------------------------------------------

fn parse_align(align: &str) -> AlignmentType {
    match align.to_lowercase().as_str() {
        "center"  => AlignmentType::Center,
        "right"   => AlignmentType::Right,
        "justify" => AlignmentType::Both,
        _         => AlignmentType::Left,
    }
}

// ---------------------------------------------------------------------------
// Run (text span) builder
// ---------------------------------------------------------------------------

fn make_run(text: &str, bold: bool, italic: bool, font_size: f64) -> Run {
    let half_pts = pts_to_half_pts(font_size);
    let mut run = Run::new().add_text(text);
    if bold   { run = run.bold(); }
    if italic { run = run.italic(); }
    run = run.size(half_pts);
    run
}

// ---------------------------------------------------------------------------
// Paragraph builders
// ---------------------------------------------------------------------------

fn build_title_paragraph(block: &TextBlock) -> Paragraph {
    let run = make_run(&block.text, true, false, block.font_size.max(24.0));
    Paragraph::new()
        .add_run(run)
        .style("Title")
        .align(AlignmentType::Center)
        .page_break_before(false)
}

fn build_heading_paragraph(block: &TextBlock) -> Paragraph {
    let level = heading_level(block.font_size);
    let style  = format!("Heading{}", level);
    let run    = make_run(&block.text, true, block.italic, block.font_size);
    Paragraph::new()
        .add_run(run)
        .style(&style)
        .align(parse_align(&block.align))
}

fn build_normal_paragraph(block: &TextBlock) -> Paragraph {
    let run = make_run(&block.text, block.bold, block.italic, block.font_size);
    Paragraph::new()
        .add_run(run)
        .style("Normal")
        .align(parse_align(&block.align))
}

/// Build a real Word bullet list (not dash-prefixed text).
/// Each newline in block.text becomes a separate bullet item.
fn build_list_paragraphs(block: &TextBlock) -> Vec<Paragraph> {
    block.text
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|line| {
            let clean = line.trim_start_matches(|c| c == '-' || c == '•' || c == '*' || c == ' ');
            let run = make_run(clean, block.bold, block.italic, block.font_size);
            Paragraph::new()
                .add_run(run)
                .style("ListBullet")
        })
        .collect()
}

/// Build a caption paragraph (smaller, italic)
fn build_caption_paragraph(block: &TextBlock) -> Paragraph {
    let size = block.font_size.min(10.0);
    let run = make_run(&block.text, false, true, size);
    Paragraph::new()
        .add_run(run)
        .style("Normal")
        .align(AlignmentType::Center)
}

// ---------------------------------------------------------------------------
// Image paragraph builder
// ---------------------------------------------------------------------------

fn build_image_paragraph(block: &ImageBlock, page_width_px: u32) -> Option<Paragraph> {
    let img_path = block.image_path.as_deref()?;
    
    let img_data = match fs::read(img_path) {
        Ok(data) => data,
        Err(e) => {
            warn!("Cannot read image {}: {}", img_path, e);
            return None;
        }
    };
    
    // Compute display size from bbox, capped at ~15cm wide (typical Word page content width)
    let [x1, y1, x2, y2] = block.bbox;
    let bbox_w = (x2.saturating_sub(x1)) as f64;
    let bbox_h = (y2.saturating_sub(y1)) as f64;
    
    // Convert pixel bbox to EMU (English Metric Units, 914400 EMU = 1 inch, 200 DPI render)
    // 1 pixel @ 200DPI = 914400/200 = 4572 EMU
    let emu_per_px = 914400.0 / 200.0;
    let img_w_emu = (bbox_w * emu_per_px) as u32;
    let img_h_emu = (bbox_h * emu_per_px) as u32;
    
    // Cap width at ~16cm (6.3in = 5760000 EMU) — standard Word content width
    let max_w_emu = 5_760_000u32;
    let (final_w, final_h) = if img_w_emu > max_w_emu {
        let scale = max_w_emu as f64 / img_w_emu as f64;
        (max_w_emu, (img_h_emu as f64 * scale) as u32)
    } else {
        (img_w_emu, img_h_emu)
    };
    
    // Determine MIME type from extension
    let ext = Path::new(img_path)
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("png")
        .to_lowercase();
    
    let pic = Pic::new(&img_data)
        .size(final_w, final_h);
    
    let run = Run::new().add_image(pic);
    Some(
        Paragraph::new()
            .add_run(run)
            .align(AlignmentType::Center)
    )
}

// ---------------------------------------------------------------------------
// Table builder
// ---------------------------------------------------------------------------

/// Build a real Word Table with borders, header row shading, and merged cells.
fn build_table(block: &TableBlock) -> Option<Table> {
    // Fallback: if no structured cells, skip table (Phase 4 will handle)
    if block.cells.is_empty() {
        warn!("Table at {:?} has no cells — skipping (Phase 4 will handle)", block.bbox);
        return None;
    }
    
    let num_rows = block.rows as usize;
    let num_cols = block.cols as usize;
    
    if num_rows == 0 || num_cols == 0 {
        return None;
    }
    
    // Build cell lookup
    let mut cell_map: std::collections::HashMap<(u32, u32), &crate::json_contract::TableCell> =
        std::collections::HashMap::new();
    for cell in &block.cells {
        cell_map.insert((cell.row, cell.col), cell);
    }
    
    let mut table_rows: Vec<TableRow> = Vec::new();
    
    for r in 0..num_rows {
        let mut table_cells: Vec<TableCell> = Vec::new();
        
        for c in 0..num_cols {
            let cell_data = cell_map.get(&(r as u32, c as u32));
            let (text, is_header, colspan, rowspan) = match cell_data {
                Some(cd) => (cd.text.clone(), cd.is_header, cd.colspan, cd.rowspan),
                None     => (String::new(), false, 1, 1),
            };
            
            // Bold header cells
            let run = if is_header {
                Run::new().add_text(&text).bold()
            } else {
                Run::new().add_text(&text)
            };
            let para = Paragraph::new().add_run(run);
            
            let mut tc = TableCell::new().add_paragraph(para);
            
            // Header row: light gray shading (#D9D9D9)
            if is_header {
                tc = tc.shading(Shading::new().shd_type(ShdType::Clear).fill("D9D9D9"));
            }
            
            // Merged cells
            if colspan > 1 {
                tc = tc.grid_span(colspan as usize);
            }
            if rowspan > 1 {
                // Start vertical merge
                tc = tc.vertical_merge(VMergeType::Restart);
            }
            
            table_cells.push(tc);
        }
        
        table_rows.push(TableRow::new(table_cells));
    }
    
    Some(
        Table::new(table_rows)
            .set_grid(vec![100 / num_cols; num_cols])  // equal column widths (percentage)
    )
}

// ---------------------------------------------------------------------------
// Page break
// ---------------------------------------------------------------------------

fn page_break_paragraph() -> Paragraph {
    Paragraph::new().add_run(Run::new().add_break(BreakType::Page))
}

// ---------------------------------------------------------------------------
// Main builder: Document → Docx
// ---------------------------------------------------------------------------

pub struct DocxBuilder {
    pub output_path: String,
}

impl DocxBuilder {
    pub fn new(output_path: &str) -> Self {
        Self { output_path: output_path.to_string() }
    }

    /// Process the full Document (all pages) and write the .docx file.
    pub fn build(&self, doc: &Document) -> Result<()> {
        info!("Building docx: {} ({} pages)", self.output_path, doc.pages.len());

        let mut docx = Docx::new();

        // ---------------------------------------------------------------------------
        // Set document-level styles (these match Word's built-in style names)
        // docx-rs picks up built-in styles automatically; we just reference them by name.
        // ---------------------------------------------------------------------------

        let mut is_first_page = true;

        for page in &doc.pages {
            if !is_first_page {
                // Page break before each new PDF page
                docx = docx.add_paragraph(page_break_paragraph());
            }
            is_first_page = false;

            info!("  Building page {}: {} blocks", page.page, page.blocks.len());

            let (header_blocks, footer_blocks, body_blocks) = split_header_footer(&page.blocks);

            // ----------------------------------------------------------------
            // Handle Header (real Word header section)
            // ----------------------------------------------------------------
            if !header_blocks.is_empty() {
                let header_text = header_blocks
                    .iter()
                    .filter_map(|b| get_text(b))
                    .collect::<Vec<_>>()
                    .join(" ");
                let header_run = Run::new().add_text(&header_text).size(18);
                let header_para = Paragraph::new().add_run(header_run).align(AlignmentType::Right);
                docx = docx.header(Header::new().add_paragraph(header_para));
            }

            // ----------------------------------------------------------------
            // Handle Footer (real Word footer section)
            // ----------------------------------------------------------------
            if !footer_blocks.is_empty() {
                let footer_text = footer_blocks
                    .iter()
                    .filter_map(|b| get_text(b))
                    .collect::<Vec<_>>()
                    .join(" ");
                let footer_run = Run::new().add_text(&footer_text).size(18);
                let footer_para = Paragraph::new().add_run(footer_run).align(AlignmentType::Center);
                docx = docx.footer(Footer::new().add_paragraph(footer_para));
            }

            // ----------------------------------------------------------------
            // Body blocks
            // ----------------------------------------------------------------
            for block in &body_blocks {
                match block {
                    Block::Title(b) => {
                        debug!("  Title: {:?}", &b.text[..b.text.len().min(50)]);
                        docx = docx.add_paragraph(build_title_paragraph(b));
                    }

                    Block::Heading(b) => {
                        debug!("  Heading: {:?}", &b.text[..b.text.len().min(50)]);
                        docx = docx.add_paragraph(build_heading_paragraph(b));
                    }

                    Block::Paragraph(b) => {
                        debug!("  Paragraph: {:?}", &b.text[..b.text.len().min(50)]);
                        docx = docx.add_paragraph(build_normal_paragraph(b));
                    }

                    Block::List(b) => {
                        debug!("  List: {} items", b.text.lines().count());
                        for para in build_list_paragraphs(b) {
                            docx = docx.add_paragraph(para);
                        }
                    }

                    Block::Caption(b) => {
                        docx = docx.add_paragraph(build_caption_paragraph(b));
                    }

                    Block::Table(b) => {
                        debug!("  Table: {}×{}", b.rows, b.cols);
                        if let Some(table) = build_table(b) {
                            docx = docx.add_table(table);
                        } else if let Some(raw) = &b.raw_text {
                            // Phase 1 fallback: insert raw text as paragraph
                            warn!("  Table fallback: inserting raw text");
                            let run = Run::new().add_text(raw.as_str());
                            docx = docx.add_paragraph(
                                Paragraph::new().add_run(run).style("Normal")
                            );
                        }
                    }

                    Block::Image(b) | Block::Figure(b) => {
                        debug!("  Image: {:?}", b.image_path);
                        if let Some(para) = build_image_paragraph(b, page.width) {
                            docx = docx.add_paragraph(para);
                        }
                    }

                    // Header/Footer already handled above
                    Block::Header(_) | Block::Footer(_) => {}
                }
            }
        }

        // Write to file
        let path = Path::new(&self.output_path);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).context("Creating output directory")?;
        }

        let file = fs::File::create(path)
            .with_context(|| format!("Creating output file: {}", self.output_path))?;

        docx.build()
            .pack(file)
            .context("Writing .docx file")?;

        info!("Wrote: {}", self.output_path);
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Split blocks into (header_blocks, footer_blocks, body_blocks).
fn split_header_footer(blocks: &[Block]) -> (Vec<&Block>, Vec<&Block>, Vec<&Block>) {
    let mut headers = Vec::new();
    let mut footers = Vec::new();
    let mut body    = Vec::new();

    for block in blocks {
        match block {
            Block::Header(_) => headers.push(block),
            Block::Footer(_) => footers.push(block),
            _                => body.push(block),
        }
    }
    (headers, footers, body)
}

fn get_text(block: &Block) -> Option<String> {
    match block {
        Block::Header(b) | Block::Footer(b) | Block::Title(b)
        | Block::Heading(b) | Block::Paragraph(b)
        | Block::List(b) | Block::Caption(b) => Some(b.text.clone()),
        _ => None,
    }
}
