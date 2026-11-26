//! main.rs — PDF-to-Word CPU Rebuilder (Rust entry point)
//!
//! This binary reads the JSON layout file produced by the Python vision pipeline
//! and builds a real, editable Word (.docx) file.
//!
//! CLI:
//!   cargo run -- input.pdf output.docx
//!   cargo run -- input.pdf output.docx --pages 1-5
//!   cargo run -- --json layout.json output.docx        (use pre-built JSON)
//!
//! Note: In Phase 1, the Rust binary expects the JSON to already exist.
//! Integration with the Python pipeline (auto-invoke Python first) is Phase 6.

mod json_contract;
mod docx_builder;

use std::path::PathBuf;
use std::fs;
use std::process;

use anyhow::{Context, Result, bail};
use clap::Parser;
use log::{info, error, warn};

use json_contract::Document;
use docx_builder::DocxBuilder;

// ---------------------------------------------------------------------------
// CLI definition
// ---------------------------------------------------------------------------

#[derive(Parser, Debug)]
#[command(
    name    = "pdf-to-word-rebuilder",
    version = "0.1.0",
    about   = "PDF-to-Word CPU Rebuilder — Rust docx builder",
    long_about = r#"
PDF-to-Word CPU Rebuilder (Phase 1)
====================================
Reads a JSON layout file produced by the Python vision pipeline and builds
a real, editable Word (.docx) file. No GPU. No cloud API. Pure CPU.

TYPICAL WORKFLOW:
  1. python vision/main.py --pdf input.pdf --out shared/output
  2. cargo run -- input.pdf output.docx           (auto-finds JSON in shared/output/)

DIRECT JSON MODE (for testing):
  cargo run -- --json shared/output/doc_layout.json output.docx
"#,
)]
struct Cli {
    /// Input PDF file (or output .docx path if --json is used with 1 positional arg)
    #[arg(value_name = "INPUT_PDF")]
    input_pdf: Option<PathBuf>,

    /// Output Word file path
    #[arg(value_name = "OUTPUT_DOCX")]
    output_docx: Option<PathBuf>,

    /// Directly specify the JSON layout file (skip PDF argument lookup).
    #[arg(long, value_name = "JSON_FILE")]
    json: Option<PathBuf>,

    /// Page range to include, e.g. "1-5" or "1,3,5" (default: all pages in JSON)
    #[arg(long, value_name = "RANGE")]
    pages: Option<String>,

    /// JSON search directory (default: ../shared/output relative to current dir)
    #[arg(long, value_name = "DIR", default_value = "../shared/output")]
    json_dir: PathBuf,

    /// Enable verbose logging
    #[arg(short, long)]
    verbose: bool,
}

// ---------------------------------------------------------------------------
// Page range parsing
// ---------------------------------------------------------------------------

fn parse_page_range(spec: &str, total: usize) -> Vec<usize> {
    let mut pages = Vec::new();
    for part in spec.split(',') {
        let part = part.trim();
        if let Some((start, end)) = part.split_once('-') {
            if let (Ok(s), Ok(e)) = (start.trim().parse::<usize>(), end.trim().parse::<usize>()) {
                for p in s..=e.min(total) {
                    if p >= 1 { pages.push(p - 1); }
                }
            }
        } else if let Ok(p) = part.parse::<usize>() {
            if p >= 1 && p <= total { pages.push(p - 1); }
        }
    }
    pages.sort();
    pages.dedup();
    pages
}

// ---------------------------------------------------------------------------
// JSON file locator
// ---------------------------------------------------------------------------

fn find_json(cli: &Cli) -> Result<PathBuf> {
    // 1. Explicit --json flag
    if let Some(ref p) = cli.json {
        if p.exists() {
            return Ok(p.clone());
        }
        bail!("JSON file not found: {}", p.display());
    }

    // 2. Derive from input PDF stem in json_dir
    if let Some(ref pdf_path) = cli.input_pdf {
        let stem = pdf_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("document");

        let candidate = cli.json_dir.join(format!("{}_layout.json", stem));
        if candidate.exists() {
            info!("Found JSON: {}", candidate.display());
            return Ok(candidate);
        }

        // Try any *_layout.json in json_dir as fallback
        if cli.json_dir.exists() {
            for entry in fs::read_dir(&cli.json_dir)? {
                let entry = entry?;
                let fname = entry.file_name();
                let name = fname.to_string_lossy();
                if name.ends_with("_layout.json") {
                    warn!("Using fallback JSON: {}", entry.path().display());
                    return Ok(entry.path());
                }
            }
        }

        bail!(
            "No JSON found for '{}' in '{}'. Run Python vision first:\n  python vision/main.py --pdf {} --out {}",
            pdf_path.display(),
            cli.json_dir.display(),
            pdf_path.display(),
            cli.json_dir.display(),
        );
    }

    bail!("Provide INPUT_PDF or --json. Run with --help for usage.");
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------

fn main() {
    let cli = Cli::parse();

    // Setup logging
    let log_level = if cli.verbose { "debug" } else { "info" };
    env_logger::Builder::new()
        .parse_filters(log_level)
        .format_timestamp_secs()
        .init();

    if let Err(e) = run(cli) {
        error!("Error: {:#}", e);
        process::exit(1);
    }
}

fn run(cli: Cli) -> Result<()> {
    let t0 = std::time::Instant::now();

    // Resolve output_docx:
    // - Normal mode: input_pdf + output_docx
    // - --json mode with 1 positional arg: input_pdf holds output_docx
    let output_docx = match (&cli.json, &cli.input_pdf, &cli.output_docx) {
        (_, _, Some(out)) => out.clone(),
        (Some(_), Some(out), None) => out.clone(),
        _ => bail!("Provide INPUT_PDF and OUTPUT_DOCX (or --json JSON_FILE OUTPUT_DOCX)."),
    };

    // Locate JSON
    let json_path = find_json(&cli)?;
    info!("Reading JSON: {}", json_path.display());

    // Parse JSON
    let json_content = fs::read_to_string(&json_path)
        .with_context(|| format!("Reading JSON: {}", json_path.display()))?;

    let mut doc: Document = serde_json::from_str(&json_content)
        .with_context(|| format!("Parsing JSON: {}", json_path.display()))?;

    info!("Loaded {} pages from JSON", doc.pages.len());

    // Apply page range filter (clean, single-pass)
    if let Some(ref range_spec) = cli.pages {
        let total = doc.pages.len();
        let indices = parse_page_range(range_spec, total);
        info!(
            "Page filter '{}': keeping pages {:?}",
            range_spec,
            indices.iter().map(|i| i + 1).collect::<Vec<_>>()
        );
        doc.pages = doc.pages
            .into_iter()
            .enumerate()
            .filter(|(i, _)| indices.contains(i))
            .map(|(_, page)| page)
            .collect();
        info!("After filter: {} pages to process", doc.pages.len());
    }

    // Build docx
    let output_path = output_docx.to_string_lossy().to_string();
    let builder = DocxBuilder::new(&output_path);
    builder.build(&doc)?;

    let elapsed = t0.elapsed();
    info!(
        "Done! Output: {} | Pages: {} | Time: {:.1}s",
        output_path,
        doc.pages.len(),
        elapsed.as_secs_f64()
    );

    // Print acceptance check hints
    println!();
    println!("✅ Output: {}", output_path);
    println!("✅ Pages processed: {}", doc.pages.len());
    println!("✅ Time: {:.1}s", elapsed.as_secs_f64());
    println!();
    println!("📋 Acceptance checks:");
    println!("   - Open in Word/LibreOffice and verify styles (Title, Heading, Normal)");
    println!("   - Check no floating text boxes exist");
    println!("   - Verify tables have real rows/cols (Insert Row works)");
    println!("   - Confirm header/footer are in real Word sections");

    Ok(())
}
