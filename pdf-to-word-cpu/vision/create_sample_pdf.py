"""
create_sample_pdf.py — Creates a sample test PDF for Phase 1 testing.
Generates a resume-style PDF with title, headings, paragraphs, bullets, and a table.
Uses pymupdf Story API for proper searchable text blocks.
"""
import sys
sys.path.insert(0, "C:\\Users\\vaibh\\AppData\\Roaming\\Python\\Python311\\site-packages")

import pymupdf
from pathlib import Path

out_path = Path(__file__).parent.parent / "shared" / "input" / "sample_resume.pdf"
out_path.parent.mkdir(parents=True, exist_ok=True)

doc = pymupdf.open()
page = doc.new_page(width=595, height=842)  # A4

# Helper: insert a line of text at (x, y) and return new y
def addtext(page, x, y, text, fontsize=11, fontname="helv", color=(0,0,0)):
    page.insert_text((x, y), text, fontsize=fontsize, fontname=fontname, color=color)
    return y + fontsize * 1.4  # advance by line height

y = 60
# Title (large, bold)
y = addtext(page, 47, y, "John Doe", fontsize=24, fontname="hebo") + 4
# Subtitle / contact
y = addtext(page, 47, y, "john.doe@email.com  |  +1 555-123-4567  |  San Francisco, CA", fontsize=10) + 8

# Heading 1
y = addtext(page, 47, y, "Professional Experience", fontsize=16, fontname="hebo") + 2
page.draw_line((47, y), (548, y), color=(0, 0, 0), width=0.5); y += 6

# Job entry
y = addtext(page, 47, y, "Senior Software Engineer — Acme Corp  (2020-Present)", fontsize=11, fontname="hebo") + 2
bullets = [
    "Led migration of monolithic backend to microservices, reducing latency by 40%",
    "Mentored 4 junior engineers and conducted weekly code reviews",
    "Designed CI/CD pipeline using GitHub Actions and Docker",
]
for b in bullets:
    y = addtext(page, 60, y, f"* {b}", fontsize=10) + 2
y += 6

# Heading 2
y = addtext(page, 47, y, "Education", fontsize=16, fontname="hebo") + 2
page.draw_line((47, y), (548, y), color=(0, 0, 0), width=0.5); y += 6
y = addtext(page, 47, y, "B.S. Computer Science  -  Stanford University, 2018", fontsize=11) + 2
y = addtext(page, 47, y, "GPA: 3.9 / 4.0  |  Deans List", fontsize=10) + 8

# Heading 3
y = addtext(page, 47, y, "Skills", fontsize=16, fontname="hebo") + 2
page.draw_line((47, y), (548, y), color=(0, 0, 0), width=0.5); y += 6

# Table (draw grid + text)
col_x = [47, 197, 347, 548]
row_h = 20
table_y = y
headers = ["Category", "Technologies", "Level"]
rows_data = [
    ["Languages",      "Rust, Python, Go, TypeScript", "Expert"],
    ["Infrastructure", "Docker, Kubernetes, AWS",       "Advanced"],
]
all_rows = [headers] + rows_data
for ri, row in enumerate(all_rows):
    ry = table_y + ri * row_h
    for ci, cell in enumerate(row):
        fn = "hebo" if ri == 0 else "helv"
        page.insert_text((col_x[ci] + 3, ry + 14), cell, fontsize=10, fontname=fn)
# Draw table grid
for ri in range(len(all_rows) + 1):
    yy = table_y + ri * row_h
    page.draw_line((col_x[0], yy), (col_x[-1], yy), color=(0,0,0), width=0.5)
for cx in col_x:
    page.draw_line((cx, table_y), (cx, table_y + len(all_rows)*row_h), color=(0,0,0), width=0.5)
y = table_y + len(all_rows) * row_h + 10

# Footer
addtext(page, 47, 820, "Page 1 of 1", fontsize=9)

doc.save(str(out_path))
doc.close()
print(f"Created sample PDF: {out_path}")
print(f"File size: {out_path.stat().st_size} bytes")
