import fitz  # PyMuPDF
import re
from pathlib import Path

def clean_text(text: str) -> str:
    """
    Cleans raw PDF page text by removing:
    - Page numbers
    - Repetitive headers/footers
    - OCR / icon artifacts
    - Non-semantic noise
    """
    lines = text.split('\n')
    cleaned_lines = []

    # Standalone page numbers (e.g., "377")
    page_num_pattern = re.compile(r'^\d+$')

    # Common Avid boilerplate
    boilerplate_patterns = [
        re.compile(r'Avid Media\s?Composer', re.I),
        re.compile(r'Copyright © \d+ Avid Technology', re.I),
        re.compile(r'All rights reserved', re.I)
    ]

    for line in lines:
        line = line.strip()
        # 1. Skip page numbers
        if page_num_pattern.match(line): continue
        # 2. Skip headers / footers
        if any(pat.search(line) for pat in boilerplate_patterns): continue
        # 3. Skip tiny OCR junk
        if len(line) < 2: continue

        cleaned_lines.append(line)

    combined_text = " ".join(cleaned_lines)
    combined_text = re.sub(r'\s+', ' ', combined_text)
    # Remove visual garbage but keep semantic punctuation
    combined_text = re.sub(r'[^\w\s\.\,\!\?\-\(\)]', '', combined_text)

    return combined_text.strip()

def extract_and_clean_pdf(pdf_path: str, output_txt: str):
    """
    Extracts text from PDF, cleans it page-wise,
    and stores with [PAGE X] markers for traceability.
    """
    doc = fitz.open(pdf_path)
    full_text = []

    for page_num in range(len(doc)):
        page = doc.load_page(page_num)
        raw_text = page.get_text("text")
        cleaned = clean_text(raw_text)

        if cleaned:
            full_text.append(f"[PAGE {page_num + 1}] {cleaned}")

    Path(output_txt).parent.mkdir(parents=True, exist_ok=True)

    with open(output_txt, "w", encoding="utf-8") as f:
        f.write("\n\n".join(full_text))

    doc.close()
    print(f"   ✅ Cleaned {len(full_text)} pages from {Path(pdf_path).name}")