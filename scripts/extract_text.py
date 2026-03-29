"""
extract_text.py
---------------
Step 1: Extract and clean text from both Inspira Enterprise PDFs.
Saves combined output to raw_text.txt.

Usage:
    python scripts/extract_text.py
"""

import os
import re
import fitz  # PyMuPDF


# ── Config ────────────────────────────────────────────────────────────────────
PDF_DIR = "pdfs"
OUTPUT_FILE = "raw_text.txt"
# ──────────────────────────────────────────────────────────────────────────────


def clean_text(text: str) -> str:
    """Remove noise from extracted PDF text."""
    # Remove page numbers standing alone on a line  (e.g. "1", "  2  ", "- 3 -")
    text = re.sub(r"^\s*[-–]?\s*\d{1,4}\s*[-–]?\s*$", "", text, flags=re.MULTILINE)

    # Collapse 3+ consecutive newlines into 2
    text = re.sub(r"\n{3,}", "\n\n", text)

    # Remove lines that are only whitespace
    lines = [line.rstrip() for line in text.splitlines()]
    text = "\n".join(lines)

    # Remove common header/footer patterns (short ALL-CAPS lines ≤ 6 words)
    text = re.sub(r"^[A-Z][A-Z\s]{0,50}[A-Z]$", "", text, flags=re.MULTILINE)

    # Collapse multiple spaces into one
    text = re.sub(r"[ \t]{2,}", " ", text)

    return text.strip()


def extract_pdf(pdf_path: str) -> str:
    """Extract all text from a single PDF file using PyMuPDF."""
    doc = fitz.open(pdf_path)
    pages_text = []

    for page_num, page in enumerate(doc, start=1):
        raw = page.get_text("text")
        cleaned = clean_text(raw)
        if cleaned:
            pages_text.append(f"\n\n--- Page {page_num} ---\n\n{cleaned}")

    doc.close()
    return "\n".join(pages_text)


def count_words(text: str) -> int:
    return len(text.split())


def main():
    # Find all PDFs in the pdfs/ folder
    if not os.path.isdir(PDF_DIR):
        print(f"❌  Folder '{PDF_DIR}' not found. Please create it and place your PDFs inside.")
        return

    pdf_files = sorted([
        os.path.join(PDF_DIR, f)
        for f in os.listdir(PDF_DIR)
        if f.lower().endswith(".pdf")
    ])

    if not pdf_files:
        print(f"❌  No PDF files found in '{PDF_DIR}/'.")
        return

    print(f"📄  Found {len(pdf_files)} PDF(s): {[os.path.basename(p) for p in pdf_files]}\n")

    all_text_parts = []

    for pdf_path in pdf_files:
        print(f"   Extracting: {pdf_path} ...", end=" ", flush=True)
        text = extract_pdf(pdf_path)
        word_count = count_words(text)
        all_text_parts.append(
            f"\n\n{'='*60}\n"
            f"SOURCE: {os.path.basename(pdf_path)}\n"
            f"{'='*60}\n\n"
            f"{text}"
        )
        print(f"✅  {word_count:,} words extracted")

    combined = "\n".join(all_text_parts)
    total_words = count_words(combined)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        f.write(combined)

    print(f"\n✅  Done! Combined text saved to '{OUTPUT_FILE}'")
    print(f"📊  Total word count: {total_words:,} words")
    estimated_chunks = (total_words // 2500) + 1
    print(f"⚙️   Estimated chunks for Step 2: ~{estimated_chunks} chunks (at 2,500 words each)\n")


if __name__ == "__main__":
    main()
