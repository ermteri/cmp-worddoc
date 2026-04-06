import argparse
import sys
from pathlib import Path
from docx import Document
from difflib import SequenceMatcher
import re

def clean_text(text: str) -> str:
    """Normalize whitespace for better comparison."""
    return re.sub(r'\s+', ' ', text).strip()

def extract_full_text(docx_path: str) -> str:
    """Extract text from paragraphs and tables (including simple tables)."""
    doc = Document(docx_path)
    parts = []

    # Paragraphs
    for paragraph in doc.paragraphs:
        if paragraph.text.strip():
            parts.append(paragraph.text)

    # Tables
    for table in doc.tables:
        for row in table.rows:
            row_cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if row_cells:
                parts.append(" | ".join(row_cells))

    return clean_text("\n".join(parts))

def main():
    parser = argparse.ArgumentParser(
        description="Compare two Word documents and show the percentage of changes."
    )
    parser.add_argument("original", help="Path to the original Word document (.docx)")
    parser.add_argument("revised",  help="Path to the revised Word document (.docx)")

    args = parser.parse_args()

    orig_path = Path(args.original)
    rev_path  = Path(args.revised)

    # Check files exist
    if not orig_path.exists():
        print(f"❌ Error: Original file not found: {orig_path}")
        sys.exit(1)
    if not rev_path.exists():
        print(f"❌ Error: Revised file not found: {rev_path}")
        sys.exit(1)

    print("📄 Extracting text from documents...")

    original_text = extract_full_text(str(orig_path))
    revised_text  = extract_full_text(str(rev_path))

    if not original_text:
        print("⚠️  Original document appears to be empty!")
        sys.exit(1)

    # Calculate similarity
    matcher = SequenceMatcher(None, original_text, revised_text)
    similarity = matcher.ratio()
    change_percent = (1 - similarity) * 100

    # Word counts
    orig_words = len(original_text.split())
    rev_words  = len(revised_text.split())

    # Output
    print("\n" + "="*60)
    print("📊 WORD DOCUMENT COMPARISON RESULT")
    print("="*60)
    print(f"Original : {orig_path.name}")
    print(f"Revised  : {rev_path.name}")
    print("-" * 60)
    print(f"🔄 Changes made     : {change_percent:.2f}%")
    print(f"✅ Similarity        : {similarity * 100:.2f}%")
    print(f"📝 Original words    : {orig_words:,}")
    print(f"📝 Revised words     : {rev_words:,}")
    print(f"📏 Word count change : {rev_words - orig_words:+,}")
    print("="*60)

if __name__ == "__main__":
    main()