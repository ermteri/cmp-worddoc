import argparse
import sys
from pathlib import Path
from docx import Document
from difflib import SequenceMatcher
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer
import re
from collections import Counter
import numpy as np

def clean_text(text: str) -> str:
    return re.sub(r'\s+', ' ', text).strip()

def extract_paragraphs(docx_path: str):
    """Extract clean paragraphs (better than full text or tiny sentences)."""
    doc = Document(docx_path)
    paragraphs = []
    for p in doc.paragraphs:
        txt = p.text.strip()
        if txt and len(txt) > 20:          # ignore very short fragments
            paragraphs.append(clean_text(txt))
    # Add simple table handling
    for table in doc.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if cells:
                paragraphs.append(clean_text(" | ".join(cells)))
    return paragraphs

def main():
    parser = argparse.ArgumentParser(description="Improved Semantic Word Document Comparison")
    parser.add_argument("original", help="Path to original .docx")
    parser.add_argument("revised",  help="Path to revised .docx")
    parser.add_argument("--model", default="all-MiniLM-L6-v2", 
                        choices=["all-MiniLM-L6-v2", "all-mpnet-base-v2"],
                        help="Embedding model (MiniLM is faster)")
    args = parser.parse_args()

    orig_path = Path(args.original)
    rev_path = Path(args.revised)

    if not orig_path.exists() or not rev_path.exists():
        print("❌ One or both files not found.")
        sys.exit(1)

    print(f"📄 Loading model: {args.model} ...")
    model = SentenceTransformer(args.model)

    print("📄 Extracting paragraphs...")
    orig_paras = extract_paragraphs(str(orig_path))
    rev_paras  = extract_paragraphs(str(rev_path))

    orig_words = sum(len(p.split()) for p in orig_paras)
    rev_words  = sum(len(p.split()) for p in rev_paras)

    if not orig_paras:
        print("⚠️ Original document has no usable paragraphs!")
        sys.exit(1)

    # === Traditional metrics (kept for reference) ===
    orig_full = " ".join(orig_paras)
    rev_full  = " ".join(rev_paras)

    seq_matcher = SequenceMatcher(None, orig_full, rev_full)
    seq_sim = seq_matcher.ratio()

    vectorizer = TfidfVectorizer(stop_words='english', ngram_range=(1,2))
    tfidf_matrix = vectorizer.fit_transform([orig_full, rev_full])
    tfidf_sim = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]

    # === Improved Semantic Matching ===
    print("🧠 Computing paragraph embeddings...")
    orig_embs = model.encode(orig_paras, convert_to_tensor=True, show_progress_bar=True)
    rev_embs  = model.encode(rev_paras,  convert_to_tensor=True, show_progress_bar=True)

    # Compute similarity matrix
    sim_matrix = cosine_similarity(orig_embs.cpu().numpy(), rev_embs.cpu().numpy())

    # For each revised paragraph, find best match in original
    rev_to_orig_max = sim_matrix.max(axis=0)
    avg_semantic_sim = float(rev_to_orig_max.mean())

    # Paragraph coverage (how many revised paragraphs have a strong match > 0.75)
    strong_matches = (rev_to_orig_max > 0.75).sum()
    coverage = strong_matches / len(rev_paras) if rev_paras else 0

    print("\n" + "="*85)
    print("📊 IMPROVED SEMANTIC WORD DOCUMENT COMPARISON")
    print("="*85)
    print(f"Original : {orig_path.name}  ({len(orig_paras)} paragraphs, {orig_words:,} words)")
    print(f"Revised  : {rev_path.name}   ({len(rev_paras)} paragraphs, {rev_words:,} words)")
    print(f"Word count change : {rev_words - orig_words:+,}")
    print("-" * 85)

    print(f"🔤 Sequence Similarity (order-sensitive)     : {seq_sim*100:6.2f}%")
    print(f"📚 TF-IDF Similarity                         : {tfidf_sim*100:6.2f}%")
    print(f"🧠 Semantic Paragraph Similarity (new)       : {avg_semantic_sim*100:6.2f}%")
    print(f"📌 Paragraph Coverage (strong matches)       : {coverage*100:5.1f}%  ({strong_matches}/{len(rev_paras)})")
    print("="*85)

    print("\n💡 Interpretation:")
    print("• Semantic Paragraph Similarity is now much more sensitive to actual content changes.")
    print("• If this score is high (>92–95%) but Sequence is low → mainly moved/reordered sections.")
    print("• If both Semantic and TF-IDF are high but you still see differences → light rephrasing.")
    print("• Low Semantic (<85%) → real meaning or content changes.")

    # Top added/removed words (still helpful)
    orig_counter = Counter(re.findall(r'\b\w+\b', orig_full.lower()))
    rev_counter  = Counter(re.findall(r'\b\w+\b', rev_full.lower()))
    added = (rev_counter - orig_counter).most_common(10)
    removed = (orig_counter - rev_counter).most_common(10)

    if added:
        print("\n➕ Top words added:")
        for w, c in added[:8]:
            print(f"   {w:<25} (+{c})")
    if removed:
        print("\n➖ Top words removed:")
        for w, c in removed[:8]:
            print(f"   {w:<25} (-{c})")

if __name__ == "__main__":
    main()