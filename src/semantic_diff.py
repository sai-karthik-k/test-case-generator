import pandas as pd
import numpy as np
import re
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from pathlib import Path

# =========================================================
# CONFIG
# =========================================================
EMBEDDING_MODEL = r"C:\Users\SaiKarthik.K\embeddinggemma-300m"
SIMILARITY_THRESHOLD = 0.65

# =========================================================
# TEXT NORMALIZATION
# =========================================================
def normalize_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"\d+", "", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

def build_text(row: pd.Series) -> str:
    title = normalize_text(row.get("Title", ""))
    section = normalize_text(row.get("Section", ""))
    expected = normalize_text(row.get("Expected Result", ""))
    return f"{title} {section} {expected}".strip()

# =========================================================
# MAIN FUNCTION (UPDATED)
# =========================================================
def mark_testcase_coverage_semantic(
    existing_file: str,
    generated_file: str,
    output_file: str,
    jira_count: int = 0  # <--- Received from pipeline
):
    print("🔍 Loading test case files for coverage...")
    
    existing_df = pd.read_csv(existing_file)
    generated_df = pd.read_csv(generated_file)

    print("🧠 Loading embedding model...")
    model = SentenceTransformer(EMBEDDING_MODEL, trust_remote_code=True)

    print("🔎 Computing semantic similarity...")
    existing_embs = model.encode(existing_df.apply(build_text, axis=1).tolist(), normalize_embeddings=True)
    generated_embs = model.encode(generated_df.apply(build_text, axis=1).tolist(), normalize_embeddings=True)

    similarity_matrix = cosine_similarity(generated_embs, existing_embs)
    max_similarities = similarity_matrix.max(axis=1)
    best_match_indices = similarity_matrix.argmax(axis=1)

    coverage_status = []
    matched_titles = []
    similarity_scores = []

    for sim, idx in zip(max_similarities, best_match_indices):
        sim_score = round(float(sim), 3)
        similarity_scores.append(sim_score)

        if sim_score >= SIMILARITY_THRESHOLD:
            coverage_status.append("Already Covered")
            matched_titles.append(existing_df.iloc[idx]["Title"])
        else:
            coverage_status.append("Missing")
            matched_titles.append("")

    generated_df["Coverage Status"] = coverage_status
    generated_df["Matched Existing Title"] = matched_titles
    generated_df["Similarity Score"] = similarity_scores

    Path(output_file).parent.mkdir(parents=True, exist_ok=True)
    generated_df.to_csv(output_file, index=False)
    
    # ---------------------------------------------------------
    # FINAL EXECUTION REPORT
    # ---------------------------------------------------------
    print("\n" + "="*30)
    print(f"Existing tests: {len(existing_df)}")
    print(f"Generated tests: {len(generated_df)}")
    print(f"Jira tickets: {jira_count}")
    print("\nSummary :")
    print(f"    Missing: {coverage_status.count('Missing')}")
    print(f"    Already Covered: {coverage_status.count('Already Covered')}")
    print("="*30)
    print(f"✅ Report saved to: {output_file}")