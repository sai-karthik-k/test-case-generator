import json
import re
from typing import List
from pathlib import Path
import yaml
import nltk
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from tenacity import retry, stop_after_attempt, wait_exponential

def load_config():
    with open("config.yaml", "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=4, max=10))
def get_embeddings(texts: List[str], model_name: str) -> np.ndarray:
    if not texts: return np.array([])
    model = SentenceTransformer(model_name, trust_remote_code=True)
    return model.encode(texts, normalize_embeddings=True, show_progress_bar=True, batch_size=load_config()["rate_limits"]["batch_size"])

def semantic_chunk(text: str, chunk_size: int, overlap: int, similarity_threshold: float) -> List[str]:
    sentences = nltk.sent_tokenize(text)
    chunks = []
    current_chunk = []
    current_tokens = 0

    for sent in sentences:
        sent_tokens = len(sent.split())
        if current_tokens + sent_tokens > chunk_size and current_chunk:
            chunks.append(" ".join(current_chunk))
            overlap_tokens = " ".join(current_chunk).split()[-overlap:]
            current_chunk = [" ".join(overlap_tokens), sent]
            current_tokens = len(overlap_tokens) + sent_tokens
        else:
            current_chunk.append(sent)
            current_tokens += sent_tokens

    if current_chunk: chunks.append(" ".join(current_chunk))

    if len(chunks) <= 1: return chunks

    config = load_config()
    embs = get_embeddings(chunks, config["models"]["embedding"])
    merged_chunks = [chunks[0]]

    for i in range(1, len(chunks)):
        sim = cosine_similarity([embs[i]], [embs[i - 1]])[0][0]
        if sim >= similarity_threshold:
            merged_chunks[-1] += " " + chunks[i]
        else:
            merged_chunks.append(chunks[i])

    return merged_chunks

def create_chunks(cleaned_txt: str, output_jsonl: str, mode: str = "w", start_id: int = 0):
    config = load_config()
    with open(cleaned_txt, "r", encoding="utf-8") as f: text = f.read()

    pages = text.split("\n\n")
    all_chunks = []
    chunk_id = start_id

    for page_text in pages:
        if "[PAGE " not in page_text: continue
        match = re.search(r"\[PAGE (\d+)\]", page_text)
        if not match: continue
        page_num = int(match.group(1))
        content = re.sub(r"\[PAGE \d+\]", "", page_text).strip()
        if not content: continue

        page_chunks = semantic_chunk(
            content,
            config["chunking"]["size_tokens"],
            config["chunking"]["overlap_tokens"],
            config["chunking"]["similarity_threshold"]
        )

        for pc in page_chunks:
            all_chunks.append({
                "chunk_id": chunk_id,
                "text": pc,
                "page": page_num,
                "source": Path(cleaned_txt).name
            })
            chunk_id += 1

    Path(output_jsonl).parent.mkdir(parents=True, exist_ok=True)
    with open(output_jsonl, mode, encoding="utf-8") as f:
        for chunk in all_chunks:
            f.write(json.dumps(chunk, ensure_ascii=False) + "\n")

    print(f"   ✅ Processed {cleaned_txt} | Added {len(all_chunks)} chunks.")
    return chunk_id