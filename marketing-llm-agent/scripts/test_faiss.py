import json
from pathlib import Path
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

ROOT = Path(".")
index = faiss.read_index(str(ROOT/"data/processed/faiss.index"))
model = SentenceTransformer("sentence-transformers/all-MiniLM-L12-v2")

# load meta
meta = []
with (ROOT/"data/processed/faiss_meta.jsonl").open("r", encoding="utf-8") as f:
    for line in f:
        meta.append(json.loads(line))

q = "抖音广告学习期需要注意什么？"
q_emb = model.encode([q], normalize_embeddings=True).astype("float32")

D, I = index.search(q_emb, 5)
for score, idx in zip(D[0], I[0]):
    print(score, meta[idx]["title"], meta[idx]["chunk_id"])
