#!/usr/bin/env python
# -*- coding: utf-8 -*-

import json
from pathlib import Path
from typing import List, Dict, Tuple

import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

     
class FaissIndexer:
    """
    Build and save FAISS index from jsonl chunks.
    Cosine similarity via IndexFlatIP on normalized vectors.
    """

    def __init__(self, embedding_model: str, device: str = None):
        self.model = SentenceTransformer(embedding_model, device=device)
        self.index = None
        self.dim = self.model.get_sentence_embedding_dimension()

    @staticmethod
    def load_chunks(jsonl_path: Path) -> List[Dict]:
        chunks = []
        with jsonl_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    chunks.append(json.loads(line))
        return chunks

    def embed_texts(
        self,
        texts: List[str],
        batch_size: int = 64,
        normalize: bool = True
    ) -> np.ndarray:
        """
        Returns float32 embeddings, shape [N, dim].
        """
        embs = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=normalize,
        )
        if embs.dtype != np.float32:
            embs = embs.astype("float32")
        return embs

    def build_index(self, embeddings: np.ndarray):
        """
        Cosine similarity -> normalize embeddings then IP index.
        """
        assert embeddings.ndim == 2 and embeddings.shape[1] == self.dim
        self.index = faiss.IndexFlatIP(self.dim)
        self.index.add(embeddings)

    def save(
        self,
        index_path: Path,
        meta_path: Path,
        chunks: List[Dict]
    ):
        """
        Save FAISS index + meta jsonl aligned with vector order.
        """
        assert self.index is not None, "Index not built yet."

        index_path.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(index_path))

        with meta_path.open("w", encoding="utf-8") as f:
            for c in chunks:
                # 只保存 RAG 检索必要的字段，避免太大
                meta = {
                    "chunk_id": c.get("chunk_id"),
                    "title": c.get("title"),
                    "source": c.get("source"),
                    "source_file": c.get("source_file"),
                    "text": c.get("text"),
                }
                f.write(json.dumps(meta, ensure_ascii=False) + "\n")

    def build_from_jsonl(
        self,
        jsonl_path: Path,
        index_path: Path,
        meta_path: Path,
        batch_size: int = 64
    ):
        chunks = self.load_chunks(jsonl_path)
        texts = [c["text"] for c in chunks]

        embeddings = self.embed_texts(texts, batch_size=batch_size, normalize=True)
        self.build_index(embeddings)
        self.save(index_path, meta_path, chunks)

        return len(chunks)
