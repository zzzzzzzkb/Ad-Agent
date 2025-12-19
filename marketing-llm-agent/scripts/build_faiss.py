#!/usr/bin/env python
# -*- coding: utf-8 -*-

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.rag_agent.index_faiss import FaissIndexer
from src.config import cfg


def main():
    jsonl_path = ROOT / "data" / "processed" / "marketing_chunks.jsonl"
    index_path = ROOT / "data" / "processed" / "faiss.index"
    meta_path = ROOT / "data" / "processed" / "faiss_meta.jsonl"

    indexer = FaissIndexer(cfg.embedding_model)

    n = indexer.build_from_jsonl(
        jsonl_path=jsonl_path,
        index_path=index_path,
        meta_path=meta_path,
        batch_size=64
    )

    print(f"✅ Built FAISS index with {n} chunks.")
    print(f"Index saved to: {index_path}")
    print(f"Meta  saved to: {meta_path}")


if __name__ == "__main__":
    main()
