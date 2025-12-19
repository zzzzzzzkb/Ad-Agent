#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Chunk markdown corpus into jsonl for RAG.

Input:
  data/external/*.md

Output:
  data/processed/marketing_chunks.jsonl

Usage:
  python scripts/chunk_corpus.py

Chunk strategy:
  1) strip markdown noise
  2) split by blank lines into paragraphs
  3) merge paragraphs into chunks with max_chars
  4) add overlap for continuity
"""

import re
import json
from pathlib import Path
from typing import List, Tuple


# ----------------------------
# Config
# ----------------------------
ROOT = Path(__file__).resolve().parents[1]
IN_DIR = ROOT / "data" / "external"
OUT_DIR = ROOT / "data" / "processed"
OUT_PATH = OUT_DIR / "marketing_chunks.jsonl"

OUT_DIR.mkdir(parents=True, exist_ok=True)

MAX_CHARS = 900          # 每个 chunk 最大字符数（你可调）
MIN_CHARS = 120          # 太短的段落会尝试合并
OVERLAP_CHARS = 150      # chunk 之间的重叠字符数（保持上下文）


# ----------------------------
# Markdown cleaning
# ----------------------------
def strip_markdown(md: str) -> str:
    """Remove obvious markdown artifacts while keeping text content."""
    md = re.sub(r"```.*?```", "", md, flags=re.S)          # code blocks
    md = re.sub(r"`([^`]+)`", r"\1", md)                  # inline code
    md = re.sub(r"!\[.*?\]\(.*?\)", "", md)               # images
    md = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", md)      # links -> anchor text
    md = re.sub(r"^>\s?", "", md, flags=re.M)             # blockquotes marker
    md = re.sub(r"^#{1,6}\s*", "", md, flags=re.M)        # headings marker
    md = re.sub(r"\n{3,}", "\n\n", md)                    # collapse blank lines
    return md.strip()


def extract_title(md_raw: str, fallback: str) -> str:
    """Try to get title from first markdown heading."""
    for line in md_raw.splitlines():
        line = line.strip()
        if line.startswith("#"):
            return line.lstrip("#").strip()
    return fallback


# ----------------------------
# Chunking
# ----------------------------
def split_paragraphs(text: str) -> List[str]:
    """Split by blank lines into paragraphs."""
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    return paras


def merge_paragraphs_into_chunks(paras: List[str],
                                 max_chars: int,
                                 min_chars: int) -> List[str]:
    chunks = []
    buf = ""

    for p in paras:
        # if current paragraph alone is huge, hard-split by sentences
        if len(p) > max_chars:
            if buf:
                chunks.append(buf.strip())
                buf = ""
            chunks.extend(hard_split(p, max_chars))
            continue

        if len(buf) + len(p) + 2 <= max_chars:
            buf = buf + ("\n\n" if buf else "") + p
        else:
            if buf:
                chunks.append(buf.strip())
            buf = p

    if buf:
        chunks.append(buf.strip())

    # second pass: merge very small chunks forward
    merged = []
    i = 0
    while i < len(chunks):
        c = chunks[i]
        if len(c) < min_chars and i + 1 < len(chunks):
            c = c + "\n\n" + chunks[i + 1]
            merged.append(c.strip())
            i += 2
        else:
            merged.append(c)
            i += 1

    return merged


def hard_split(text: str, max_chars: int) -> List[str]:
    """Split long text by punctuation, fallback to fixed windows."""
    # try punctuation split
    sents = re.split(r"(?<=[。！？.!?])\s*", text)
    out, buf = [], ""
    for s in sents:
        if not s:
            continue
        if len(buf) + len(s) <= max_chars:
            buf += s
        else:
            if buf:
                out.append(buf.strip())
            buf = s
    if buf:
        out.append(buf.strip())

    # still too long -> fixed windows
    final = []
    for c in out:
        if len(c) <= max_chars:
            final.append(c)
        else:
            for j in range(0, len(c), max_chars):
                final.append(c[j:j+max_chars].strip())

    return final


def add_overlap(chunks: List[str], overlap_chars: int) -> List[str]:
    """Add tail overlap from previous chunk to current chunk."""
    if overlap_chars <= 0 or len(chunks) <= 1:
        return chunks

    out = [chunks[0]]
    for i in range(1, len(chunks)):
        prev = out[-1]
        tail = prev[-overlap_chars:]
        out.append((tail + "\n\n" + chunks[i]).strip())
    return out


# ----------------------------
# Main
# ----------------------------
def main():
    md_files = sorted(IN_DIR.glob("*.md"))
    if not md_files:
        print(f"⚠️ No md files found in {IN_DIR}")
        return

    total_chunks = 0
    with OUT_PATH.open("w", encoding="utf-8") as fout:
        for fp in md_files:
            md_raw = fp.read_text(encoding="utf-8", errors="ignore")
            title = extract_title(md_raw, fp.stem)

            text = strip_markdown(md_raw)
            paras = split_paragraphs(text)
            chunks = merge_paragraphs_into_chunks(paras, MAX_CHARS, MIN_CHARS)
            chunks = add_overlap(chunks, OVERLAP_CHARS)

            for idx, ch in enumerate(chunks):
                record = {
                    "source_file": str(fp.name),
                    "source": fp.stem,
                    "title": title,
                    "chunk_id": f"{fp.stem}_{idx:04d}",
                    "text": ch,
                    "char_len": len(ch),
                }
                fout.write(json.dumps(record, ensure_ascii=False) + "\n")

            total_chunks += len(chunks)
            print(f"✅ {fp.name}: {len(chunks)} chunks")

    print(f"\nDone. Total chunks: {total_chunks}")
    print(f"Output: {OUT_PATH}")


if __name__ == "__main__":
    main()
