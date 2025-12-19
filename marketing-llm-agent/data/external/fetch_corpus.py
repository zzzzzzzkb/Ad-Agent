#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Fetch marketing corpus articles and save as markdown files.

Usage:
    python scripts/fetch_corpus.py

Requirements:
    pip install requests beautifulsoup4 readability-lxml lxml tqdm python-slugify
"""

import os
import re
import json
import time
from pathlib import Path
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup
from readability import Document
from tqdm import tqdm
from slugify import slugify


# ----------------------------
# Config
# ----------------------------
ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data" / "external"
META_PATH = OUT_DIR / "corpus_meta.jsonl"

OUT_DIR.mkdir(parents=True, exist_ok=True)

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0 Safari/537.36"
    ),
    "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
}

REQUEST_TIMEOUT = 15
SLEEP_SEC = 1.0   # polite crawling


# ----------------------------
# URL list (fill these)
# ----------------------------
URLS = [
    # 中文（投放 / 运营）
    # "https://school.oceanengine.com/product_help",                # 巨量引擎产品帮助中心（官方） :contentReference[oaicite:0]{index=0}
    # "https://school.oceanengine.com/page/academy-ad",            # 巨量广告营销知识/投放指南合集（官方） :contentReference[oaicite:1]{index=1}
    # "https://zhuanlan.zhihu.com/p/10281761775",                  # 巨量广告短视频投放优化攻略（知乎） :contentReference[oaicite:2]{index=2}
    # "https://www.sohu.com/a/919881595_122029242",                # 短视频广告投放优化指南（搜狐） :contentReference[oaicite:3]{index=3}
    # "https://www.bilibili.com/opus/1041111239503118360",        # 短视频创作与运营系统指南（B站专栏） :contentReference[oaicite:4]{index=4}

    # # 英文（TikTok Ads / Creative）
    # "https://ads.tiktok.com/business/en-US/blog/creative-best-practices-top-performing-ads",  # TikTok Creative Best Practices（官方博客） :contentReference[oaicite:5]{index=5}
    # "https://ads.tiktok.com/help/article/creative-best-practices?lang=en",                    # Creative best practices for performance ads（官方帮助） :contentReference[oaicite:6]{index=6}
    # "https://blog.rockads.com/tiktok-ads-creative-best-practices/",                           # 2025算法变化后的创意实践（行业） :contentReference[oaicite:7]{index=7}
    "https://www.fanruan.com/blog/article/1745473/",
    "https://www.chwang.com/ask/187506429000",
    "https://meijiehezi.com/news/id/17953.html",
]

# ----------------------------
# Helpers
# ----------------------------
def clean_text(text: str) -> str:
    """Light cleanup for markdown."""
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = text.strip()
    return text


def filename_from_title(title: str, url: str) -> str:
    """Generate safe filename."""
    if title:
        base = slugify(title, lowercase=False)
    else:
        base = slugify(urlparse(url).path.split("/")[-1] or "article")
    return base[:80] + ".md"


def extract_with_readability(html: str) -> (str, str):
    """Extract title and main content using readability-lxml."""
    doc = Document(html)
    title = doc.short_title()
    content_html = doc.summary()
    soup = BeautifulSoup(content_html, "lxml")
    text = soup.get_text("\n")
    return title, clean_text(text)


def extract_with_bs4(html: str) -> (str, str):
    """Fallback extraction using BS4: remove scripts/styles and take body text."""
    soup = BeautifulSoup(html, "lxml")
    # title
    title = soup.title.get_text(strip=True) if soup.title else ""

    for tag in soup(["script", "style", "noscript", "header", "footer", "nav", "aside"]):
        tag.decompose()

    body = soup.body or soup
    text = body.get_text("\n")
    return title, clean_text(text)


def fetch_url(url: str) -> str:
    resp = requests.get(url, headers=HEADERS, timeout=REQUEST_TIMEOUT)
    resp.raise_for_status()
    resp.encoding = resp.apparent_encoding or "utf-8"
    return resp.text


def save_article(title: str, text: str, url: str):
    fname = filename_from_title(title, url)
    fpath = OUT_DIR / fname

    md = []
    if title:
        md.append(f"# {title}\n")
    md.append(f"> Source: {url}\n")
    md.append(text)
    fpath.write_text("\n".join(md), encoding="utf-8")

    meta = {"title": title, "url": url, "file": str(fpath.relative_to(ROOT))}
    with META_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(meta, ensure_ascii=False) + "\n")

    return fpath


# ----------------------------
# Main
# ----------------------------
def main():
    if not URLS:
        print("⚠️ URLS is empty. Please add article links in URLS list first.")
        return

    print(f"Saving files to: {OUT_DIR}")
    print(f"Meta will be appended to: {META_PATH}")

    for url in tqdm(URLS, desc="Fetching corpus"):
        try:
            html = fetch_url(url)

            # try readability first
            try:
                title, text = extract_with_readability(html)
                if len(text) < 200:  # too short, fallback
                    raise ValueError("Readability extraction too short.")
            except Exception:
                title, text = extract_with_bs4(html)

            if len(text) < 200:
                print(f"\n⚠️ Skip (content too short). url={url}")
                continue

            fpath = save_article(title, text, url)
            tqdm.write(f"✅ Saved: {fpath.name}")

        except requests.HTTPError as e:
            tqdm.write(f"❌ HTTP error: {url}  {e}")
        except Exception as e:
            tqdm.write(f"❌ Failed: {url}  {e}")

        time.sleep(SLEEP_SEC)

    print("\nDone.")


if __name__ == "__main__":
    main()
