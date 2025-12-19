from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Iterable, List

import jieba


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_STOPWORDS_PATH = PROJECT_ROOT / "data" / "external" / "stopwords.txt"


def normalize_text(text: str) -> str:
	"""Basic normalization: strip whitespace and unify spaces.

	This can be extended later (e.g., punctuation handling, lowercasing, etc.).
	"""

	return " ".join(str(text).split())


@lru_cache(maxsize=1)
def load_stopwords(path: Path | None = None) -> set[str]:
	"""Load stopwords from a file, one word per line.

	If file does not exist, returns an empty set.
	"""

	if path is None:
		path = DEFAULT_STOPWORDS_PATH

	if not path.exists():
		return set()

	stopwords: set[str] = set()
	with path.open("r", encoding="utf-8") as f:
		for line in f:
			w = line.strip()
			if not w:
				continue
			stopwords.add(w)
	return stopwords


def tokenize(text: str, remove_stopwords: bool = True) -> List[str]:
	"""Tokenize Chinese text using jieba and optionally remove stopwords."""

	norm = normalize_text(text)
	tokens = list(jieba.lcut(norm))

	if remove_stopwords:
		stops = load_stopwords()
		tokens = [t for t in tokens if t and t not in stops]

	return tokens


def batch_tokenize(texts: Iterable[str], remove_stopwords: bool = True) -> List[List[str]]:
	"""Tokenize a list of texts into tokens."""

	return [tokenize(t, remove_stopwords=remove_stopwords) for t in texts]


__all__ = ["normalize_text", "load_stopwords", "tokenize", "batch_tokenize"]
