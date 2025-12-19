from __future__ import annotations

from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Sequence, Tuple

from sklearn.feature_extraction.text import TfidfVectorizer


def _join_tokens(docs_tokens: Sequence[Sequence[str]]) -> List[str]:
	"""Helper: join token lists back to whitespace-separated strings."""

	return [" ".join(tokens) for tokens in docs_tokens]


def compute_word_freq(corpus_tokens: Sequence[Sequence[str]], topk: int = 50) -> List[Tuple[str, int]]:
	"""Compute global word frequency over the tokenized corpus.

	Returns a list of (word, freq) sorted by freq desc.
	"""

	counter: Counter[str] = Counter()
	for tokens in corpus_tokens:
		counter.update(tokens)

	return counter.most_common(topk)


def compute_tf_idf(corpus_tokens: Sequence[Sequence[str]], topk: int = 50) -> List[Tuple[str, float]]:
	"""Compute global TF-IDF scores and return top words.

	We treat each document as whitespace-joined tokens and use
	scikit-learn's TfidfVectorizer to compute scores.
	"""

	if not corpus_tokens:
		return []

	docs = _join_tokens(corpus_tokens)
	vectorizer = TfidfVectorizer(token_pattern=r"[^\s]+")
	tfidf_matrix = vectorizer.fit_transform(docs)

	# Global score: take max TF-IDF over all documents for each term
	max_scores = tfidf_matrix.max(axis=0).A1
	terms = vectorizer.get_feature_names_out()

	scores = list(zip(terms, max_scores))
	scores.sort(key=lambda x: x[1], reverse=True)

	return scores[:topk]


def compute_co_occurrence(
	corpus_tokens: Sequence[Sequence[str]],
	topk: int = 50,
	window_size: int = 5,
) -> List[Tuple[str, str, int]]:
	"""Compute simple word co-occurrence statistics.

	For each document, we slide a window (size `window_size`) over
	the token list and count co-occurrence of word pairs within
	the same window. The pair (w1, w2) is stored in sorted order
	so that (w1, w2) and (w2, w1) are treated as the same.
	"""

	pair_counts: Dict[Tuple[str, str], int] = defaultdict(int)

	for tokens in corpus_tokens:
		n = len(tokens)
		if n < 2:
			continue

		for i in range(n):
			start = i + 1
			end = min(i + window_size, n)
			for j in range(start, end):
				w1, w2 = tokens[i], tokens[j]
				if w1 == w2:
					continue
				if w1 > w2:
					w1, w2 = w2, w1
				pair_counts[(w1, w2)] += 1

	items = [ (w1, w2, c) for (w1, w2), c in pair_counts.items() ]
	items.sort(key=lambda x: x[2], reverse=True)

	return items[:topk]


def build_hotspot_summary(
	corpus_tokens: Sequence[Sequence[str]],
	topk: int = 50,
	window_size: int = 5,
) -> Dict[str, object]:
	"""Build a unified hotspot summary structure.

	Returns a dict like:
	{
		"top_words": [(word, freq), ...],
		"tfidf_top": [(word, score), ...],
		"top_bigrams": [(w1, w2, co_freq), ...],
	}
	"""

	top_words = compute_word_freq(corpus_tokens, topk=topk)
	tfidf_top = compute_tf_idf(corpus_tokens, topk=topk)
	top_bigrams = compute_co_occurrence(corpus_tokens, topk=topk, window_size=window_size)

	return {
		"top_words": top_words,
		"tfidf_top": tfidf_top,
		"top_bigrams": top_bigrams,
	}


__all__ = [
	"compute_word_freq",
	"compute_tf_idf",
	"compute_co_occurrence",
	"build_hotspot_summary",
]
