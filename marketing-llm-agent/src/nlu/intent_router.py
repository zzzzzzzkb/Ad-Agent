from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Tuple

import numpy as np

from rag_agent.embeddings import LocalEmbeddingClient
from .intent_clf import (
	INTENT_DESCRIPTIONS,
	INTENT_LABELS,
	IntentModel,
	load_intent_clf,
	predict_intent,
)


@dataclass
class IntentResult:
	label: str
	confidence: float
	source: Literal["clf", "retriever"]


class IntentRetriever:
	def __init__(self, embedding_client: LocalEmbeddingClient | None = None) -> None:
		self.embedding_client = embedding_client or LocalEmbeddingClient()
		self.labels = list(INTENT_LABELS)
		self.texts = [INTENT_DESCRIPTIONS[l] for l in self.labels]
		self.embeddings = np.array(self.embedding_client.embed(self.texts))

	def retrieve(self, query: str) -> Tuple[str, float]:
		q_emb = np.array(self.embedding_client.embed([query])[0])
		# cosine similarity
		a = q_emb / (np.linalg.norm(q_emb) + 1e-9)
		b = self.embeddings / (np.linalg.norm(self.embeddings, axis=1, keepdims=True) + 1e-9)
		sims = b @ a
		idx = int(np.argmax(sims))
		return self.labels[idx], float(sims[idx])


class IntentRouter:
	def __init__(
		self,
		clf_model_path: str,
		clf_threshold: float = 0.6,
		retriever_threshold: float = 0.7,
		embedding_client: LocalEmbeddingClient | None = None,
	) -> None:
		self.model: IntentModel = load_intent_clf(clf_model_path)
		self.clf_threshold = clf_threshold
		self.retriever_threshold = retriever_threshold
		self.retriever = IntentRetriever(embedding_client=embedding_client)

	def route(self, text: str) -> IntentResult:
		label, score = predict_intent(text, self.model)
		if score >= self.clf_threshold:
			return IntentResult(label=label, confidence=score, source="clf")

		# fallback to vector retriever
		r_label, sim = self.retriever.retrieve(text)
		if sim >= self.retriever_threshold:
			return IntentResult(label=r_label, confidence=sim, source="retriever")

		# if retriever 也很不确定，统一兜底为 other
		return IntentResult(label="other", confidence=max(score, sim), source="retriever")


__all__ = ["IntentResult", "IntentRetriever", "IntentRouter"]

