import json
from collections import Counter
from typing import Iterable, Dict, Any, List, Tuple

import networkx as nx


Triple = Dict[str, Any]


class MarketingKnowledgeGraph:
	"""Simple wrapper around a NetworkX MultiDiGraph for brand-sentiment triples.

	Expected triple format (one per JSON line in the triples file):
	{
		"subject": str,
		"relation": str,
		"object": str,
		"metadata": {...}
	}
	"""

	def __init__(self) -> None:
		self.graph = nx.MultiDiGraph()

	# ------------------------------------------------------------------
	# Build / IO
	# ------------------------------------------------------------------
	def add_triple(self, triple: Triple) -> None:
		subject = triple.get("subject")
		relation = triple.get("relation")
		obj = triple.get("object")
		metadata = triple.get("metadata", {})

		if subject is None or relation is None or obj is None:
			return

		# Infer simple node types based on relation
		if relation.startswith("feel_"):
			subject_type = "user"
			object_type = "brand"
		elif relation.startswith("receive_"):
			subject_type = "brand"
			object_type = "aspect"
		elif relation == "discuss":
			subject_type = "user"
			object_type = "topic"
		elif relation == "related_to":
			subject_type = "brand"
			object_type = "topic"
		else:
			subject_type = metadata.get("subject_type", "entity")
			object_type = metadata.get("object_type", "entity")

		self.graph.add_node(subject, type=subject_type)
		self.graph.add_node(obj, type=object_type)
		self.graph.add_edge(subject, obj, relation=relation, **metadata)

	def build_from_triples(self, triples: Iterable[Triple]) -> None:
		for triple in triples:
			self.add_triple(triple)

	def build_from_triples_file(self, path: str) -> None:
		"""Load triples from a JSONL file and add them into the graph."""

		with open(path, "r", encoding="utf-8") as f:
			for line in f:
				line = line.strip()
				if not line:
					continue
				try:
					triple = json.loads(line)
				except json.JSONDecodeError:
					continue
				self.add_triple(triple)

	@classmethod
	def from_jsonl(cls, path: str) -> "MarketingKnowledgeGraph":
		kg = cls()
		kg.build_from_triples_file(path)
		return kg

	def save_graph(self, path: str) -> None:
		"""Persist underlying NetworkX graph to disk using pickle format."""

		nx.write_gpickle(self.graph, path)

	def load_graph(self, path: str) -> None:
		"""Load a previously saved NetworkX graph from disk."""

		self.graph = nx.read_gpickle(path)

	# ------------------------------------------------------------------
	# Queries
	# ------------------------------------------------------------------
	def get_top_brands(self, limit: int = 10) -> List[Tuple[str, int]]:
		"""Return brands that被用户提及/评价的次数最多.

		统计规则：
		- 只统计 relation in {"feel_*", "receive_*", "related_to"} 中出现的品牌。
		- 品牌来自：
		  - user_feel_brand: object
		  - brand_receive_sentiment / brand_related_topic: subject
		"""

		brand_counts: Counter = Counter()

		for u, v, data in self.graph.edges(data=True):
			relation: str = data.get("relation", "")
			if relation.startswith("feel_"):
				# user -> brand
				brand = v
			elif relation.startswith("receive_") or relation == "related_to":
				# brand -> aspect/topic
				brand = u
			else:
				continue

			brand_counts[brand] += 1

		return brand_counts.most_common(limit)

	def get_negative_sentences_for_brand(self, brand: str, limit: int = 20) -> List[str]:
		"""Collect typical negative review texts for a brand.

		规则：
		- 找到 subject == brand 且 relation == "receive_negative" 的边。
		- 这些边的 object 就是单条评论文本（aspect_or_reason）。
		"""

		if brand not in self.graph:
			return []

		negative_snippets: List[str] = []
		seen: set = set()

		for _, v, edge_data in self.graph.out_edges(brand, data=True):
			relation = edge_data.get("relation", "")
			if relation != "receive_negative":
				continue

			text = edge_data.get("review_text") or edge_data.get("object") or ""
			if not text:
				continue
			text = str(text).strip()
			if not text or text in seen:
				continue

			seen.add(text)
			negative_snippets.append(text)
			if len(negative_snippets) >= limit:
				break

		return negative_snippets


__all__ = ["MarketingKnowledgeGraph"]

