from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Literal, Optional

import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer


EntityLabel = Literal["PER", "LOC", "ORG", "MISC"]


@dataclass
class Entity:
	text: str
	label: EntityLabel
	start: int
	end: int

	def to_dict(self) -> Dict[str, object]:
		return {"text": self.text, "label": self.label, "start": self.start, "end": self.end}


class HFNERExtractor:
	"""Chinese NER extractor using a HuggingFace token classification model.

	This wrapper assumes a standard BIO/BIES tagging scheme and merges
	subword tokens back into entity spans on the original text.
	"""

	def __init__(
		self,
		model_name: str = "bert-base-chinese",
		device: Optional[str] = None,
		kept_labels: Optional[List[EntityLabel]] = None,
	) -> None:
		# NOTE: you can replace `bert-base-chinese` with a fine-tuned
		# Chinese NER model from HuggingFace, e.g.:
		#   "shiyongliu/chinese-ner-roberta-wwm-ext"
		self.model_name = model_name
		self.kept_labels = kept_labels or ["PER", "LOC", "ORG"]

		if device is None:
			device = "cuda" if torch.cuda.is_available() else "cpu"
		self.device = torch.device(device)

		self.tokenizer = AutoTokenizer.from_pretrained(model_name)
		self.model = AutoModelForTokenClassification.from_pretrained(model_name)
		self.model.to(self.device)
		self.model.eval()

		# Build id2label mapping from model config
		self.id2label = {int(i): str(l) for i, l in self.model.config.id2label.items()}

	@torch.inference_mode()
	def extract(self, texts: List[str], batch_size: int = 8) -> List[List[Dict[str, object]]]:
		"""Extract named entities from a batch of texts.

		Returns a list (for each text) of entity dicts:
		{"text": str, "label": str, "start": int, "end": int}.
		Only entities whose label is in `kept_labels` are kept.
		"""

		if not texts:
			return []

		all_results: List[List[Dict[str, object]]] = []

		for start_idx in range(0, len(texts), batch_size):
			batch_texts = texts[start_idx : start_idx + batch_size]
			encoded = self.tokenizer(
				batch_texts,
				return_offsets_mapping=True,
				padding=True,
				truncation=True,
				max_length=256,
				return_tensors="pt",
			)

			offset_mapping = encoded.pop("offset_mapping")
			encoded = {k: v.to(self.device) for k, v in encoded.items()}

			outputs = self.model(**encoded)
			predictions = torch.argmax(outputs.logits, dim=-1).cpu().tolist()

			for text, offsets, preds in zip(batch_texts, offset_mapping, predictions):
				entities = self._decode_entities(text, offsets.tolist(), preds)
				all_results.append([e.to_dict() for e in entities if e.label in self.kept_labels])

		return all_results

	def _decode_entities(
		self,
		text: str,
		offsets: List[List[int]],
		preds: List[int],
	) -> List[Entity]:
		"""Convert token-level predictions into entity spans on original text."""

		entities: List[Entity] = []
		current_label: Optional[str] = None
		current_start: Optional[int] = None
		current_end: Optional[int] = None

		for idx, (offset, pred_id) in enumerate(zip(offsets, preds)):
			start_char, end_char = offset

			# Special tokens have offset (0,0), skip them
			if start_char == end_char == 0:
				continue

			raw_label = self.id2label.get(int(pred_id), "O")
			if raw_label == "O" or raw_label.startswith("O-"):
				# Close any ongoing entity
				if current_label is not None and current_start is not None and current_end is not None:
					entities.append(
						Entity(text=text[current_start:current_end], label=current_label, start=current_start, end=current_end)
					)
				current_label, current_start, current_end = None, None, None
				continue

			# Expect tags like B-XXX, I-XXX, S-XXX, E-XXX
			if "-" in raw_label:
				tag, ent_type = raw_label.split("-", 1)
			else:
				tag, ent_type = "I", raw_label

			ent_type = ent_type.upper()

			if tag in {"B", "S"}:
				# Close previous
				if current_label is not None and current_start is not None and current_end is not None:
					entities.append(
						Entity(text=text[current_start:current_end], label=current_label, start=current_start, end=current_end)
					)
				current_label = ent_type
				current_start = start_char
				current_end = end_char
				# Single token entity
				if tag == "S":
					entities.append(
						Entity(text=text[current_start:current_end], label=current_label, start=current_start, end=current_end)
					)
					current_label, current_start, current_end = None, None, None
			elif tag in {"I", "E"} and current_label == ent_type:
				# Continue current entity
				if current_start is None:
					current_start = start_char
				current_end = end_char
				if tag == "E":
					entities.append(
						Entity(text=text[current_start:current_end], label=current_label, start=current_start, end=current_end)
					)
					current_label, current_start, current_end = None, None, None
			else:
				# Inconsistent tag, reset
				if current_label is not None and current_start is not None and current_end is not None:
					entities.append(
						Entity(text=text[current_start:current_end], label=current_label, start=current_start, end=current_end)
					)
				current_label, current_start, current_end = None, None, None

		# Flush tail entity
		if current_label is not None and current_start is not None and current_end is not None:
			entities.append(Entity(text=text[current_start:current_end], label=current_label, start=current_start, end=current_end))

		return entities


def extract_entities_for_dataset(
	df,
	text_column: str = "review",
	batch_size: int = 8,
	model_name: str = "bert-base-chinese",
	kept_labels: Optional[List[EntityLabel]] = None,
):
	"""Run NER on a pandas DataFrame and attach an `entities` column.

	Returns a tuple of (df_with_entities, entities_stats_df).
	"""

	import pandas as pd  # local import to avoid hard dependency if unused

	if text_column not in df.columns:
		raise ValueError(f"Text column '{text_column}' not found in DataFrame, available: {list(df.columns)}")

	texts = df[text_column].astype(str).tolist()

	extractor = HFNERExtractor(model_name=model_name, kept_labels=kept_labels)
	all_entities = extractor.extract(texts, batch_size=batch_size)

	# Attach JSON-style list of entities per row
	df = df.copy()
	df["entities"] = all_entities

	# Flatten to build statistics
	flat_records: List[Dict[str, object]] = []
	for row_idx, ents in enumerate(all_entities):
		for ent in ents:
			flat_records.append(
				{
					"row_index": row_idx,
					"entity_text": ent["text"],
					"entity_type": ent["label"],
				}
			)

	if flat_records:
		stats_df = (
			pd.DataFrame(flat_records)
			.groupby(["entity_text", "entity_type"], as_index=False)["row_index"]
			.count()
			.rename(columns={"row_index": "freq"})
			.sort_values("freq", ascending=False)
		)
	else:
		stats_df = pd.DataFrame(columns=["entity_text", "entity_type", "freq"])

	return df, stats_df


__all__ = ["HFNERExtractor", "Entity", "extract_entities_for_dataset"]
