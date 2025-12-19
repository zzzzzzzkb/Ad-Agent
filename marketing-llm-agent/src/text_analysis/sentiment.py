from typing import List, Literal

from transformers import AutoModelForSequenceClassification, AutoTokenizer
import torch


SentimentLabel = Literal["positive", "negative", "neutral"]


class HFSentimentAnalyzer:
	"""Chinese sentiment analyzer based on a HuggingFace classification model.

	This is a light wrapper that maps model logits to
	["positive", "negative", "neutral"]. The underlying model is
	expected to be a binary sentiment model with labels
	like POSITIVE/NEGATIVE or 0/1.
	"""

	def __init__(
		self,
		model_name: str = "uer/roberta-base-finetuned-jd-binary-chinese",
		device: str | None = None,
		neutral_threshold: float = 0.6,
	) -> None:
		self.model_name = model_name
		self.neutral_threshold = neutral_threshold

		if device is None:
			device = "cuda" if torch.cuda.is_available() else "cpu"
		self.device = torch.device(device)

		self.tokenizer = AutoTokenizer.from_pretrained(model_name)
		self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
		self.model.to(self.device)
		self.model.eval()

	@torch.inference_mode()
	def predict(self, texts: List[str], batch_size: int = 16) -> List[SentimentLabel]:
		"""Run sentiment prediction for a batch of texts.

		Returns a list of labels in {"positive", "negative", "neutral"}.
		"""

		if not texts:
			return []

		labels: List[SentimentLabel] = []
		for start in range(0, len(texts), batch_size):
			batch = texts[start : start + batch_size]
			enc = self.tokenizer(
				batch,
				padding=True,
				truncation=True,
				max_length=256,
				return_tensors="pt",
			)
			enc = {k: v.to(self.device) for k, v in enc.items()}

			outputs = self.model(**enc)
			probs = torch.softmax(outputs.logits, dim=-1)

			# Assume index 1 is positive, 0 is negative (common convention),
			# adjust if model's config.id2label suggests otherwise.
			if hasattr(self.model.config, "id2label"):
				id2label = self.model.config.id2label
				# Try to infer which index is positive/negative by name
				pos_idx = None
				neg_idx = None
				for i, name in id2label.items():
					lower = str(name).lower()
					if "pos" in lower or "positive" in lower:
						pos_idx = int(i)
					if "neg" in lower or "negative" in lower:
						neg_idx = int(i)
				# Fallback to binary 0/1 if not found
				if pos_idx is None or neg_idx is None:
					pos_idx, neg_idx = 1, 0
			else:
				pos_idx, neg_idx = 1, 0

			for p in probs:
				pos_prob = float(p[pos_idx])
				neg_prob = float(p[neg_idx])
				max_prob = max(pos_prob, neg_prob)

				if max_prob < self.neutral_threshold:
					labels.append("neutral")
				else:
					labels.append("positive" if pos_prob >= neg_prob else "negative")

		return labels


__all__ = ["HFSentimentAnalyzer", "SentimentLabel"]
