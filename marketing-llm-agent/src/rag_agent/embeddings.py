from __future__ import annotations

from typing import Iterable, List

from transformers import AutoModel, AutoTokenizer
import torch


class LocalEmbeddingClient:
	"""非常简单的本地中文句向量客户端，用于小规模实验。

	默认使用一个轻量中文模型，你也可以替换成自己环境里的。
	这里只做 mean pooling，满足意图检索需求即可。
	"""

	def __init__(self, model_name: str = "shibing624/text2vec-base-chinese") -> None:
		self.tokenizer = AutoTokenizer.from_pretrained(model_name)
		self.model = AutoModel.from_pretrained(model_name)
		self.model.eval()

	@torch.inference_mode()
	def embed(self, texts: Iterable[str]) -> List[List[float]]:
		encoded_input = self.tokenizer(
			list(texts),
			padding=True,
			truncation=True,
			return_tensors="pt",
		)
		outputs = self.model(**encoded_input)
		token_embeddings = outputs.last_hidden_state
		# mean pooling
		input_mask_expanded = (
			encoded_input["attention_mask"].unsqueeze(-1).expand(token_embeddings.size()).float()
		)
		sum_embeddings = torch.sum(token_embeddings * input_mask_expanded, 1)
		sum_mask = torch.clamp(input_mask_expanded.sum(1), min=1e-9)
		embeddings = sum_embeddings / sum_mask
		return embeddings.cpu().tolist()


__all__ = ["LocalEmbeddingClient"]

