"""Project-wide configuration helpers."""

from dataclasses import dataclass
import os


@dataclass
class Config:
	"""Centralized config with sensible defaults, overridable via env vars."""

	embedding_model: str = os.getenv(
		"EMBEDDING_MODEL",
		"sentence-transformers/all-MiniLM-L12-v2",
	)


cfg = Config()
