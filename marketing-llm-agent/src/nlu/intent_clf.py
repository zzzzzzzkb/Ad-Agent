from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression


INTENT_LABELS = [
	"query_data",
	"generate_copy",
	"analyze_users",
	"rewrite_copy",
	"analyze_creative",
	"campaign_strategy",
	"other",
]


INTENT_DESCRIPTIONS = {
	"query_data": "查询广告数据和效果指标，例如最近转化怎么样、花费多少",
	"generate_copy": "生成广告投放文案，例如帮我写个抖音投放文案",
	"analyze_users": "分析用户画像或吐槽点，例如用户最近在吐槽什么",
	"rewrite_copy": "改写文案或给 AB 测试文案建议",
	"analyze_creative": "分析创意素材表现，例如这个视频点击率咋样",
	"campaign_strategy": "广告投放策略建议，例如预算如何分配、出价怎么调",
	"other": "其他不在上述范围内的请求",
}


@dataclass
class IntentModel:
	vectorizer: TfidfVectorizer
	classifier: LogisticRegression

	def predict(self, text: str) -> Tuple[str, float]:
		X = self.vectorizer.transform([text])
		if hasattr(self.classifier, "predict_proba"):
			probs = self.classifier.predict_proba(X)[0]
			label_idx = probs.argmax()
			label = self.classifier.classes_[label_idx]
			score = float(probs[label_idx])
		else:
			# 兼容没有 predict_proba 的线性模型，退化为硬预测
			label = self.classifier.predict(X)[0]
			score = 1.0
		return label, score


def _load_jsonl(path: Path):
	texts = []
	labels = []
	with path.open("r", encoding="utf-8") as f:
		for line in f:
			if not line.strip():
				continue
			obj = json.loads(line)
			text = obj.get("text", "").strip()
			label = obj.get("label")
			if not text or label not in INTENT_LABELS:
				continue
			texts.append(text)
			labels.append(label)
	return texts, labels


def train_intent_clf(data_path: str, model_path: str) -> None:
	data_file = Path(data_path)
	texts, labels = _load_jsonl(data_file)
	if not texts:
		raise ValueError(f"No valid training data found in {data_file}")

	vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=5000)
	X = vectorizer.fit_transform(texts)

	clf = LogisticRegression(max_iter=1000)
	clf.fit(X, labels)

	model = {
		"vectorizer": vectorizer,
		"classifier": clf,
		"labels": INTENT_LABELS,
	}
	Path(model_path).parent.mkdir(parents=True, exist_ok=True)
	joblib.dump(model, model_path)


def load_intent_clf(model_path: str) -> IntentModel:
	obj = joblib.load(model_path)
	vectorizer = obj["vectorizer"]
	classifier = obj["classifier"]
	return IntentModel(vectorizer=vectorizer, classifier=classifier)


def predict_intent(text: str, model: IntentModel) -> Tuple[str, float]:
	return model.predict(text)


__all__ = [
	"INTENT_LABELS",
	"INTENT_DESCRIPTIONS",
	"IntentModel",
	"train_intent_clf",
	"load_intent_clf",
	"predict_intent",
]

