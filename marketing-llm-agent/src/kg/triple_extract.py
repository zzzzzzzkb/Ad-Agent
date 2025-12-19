import json
from dataclasses import dataclass, asdict
from typing import List, Dict, Any, Tuple

import pandas as pd


Triple = Dict[str, Any]


@dataclass
class AmazonRecord:
	uniq_id: str
	product_name: str
	manufacturer: str
	average_review_rating: str
	amazon_category_and_sub_category: str
	customer_reviews: str


@dataclass
class ParsedReview:
	"""Parsed single review from the packed `customer_reviews` field."""
	title: str
	rating: float
	date: str
	user_id: str
	review_text: str


def load_amazon_head(csv_path: str, n_rows: int = 500) -> List[AmazonRecord]:
	df = pd.read_csv(csv_path, nrows=n_rows)
	needed_cols = [
		"uniq_id",
		"product_name",
		"manufacturer",
		"average_review_rating",
		"amazon_category_and_sub_category",
		"customer_reviews",
	]
	for col in needed_cols:
		if col not in df.columns:
			df[col] = ""

	records: List[AmazonRecord] = []
	for _, row in df.iterrows():
		records.append(
			AmazonRecord(
				uniq_id=str(row["uniq_id"]),
				product_name=str(row["product_name"]),
				manufacturer=str(row["manufacturer"]),
				average_review_rating=str(row["average_review_rating"]),
				amazon_category_and_sub_category=str(row["amazon_category_and_sub_category"]),
				customer_reviews=str(row["customer_reviews"]),
			)
		)
	return records


def simple_rating_to_sentiment(rating: float) -> str:
	if rating >= 4.0:
		return "positive"
	if rating <= 2.0:
		return "negative"
	return "neutral"


def parse_single_review(raw: str) -> ParsedReview | None:
	"""Parse a single review block like

	"Title // 4.0 // 6 April 2014 // By\n    User\n  on 6 April 2014 // review text"
	"""
	parts = [p.strip() for p in raw.split("//")]
	if len(parts) < 5:
		return None

	title = parts[0]
	# rating
	try:
		rating = float(parts[1].split()[0])
	except Exception:
		return None
	date = parts[2]
	user_block = parts[3]
	rest = "//".join(parts[4:]).strip()

	user_id = ""
	for line in user_block.splitlines():
		line = line.strip()
		if line and not line.lower().startswith("by") and not line.lower().startswith("on "):
			user_id = line
			break
	if not user_id:
		user_id = "anonymous"

	review_text = rest
	return ParsedReview(
		title=title,
		rating=rating,
		date=date,
		user_id=user_id,
		review_text=review_text,
	)


def parse_customer_reviews(packed: str) -> List[ParsedReview]:
	if not packed or str(packed).lower() == "nan":
		return []
	reviews: List[ParsedReview] = []
	for raw in str(packed).split("|"):
		raw = raw.strip()
		if not raw:
			continue
		parsed = parse_single_review(raw)
		if parsed is not None:
			reviews.append(parsed)
	return reviews


def extract_triples_from_record(record: AmazonRecord) -> List[Triple]:
	"""Extract triples for one product across all its reviews.

	Generates:
	1. user_feel_brand: (user_id, "feel_positive"/"feel_negative", brand)
	2. user_discuss_topic: (user_id, "discuss", topic)
	3. brand_receive_sentiment: (brand, "receive_positive"/"receive_negative", aspect_or_reason)
	4. brand_related_topic: (brand, "related_to", topic)
	"""

	triples: List[Triple] = []
	brand = record.manufacturer or "UnknownBrand"
	product = record.product_name or "UnknownProduct"
	topic = record.amazon_category_and_sub_category or ""

	parsed_reviews = parse_customer_reviews(record.customer_reviews)
	meta_base = asdict(record)

	for pr in parsed_reviews:
		user_id = pr.user_id or "anonymous"
		sentiment = simple_rating_to_sentiment(pr.rating)
		if sentiment == "neutral":
			continue

		meta: Dict[str, Any] = {
			**meta_base,
			"review_title": pr.title,
			"review_rating": pr.rating,
			"review_date": pr.date,
			"review_user_id": pr.user_id,
			"review_text": pr.review_text,
		}

		# 1. 用户情绪品牌
		triples.append(
			{
				"subject": user_id,
				"relation": f"feel_{sentiment}",
				"object": brand,
				"metadata": meta,
			}
		)

		# 2. 用户讨论话题（这里用 product_name 或 category 做 topic 占位）
		user_topic = topic or product
		triples.append(
			{
				"subject": user_id,
				"relation": "discuss",
				"object": user_topic,
				"metadata": meta,
			}
		)

		# 3. 品牌情绪（aspect_or_reason => review_text）
		triples.append(
			{
				"subject": brand,
				"relation": f"receive_{sentiment}",
				"object": pr.review_text,
				"metadata": meta,
			}
		)

		# 4. 品牌话题
		if topic:
			triples.append(
				{
					"subject": brand,
					"relation": "related_to",
					"object": topic,
					"metadata": meta,
				}
			)

	return triples


def extract_triples_from_amazon_csv(csv_path: str, n_rows: int = 500) -> List[Triple]:
	records = load_amazon_head(csv_path, n_rows=n_rows)
	all_triples: List[Triple] = []
	for rec in records:
		all_triples.extend(extract_triples_from_record(rec))
	return all_triples


def save_triples_to_jsonl(triples: List[Triple], output_path: str) -> None:
	with open(output_path, "w", encoding="utf-8") as f:
		for t in triples:
			f.write(json.dumps(t, ensure_ascii=False) + "\n")


if __name__ == "__main__":
	import argparse

	parser = argparse.ArgumentParser()
	parser.add_argument("--csv_path", type=str, required=True)
	parser.add_argument("--output_path", type=str, required=True)
	parser.add_argument("--n_rows", type=int, default=500)
	args = parser.parse_args()

	triples = extract_triples_from_amazon_csv(args.csv_path, n_rows=args.n_rows)
	save_triples_to_jsonl(triples, args.output_path)

