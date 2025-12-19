import argparse

from src.kg.build_graph import MarketingKnowledgeGraph


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build marketing knowledge graph from triples and run sample queries.",
    )
    parser.add_argument(
        "--triples_path",
        type=str,
        required=True,
        help="Path to triples JSONL file (e.g. data/processed/kg_triples_amazon_head500.jsonl)",
    )
    parser.add_argument(
        "--top_k_brands",
        type=int,
        default=10,
        help="Number of top brands to show.",
    )
    parser.add_argument(
        "--brand_for_negative",
        type=str,
        default="",
        help="Brand name to show negative review examples for.",
    )
    parser.add_argument(
        "--negative_limit",
        type=int,
        default=10,
        help="Max number of negative review snippets to show.",
    )
    args = parser.parse_args()

    kg = MarketingKnowledgeGraph.from_jsonl(args.triples_path)

    # Top brands
    top_brands = kg.get_top_brands(limit=args.top_k_brands)
    print("=== Top brands mentioned in reviews ===")
    for brand, cnt in top_brands:
        print(f"{brand}: {cnt}")

    # Negative sentences for a specific brand
    if args.brand_for_negative:
        print("\n=== Negative review examples for brand:", args.brand_for_negative, "===")
        neg_snippets = kg.get_negative_sentences_for_brand(
            args.brand_for_negative, limit=args.negative_limit
        )
        if not neg_snippets:
            print("No negative reviews found.")
        else:
            for i, txt in enumerate(neg_snippets, 1):
                print(f"[{i}] {txt}")


if __name__ == "__main__":
    main()
