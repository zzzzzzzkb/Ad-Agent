import argparse

from src.kg.query_graph import query_knowledge_graph


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Quick manual test for knowledge graph queries.",
    )
    parser.add_argument(
        "--triples_path",
        type=str,
        required=True,
        help="Path to triples JSONL file, e.g. data/processed/kg_triples_amazon_head500.jsonl",
    )
    parser.add_argument(
        "--query",
        type=str,
        required=False,
        default="最近提到最多的品牌有哪些？",
        help="Natural language question to ask the knowledge graph.",
    )
    args = parser.parse_args()

    answer = query_knowledge_graph(args.query, triples_path=args.triples_path)
    print("=== Query ===")
    print(args.query)
    print("\n=== Answer ===")
    print(answer)


if __name__ == "__main__":
    main()
