import argparse
from pathlib import Path

import pandas as pd

from src.text_analysis.ner import extract_entities_for_dataset


def run(
    input_path: Path,
    output_path: Path,
    stats_path: Path,
    text_column: str = "review",
    batch_size: int = 8,
    model_name: str = "bert-base-chinese",
) -> None:
    df = pd.read_csv(input_path)

    df_with_entities, stats_df = extract_entities_for_dataset(
        df,
        text_column=text_column,
        batch_size=batch_size,
        model_name=model_name,
        kept_labels=["PER", "LOC", "ORG"],
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    stats_path.parent.mkdir(parents=True, exist_ok=True)

    # 保存带实体列的完整数据
    df_with_entities.to_json(output_path, orient="records", force_ascii=False, lines=True)

    # 保存实体统计表
    stats_df.to_json(stats_path, orient="records", force_ascii=False, lines=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Chinese NER on online_shopping_10_cats.csv")
    parser.add_argument(
        "--input",
        type=str,
        default=str(Path("data/raw/online_shopping_10_cats.csv")),
        help="Path to input CSV file.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(Path("data/processed/online_shopping_ner.jsonl")),
        help="Path to output JSONL file with entities column.",
    )
    parser.add_argument(
        "--stats-output",
        type=str,
        default=str(Path("data/processed/online_shopping_ner_stats.jsonl")),
        help="Path to output JSONL file with flattened entity statistics.",
    )
    parser.add_argument(
        "--text-column",
        type=str,
        default="review",
        help="Name of the text column in the CSV.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="Batch size for model inference.",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default="bert-base-chinese",
        help="HuggingFace model name for NER.",
    )

    args = parser.parse_args()

    run(
        input_path=Path(args.input),
        output_path=Path(args.output),
        stats_path=Path(args.stats_output),
        text_column=args.text_column,
        batch_size=args.batch_size,
        model_name=args.model_name,
    )


if __name__ == "__main__":
    main()
