import argparse
from pathlib import Path

import pandas as pd

from src.text_analysis.sentiment import HFSentimentAnalyzer


def run(input_path: Path, output_path: Path, text_column: str = "review", batch_size: int = 16) -> None:
    df = pd.read_csv(input_path)
    if text_column not in df.columns:
        raise ValueError(f"Text column '{text_column}' not found in CSV, available: {list(df.columns)}")

    texts = df[text_column].astype(str).tolist()

    analyzer = HFSentimentAnalyzer()
    sentiments = analyzer.predict(texts, batch_size=batch_size)

    df["sentiment"] = sentiments

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)


def main() -> None:
    analyzer = HFSentimentAnalyzer()
    labels = analyzer.predict(["这本书太好看了", "质量很差，非常失望"])
    print(labels)  
    
    # parser = argparse.ArgumentParser(description="Run Chinese sentiment analysis on online_shopping_10_cats.csv")
    # parser.add_argument(
    #     "--input",
    #     type=str,
    #     default=str(Path("data/raw/online_shopping_10_cats.csv")),
    #     help="Path to input CSV file.",
    # )
    # parser.add_argument(
    #     "--output",
    #     type=str,
    #     default=str(Path("data/processed/online_shopping_10_cats_with_sentiment.csv")),
    #     help="Path to output CSV file with sentiment column.",
    # )
    # parser.add_argument(
    #     "--text-column",
    #     type=str,
    #     default="review",
    #     help="Name of the text column in the CSV.",
    # )
    # parser.add_argument(
    #     "--batch-size",
    #     type=int,
    #     default=16,
    #     help="Batch size for model inference.",
    # )

    # args = parser.parse_args()

    # input_path = Path(args.input)
    # output_path = Path(args.output)

    # run(input_path=input_path, output_path=output_path, text_column=args.text_column, batch_size=args.batch_size)


if __name__ == "__main__":
    main()
