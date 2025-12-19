from __future__ import annotations

from pathlib import Path

from scripts.ad_metrics_db import DB_PATH, init_db
from src.nlu.nl2sql import NL2SQLGenerator


EXAMPLE_QUERIES = [
    "最近7天各个 campaign 的转化情况?",
    "花费最高的 3 个广告系列是哪几个?",
    "展示量最高的广告系列和对应的点击率?",
]


def main() -> None:
    init_db(str(DB_PATH))

    generator = NL2SQLGenerator()

    for q in EXAMPLE_QUERIES:
        print("=" * 80)
        print("问题:", q)
        try:
            result = generator.query(DB_PATH, q)
            print("生成的 SQL:")
            print(result.sql)
            print("查询结果 (前 5 行):")
            for row in result.rows[:5]:
                print(row)
        except Exception as e:
            print("查询失败:", e)


if __name__ == "__main__":
    main()
