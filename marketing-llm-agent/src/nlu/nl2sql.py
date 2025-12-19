from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any, List

from src.rag_agent.llm_client import LLMClient  # type: ignore

# 简单占位：如果项目里暂无实现，可以根据你实际的 LLMClient 修改


TABLE_SCHEMA_TEXT = """\
ad_metrics(
    date TEXT -- 日期，格式 YYYY-MM-DD
    campaign TEXT -- 广告系列名称
    ctr REAL -- 点击率
    cvr REAL -- 转化率
    spend REAL -- 消耗
    impressions INTEGER -- 展现
    clicks INTEGER -- 点击
    conversions INTEGER -- 转化次数
)
"""


SYSTEM_PROMPT = """你是一个 SQL 生成助手。根据用户的中文问题和给定的 SQLite 表结构，生成一个安全的 SELECT 语句。
要求：
1. 只允许 SELECT，不要生成 INSERT/UPDATE/DELETE/CREATE/DROP/ALTER 等语句。
2. 不要加解释，只返回 SQL 语句本身。
3. 如果问题无法用当前表回答，返回一个简单的 SELECT 语句，比如: SELECT * FROM ad_metrics LIMIT 10;
4. 确保 SQL 语法符合 SQLite。
"""


USER_TEMPLATE = """表结构:
{schema}

用户问题: {query}

请生成一条 SQL 查询语句：
"""


FORBIDDEN_PATTERN = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|TRUNCATE|CREATE|ATTACH|DETACH)\b",
    flags=re.IGNORECASE,
)


@dataclass
class NL2SQLResult:
    sql: str
    rows: List[dict]


class NL2SQLGenerator:
    def __init__(self, llm_client: LLMClient | None = None) -> None:
        # 你可以在 rag_agent/llm_client.py 中实现 LLMClient，提供一个 simple .complete(system, user) 接口
        self.llm_client = llm_client or LLMClient()

    def generate_sql(self, nl_query: str, table_schema: str = TABLE_SCHEMA_TEXT) -> str:
        user_prompt = USER_TEMPLATE.format(schema=table_schema, query=nl_query)
        sql = self.llm_client.complete(system=SYSTEM_PROMPT, user=user_prompt)
        # print(sql)
        sql = sql.strip().strip("`;\n")
        # 有些模型会返回 ```sql ... ``` 包裹，做个简单清洗
        if sql.lower().startswith("```sql"):
            sql = sql[6:]
        if sql.startswith("```"):
            sql = sql[3:]
        if sql.lower().startswith("sql"):
            sql = sql[3:]
        if sql.endswith("```"):
            sql = sql[:-3]
        sql = sql.strip().rstrip(";")
        # print(sql)
        return sql

    @staticmethod
    def _is_safe(sql: str) -> bool:
        if not sql:
            return False
        # 必须以 SELECT 开头
        if not sql.strip().lower().startswith("select"):
            return False
        # 禁止多语句（简单判定）
        if ";" in sql:
            return False
        # 禁止危险关键字
        if FORBIDDEN_PATTERN.search(sql):
            return False
        return True

    def run_sql(self, db_path: str | Path, sql: str) -> List[dict]:
        if not self._is_safe(sql):
            raise ValueError(f"Unsafe SQL detected: {sql}")

        path = Path(db_path)
        conn = sqlite3.connect(path)
        conn.row_factory = sqlite3.Row
        cur = conn.cursor()
        cur.execute(sql)
        rows = [dict(r) for r in cur.fetchall()]
        conn.close()
        return rows

    def query(self, db_path: str | Path, nl_query: str) -> NL2SQLResult:
        sql = self.generate_sql(nl_query)
        rows = self.run_sql(db_path, sql)
        return NL2SQLResult(sql=sql, rows=rows)


__all__ = ["NL2SQLGenerator", "NL2SQLResult", "TABLE_SCHEMA_TEXT"]
