from typing import List

from .build_graph import MarketingKnowledgeGraph


# 简单的全局单例，实际部署时可改为注入
_kg_instance: MarketingKnowledgeGraph | None = None


def load_kg(triples_path: str) -> MarketingKnowledgeGraph:
    global _kg_instance
    if _kg_instance is None:
        _kg_instance = MarketingKnowledgeGraph.from_jsonl(triples_path)
    return _kg_instance


def format_top_brands_answer(brands: List[tuple[str, int]]) -> str:
    if not brands:
        return "当前知识图谱中还没有品牌信息。"
    lines = ["最近提到最多的品牌有："]
    for name, count in brands:
        lines.append(f"- {name}：共 {count} 次相关提及/评价")
    return "\n".join(lines)


def format_negative_examples_answer(brand: str, snippets: List[str]) -> str:
    if not snippets:
        return f"暂未在知识图谱中发现品牌 {brand} 的负向评论。"
    lines = [f"品牌 {brand} 的典型负向评论片段："]
    for i, s in enumerate(snippets, 1):
        lines.append(f"{i}. {s}")
    return "\n".join(lines)


def extract_brand_from_query(query: str, candidate_brands: List[str]) -> str | None:
    # 最简单的实现：从候选品牌列表里做子串匹配
    query_lower = query.lower()
    for b in candidate_brands:
        if b and b.lower() in query_lower:
            return b
    return None


def query_knowledge_graph(query: str, triples_path: str) -> str:
    """高层封装：根据自然语言问题，调用 KG 查询并返回文本答案。

    参数：
    - query: 用户自然语言问题
    - triples_path: 预构建三元组 JSONL 文件路径
    """

    kg = load_kg(triples_path)

    q = query.strip()
    q_lower = q.lower()

    # 1. Top brands 查询
    if "提到最多" in q or "最常被提到" in q or "top" in q_lower:
        top = kg.get_top_brands(limit=10)
        return format_top_brands_answer(top)

    # 从图中收集候选品牌名称
    candidate_brands: List[str] = []
    for node, data in kg.graph.nodes(data=True):
        if data.get("type") == "brand":
            candidate_brands.append(str(node))

    # 2. 品牌负向情绪查询
    if "负向" in q or "差评" in q or "差" in q:
        brand = extract_brand_from_query(q, candidate_brands)
        if not brand:
            return "请在问题中包含具体品牌名称，例如：对 Sony 的差评有哪些？"
        neg = kg.get_negative_sentences_for_brand(brand, limit=20)
        return format_negative_examples_answer(brand, neg)

    # 兜底：返回一个简要说明
    return (
        "当前知识图谱主要支持：\n"
        "1. 询问最近提到最多的品牌，例如：最近提到最多的品牌有哪些？\n"
        "2. 询问某个品牌的负向评论，例如：对 Sony 的差评有哪些？"
    )
