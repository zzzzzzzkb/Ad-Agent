from __future__ import annotations

"""
Multi-Agent Demo (V2.1): 广告投放策略助手（加入 RePlan 闭环）

在你 V2 的基础上新增：
1) Diagnose -> RePlanner -> Gather -> Synth 的 “replan” 闭环
   - Strategy 不再负责决定是否要工具调研
   - Diagnose 负责：整体诊断 + 信息缺口(gaps) + 是否需要 replan
   - RePlanner 负责：基于 diagnosis 更新 plan（决定是否 web/sql/时间窗/问题改写）
2) 证据累积：sql_history / web_history，Synth 使用累计证据（上次数据 + 下次搜索结果）
3) LangGraph & Fallback Loop 都支持 replan（默认最多 1 轮，防止发散）

运行：
    python -m scripts.multi_agent_demo_v2_1 \
        --question "最近我们针对年轻职场女性人群的投放效果怎么样？应该怎么改？"
"""

import argparse
import concurrent.futures as futures
import dataclasses
import html
import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, TypedDict, Literal, Tuple

import requests

from scripts.ad_metrics_db import DB_PATH, init_db
from src.kg.query_graph import query_knowledge_graph
from src.nlu.nl2sql import NL2SQLGenerator, NL2SQLResult
from src.rag_agent.llm_client import LLMClient


# =============================================================================
# 可选：LangGraph（若没装则自动回退到循环协调器）
# =============================================================================
LANGGRAPH_AVAILABLE = False
try:
    from langgraph.graph import StateGraph, END  # type: ignore

    LANGGRAPH_AVAILABLE = True
except Exception:
    LANGGRAPH_AVAILABLE = False


# =============================================================================
# State / Schema
# =============================================================================

class Plan(TypedDict, total=False):
    time_window_days: int
    audience: str
    metrics_focus: List[str]
    sql_question: str
    use_web_search: bool
    web_search_query: str
    use_kg: bool
    use_sentiment: bool


class FactsSummary(TypedDict, total=False):
    window: str
    audience: str
    kpis: Dict[str, float]
    aggregates: Dict[str, float]
    cuts: List[Dict[str, Any]]
    anomalies: List[str]
    evidence: List[str]
    preview_rows: List[Dict[str, Any]]


class EvaluationResult(TypedDict, total=False):
    pass_gate: bool
    score: float
    issues: List[str]
    rewrite_target: Optional[Literal["strategy", "copy"]]
    rewrite_instructions: str


class TraceEvent(TypedDict, total=False):
    ts: float
    step: str
    latency_ms: int
    note: str


class AgentState(TypedDict, total=False):
    question: str

    # planning
    plan: Plan

    # execution outputs (last round)
    sql_result: Dict[str, Any]               # {"sql":..., "rows":[...]}
    web_search_results: List[Dict[str, str]] # last round results
    kg_answer: str

    # NEW: cumulative evidence across (re)plan rounds
    sql_history: List[Dict[str, Any]]        # [{"round":0,"sql":...,"rows":[...]}...]
    web_history: List[Dict[str, str]]        # deduped by url

    # synthesized facts
    facts_struct: FactsSummary
    facts_summary_text: str

    # NEW: diagnosis & replan control
    diagnosis: Dict[str, Any]
    replan_round: int
    max_replan_rounds: int

    # outputs
    strategy: str
    copies: List[str]
    copy_explanation: str

    # eval / reflexion
    evaluation: EvaluationResult
    rewrite_round: int
    max_rewrite_rounds: int

    # observability
    trace: List[TraceEvent]


# =============================================================================
# Utils
# =============================================================================

def _now() -> float:
    return time.time()


def add_trace(state: AgentState, step: str, t0: float, note: str = "") -> None:
    t1 = _now()
    evt: TraceEvent = {
        "ts": t1,
        "step": step,
        "latency_ms": int((t1 - t0) * 1000),
        "note": note,
    }
    state.setdefault("trace", []).append(evt)


def _extract_json(text: str) -> str:
    """从 LLM 返回文本中抽取 JSON 段。兼容 ```json ...```。"""
    text = (text or "").strip()
    if text.lower().startswith("```json"):
        text = text[7:]
    if text.startswith("```"):
        text = text[3:]
    if text.endswith("```"):
        text = text[:-3]
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("未在文本中找到有效 JSON 片段")
    return text[start : end + 1]


def _safe_float(x: Any) -> Optional[float]:
    try:
        if x is None:
            return None
        if isinstance(x, bool):
            return None
        return float(x)
    except Exception:
        return None


def _aggregate_numeric(rows: List[Dict[str, Any]]) -> Dict[str, float]:
    agg: Dict[str, float] = {}
    for r in rows:
        for k, v in r.items():
            fv = _safe_float(v)
            if fv is None:
                continue
            agg[k] = agg.get(k, 0.0) + fv
    return agg


def _infer_kpis(agg: Dict[str, float]) -> Dict[str, float]:
    def pick(*names: str) -> Optional[float]:
        for n in names:
            if n in agg:
                return agg[n]
        return None

    imp = pick("impressions", "imp", "shows", "views")
    clk = pick("clicks", "click")
    conv = pick("conversions", "conversion", "conv", "orders", "purchases")
    cost = pick("cost", "spend", "expense")
    rev = pick("revenue", "gmv", "sales", "income")

    kpis: Dict[str, float] = {}
    if imp and imp > 0 and clk is not None:
        kpis["CTR"] = clk / imp
    if clk and clk > 0 and conv is not None:
        kpis["CVR"] = conv / clk
    if conv and conv > 0 and cost is not None:
        kpis["CPA"] = cost / conv
    if cost and cost > 0 and rev is not None:
        kpis["ROAS"] = rev / cost
    return kpis


def _detect_cuts(rows: List[Dict[str, Any]], max_cuts: int = 10) -> List[Dict[str, Any]]:
    dim_keys = {"channel", "platform", "campaign", "adgroup", "creative", "audience", "segment", "gender", "age"}
    cuts: List[Dict[str, Any]] = []
    for r in rows:
        if any(k.lower() in dim_keys for k in r.keys()):
            cuts.append(r)
        if len(cuts) >= max_cuts:
            break
    return cuts


def _detect_anomalies(kpis: Dict[str, float], agg: Dict[str, float]) -> List[str]:
    anomalies: List[str] = []
    ctr = kpis.get("CTR")
    cvr = kpis.get("CVR")
    roas = kpis.get("ROAS")
    freq = agg.get("frequency")

    if ctr is not None and ctr < 0.005:
        anomalies.append(f"CTR 偏低（{ctr:.3%}）：创意/定向可能不匹配或素材疲劳。")
    if cvr is not None and cvr < 0.01:
        anomalies.append(f"CVR 偏低（{cvr:.3%}）：落地页/转化链路可能有阻力。")
    if roas is not None and roas < 1.0:
        anomalies.append(f"ROAS < 1（{roas:.2f}）：投产不达标，需优化人群/出价/转化。")
    if freq is not None and freq > 6:
        anomalies.append(f"频次偏高（frequency≈{freq:.2f}）：可能引发反感，建议控频或拓新。")
    return anomalies


# =============================================================================
# Memory（短期 + 总结）
# =============================================================================

@dataclass
class ShortTermMemory:
    max_events: int = 12
    events: List[str] = field(default_factory=list)

    def add(self, text: str) -> None:
        text = (text or "").strip()
        if not text:
            return
        self.events.append(text)
        if len(self.events) > self.max_events:
            self.events = self.events[-self.max_events :]

    def to_bulleted_text(self) -> str:
        if not self.events:
            return ""
        return "\n".join(f"- {e}" for e in self.events)


SUMMARY_SYSTEM_PROMPT = """你是一个帮助多智能体系统做长期记忆总结的助手。
你会接收当前摘要和一个新的事件描述，请输出更新后的简洁摘要（保留对后续决策有用的信息）。
要求：
1. 用 3-6 行中文总结；
2. 重点保留关于用户意图、数据结论、策略方向、文案质量等关键信息；
3. 不要输出多余装饰。
"""

@dataclass
class SummaryMemory:
    llm: LLMClient
    summary: str = ""

    def update(self, new_event: str) -> str:
        new_event = (new_event or "").strip()
        if not new_event:
            return self.summary
        user_prompt = (
            "当前摘要如下（可能为空）：\n"
            f"{self.summary or '（暂无摘要）'}\n\n"
            "新的事件描述：\n"
            f"{new_event}\n\n"
            "请更新成一份面向后续决策的简洁摘要。"
        )
        new_summary = self.llm.complete(system=SUMMARY_SYSTEM_PROMPT, user=user_prompt)
        self.summary = (new_summary or "").strip()
        return self.summary


# =============================================================================
# Agent 0: Planner
# =============================================================================

PLANNER_SYSTEM_PROMPT = """你是 Planner Agent（计划生成器）。
目标：把用户的自然语言问题，改写成一份可执行的结构化计划，用于后续多智能体协作。

请只输出一个 JSON 对象，不要解释文字。
字段要求：
- time_window_days: int（建议 7/14/30 之一）
- audience: string（若用户未明确，请根据问题补全一个合理的人群描述）
- metrics_focus: string list（从 CTR/CVR/CPA/ROAS/Impressions/Clicks/Cost/Revenue 中选）
- sql_question: string（给 NL2SQL 的更清晰问题，需包含时间窗与人群）
- use_web_search: bool
- web_search_query: string（如果 use_web_search 为 true，请给出更具体的检索词）
- use_kg: bool
- use_sentiment: bool（如无真实评论数据可设 false）
"""

class PlannerAgent:
    def __init__(self, llm: Optional[LLMClient] = None) -> None:
        self.llm = llm or LLMClient()

    def __call__(self, state: AgentState) -> AgentState:
        t0 = _now()
        q = state["question"].strip()

        user_prompt = f"用户问题：\n{q}\n\n请输出计划 JSON："
        raw = self.llm.complete(system=PLANNER_SYSTEM_PROMPT, user=user_prompt)

        plan: Plan
        try:
            plan = json.loads(_extract_json(raw))
        except Exception:
            plan = {
                "time_window_days": 30,
                "audience": "目标人群（未明确）",
                "metrics_focus": ["CTR", "CVR", "CPA", "ROAS", "Cost", "Revenue"],
                "sql_question": f"最近30天 {q}",
                "use_web_search": False,
                "web_search_query": "",
                "use_kg": False,
                "use_sentiment": False,
            }

        new_state: AgentState = dict(state)
        new_state["plan"] = plan
        add_trace(new_state, "planner", t0, note=f"time_window_days={plan.get('time_window_days')}, use_web={plan.get('use_web_search')}")
        return new_state


# =============================================================================
# Agent A: Data Analysis（SQL + KG）
# =============================================================================

@dataclass
class DataAnalysisAgent:
    nl2sql: NL2SQLGenerator
    kg_triples_path: Optional[Path] = None

    def __call__(self, state: AgentState) -> AgentState:
        t0 = _now()
        plan = state.get("plan", {})
        sql_question = (plan.get("sql_question") or state["question"]).strip()

        sql_result = self._query_ad_metrics(sql_question)

        kg_answer: Optional[str] = None
        use_kg = bool(plan.get("use_kg"))
        if use_kg and self.kg_triples_path is not None and self.kg_triples_path.exists():
            kg_answer = query_knowledge_graph(
                query="最近提到最多的品牌有哪些？",
                triples_path=str(self.kg_triples_path),
            )

        new_state: AgentState = dict(state)
        new_state["sql_result"] = {"sql": sql_result.sql, "rows": sql_result.rows}

        # NEW: sql_history append
        rr = int(state.get("replan_round") or 0)
        hist = new_state.setdefault("sql_history", [])
        hist.append({"round": rr, "sql": sql_result.sql, "rows": sql_result.rows})

        if kg_answer is not None:
            new_state["kg_answer"] = kg_answer

        add_trace(new_state, "data_agent", t0, note=f"rows={len(sql_result.rows)}, round={rr}")
        return new_state

    def _query_ad_metrics(self, question: str) -> NL2SQLResult:
        return self.nl2sql.query(DB_PATH, question)


# =============================================================================
# Tool: Web Search（轻量解析）
# =============================================================================

def web_search(query: str, max_results: int = 5) -> List[Dict[str, str]]:
    """
    轻量网页搜索：用 Bing HTML 结果做 demo 解析，仅返回 title + url。
    """
    try:
        resp = requests.get(
            "https://www.bing.com/search",
            params={"q": query},
            headers={
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"
                " AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36",
            },
            timeout=8,
        )
        resp.raise_for_status()
    except Exception as e:
        return [{"title": "网页搜索不可用（Bing）", "url": f"error: {e}"}]

    html_text = resp.text
    pattern = re.compile(
        r'<li class="b_algo".*?<h2>\s*<a href="(?P<href>[^\"]+)"[^>]*>(?P<title>.*?)</a>',
        re.S,
    )

    results: List[Dict[str, str]] = []
    for m in pattern.finditer(html_text):
        href = html.unescape(m.group("href"))
        title_raw = m.group("title")
        title = re.sub("<.*?>", "", title_raw)
        title = html.unescape(title).strip()
        if not title:
            continue
        results.append({"title": title, "url": href})
        if len(results) >= max_results:
            break

    if not results:
        return [{"title": f"未检索到结果：{query}", "url": ""}]
    return results


class WebResearchAgent:
    def __call__(self, state: AgentState) -> AgentState:
        t0 = _now()
        plan = state.get("plan", {})
        use_web = bool(plan.get("use_web_search"))
        if not use_web:
            add_trace(state, "web_research_skip", t0, note="use_web_search=false")
            return state

        query = (plan.get("web_search_query") or state["question"]).strip()
        results = web_search(query=query, max_results=5)

        new_state: AgentState = dict(state)
        new_state["web_search_results"] = results

        # NEW: web_history dedup by url
        hist = new_state.setdefault("web_history", [])
        seen = {r.get("url") for r in hist if r.get("url")}
        for r in results:
            u = r.get("url")
            if u and u not in seen:
                hist.append(r)
                seen.add(u)

        add_trace(new_state, "web_research", t0, note=f"query={query}, n={len(results)}")
        return new_state


# =============================================================================
# Agent: Synthesizer（结构化 facts + 面向 LLM 的短摘要）
# =============================================================================

SYNTH_SYSTEM_PROMPT = """你是 Synthesizer Agent，负责把结构化数据汇总成“给策略与文案看的”事实摘要。
请严格基于输入，写一段简洁中文摘要，包含：
- 时间窗、人群
- 核心 KPI（若有）
- 主要异常/机会点（若有）
- 如果有网页检索/知识图谱，也用一句话说明“能支持什么决策”
字数控制在 200-350 字。
"""

class SynthesizerAgent:
    def __init__(self, llm: Optional[LLMClient] = None) -> None:
        self.llm = llm or LLMClient()

    def __call__(self, state: AgentState) -> AgentState:
        t0 = _now()
        plan = state.get("plan", {})

        # NEW: use cumulative SQL rows
        rows: List[Dict[str, Any]] = []
        for item in (state.get("sql_history") or []):
            rows.extend(item.get("rows") or [])
        if not rows:
            rows = (state.get("sql_result") or {}).get("rows") or []

        sql_last = (state.get("sql_result") or {}).get("sql") or ""

        # NEW: use cumulative web
        web_results = state.get("web_history") or state.get("web_search_results") or []
        kg_answer = state.get("kg_answer", "")

        agg = _aggregate_numeric(rows)
        kpis = _infer_kpis(agg)
        cuts = _detect_cuts(rows)
        anomalies = _detect_anomalies(kpis, agg)

        days = int(plan.get("time_window_days") or 30)
        audience = (plan.get("audience") or "未指定人群").strip()

        facts_struct: FactsSummary = {
            "window": f"最近{days}天",
            "audience": audience,
            "kpis": {k: float(v) for k, v in kpis.items()},
            "aggregates": {k: float(v) for k, v in agg.items()},
            "cuts": cuts,
            "anomalies": anomalies,
            "evidence": [],
            "preview_rows": rows[:5],
        }

        # evidence (include last sql + web top + kg)
        if sql_last:
            facts_struct["evidence"].append(f"NL2SQL(last): {sql_last}")
        if web_results:
            top = "; ".join([f"{r.get('title','')}" for r in web_results[:3]])
            facts_struct["evidence"].append(f"WebTop(cum): {top}")
        if kg_answer:
            facts_struct["evidence"].append(f"KG: {kg_answer[:120]}")

        synth_input = {
            "window": facts_struct["window"],
            "audience": facts_struct["audience"],
            "kpis": facts_struct.get("kpis", {}),
            "anomalies": facts_struct.get("anomalies", []),
            "preview_rows": facts_struct.get("preview_rows", []),
            "web_top3": web_results[:3],
            "kg": kg_answer[:400] if kg_answer else "",
            "evidence_count": {
                "sql_rounds": len(state.get("sql_history") or []),
                "web_items": len(web_results),
            },
        }

        user_prompt = "输入数据如下（JSON）：\n" + json.dumps(synth_input, ensure_ascii=False, indent=2)
        facts_text = self.llm.complete(system=SYNTH_SYSTEM_PROMPT, user=user_prompt)

        new_state: AgentState = dict(state)
        new_state["facts_struct"] = facts_struct
        new_state["facts_summary_text"] = (facts_text or "").strip()

        add_trace(new_state, "synthesizer", t0, note=f"kpis={list(kpis.keys())}, anomalies={len(anomalies)}, sql_rounds={len(state.get('sql_history') or [])}")
        return new_state


# =============================================================================
# NEW: Diagnose -> RePlanner（replan 闭环）
# =============================================================================

DIAGNOSE_SYSTEM_PROMPT = """你是 Diagnose Agent。
基于用户问题 + facts_summary_text + facts_struct，输出一个 JSON：
{
  "diagnosis": "一句话总体判断",
  "key_findings": ["..."],
  "gaps": ["还缺什么证据/分维度看什么/需要外部基准吗"],
  "recommended_actions_if_more_data": ["如果补到数据，你会怎么用它"],
  "replan_needed": true/false,
  "suggested_web_queries": ["..."],
  "suggested_sql_question": "更细的SQL问题（可选）",
  "suggested_time_window_days": 7/14/30 (可选)
}
只输出 JSON，不要解释文字。
"""

class DiagnoseAgent:
    def __init__(self, llm: Optional[LLMClient] = None) -> None:
        self.llm = llm or LLMClient()

    def __call__(self, state: AgentState) -> AgentState:
        t0 = _now()
        payload = {
            "question": state.get("question", ""),
            "facts_summary_text": state.get("facts_summary_text", ""),
            "facts_struct": state.get("facts_struct", {}),
            "evidence": (state.get("facts_struct") or {}).get("evidence", []),
        }
        raw = self.llm.complete(
            system=DIAGNOSE_SYSTEM_PROMPT,
            user="输入如下(JSON)：\n" + json.dumps(payload, ensure_ascii=False, indent=2),
        )
        try:
            diagnosis = json.loads(_extract_json(raw))
            diagnosis.setdefault("replan_needed", False)
            diagnosis.setdefault("gaps", [])
            diagnosis.setdefault("suggested_web_queries", [])
        except Exception:
            diagnosis = {
                "replan_needed": False,
                "gaps": ["诊断 JSON 解析失败，默认不 replan。"],
                "suggested_web_queries": [],
            }

        new_state: AgentState = dict(state)
        new_state["diagnosis"] = diagnosis
        add_trace(new_state, "diagnose_agent", t0, note=f"replan={diagnosis.get('replan_needed')}, gaps={len(diagnosis.get('gaps') or [])}")
        return new_state


REPLANNER_SYSTEM_PROMPT = """你是 RePlanner（计划更新器）。
输入：旧 plan + Diagnose JSON + 已有证据（sql/web/kg 简述）。
输出：更新后的 plan JSON（字段同 Planner 的 Plan），用于下一轮 gather。
要求：
- 若诊断显示证据足够：use_web_search=false 且 sql_question 尽量保持不变。
- 若需要补证据：给出更具体的 web_search_query 和/或更细的 sql_question（可按渠道/创意/年龄段等切片）。
只输出 Plan JSON，不要解释文字。
"""

class RePlannerAgent:
    def __init__(self, llm: Optional[LLMClient] = None) -> None:
        self.llm = llm or LLMClient()

    def __call__(self, state: AgentState) -> AgentState:
        t0 = _now()
        plan = state.get("plan", {})
        diagnosis = state.get("diagnosis", {})
        payload = {
            "old_plan": plan,
            "diagnosis": diagnosis,
            "evidence": (state.get("facts_struct") or {}).get("evidence", []),
        }
        raw = self.llm.complete(
            system=REPLANNER_SYSTEM_PROMPT,
            user="输入如下(JSON)：\n" + json.dumps(payload, ensure_ascii=False, indent=2),
        )
        try:
            new_plan = json.loads(_extract_json(raw))
        except Exception:
            new_plan = plan  # 失败就不改

        # 一些小兜底，避免缺字段导致后续 KeyError
        if "use_web_search" not in new_plan:
            new_plan["use_web_search"] = False
        if new_plan.get("use_web_search") and not new_plan.get("web_search_query"):
            # 诊断里有建议就拿建议，否则回退 question
            sug = (diagnosis.get("suggested_web_queries") or [])
            new_plan["web_search_query"] = sug[0] if sug else state.get("question", "")

        new_state: AgentState = dict(state)
        new_state["plan"] = new_plan
        add_trace(new_state, "replanner", t0, note=f"use_web={new_plan.get('use_web_search')}, window={new_plan.get('time_window_days')}")
        return new_state


# =============================================================================
# Agent B: Strategy
# =============================================================================

STRATEGY_SYSTEM_PROMPT = """你是 Agent B，一名资深广告投放策略顾问。
你会阅读事实摘要和结构化指标，结合用户问题输出：
一、整体诊断（好/问题/风险）
二、策略建议（人群/创意/出价预算/节奏/落地页/再营销）
三、下一步 Action List（按优先级 + 预期影响）
四、A/B Test 方向（至少 4 个，包含假设 + 成功指标）
要求：专业但易懂，尽量具体可执行。
"""

class StrategyAgent:
    def __init__(self, llm: Optional[LLMClient] = None) -> None:
        self.llm = llm or LLMClient()

    def __call__(self, state: AgentState) -> AgentState:
        t0 = _now()
        question = state["question"]
        facts_text = state.get("facts_summary_text") or "（暂无事实摘要）"
        facts_struct = state.get("facts_struct") or {}

        rewrite_hint = ""
        ev = state.get("evaluation") or {}
        if ev.get("rewrite_target") == "strategy" and ev.get("rewrite_instructions"):
            rewrite_hint = "\n\n【重写要求（来自 Evaluator）】\n" + ev["rewrite_instructions"]

        user_prompt = (
            f"【用户问题】\n{question}\n\n"
            f"【事实摘要】\n{facts_text}\n\n"
            f"【结构化指标（JSON）】\n{json.dumps(facts_struct, ensure_ascii=False, indent=2)}"
            f"{rewrite_hint}\n\n"
            "请严格按系统要求输出。"
        )

        strategy_text = self.llm.complete(system=STRATEGY_SYSTEM_PROMPT, user=user_prompt)

        new_state: AgentState = dict(state)
        new_state["strategy"] = (strategy_text or "").strip()
        add_trace(new_state, "strategy_agent", t0, note=f"len={len(new_state['strategy'])}")
        return new_state


# =============================================================================
# Agent C: Copywriting
# =============================================================================

COPY_SYSTEM_PROMPT = """你是 Agent C，一名资深中文广告文案策划。
根据用户问题 + 投放策略，产出两版不同风格广告文案：

版本 A（理性/数据向）：
- 标题（<=15字）
- 主文案（2-4句）
- CTA（可选）

版本 B（情绪/故事向）：
- 标题（<=15字）
- 主文案（2-4句）
- CTA（可选）

最后用一段中文解释：
- 为什么这样写
- 分别适合的人群/投放场景
注意：不要输出 JSON，不要夹带英文结构化标签。
"""

class CopywritingAgent:
    def __init__(self, llm: Optional[LLMClient] = None) -> None:
        self.llm = llm or LLMClient()

    def __call__(self, state: AgentState) -> AgentState:
        t0 = _now()
        question = state["question"]
        strategy = state.get("strategy") or "（暂无策略建议）"

        rewrite_hint = ""
        ev = state.get("evaluation") or {}
        if ev.get("rewrite_target") == "copy" and ev.get("rewrite_instructions"):
            rewrite_hint = "\n\n【重写要求（来自 Evaluator）】\n" + ev["rewrite_instructions"]

        user_prompt = (
            f"【用户问题】\n{question}\n\n"
            f"【投放策略（来自 Agent B）】\n{strategy}\n"
            f"{rewrite_hint}\n\n"
            "请按系统提示输出。"
        )

        copy_text = self.llm.complete(system=COPY_SYSTEM_PROMPT, user=user_prompt) or ""
        copies, explanation = self._split_copies(copy_text)

        new_state: AgentState = dict(state)
        new_state["copies"] = copies
        new_state["copy_explanation"] = explanation
        add_trace(new_state, "copy_agent", t0, note=f"copies={len(copies)}")
        return new_state

    def _split_copies(self, text: str) -> Tuple[List[str], str]:
        t = (text or "").strip()
        if not t:
            return (["（文案生成为空）"], "")

        pattern_a = re.compile(r"(版本\s*[AＡ])", re.I)
        pattern_b = re.compile(r"(版本\s*[BＢ])", re.I)

        a_pos = pattern_a.search(t)
        b_pos = pattern_b.search(t)

        if not a_pos or not b_pos:
            return ([t], "（未能自动拆分为两版，建议检查输出格式是否包含“版本 A / 版本 B”。）")

        start_a = a_pos.start()
        start_b = b_pos.start()
        if start_b <= start_a:
            return ([t], "（拆分失败：版本标记顺序异常。）")

        part_a = t[start_a:start_b].strip()
        part_b_and_more = t[start_b:].strip()

        expl_pat = re.compile(r"(解释|说明|设计思路|为什么这样写|思路)", re.I)
        expl = expl_pat.search(part_b_and_more)
        if expl:
            part_b = part_b_and_more[: expl.start()].strip()
            explanation = part_b_and_more[expl.start():].strip()
        else:
            part_b = part_b_and_more
            explanation = "（未检测到独立解释段落；如需更清晰，请在末尾添加“解释：...”）"

        return ([part_a, part_b], explanation)


# =============================================================================
# Evaluator / Critic
# =============================================================================

EVALUATOR_SYSTEM_PROMPT = """你是 Evaluator Agent（质量评估与改写指令生成器）。
目标：判断当前输出是否达标，并在不达标时给出具体可执行的改写指令。

请只输出 JSON，不要解释文字。
字段：
- pass_gate: bool
- score: float（0-10）
- issues: string list（问题列表）
- rewrite_target: "strategy" | "copy" | null
- rewrite_instructions: string（当 pass_gate=false 时必须给出，越具体越好）
"""

class EvaluatorAgent:
    def __init__(self, llm: Optional[LLMClient] = None) -> None:
        self.llm = llm or LLMClient()

    def __call__(self, state: AgentState) -> AgentState:
        t0 = _now()

        rule_fail, rule_issues, rule_target, rule_instr = self._rule_check(state)
        if rule_fail:
            ev: EvaluationResult = {
                "pass_gate": False,
                "score": 3.0,
                "issues": rule_issues,
                "rewrite_target": rule_target,
                "rewrite_instructions": rule_instr,
            }
            new_state: AgentState = dict(state)
            new_state["evaluation"] = ev
            add_trace(new_state, "evaluator_rule_fail", t0, note="; ".join(rule_issues)[:120])
            return new_state

        payload = {
            "question": state.get("question", ""),
            "facts_summary_text": state.get("facts_summary_text", ""),
            "strategy": state.get("strategy", ""),
            "copies": state.get("copies", []),
            "copy_explanation": state.get("copy_explanation", ""),
        }
        user_prompt = "请评估以下输出是否达标（JSON 输入）：\n" + json.dumps(payload, ensure_ascii=False, indent=2)
        raw = self.llm.complete(system=EVALUATOR_SYSTEM_PROMPT, user=user_prompt)

        try:
            ev = json.loads(_extract_json(raw))
            ev.setdefault("pass_gate", True)
            ev.setdefault("score", 8.0)
            ev.setdefault("issues", [])
            ev.setdefault("rewrite_target", None)
            ev.setdefault("rewrite_instructions", "")
        except Exception:
            ev = {
                "pass_gate": True,
                "score": 7.5,
                "issues": ["评估 JSON 解析失败，默认放行。"],
                "rewrite_target": None,
                "rewrite_instructions": "",
            }

        new_state: AgentState = dict(state)
        new_state["evaluation"] = ev
        add_trace(new_state, "evaluator", t0, note=f"pass={ev.get('pass_gate')}, score={ev.get('score')}")
        return new_state

    def _rule_check(self, state: AgentState) -> Tuple[bool, List[str], Optional[Literal["strategy","copy"]], str]:
        issues: List[str] = []
        strategy = (state.get("strategy") or "").strip()
        copies = state.get("copies") or []

        required_heads = ["一、", "二、", "三、", "四、"]
        if not strategy:
            issues.append("策略为空。")
        else:
            missing = [h for h in required_heads if h not in strategy]
            if missing:
                issues.append(f"策略缺少结构小标题：{','.join(missing)}")

        if len(copies) < 2:
            issues.append("文案未拆分为两版（版本 A / 版本 B）。")

        if issues:
            if "文案未拆分为两版" in " ".join(issues):
                target: Optional[Literal["strategy", "copy"]] = "copy"
                instr = (
                    "请严格输出两版文案，明确标注“版本 A”“版本 B”。"
                    "每版必须含：标题<=15字、2-4句主文案、CTA（可选）。"
                    "末尾再写一段解释两版适用人群与场景。"
                )
            else:
                target = "strategy"
                instr = (
                    "请按结构输出：一、整体诊断 二、策略建议 三、Action List 四、A/B Test。"
                    "Action List 要按优先级排序并写预期影响；A/B Test 至少 4 个，每个写假设+成功指标。"
                )
            return True, issues, target, instr

        return False, [], None, ""


# =============================================================================
# Orchestrator：Plan -> Gather -> Synth -> Diagnose -> (RePlan Loop) -> Strategy -> Copy -> Eval -> (Rewrite Loop)
# =============================================================================

@dataclass
class Orchestrator:
    llm: LLMClient
    kg_triples_path: Optional[Path] = None
    max_replan_rounds: int = 1
    max_rewrite_rounds: int = 2

    # agents
    planner: PlannerAgent = field(init=False)
    replanner: RePlannerAgent = field(init=False)
    diagnose_agent: DiagnoseAgent = field(init=False)

    data_agent: DataAnalysisAgent = field(init=False)
    web_agent: WebResearchAgent = field(init=False)
    synth: SynthesizerAgent = field(init=False)
    strategy_agent: StrategyAgent = field(init=False)
    copy_agent: CopywritingAgent = field(init=False)
    evaluator: EvaluatorAgent = field(init=False)

    # memory
    short_mem: ShortTermMemory = field(default_factory=ShortTermMemory)
    summary_mem: SummaryMemory = field(init=False)

    def __post_init__(self) -> None:
        self.planner = PlannerAgent(self.llm)
        self.replanner = RePlannerAgent(self.llm)
        self.diagnose_agent = DiagnoseAgent(self.llm)

        self.data_agent = DataAnalysisAgent(nl2sql=NL2SQLGenerator(), kg_triples_path=self.kg_triples_path)
        self.web_agent = WebResearchAgent()
        self.synth = SynthesizerAgent(self.llm)
        self.strategy_agent = StrategyAgent(self.llm)
        self.copy_agent = CopywritingAgent(self.llm)
        self.evaluator = EvaluatorAgent(self.llm)
        self.summary_mem = SummaryMemory(llm=self.llm)

    # ---------- Graph version (LangGraph) ----------
    def run_with_langgraph(self, question: str) -> AgentState:
        if not LANGGRAPH_AVAILABLE:
            return self.run_fallback_loop(question)

        def node_planner(s: AgentState) -> AgentState:
            self.short_mem.add(f"收到问题：{s['question']}")
            self.summary_mem.update(f"用户问题：{s['question']}")
            return self.planner(s)

        def node_gather(s: AgentState) -> AgentState:
            t0 = _now()

            def run_data() -> AgentState:
                return self.data_agent(s)

            def run_web() -> AgentState:
                return self.web_agent(s)

            new_state = dict(s)
            with futures.ThreadPoolExecutor(max_workers=2) as ex:
                fs = [ex.submit(run_data), ex.submit(run_web)]
                for f in futures.as_completed(fs):
                    out = f.result()
                    new_state.update(out)

            add_trace(new_state, "gather_parallel", t0, note="data+web")
            return new_state

        def node_synth(s: AgentState) -> AgentState:
            return self.synth(s)

        def node_diagnose(s: AgentState) -> AgentState:
            return self.diagnose_agent(s)

        def node_replan(s: AgentState) -> AgentState:
            # increment replan_round and update plan
            out = dict(s)
            out["replan_round"] = int(out.get("replan_round") or 0) + 1
            out = self.replanner(out)
            return out

        def node_strategy(s: AgentState) -> AgentState:
            return self.strategy_agent(s)

        def node_copy(s: AgentState) -> AgentState:
            return self.copy_agent(s)

        def node_eval_with_counter(s: AgentState) -> AgentState:
            out = self.evaluator(s)
            ev2 = out.get("evaluation") or {}
            if ev2.get("pass_gate") is False:
                out["rewrite_round"] = int(out.get("rewrite_round") or 0) + 1
            return out

        def node_replan_router(s: AgentState) -> str:
            d = s.get("diagnosis") or {}
            rr = int(s.get("replan_round") or 0)
            max_rr = int(s.get("max_replan_rounds") or self.max_replan_rounds)
            if d.get("replan_needed") and rr < max_rr:
                return "replan"
            return "strategy"

        def node_reflexion_router(s: AgentState) -> str:
            ev = s.get("evaluation") or {}
            rr = int(s.get("rewrite_round") or 0)
            max_rr = int(s.get("max_rewrite_rounds") or self.max_rewrite_rounds)

            if ev.get("issues"):
                self.short_mem.add("Critique: " + "; ".join(ev["issues"]))
                self.summary_mem.update("评估问题：" + "; ".join(ev["issues"]))

            if ev.get("pass_gate") is True:
                return "end"
            if rr < max_rr and ev.get("rewrite_target") in ("strategy", "copy"):
                return ev["rewrite_target"]
            return "end"

        graph = StateGraph(AgentState)
        graph.add_node("planner", node_planner)
        graph.add_node("gather", node_gather)
        graph.add_node("synth", node_synth)
        graph.add_node("diagnose", node_diagnose)
        graph.add_node("replan", node_replan)
        graph.add_node("strategy", node_strategy)
        graph.add_node("copy", node_copy)
        graph.add_node("eval", node_eval_with_counter)

        graph.set_entry_point("planner")
        graph.add_edge("planner", "gather")
        graph.add_edge("gather", "synth")
        graph.add_edge("synth", "diagnose")

        # NEW: diagnose -> (replan or strategy)
        graph.add_conditional_edges(
            "diagnose",
            node_replan_router,
            {"replan": "replan", "strategy": "strategy"},
        )

        # replan -> gather -> synth -> diagnose (loop)
        graph.add_edge("replan", "gather")
        graph.add_edge("strategy", "copy")
        graph.add_edge("copy", "eval")

        graph.add_conditional_edges(
            "eval",
            node_reflexion_router,
            {"strategy": "strategy", "copy": "copy", "end": END},
        )

        compiled = graph.compile()

        init_state: AgentState = {
            "question": question,
            "rewrite_round": 0,
            "max_rewrite_rounds": self.max_rewrite_rounds,
            "replan_round": 0,
            "max_replan_rounds": self.max_replan_rounds,
            "sql_history": [],
            "web_history": [],
            "trace": [],
        }

        final_state = compiled.invoke(init_state)
        final_state.setdefault("trace", []).append({
            "ts": _now(),
            "step": "memory_snapshot",
            "latency_ms": 0,
            "note": f"short_mem={len(self.short_mem.events)} events; summary_len={len(self.summary_mem.summary)}",
        })
        return final_state

    # ---------- Fallback loop version ----------
    def run_fallback_loop(self, question: str) -> AgentState:
        state: AgentState = {
            "question": question,
            "rewrite_round": 0,
            "max_rewrite_rounds": self.max_rewrite_rounds,
            "replan_round": 0,
            "max_replan_rounds": self.max_replan_rounds,
            "sql_history": [],
            "web_history": [],
            "trace": [],
        }

        self.short_mem = ShortTermMemory()
        self.summary_mem.summary = ""

        self.short_mem.add(f"收到问题：{question}")
        self.summary_mem.update(f"用户问题：{question}")

        # 1) Plan
        state = self.planner(state)

        # 2) Gather (data + web)
        t0 = _now()
        with futures.ThreadPoolExecutor(max_workers=2) as ex:
            f_data = ex.submit(self.data_agent, state)
            f_web = ex.submit(self.web_agent, state)
            out_data = f_data.result()
            out_web = f_web.result()
        state.update(out_data)
        state.update(out_web)
        add_trace(state, "gather_parallel", t0, note="fallback data+web")

        # 3) Synth
        state = self.synth(state)

        # 4) Diagnose
        state = self.diagnose_agent(state)

        # 5) RePlan loop (最多 max_replan_rounds 轮)
        for _ in range(int(state.get("max_replan_rounds") or self.max_replan_rounds)):
            diag = state.get("diagnosis") or {}
            if not diag.get("replan_needed"):
                break

            rr = int(state.get("replan_round") or 0)
            max_rr = int(state.get("max_replan_rounds") or self.max_replan_rounds)
            if rr >= max_rr:
                break

            # replan_round +1, update plan
            state["replan_round"] = rr + 1
            state = self.replanner(state)

            # gather again
            t1 = _now()
            with futures.ThreadPoolExecutor(max_workers=2) as ex:
                f_data = ex.submit(self.data_agent, state)
                f_web = ex.submit(self.web_agent, state)
                out_data = f_data.result()
                out_web = f_web.result()
            state.update(out_data)
            state.update(out_web)
            add_trace(state, "gather_parallel", t1, note=f"replan_round={state['replan_round']} data+web")

            # synth again with cumulative evidence
            state = self.synth(state)

            # diagnose again (可选，但能决定是否继续 replan)
            state = self.diagnose_agent(state)

        # 6) Strategy + Copy + Eval + Rewrite loop
        for _ in range(self.max_rewrite_rounds + 1):
            state = self.strategy_agent(state)
            state = self.copy_agent(state)
            state = self.evaluator(state)

            ev = state.get("evaluation") or {}
            if ev.get("issues"):
                self.short_mem.add("Critique: " + "; ".join(ev["issues"]))
                self.summary_mem.update("评估问题：" + "; ".join(ev["issues"]))

            if ev.get("pass_gate") is True:
                break

            rr = int(state.get("rewrite_round") or 0)
            if rr >= self.max_rewrite_rounds:
                break

            target = ev.get("rewrite_target")
            state["rewrite_round"] = rr + 1

            if target == "strategy":
                state = self.strategy_agent(state)
            elif target == "copy":
                state = self.copy_agent(state)
            else:
                break

        state.setdefault("trace", []).append({
            "ts": _now(),
            "step": "memory_snapshot",
            "latency_ms": 0,
            "note": f"short_mem={len(self.short_mem.events)} events; summary_len={len(self.summary_mem.summary)}",
        })
        return state

    def run(self, question: str) -> AgentState:
        if LANGGRAPH_AVAILABLE:
            return self.run_with_langgraph(question)
        return self.run_fallback_loop(question)


# =============================================================================
# CLI
# =============================================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Multi-Agent 广告投放策略助手 Demo（V2.1, with RePlan）")
    parser.add_argument(
        "--question",
        type=str,
        default="最近我们针对年轻职场女性人群的投放效果怎么样？应该怎么改？",
        help="用户的自然语言问题。",
    )
    parser.add_argument(
        "--kg-triples-path",
        type=str,
        default=str(
            Path(__file__).resolve().parent.parent
            / "data"
            / "processed"
            / "kg_triples_amazon_head500.jsonl"
        ),
        help="可选的知识图谱三元组 JSONL 文件路径。",
    )
    parser.add_argument(
        "--max-replan-rounds",
        type=int,
        default=1,
        help="Diagnose 指示需要补证据时，最多 replan 轮数（默认 1）。",
    )
    parser.add_argument(
        "--max-rewrite-rounds",
        type=int,
        default=2,
        help="Evaluator 不通过时最多重写轮数（默认 2）。",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    init_db(str(DB_PATH))

    kg_triples_path = Path(args.kg_triples_path)
    orchestrator = Orchestrator(
        llm=LLMClient(),
        kg_triples_path=kg_triples_path,
        max_replan_rounds=args.max_replan_rounds,
        max_rewrite_rounds=args.max_rewrite_rounds,
    )

    final_state = orchestrator.run(args.question)

    print("=" * 80)
    print("用户问题：", args.question)
    print("LangGraph 可用：", LANGGRAPH_AVAILABLE)
    print("=" * 80)

    print("\n[Plan]")
    print(json.dumps(final_state.get("plan", {}), ensure_ascii=False, indent=2))

    print("\n[RePlan Diagnosis]")
    print(json.dumps(final_state.get("diagnosis", {}), ensure_ascii=False, indent=2))

    print("\n[FactsSummaryText]")
    print(final_state.get("facts_summary_text", "(无)"))

    print("\n[Strategy]")
    print(final_state.get("strategy", "(无)"))

    print("\n[Copies]")
    copies = final_state.get("copies") or []
    if len(copies) == 1:
        print(copies[0])
    else:
        for i, c in enumerate(copies, 1):
            print(f"\n--- Copy {i} ---\n{c}")

    print("\n[Copy Explanation]")
    print(final_state.get("copy_explanation", "(无)"))

    print("\n[Evaluation]")
    print(json.dumps(final_state.get("evaluation", {}), ensure_ascii=False, indent=2))

    print("\n[Trace]")
    for e in final_state.get("trace", []):
        ts = e.get("ts")
        step = e.get("step")
        lat = e.get("latency_ms")
        note = e.get("note", "")
        print(f"- {ts:.0f} | {step:18s} | {lat:4d} ms | {note}")


if __name__ == "__main__":
    main()
