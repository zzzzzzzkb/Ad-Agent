from __future__ import annotations

"""Simple multi-agent demo: 广告投放策略助手

Agent A: 数据分析 Agent
- 调用 NL2SQL / 知识图谱 / 情绪分析，负责查事实 & 做基础数据解读

Agent B: 营销策略 Agent
- 根据数据/洞察，给出「问题诊断 + 策略建议 + 下一步动作」

Agent C: 文案 Agent
- 根据策略生成两版不同风格的广告文案，并解释这样写的原因

流程说明（用 LangChain 串联三个 Agent 的对话流程）：
1. 用户输入问题，如："最近我们针对 XX 人群的投放效果怎么样？应该怎么改？"
2. Agent A：
   - 使用 NL2SQL + SQLite 广告指标库，查询最近一段时间的投放表现
   - 可选：查询知识图谱中最近提到较多的品牌
   - 可选：对几条示例用户评论做情绪分析
   - 输出结构化的 "facts_summary" 供后续 Agent 使用
3. Agent B：
   - 读取用户提问 + facts_summary
   - 以资深投放策略顾问视角，输出诊断和可执行的优化建议
4. Agent C：
   - 读取用户提问 + Agent B 的策略
   - 生成两版不同风格（例如：理性数据向 / 情绪共鸣向）的广告文案，并用中文解释设计思路

运行方式：
    python -m scripts.multi_agent_demo \
        --question "最近我们针对年轻职场女性人群的投放效果怎么样？应该怎么改？"

(确保已安装 requirements.txt 中的依赖，并配置好 QIANFAN_API_KEY 等环境变量。)
"""

import argparse
import json
import html
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, TypedDict

import requests
from langchain_core.runnables import RunnableLambda

from scripts.ad_metrics_db import DB_PATH, init_db
from src.kg.query_graph import query_knowledge_graph
from src.nlu.nl2sql import NL2SQLGenerator, NL2SQLResult
from src.rag_agent.llm_client import LLMClient
from src.text_analysis.sentiment import HFSentimentAnalyzer


# ---------------------------------------------------------------------------
# LangGraph 状态定义
# ---------------------------------------------------------------------------


class AgentState(TypedDict, total=False):
    """跨 Agent 共享的对话/上下文状态。

    - question: 原始用户问题
    - sql_result: NL2SQL 的结果对象（转成 dict 保存）
    - facts_summary: Agent A 汇总后的数据/事实说明
    - strategy: Agent B 给出的策略建议
    - copies: Agent C 生成的文案列表
    - copy_explanation: 对两版文案设计思路的说明
    """

    question: str
    sql_result: Dict[str, Any]
    facts_summary: str
    strategy: str
    copies: List[str]
    copy_explanation: str
    web_search_results: str


# ---------------------------------------------------------------------------
# 简单 Memory 实现：短期记忆 + 总结记忆
# ---------------------------------------------------------------------------


@dataclass
class ShortTermMemory:
    """短期记忆：保存最近若干条思考和观察，用于 ReAct 规划。"""

    max_events: int = 10
    events: List[str] = field(default_factory=list)

    def add(self, text: str) -> None:
        text = text.strip()
        if not text:
            return
        self.events.append(text)
        if len(self.events) > self.max_events:
            # 只保留最近 max_events 条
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
3. 不要重复无关细节，不要输出列表符号以外的多余装饰。
"""


@dataclass
class SummaryMemory:
    """总结记忆：基于 LLM 的摘要，用于跨多步整合关键信息。"""

    llm: LLMClient
    summary: str = ""

    def update(self, new_event: str) -> str:
        new_event = new_event.strip()
        if not new_event:
            return self.summary

        user_prompt = (
            "当前摘要如下（可能为空）：\n" f"{self.summary or '（暂无摘要）'}\n\n" "新的事件描述：\n" f"{new_event}\n\n" "请更新成一份面向后续决策的简洁摘要。"
        )

        new_summary = self.llm.complete(
            system=SUMMARY_SYSTEM_PROMPT,
            user=user_prompt,
        )
        self.summary = new_summary.strip()
        return self.summary


# ---------------------------------------------------------------------------
# Agent A: 数据分析 Agent
# ---------------------------------------------------------------------------


@dataclass
class DataAnalysisAgent:
    nl2sql: NL2SQLGenerator
    kg_triples_path: Optional[Path] = None

    def __call__(self, state: AgentState) -> AgentState:
        """执行数据分析 Agent 的完整流程，并更新共享状态。"""

        question = state["question"].strip()

        # 1) 调用 NL2SQL + SQLite 广告指标库
        sql_result = self._query_ad_metrics(question)

        # 2) 可选：调用知识图谱（如果本地有三元组文件）
        kg_answer: Optional[str] = None
        if self.kg_triples_path is not None and self.kg_triples_path.exists():
            kg_answer = query_knowledge_graph(
                query="最近提到最多的品牌有哪些？",
                triples_path=str(self.kg_triples_path),
            )

        # 3) 可选：对几条示例用户评论做情绪分析
        sentiment_summary = self._run_sentiment_analysis()

        # 4) 汇总成给下游 Agent 使用的文本说明
        facts_summary = self._format_facts_summary(
            question=question,
            sql_result=sql_result,
            kg_answer=kg_answer,
            sentiment_summary=sentiment_summary,
        )

        new_state: AgentState = dict(state)
        new_state["sql_result"] = {
            "sql": sql_result.sql,
            "rows": sql_result.rows,
        }
        new_state["facts_summary"] = facts_summary
        return new_state

    def _query_ad_metrics(self, question: str) -> NL2SQLResult:
        result = self.nl2sql.query(DB_PATH, question)
        return result

    # def _run_sentiment_analysis(self) -> str:
    #     example_feedback = [
    #         "最近看到的广告创意有点老套，看完没什么感觉。",
    #         "这次的视频广告非常有代入感，看完就想下单。",
    #         "频次有点高了，刷短视频总能看到同一个广告，有点烦。",
    #     ]

    #     try:
    #         analyzer = HFSentimentAnalyzer()
    #         labels = analyzer.predict(example_feedback)
    #     except Exception as e:  # pragma: no cover - demo 友好兜底
    #         return f"情绪分析模型暂时不可用，原因：{e}"

    #     lines: List[str] = ["示例用户评论情绪分析："]
    #     for text, label in zip(example_feedback, labels):
    #         lines.append(f"- [{label}]: {text}")
    #     return "\n".join(lines)
    def _run_sentiment_analysis(self) -> str:
    # 为了避免在无法访问 huggingface.co 时长时间重试，这里直接返回一个占位说明。
        return "（已跳过情绪分析：当前环境无法访问 HuggingFace，不影响主流程演示。）"

    def _format_facts_summary(
        self,
        question: str,
        sql_result: NL2SQLResult,
        kg_answer: Optional[str],
        sentiment_summary: str,
    ) -> str:
        lines: List[str] = []
        lines.append("[数据分析 Agent A 汇总结果]")
        lines.append(f"用户问题：{question}")
        lines.append("")
        lines.append("一、广告投放数据（来自 NL2SQL + ad_metrics 数据库）")
        lines.append(f"生成的 SQL：{sql_result.sql}")
        lines.append(f"返回行数：{len(sql_result.rows)}，前 5 行示例：")

        for row in sql_result.rows[:5]:
            # 简单地把每行 dict 打平输出
            pretty = ", ".join(f"{k}={v}" for k, v in row.items())
            lines.append(f"- {pretty}")

        lines.append("")

        if kg_answer is not None:
            lines.append("二、用户/品牌舆情（来自知识图谱）")
            lines.append(kg_answer)
            lines.append("")

        if sentiment_summary:
            lines.append("三、示例用户评论情绪分析")
            lines.append(sentiment_summary)

        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Agent B: 营销策略 Agent
# ---------------------------------------------------------------------------


STRATEGY_SYSTEM_PROMPT = """你是 Agent B，一名资深广告投放策略顾问。
你会阅读数据分析 Agent 提供的事实总结（包含投放数据、品牌舆情、用户情绪等），
结合用户的问题，从专业营销视角给出：
1）当前投放表现的诊断（哪里好/哪里有问题）；
2）可以落地执行的优化策略；
3）未来 1-2 周可以尝试的小实验或 A/B Test 方向。
回答请使用清晰的小标题和条目列表，语言风格专业但易懂。
"""


class StrategyAgent:
    def __init__(self, llm: Optional[LLMClient] = None) -> None:
        self.llm = llm or LLMClient()

    def __call__(self, state: AgentState) -> AgentState:
        question = state["question"]
        facts_summary = state.get(
            "facts_summary",
            "（当前没有来自 Agent A 的数据总结，请结合用户问题和常识给出建议。）",
        )

        user_prompt = (
            "下面是用户问题和数据分析 Agent A 给出的事实总结。\n"
            "请基于这些信息，从广告投放策略角度，输出你的专业建议。\n\n"
            f"【用户问题】\n{question}\n\n"
            f"【数据与洞察（来自 Agent A）】\n{facts_summary}\n\n"
            "请按照以下结构输出：\n"
            "一、整体诊断\n二、策略建议（从人群、创意、出价/预算、投放节奏等维度展开）\n三、下一步可执行的 Action List\n四、可以尝试的 A/B Test 方向\n"
        )

        strategy_text = self.llm.complete(
            system=STRATEGY_SYSTEM_PROMPT,
            user=user_prompt,
        )

        new_state: AgentState = dict(state)
        new_state["strategy"] = strategy_text
        return new_state


# ---------------------------------------------------------------------------
# Agent C: 文案 Agent
# ---------------------------------------------------------------------------


COPY_SYSTEM_PROMPT = """你是 Agent C，一名资深中文广告文案策划。
你的任务：根据 Agent B 提供的投放策略，把抽象的策略转成具体可用的广告文案。\n
要求：
1. 输出【两版】不同风格的广告文案，可以理解为两个方向的创意：\n   - 版本 A：偏理性/数据感，突出产品价值与效果；\n   - 版本 B：偏情绪/故事感，突出共鸣与场景。\n2. 每个版本需包含：\n   - 标题（15 字以内）；\n   - 主文案（2-4 句）；\n   - 可选的行动号召（CTA）文案。\n3. 在最后简单解释：为什么这样写、分别适合什么人群或投放场景。\n4. 全程使用中文回答，不要输出 JSON。\n"""


class CopywritingAgent:
    def __init__(self, llm: Optional[LLMClient] = None) -> None:
        self.llm = llm or LLMClient()

    def __call__(self, state: AgentState) -> AgentState:
        question = state["question"]
        strategy = state.get(
            "strategy",
            "（当前没有来自 Agent B 的策略建议，如有需要请结合用户问题自行补全。）",
        )

        user_prompt = (
            "下面是用户的问题以及 Agent B 给出的投放策略建议。\n"
            "请基于这些内容，产出两版不同风格的广告文案，并在最后解释设计思路。\n\n"
            f"【用户问题】\n{question}\n\n"
            f"【投放策略（来自 Agent B）】\n{strategy}\n\n"
            "请严格按照系统提示中的要求输出。\n"
        )

        copy_text = self.llm.complete(
            system=COPY_SYSTEM_PROMPT,
            user=user_prompt,
        )

        new_state: AgentState = dict(state)
        # 这里为了简单起见，直接把整段输出视作一个整体结果
        new_state["copies"] = [copy_text]
        new_state["copy_explanation"] = (
            "文案 Agent 已在文末包含设计思路和适用场景说明。"
        )
        return new_state


# ---------------------------------------------------------------------------
# Web 搜索工具（作为一个简单的外部信息来源）
# ---------------------------------------------------------------------------


def web_search(query: str, max_results: int = 3) -> str:
    """简单网页搜索工具。

    说明：
    - 为了 demo，使用 DuckDuckGo 的 HTML 搜索结果页面做轻量解析；
    - 仅返回若干条 "标题 + URL"，不抓取网页正文内容。
    """

    try:
        resp = requests.get(
            "https://duckduckgo.com/html/",
            params={"q": query},
            timeout=8,
        )
        resp.raise_for_status()
    except Exception as e:  # pragma: no cover - 网络异常时兜底
        return f"网页搜索暂时不可用，原因：{e}"

    html_text = resp.text

    # 非严格 HTML 解析：仅通过正则抓取结果标题和链接
    pattern = re.compile(
        r'<a[^>]+class="result__a"[^>]*href="(?P<href>[^"]+)"[^>]*>'
        r"(?P<title>.*?)" "</a>",
        re.S,
    )

    results = []
    for match in pattern.finditer(html_text):
        href = html.unescape(match.group("href"))
        title_raw = match.group("title")
        title = re.sub("<.*?>", "", title_raw)
        title = html.unescape(title).strip()
        if not title:
            continue
        results.append((title, href))
        if len(results) >= max_results:
            break

    if not results:
        return f"未能从搜索引擎获取到关于「{query}」的结果摘要。"

    lines = [f"关于「{query}」的网页搜索结果（最多 {max_results} 条）："]
    for idx, (title, href) in enumerate(results, 1):
        lines.append(f"{idx}. {title} - {href}")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 使用 LangChain 串联三个 Agent（顺序 runnable pipeline）
# ---------------------------------------------------------------------------


def build_chain(kg_triples_path: Optional[Path] = None) -> RunnableLambda:
    """构建一个简单的线性多 Agent 工作流：A -> B -> C。

    返回值是一个 LangChain Runnable，可以直接 .invoke(state)。
    """

    nl2sql = NL2SQLGenerator()
    data_agent = DataAnalysisAgent(nl2sql=nl2sql, kg_triples_path=kg_triples_path)
    strategy_agent = StrategyAgent()
    copy_agent = CopywritingAgent()

    chain: RunnableLambda = RunnableLambda(data_agent) | RunnableLambda(
        strategy_agent
    ) | RunnableLambda(copy_agent)

    return chain


# ---------------------------------------------------------------------------
# 协调者 Agent：根据用户问题，决定调用哪些子 Agent / 工具
# ---------------------------------------------------------------------------


PLAN_SYSTEM_PROMPT = """你是一个多智能体系统中的“协调者 Agent”。
你可以调用以下能力：
- Agent A（data_agent）：查询广告投放数据、知识图谱、情绪分析并给出事实总结；
- Agent B（strategy_agent）：根据事实总结给出营销策略与下一步行动建议；
- Agent C（copy_agent）：根据策略和问题生成两版不同风格的广告文案；
- WebSearch（web_search）：在互联网上搜索与问题相关的行业/竞品信息。

你的任务：
根据用户的问题，决定本轮需要调用哪些能力，以及是否需要先做网页搜索补充信息。

请只输出一个 JSON 对象，不要输出任何解释性文字。
JSON 字段说明：
- use_data_agent: bool
- use_strategy_agent: bool
- use_copy_agent: bool
- use_web_search: bool
- web_search_query: string（如果为空则默认使用用户原始问题）

示例：
{"use_data_agent": true, "use_strategy_agent": true, "use_copy_agent": true, "use_web_search": false, "web_search_query": ""}
"""


REACT_PLAN_SYSTEM_PROMPT = """你是一个多智能体系统中的“协调者 Agent”，采用 ReAct 模式进行推理与决策。
可用工具：
- data_agent：查询广告投放数据、知识图谱、情绪分析并给出事实总结；
- strategy_agent：根据事实总结给出营销策略与下一步行动建议；
- copy_agent：根据策略和问题生成两版不同风格的广告文案；
- web_search：在互联网上搜索与问题相关的行业/竞品信息；
- finish：认为当前信息已经足够，结束本轮协作。

你会综合「用户问题、当前共享状态、短期记忆、总结记忆」思考下一步应该调用哪个工具，或直接结束。

请只输出一个 JSON 对象，不要输出任何解释性文字。
JSON 字段说明：
- thought: string，本轮你的思考过程（会写入短期记忆）；
- action: string，必须是 ["data_agent", "strategy_agent", "copy_agent", "web_search", "finish"] 之一；
- web_search_query: string，当 action 为 "web_search" 时使用，否则可以为空字符串；
- question_override: string，如需改写用户问题供后续 Agent 使用时填写，否则为空字符串；
- critique: string，可选字段，用于对上一轮结果进行评价或指出需要修正的地方，没有可以写空字符串。

示例：
{
    "thought": "需要先看最近 30 天的投放数据，然后再做策略和文案。",
    "action": "data_agent",
    "web_search_query": "",
    "question_override": "最近 30 天针对 XX 人群的广告投放效果如何？",
    "critique": "当前还没有任何数据分析结果，需要先补齐。"
}
"""


def _extract_json(text: str) -> str:
    """从 LLM 返回的文本中抽取 JSON 片段。"""

    text = text.strip()
    # 处理 ```json ... ``` 包裹的情况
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


@dataclass
class CoordinatorAgent:
    """协调者 Agent：基于 ReAct + Memory 规划子 Agent / 工具调用。

    能力：
    - 使用 ReAct 风格的 LLM 规划多步调用序列；
    - 维护短期记忆（最近若干思考与观察）和总结记忆；
    - 基于中间结果评估是否继续调用数据分析 / 策略 / 文案 Agent。
    """

    data_agent: DataAnalysisAgent
    strategy_agent: StrategyAgent
    copy_agent: CopywritingAgent
    llm: LLMClient
    max_steps: int = 5
    short_term_memory: ShortTermMemory = field(default_factory=ShortTermMemory)
    summary_memory: Optional[SummaryMemory] = None

    def __post_init__(self) -> None:
        # 默认使用与协调者相同的 LLM 做总结记忆
        if self.summary_memory is None:
            self.summary_memory = SummaryMemory(llm=self.llm)

    def plan(self, question: str) -> Dict[str, Any]:
        """（保留的简单规划接口）基于用户问题决定是否走完整链路。

        兼容旧逻辑：当需要简单链路时仍可调用；当前 __call__ 使用 ReAct 规划。
        """

        user_prompt = f"用户问题：\n{question}\n\n请根据以上说明输出调用计划的 JSON："
        raw = self.llm.complete(system=PLAN_SYSTEM_PROMPT, user=user_prompt)
        try:
            json_str = _extract_json(raw)
            plan = json.loads(json_str)
        except Exception:
            plan = {
                "use_data_agent": True,
                "use_strategy_agent": True,
                "use_copy_agent": True,
                "use_web_search": False,
                "web_search_query": "",
            }
        return plan

    def _build_react_plan(self, question: str, state: AgentState) -> Dict[str, Any]:
        """构建单步 ReAct 计划：让 LLM 决定下一步 action。"""

        short_mem = self.short_term_memory.to_bulleted_text()
        summary = self.summary_memory.summary if self.summary_memory is not None else ""

        state_keys = ", ".join(state.keys()) if state else "（暂无）"
        user_prompt = (
            "用户问题：\n"
            f"{question}\n\n"
            "当前短期记忆：\n"
            f"{short_mem or '（暂无）'}\n\n"
            "当前总结记忆：\n"
            f"{summary or '（暂无）'}\n\n"
            "当前可用状态字段：\n"
            f"{state_keys}\n\n"
            "请根据上述信息，输出下一步 ReAct 计划对应的 JSON。"
        )

        raw = self.llm.complete(system=REACT_PLAN_SYSTEM_PROMPT, user=user_prompt)
        try:
            json_str = _extract_json(raw)
            plan = json.loads(json_str)
        except Exception:
            # 兜底：解析失败时直接结束，避免死循环
            plan = {
                "thought": "解析规划 JSON 失败，选择结束本轮协作。",
                "action": "finish",
                "web_search_query": "",
                "question_override": "",
                "critique": "",
            }
        return plan

    def __call__(self, question: str) -> AgentState:
        """基于 ReAct + Memory 的动态多步协调流程。

        - 每一步由 LLM 输出 thought + action；
        - 调用相应子 Agent / 工具，并写入短期/总结记忆；
        - LLM 可以根据中间结果决定是否继续查询数据、重做策略或生成/修正文案。
        """

        # 初始化共享状态与记忆
        state: AgentState = {"question": question}
        self.short_term_memory = ShortTermMemory()
        if self.summary_memory is None:
            self.summary_memory = SummaryMemory(llm=self.llm)
        else:
            self.summary_memory.summary = ""

        self.short_term_memory.add(f"收到用户问题：{question}")
        self.summary_memory.update(f"用户问题：{question}")

        for _ in range(self.max_steps):
            plan = self._build_react_plan(state["question"], state)

            action = str(plan.get("action", "finish")).strip()
            thought = str(plan.get("thought", "")).strip()
            critique = str(plan.get("critique", "")).strip()
            question_override = str(plan.get("question_override", "")).strip()

            if thought:
                self.short_term_memory.add(f"Thought: {thought}")
            if critique:
                self.short_term_memory.add(f"Critique: {critique}")

            if thought or critique:
                combined = "\n".join(x for x in (thought, critique) if x)
                self.summary_memory.update(combined)

            if question_override:
                # 允许协调者在纠错时改写问题，驱动 NL2SQL / 策略重跑
                state["question"] = question_override

            if action == "finish":
                break

            observation = ""

            if action == "data_agent":
                state = self.data_agent(state)
                obs_len = len(state.get("facts_summary", ""))
                observation = f"数据分析完成，facts_summary 长度约为 {obs_len} 字符。"
            elif action == "strategy_agent":
                state = self.strategy_agent(state)
                obs_len = len(state.get("strategy", ""))
                observation = f"策略建议已生成，长度约为 {obs_len} 字符。"
            elif action == "copy_agent":
                state = self.copy_agent(state)
                copies = state.get("copies") or []
                observation = f"文案生成完成，当前共 {len(copies)} 条文案结果。"
            elif action == "web_search":
                web_query = str(plan.get("web_search_query") or state["question"])
                web_result = web_search(web_query)
                state["web_search_results"] = web_result

                prev_summary = state.get("facts_summary", "")
                extra = "\n\n四、来自网页搜索的补充信息：\n" + web_result
                state["facts_summary"] = prev_summary + extra if prev_summary else extra
                observation = "已完成网页搜索并将结果合并进 facts_summary。"
            else:
                # 未知 action，避免不受控循环，直接结束
                observation = f"收到未知动作 {action}，结束本轮协作。"
                self.short_term_memory.add(f"Observation: {observation}")
                self.summary_memory.update(observation)
                break

            if observation:
                self.short_term_memory.add(f"Observation: {observation}")
                self.summary_memory.update(observation)

        return state


# ---------------------------------------------------------------------------
# CLI 入口
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Multi-Agent 广告投放策略助手 Demo")
    parser.add_argument(
        "--question",
        type=str,
        default="我要投放一个关于婴儿奶粉的广告，应该怎么做？",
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
        help="可选的知识图谱三元组 JSONL 文件路径。默认指向项目内示例文件。",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # 确保广告指标数据库就绪
    init_db(str(DB_PATH))

    kg_triples_path = Path(args.kg_triples_path)

    # 子 Agent 实例
    nl2sql = NL2SQLGenerator()
    data_agent = DataAnalysisAgent(nl2sql=nl2sql, kg_triples_path=kg_triples_path)
    strategy_agent = StrategyAgent()
    copy_agent = CopywritingAgent()

    # 协调者 Agent：由它来决定是否调用 A/B/C 以及是否做网页搜索
    coordinator = CoordinatorAgent(
        data_agent=data_agent,
        strategy_agent=strategy_agent,
        copy_agent=copy_agent,
        llm=LLMClient(),
    )

    final_state: AgentState = coordinator(args.question)

    print("=" * 80)
    print("用户问题：", args.question)
    print("=" * 80)

    print("[Agent A] 数据与事实总结：")
    print(final_state.get("facts_summary", "(无)"))
    print("\n" + "-" * 80)

    print("[Agent B] 投放策略建议：")
    print(final_state.get("strategy", "(无)"))
    print("\n" + "-" * 80)

    print("[Agent C] 广告文案与说明：")
    copies = final_state.get("copies") or []
    if copies:
        # 目前我们把所有内容都放在一个字符串中输出
        print(copies[0])
    else:
        print("(暂无文案输出)")

    explanation = final_state.get("copy_explanation")
    if explanation:
        print("\n[文案 Agent 说明]", explanation)


if __name__ == "__main__":
    main()
