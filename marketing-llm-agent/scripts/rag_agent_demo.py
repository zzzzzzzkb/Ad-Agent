#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""LangChain demo agent powered by local FAISS knowledge base + Qianfan LLM."""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import faiss
import numpy as np
import requests
try:
    from langchain.agents import AgentType, initialize_agent
except ImportError:  # Older LangChain versions
    AgentType = None
    initialize_agent = None
CallbackManagerForLLMRun = Any  # type: ignore
try:
    from langchain.llms.base import LLM
except ImportError:  # legacy versions
    try:
        from langchain.llms import BaseLLM as LLM  # type: ignore
    except ImportError:
        try:
            from langchain.base_language import BaseLanguageModel as LLM  # type: ignore
        except ImportError:
            from langchain.schema import BaseLanguageModel as LLM  # type: ignore
try:
    from langchain.tools import Tool
except ImportError:  # very old versions
    from langchain.tools.base import Tool
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import cfg  # noqa: E402

DATA_DIR = ROOT / "data" / "processed"
INDEX_PATH = DATA_DIR / "faiss.index"
META_PATH = DATA_DIR / "faiss_meta.jsonl"
DEFAULT_QIANFAN_MODEL = os.getenv("QIANFAN_MODEL", "ernie-4.5-turbo-128k")
DEFAULT_QIANFAN_API_KEY = os.getenv(
    "QIANFAN_API_KEY",
    "bce-v3/ALTAK-GaoZqjAcEdHOVI7hEQmyU/cc148fcaeaa5ed7acb4a7f988725721f5c2ea725",
)

if initialize_agent is None:  # define fallback for legacy LangChain
    from langchain.agents import AgentExecutor, ZeroShotAgent
    from langchain.chains import LLMChain

    def _fallback_initialize_agent(*, tools, llm, verbose):
        """Simple ZeroShot ReAct agent for LangChain<0.0.200."""

        prefix = (
            "你是资深营销顾问。你可以使用以下工具来回答短视频投放、营销策略等问题。"
            "如果工具无帮助，请根据自身知识回答。"
        )
        suffix = "开始吧！\n问题: {input}\n思考:{agent_scratchpad}"
        prompt = ZeroShotAgent.create_prompt(
            tools,
            prefix=prefix,
            suffix=suffix,
            input_variables=["input", "agent_scratchpad"],
        )
        llm_chain = LLMChain(llm=llm, prompt=prompt)
        agent = ZeroShotAgent(llm_chain=llm_chain, tools=tools, verbose=verbose)
        return AgentExecutor.from_agent_and_tools(
            agent=agent,
            tools=tools,
            verbose=verbose,
        )

    def initialize_agent(*, tools, llm, agent=None, verbose=False):  # type: ignore
        return _fallback_initialize_agent(tools=tools, llm=llm, verbose=verbose)


class MarketingKnowledgeBase:
    """Thin wrapper around the FAISS index + metadata jsonl."""

    def __init__(self, index_path: Path, meta_path: Path, embedding_model: str):
        self.index_path = index_path
        self.meta_path = meta_path
        self.embedding_model = embedding_model
        self.index = self._load_index()
        self.meta = self._load_meta()
        self.embedder = SentenceTransformer(self.embedding_model)

    def _load_index(self) -> faiss.Index:
        if not self.index_path.exists():
            raise FileNotFoundError(f"Missing FAISS index at {self.index_path}")
        return faiss.read_index(str(self.index_path))

    def _load_meta(self) -> List[Dict[str, Any]]:
        if not self.meta_path.exists():
            raise FileNotFoundError(f"Missing metadata jsonl at {self.meta_path}")
        docs: List[Dict[str, Any]] = []
        with self.meta_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    docs.append(json.loads(line))
        if not docs:
            raise ValueError("Metadata file is empty; cannot run retrieval")
        return docs

    def search(self, question: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """Return top_k snippets ranked by cosine similarity."""
        query_vec = self.embedder.encode(
            [question],
            batch_size=1,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        if query_vec.dtype != np.float32:
            query_vec = query_vec.astype("float32")
        scores, indices = self.index.search(query_vec, top_k)
        hits: List[Dict[str, Any]] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.meta):
                continue
            doc = self.meta[idx]
            hits.append({
                "score": float(score),
                "chunk_id": doc.get("chunk_id"),
                "title": doc.get("title"),
                "source": doc.get("source"),
                "source_file": doc.get("source_file"),
                "text": doc.get("text", ""),
            })
        return hits


class QianfanLLM(LLM):
    """Minimal LangChain-compatible wrapper around Baidu Qianfan chat completions."""

    endpoint: str = "https://qianfan.baidubce.com/v2/chat/completions"

    # 必须声明字段
    api_key: str
    model: str
    system_prompt: str = "你是一名资深营销顾问，擅长中文回答。"
    temperature: float = 0.3
    timeout: int = 30

    # 注意：这里的参数必须传给 super().__init__
    def __init__(
        self,
        api_key: str,
        model: str,
        system_prompt: str = "你是一名资深营销顾问，擅长中文回答。",
        temperature: float = 0.3,
        timeout: int = 30,
    ):
        super().__init__(
            api_key=api_key,
            model=model,
            system_prompt=system_prompt,
            temperature=temperature,
            timeout=timeout,
        )

    @property
    def _llm_type(self) -> str:
        return "qianfan-chat"

    def _call(
        self,
        prompt: str,
        stop: Optional[List[str]] = None,
        run_manager=None,
        **kwargs,
    ) -> str:
        payload = {
            "model": self.model,
            "temperature": kwargs.get("temperature", self.temperature),
            "messages": [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": prompt},
            ],
        }
        if stop:
            payload["stop"] = stop

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        response = requests.post(
            self.endpoint,
            headers=headers,
            json=payload,
            timeout=self.timeout,
        )
        response.raise_for_status()
        data = response.json()
        if "result" in data:
            return data["result"].strip()
        if "choices" in data and data["choices"]:
            return data["choices"][0]["message"].get("content", "").strip()
        raise ValueError(f"Unexpected response from Qianfan API: {data}")

class KnowledgeTool:
    """LangChain tool wrapping FAISS retrieval."""

    def __init__(self, kb: MarketingKnowledgeBase, top_k: int = 5):
        self.kb = kb
        self.top_k = top_k

    def __call__(self, question: str) -> str:
        hits = self.kb.search(question, top_k=self.top_k)
        if not hits:
            return "未检索到相关内容。"
        lines = []
        for i, hit in enumerate(hits, start=1):
            snippet = " ".join(hit["text"].split())
            snippet = snippet[:400] + ("..." if len(snippet) > 400 else "")
            lines.append(
                f"[{i}] score={hit['score']:.4f} title={hit['title']} source={hit['source_file']}\n{snippet}"
            )
        return "\n\n".join(lines)


def build_agent(kb: MarketingKnowledgeBase, api_key: str, model: str, top_k: int) -> Any:
    tool = KnowledgeTool(kb, top_k=top_k)
    langchain_tool = Tool(
        name="search_marketing_knowledge",
        func=tool,
        description=(
            "检索本地营销知识库。使用该工具来获取短视频投放/营销策略等事实信息，"
            "输出包含命中片段摘要，可据此撰写回答。"
        ),
    )
    llm = QianfanLLM(api_key=api_key, model=model)
    agent_kwargs = {
        "tools": [langchain_tool],
        "llm": llm,
        "verbose": True,
    }
    if AgentType is not None:
        agent_kwargs["agent"] = AgentType.ZERO_SHOT_REACT_DESCRIPTION
    else:
        agent_kwargs["agent"] = "zero-shot-react-description"
    agent = initialize_agent(**agent_kwargs)
    return agent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run LangChain agent with FAISS marketing knowledge base."
    )
    parser.add_argument("question", nargs="?", help="Question to ask the agent.")
    parser.add_argument("--top-k", type=int, default=5, help="Retriever top_k (default: 5)")
    parser.add_argument("--api-key", help="Qianfan API key (default: env QIANFAN_API_KEY)")
    parser.add_argument(
        "--model",
        default=DEFAULT_QIANFAN_MODEL,
        help="Qianfan model name (default: ERNIE-4.0-8K)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    question = args.question or input("请输入你的问题：").strip()
    if not question:
        raise ValueError("Question cannot be empty.")

    api_key = args.api_key or DEFAULT_QIANFAN_API_KEY
    if not api_key:
        raise ValueError(
            "Missing Qianfan API key. Pass --api-key or set QIANFAN_API_KEY environment var."
        )

    kb = MarketingKnowledgeBase(
        index_path=INDEX_PATH,
        meta_path=META_PATH,
        embedding_model=cfg.embedding_model,
    )
    agent = build_agent(kb, api_key=api_key, model=args.model, top_k=args.top_k)
    response = agent.invoke({"input": question})

    if isinstance(response, dict) and "output" in response:
        print("\n=== Agent Answer ===\n")
        print(response["output"])
    else:
        print(response)


if __name__ == "__main__":
    main()
