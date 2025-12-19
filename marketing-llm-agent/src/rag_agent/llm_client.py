from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import requests


DEFAULT_QIANFAN_MODEL = os.getenv("QIANFAN_MODEL", "ernie-4.5-turbo-128k")
DEFAULT_QIANFAN_API_KEY = os.getenv("QIANFAN_API_KEY", "bce-v3/ALTAK-GaoZqjAcEdHOVI7hEQmyU/cc148fcaeaa5ed7acb4a7f988725721f5c2ea725")


@dataclass
class QianfanConfig:
    api_key: str = DEFAULT_QIANFAN_API_KEY
    model: str = DEFAULT_QIANFAN_MODEL
    system_prompt: str = "你是一名资深营销顾问，擅长中文回答。"
    temperature: float = 0.3
    timeout: int = 30


class LLMClient:
    """Thin wrapper around Baidu Qianfan chat completions.

    提供一个简单接口: ``complete(system, user) -> str``，方便在项目中统一调用。
    默认从环境变量 ``QIANFAN_API_KEY`` 和 ``QIANFAN_MODEL`` 读取配置。
    """

    endpoint: str = "https://qianfan.baidubce.com/v2/chat/completions"
    timeout = 60

    def __init__(self, config: Optional[QianfanConfig] = []) -> None:
        self.config = QianfanConfig()
        if not self.config.api_key:
            raise ValueError(
                "Missing QIANFAN_API_KEY. Set env var or pass QianfanConfig(api_key=...)."
            )

    def _build_payload(self, system: str, user: str) -> Dict[str, Any]:
        messages: List[Dict[str, str]] = [
            {"role": "system", "content": system or self.config.system_prompt},
            {"role": "user", "content": user},
        ]
        return {
            "model": self.config.model,
            "temperature": self.config.temperature,
            "messages": messages,
        }

    def complete(self, system: str, user: str) -> str:
        payload = self._build_payload(system, user)
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.config.api_key}",
        }

        try:
            resp = requests.post(
                self.endpoint,
                headers=headers,
                json=payload,
                timeout=self.timeout,
            )
            resp.raise_for_status()
        except requests.exceptions.RequestException as e:
            # 在无法正常访问 Qianfan 服务（如超时、网络不可达、鉴权失败）时，
            # 返回一个本地占位回复，避免整个 Demo 直接崩溃。
            return (
                "【LLM 调用失败，已使用本地占位回复】\n"
                f"错误类型：{type(e).__name__}\n"
                "请检查网络连接或 QIANFAN_API_KEY 配置。\n\n"
                "以下为根据用户输入自动生成的占位说明，方便后续流程调试：\n"
                f"用户输入片段：{user[:200]}"
            )

        data: Dict[str, Any] = resp.json()

        # 兼容两种典型返回结构
        if "result" in data:
            return str(data["result"]).strip()
        if "choices" in data and data["choices"]:
            msg = data["choices"][0].get("message", {})
            return str(msg.get("content", "")).strip()

        raise ValueError(f"Unexpected response from Qianfan API: {data}")


__all__ = ["LLMClient", "QianfanConfig"]
