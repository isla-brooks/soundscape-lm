"""大语言模型后端协议与离线占位实现。"""

from __future__ import annotations

from typing import Protocol


class LLMBackend(Protocol):
    """把一段提示词转成文本的最小接口。"""

    def complete(self, prompt: str) -> str: ...


class TemplateBackend:
    """确定性的离线后端，不访问任何网络或模型。

    它把提示词原样回显并加上一个前缀，用于在离线环境和测试中走通「带后端」的
    代码路径。真正的自然语言生成请接入 :class:`~soundscape.llm.openai_backend.OpenAIBackend`
    或自定义后端。
    """

    def __init__(self, lead_in: str = "[template] ") -> None:
        self.lead_in = lead_in

    def complete(self, prompt: str) -> str:
        return f"{self.lead_in}{prompt}"
