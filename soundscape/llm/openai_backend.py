"""OpenAI 兼容的 HTTP 后端（可选，需安装 ``soundscape-lm[llm]``）。

刻意不被默认导入，也不参与测试，从而保证核心功能始终离线可用。
"""

from __future__ import annotations

import os
from typing import Any


class OpenAIBackend:
    """调用任意 OpenAI 兼容的 ``/chat/completions`` 接口。"""

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        timeout: float = 30.0,
        temperature: float = 0.7,
    ) -> None:
        env_base = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
        self.model = model
        self.base_url = (base_url or env_base).rstrip("/")
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY")
        self.timeout = timeout
        self.temperature = temperature

    def complete(self, prompt: str) -> str:
        try:
            import requests
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise RuntimeError("requests is required; install soundscape-lm[llm]") from exc
        if not self.api_key:
            raise RuntimeError("missing API key; set OPENAI_API_KEY or pass api_key")

        response = requests.post(
            f"{self.base_url}/chat/completions",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": self.model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": self.temperature,
            },
            timeout=self.timeout,
        )
        response.raise_for_status()
        data: Any = response.json()
        return str(data["choices"][0]["message"]["content"])
