"""大语言模型接入：离线模板与场景描述。"""

from soundscape.llm.backend import LLMBackend, TemplateBackend
from soundscape.llm.describe import SceneNarrator, render_description

__all__ = ["LLMBackend", "TemplateBackend", "SceneNarrator", "render_description"]
