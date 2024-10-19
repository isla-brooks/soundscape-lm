# Changelog

本项目遵循 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/) 与
[语义化版本](https://semver.org/lang/zh-CN/)。

## [Unreleased]

### Added
- `AnalysisPipeline`：把特征、场景分类、事件检测与描述串成端到端流程。
- 命令行 `soundscape evaluate` / `describe` / `demo` 子命令。

## [0.1.0] - 2026-07-05

首个公开版本，包含环境声音理解的基础组件。

### Added
- **特征**：基于 numpy 的 log-mel 特征提取（framing / STFT / 梅尔滤波器组）。
- **ASC**：`PrototypeSceneClassifier` 最近原型分类器与 clip 级池化。
- **SED**：`SoundEventDetector`、中值滤波后处理、帧概率解码为事件。
- **指标**：分段指标（P/R/F、错误率）、事件指标（时间容差 + 最优二分匹配）、
  检索指标（R@k、mAP@10）。
- **检索**：`EmbeddingIndex` 余弦相似度检索与 top-k 搜索。
- **LLM**：离线场景描述模板与 OpenAI 兼容后端。
- 完整的开发基础设施：CI、ruff、mypy、pre-commit、覆盖率与示例。

[Unreleased]: https://github.com/isla-brooks/soundscape-lm/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/isla-brooks/soundscape-lm/releases/tag/v0.1.0
