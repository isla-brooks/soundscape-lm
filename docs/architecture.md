# 架构总览

`soundscape-lm` 按「特征 → 任务 → 描述/检索」的数据流拆分为若干互相独立的子包，
每一层都可以单独使用或替换。

```
音频波形
   │
   ▼
features/            log-mel 特征提取（framing → stft → melfilter → logmel）
   │
   ├────────────► asc/         场景分类（pooling + 最近原型分类器）
   │
   ├────────────► sed/         事件检测（frame model → postprocess → events）
   │
   ▼
metrics/             分段 / 事件 / 检索指标
retrieval/           音频-文本嵌入检索
llm/                 场景描述（离线模板或大语言模型后端）
pipeline.py          把上述组件组装成端到端流程
```

## 子包职责

| 子包 | 职责 | 关键对外接口 |
|------|------|--------------|
| `features` | 波形 → log-mel 特征 | `FeatureConfig`、`logmel_spectrogram` |
| `asc` | 声学场景分类 | `PrototypeSceneClassifier`、`mean_std_pool` |
| `sed` | 声音事件检测 | `SoundEventDetector`、`decode_events`、`Event` |
| `metrics` | 评估指标 | `SegmentBasedMetrics`、`EventBasedMetrics`、`retrieval_report` |
| `retrieval` | 跨模态检索 | `EmbeddingIndex`、`search` |
| `llm` | 场景描述 | `SceneNarrator`、`render_description` |
| `io` | 标签文件读写 | `read_event_list`、`read_scene_labels` |

## 设计约束

- **核心零重依赖**：`features` / `sed` / `metrics` / `retrieval` 只用 `numpy` 与 `scipy`。
- **模型是插件**：SED 依赖一个 `FrameModel` 协议（`features → probabilities`），
  ASC 依赖一个 `SceneClassifier` 协议。用户可以接入任意 PyTorch / ONNX 模型，
  只要满足这两个协议即可。
- **离线优先**：LLM 描述默认走确定性模板；接入真实模型是可选项。

## 典型调用关系

`AnalysisPipeline.analyze` 是最完整的一条链路：它先提取一次 log-mel 特征，
把 clip 级池化结果交给场景分类器，把帧级特征交给事件检测器，最后把两者的结果
交给 `SceneNarrator` 生成描述——特征只计算一次，两个任务共享。
