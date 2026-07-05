# API 参考

只列出对外稳定的入口，细节以 docstring 为准。

## soundscape.features

- `FeatureConfig(sample_rate=32000, n_fft=1024, hop_length=320, win_length=800, n_mels=64, fmin=0.0, fmax=None, log_offset=1e-6)`
  - `.frame_rate` → `float`：每秒帧数
  - `.effective_fmax` → `float`：有效上限频率（默认奈奎斯特）
- `logmel_spectrogram(signal, config=None)` → `ndarray (帧数, n_mels)`

## soundscape.asc

- `PrototypeSceneClassifier()`
  - `.fit(features, labels)` → `self`
  - `.predict(features)` → `list[str]`
  - `.predict_proba(features)` → `ndarray (n, 类别数)`
- `mean_pool(features)` / `mean_std_pool(features)` → `ndarray`
- `TAU_SCENES` → `tuple[str, ...]`

## soundscape.sed

- `Event(onset, offset, label)`：`.duration`、`.overlaps(other)`、`.as_tuple()`
- `SoundEventDetector(frame_model, labels, feature_config=None, *, threshold=0.5, median_kernel=5, min_duration=0.0)`
  - `.detect(signal)` / `.detect_from_features(features)` → `list[Event]`
- `LinearFrameModel(weights, bias=None)` / `LinearFrameModel.random(n_bands, n_classes, seed=0)`
- `decode_events(probabilities, labels, frame_rate, *, threshold=0.5, median_kernel=5, min_duration=0.0)`
- `DESED_EVENTS` → `tuple[str, ...]`

## soundscape.metrics

- `SegmentBasedMetrics(labels, time_resolution=1.0)` → `.evaluate(ref, est, duration=None)` → `.results()`
- `EventBasedMetrics(labels, t_collar=0.2, offset_ratio=0.2)` → `.evaluate(ref, est)` → `.results()`
- `recall_at_k(similarity, relevant, k)` → `float`
- `mean_average_precision_at_k(similarity, relevant, k)` → `float`
- `retrieval_report(similarity, relevant=None, ks=(1, 5, 10))` → `dict[str, float]`

## soundscape.retrieval

- `EmbeddingIndex(embeddings, ids=None)`：`.similarity(queries)`、`len()`、`.dim`
- `search(index, query, top_k=None)` → `list[SearchResult]`
- `batch_search(index, queries, top_k=None)` → `list[list[SearchResult]]`
- `SearchResult(id, score, rank)`

## soundscape.llm

- `SceneNarrator(backend=None, language="zh")` → `.describe(scene, events)` → `str`
- `render_description(scene, events, language="zh")` → `str`
- `TemplateBackend(prefix="[template] ")`，`OpenAIBackend(...)`（需要 `[llm]` 额外依赖）

## soundscape.io

- `read_event_list(path)` / `write_event_list(path, events)`
- `read_scene_labels(path)` / `write_scene_labels(path, mapping)`
