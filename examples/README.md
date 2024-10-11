# 示例

这些脚本都只依赖核心安装（`numpy` + `scipy`），用合成数据演示各条链路，
可直接运行：

| 脚本 | 演示内容 |
|------|----------|
| [`analyze_clip.py`](analyze_clip.py) | 提取 log-mel 特征并做声音事件检测 |
| [`retrieval_demo.py`](retrieval_demo.py) | 音频-文本检索的 R@k 与 mAP@10 |
| [`describe_scene.py`](describe_scene.py) | 由场景与事件生成中/英文描述 |

运行方式：

```bash
python examples/analyze_clip.py
python examples/retrieval_demo.py
python examples/describe_scene.py
```
