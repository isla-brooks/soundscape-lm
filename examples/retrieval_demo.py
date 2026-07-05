"""音频-文本检索示例：用合成嵌入演示 R@k 与 mAP@10。

运行方式::

    python examples/retrieval_demo.py

这里用「音频嵌入 + 噪声」模拟成对的文本嵌入，真实场景中应替换为 CLAP 等模型的输出。
"""

from __future__ import annotations

import numpy as np

from soundscape.metrics.retrieval import retrieval_report
from soundscape.retrieval import EmbeddingIndex, search


def main() -> None:
    rng = np.random.default_rng(0)
    n_items, dim = 20, 32

    audio = rng.standard_normal((n_items, dim))
    text = audio + 0.1 * rng.standard_normal((n_items, dim))  # paired, noisy

    index = EmbeddingIndex(audio, ids=[f"clip_{i:02d}" for i in range(n_items)])
    similarity = index.similarity(text)  # rows: text queries, cols: audio items

    print("text -> audio 检索指标：")
    for name, value in retrieval_report(similarity).items():
        print(f"  {name}: {value:.3f}")

    top = search(index, text[0], top_k=3)
    print("查询 0 的前 3 个结果：", [(r.id, round(r.score, 3)) for r in top])


if __name__ == "__main__":
    main()
