# 贡献指南

感谢你愿意为 `soundscape-lm` 出一份力！这是一个偏研究性质的早期项目，欢迎
issue、讨论与 PR。

## 开发环境

```bash
git clone https://github.com/isla-brooks/soundscape-lm.git
cd soundscape-lm
pip install -e ".[dev]"
pre-commit install
```

## 提交前请确认

```bash
ruff check .
ruff format --check .
mypy soundscape
pytest --cov=soundscape
```

`pre-commit` 会在每次提交时自动跑 ruff；CI 会在多个 Python 版本上重复上述检查。

## 一些约定

- 保持核心链路（`features` / `sed` / `metrics` / `retrieval`）只依赖 `numpy`
  与 `scipy`；重量级依赖放进可选 extra。
- 对外函数写类型注解与 docstring；注释只解释「为什么」。
- 新增功能请配套测试，尽量用合成数据，避免依赖外部音频文件。
- 提交信息风格不限，能说清楚改了什么即可。

## 报告问题

请附上可复现的最小脚本、`soundscape-lm` 与 Python 版本，以及期望与实际的行为。
