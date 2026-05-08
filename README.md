# SII 2026 Summer Harness Engineering

本项目是 2026 年创智学院夏令营 Harness Engineering 考核的本地开发与调试工程。目标是在给定训练样本流的条件下，实现 `solution.py` 中的 `MyHarness`，并通过 `update()` 累积训练样本、通过 `predict()` 对测试文本输出标签。

## 数据集来源

数据集来源于：

<https://github.com/lyx-JuneSnow/SII-26Summer-HE-Data>

当前工作区内包含多组本地调试数据：

- `data/`: 基础 DEV、OOD、MCQ 等调试数据。
- `data2/`: 按任务拆分的模拟数据集，详见 `data2/README.md`。
- `data3/`: 混合中英多任务 benchmark，包含同标签分类、OOD 多域分类、复杂选择题和项目友好 MCQ 任务，详见 `data3/README.md`。

## 项目结构

```text
.
├── run.py                         # 本地调试评测入口
├── solution.py                    # 考生主要实现文件，只修改 MyHarness 类内部
├── harness_base.py                # Harness 基类与接口约定
├── llm_client.py                  # OpenAI-compatible LLM 客户端配置
├── requirements.txt               # Python 依赖
├── tokenizer/                     # 本地 token 计数器所需 tokenizer
├── data/                          # 默认本地调试数据
├── data2/                         # 模拟数据集 v2
├── data3/                         # 混合中英多任务 benchmark
├── Harness Engineering 考核说明（2026年夏）.pdf
└── Harness_Engineering_技术报告.pdf
```

## 环境准备

建议使用 Python 虚拟环境：

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

在 `llm_client.py` 中配置 OpenAI-compatible 服务：

```python
BASE_URL = "..."
API_KEY = "..."
MODEL = "..."
```

可以先测试 LLM 连通性：

```bash
python llm_client.py
```

## 本地评测

默认使用 `data/train_dev.jsonl` 作为训练流，使用 `data/test_dev.jsonl` 作为本地验证集：

```bash
python run.py
```

常用参数：

```bash
python run.py --workers 20 --max-prompt-tokens 2048 --runs 4
python run.py --train data/train_ood.jsonl --dev data/test_ood.jsonl
python run.py --train data/train_mcq.jsonl --dev data/test_mcq.jsonl
```

输出中会展示每轮准确率、平均准确率、token 使用量和耗时。正式评分使用的数据与本地 DEV 集不同，请避免对本地文件过拟合。

## 实现约束

`solution.py` 顶部注释列出了正式约束，关键点包括：

- 只修改 `MyHarness` 类内部。
- 只使用 Python 标准库、`numpy` 和 `harness_base`。
- 不要在 `solution.py` 中读写磁盘文件。
- `predict()` 只能根据传入的 `text` 预测标签，不能绕过接口获取测试标签。
- 每次 `call_llm()` 的 prompt token 数会受 `max_prompt_tokens` 限制，必要时需要先检索候选标签和样例再构造 prompt。

## 数据格式

数据文件使用 JSONL 格式，每行一条样本：

```json
{"text": "...", "label": "..."}
```

`update(text, label)` 会按训练流逐条接收带标签样本；`predict(text)` 需要返回一个精确匹配的标签字符串。

## 提交流程建议

1. 在 `solution.py` 的 `MyHarness` 内完成策略实现。
2. 配置 `llm_client.py` 并运行 `python llm_client.py` 检查模型可用。
3. 运行 `python run.py` 完成本地验证。
4. 针对 OOD、MCQ 或 `data3/tasks/*` 额外运行自定义 train/dev 组合做稳健性检查。
5. 提交前确认没有提交本地缓存、虚拟环境、API 密钥或临时输出文件。
