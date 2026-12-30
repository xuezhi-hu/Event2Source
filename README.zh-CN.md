# Event2Source

[English](README.md) · [简体中文](README.zh-CN.md)

Event2Source 是一个面向长期对话问答的轻量级记忆系统。它通过依存句法引导的事件索引定位对话中的相关信息，再回溯原始对话片段，为回答模型提供可追溯的证据。

## 仓库范围

本仓库只包含当前版本的 Event2Source 流程，不包含旧版检索分支、轨迹记忆、基准测试输出、数据集、模型权重或 API 密钥。当前实现对应论文中的配置：先进行事件稠密检索，再使用 Qwen 重排，最后恢复关联原文。

## 方法流程

1. 使用 spaCy 依存关系、时间规则和本地上下文补全构建与原文关联的事件记录。记忆构建阶段不调用生成式大模型。
2. 使用 `all-MiniLM-L6-v2` 将事件条目编码为向量。条目以说话角色和事件所在原句为主体，可附加上下文与日期信息；每个输入最多 256 个 token。
3. 先按余弦相似度召回最多 200 个事件，再用 `Qwen3-Reranker-4B` 重排。随后合并相同事件 ID，并优先保留能够带来新原文轮次的事件。
4. 根据事件关联的 turn ID 回溯并合并对话片段，在证据预算内装配原文，最后交给可选的 Reader 生成答案。

核心思想是：**检索事件，回答读取原文。**

## 安装

需要 Python 3.9 或更高版本。在仓库根目录执行：

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

首次运行会下载模型和 tokenizer 文件，也可以通过 `--encoder`、`--tokenizer` 和 `--reranker` 指定本地目录。重排器默认使用 CUDA；没有 GPU 时可使用 `--reranker-device cpu`，但需要足够的内存。Qwen 重排器的评分协议参见其模型卡。

## 快速开始

```bash
event2source --profile locomo --input examples/backpack.json
```

程序会为每道题输出一行 JSON，其中包含选中的事件、关联原文 turn ID、最终证据和证据 token 数。输入可以是 JSON 对象或数组，每项至少包含 `question_id`、`question`，还可以包含 `question_date` 和 `turns`。每个 turn 包含 `id`、`session`、`role`、`date` 和 `text`。请按对话顺序提供历史，并只提供该问题可见的历史。

如果需要生成答案，请设置 OpenAI 兼容的 Qwen 服务地址和密钥：

```bash
export EVENT2SOURCE_READER_BASE_URL="https://your-provider.example/v1"
export EVENT2SOURCE_READER_API_KEY="your-api-key"
event2source --profile locomo --input examples/backpack.json --answer
```

密钥应保存在仓库之外。默认 Reader 模型为 `Qwen3-30B-A3B-Instruct-2507`。

## 论文实验配置

| 配置 | 事件选择 | 默认证据预算 | 超预算处理 |
|---|---|---:|---|
| LoCoMo | 在用户和助手历史中选择最多 15 个不同来源的事件 | 1,024 | 如果首个超预算原文仍能放入标题和部分文本，则截断该原文后停止 |
| LongMemEval-S | 用户视图最多 15 个事件，助手视图最多 3 个事件，分别重排后合并 | 4,096 | 跳过放不下的原文块 |

LoCoMo 的预算实验还使用 512 和 2,048 token。运行时可通过 `--budget` 指定预算。数据集和模型权重需要单独获取；可以使用 `--limit` 或 `--question-id` 进行小规模试跑。

```bash
event2source --profile locomo --input data/locomo-prepared --budget 1024 --answer
event2source --profile longmemeval --input data/longmemeval_s.json --answer
```

开启 `--answer` 后，程序会保存模型回答。正式评分需要单独运行基于 LightMem 评分提示词的 GPT-4o-mini 评测流程。精确复现还取决于数据预处理、模型检查点、运行环境和模型输出。

## 引用

**Event2Source: Lightweight Long-Term Conversational Memory via Dependency-Guided Event Indexing and Source Recovery.**
