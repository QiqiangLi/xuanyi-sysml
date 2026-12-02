# 子任务 3 · 识别建模问题的检索目标

给定建模问题和已有上下文，模型需要指出，为回答问题还要查找哪些信息。当题面已经提供所需信息时，预期输出为空目标。例如，若任务要求分析需求变更的影响，而题面缺少需求之间的追踪关系，这些关系就构成一个检索目标。

评测逐题比较模型输出与参考目标。需要检索的题目按命中数除以命中、漏报和多报数之和计分；无需检索的题目以有效空目标计满分。评分关注目标的含义和范围，允许措辞不同。

## 最终版本：v2.1 适配器与 v5.1 测试集

[最终 LoRA 适配器](experiment/frozen-adapter)使用 v2.1 训练集训练，在 v5.1 测试集上评测。训练集共 1,000 题，其中 517 题需要检索，483 题可以根据已有信息作答。模型通过 LoRA 监督微调学习输出检索目标。测试集共 200 题，其中 160 题需要检索，40 题无需检索。

## 冻结版本在 200 道测试题上的原始成绩

在 v5.1 全部 200 道测试题上，基模和加载 v2.1 LoRA 适配器的模型分别生成回答。按当时的 AI 语义初评，基模的检索目标匹配均分为 **51.49%**，加载适配器后为 **81.03%**。这是逐题得分的平均值，单题可以获得部分分数。

早期初评对部分语义相近回答的匹配尺度有差异，以上数字按原始评分记录报告。

## 实验代码

| 脚本 | 用途 |
| --- | --- |
| [train_task3_v2.py](experiment/train_task3_v2.py) | 在 v2.1 训练集上做 QLoRA 微调，仅对回答部分计算损失 |
| [eval_task3_v51.py](experiment/eval_task3_v51.py) | 用相同的贪心生成设置，分别运行基模和适配器，保存 v5.1 全部 200 题的回答 |
| [pipeline.py](experiment/pipeline.py) | 顺序执行训练和双模型推理 |
| [aggregate_semantic.py](experiment/aggregate_semantic.py) | 根据已有的逐题语义标注汇总原始评分 |

在本分支根目录运行以下命令即可用 CPU 复算 200 题的原始成绩，只需 Python 3 标准库：

```bash
python experiment/aggregate_semantic.py --reference experiment/scoring/reference.json --review-dir experiment/scoring
```

终端输出基模和适配器的逐题平均分（四舍五入为 51.49% 和 81.03%）。每题的匹配与得分写入 `experiment/scoring/semantic_initial_scores.json`。[评分输入及两组原答](experiment/scoring/assessed_rows.json)按题号和模型分组。

本分支也附有 [1,000 条训练样本](experiment/train_v21.json)、[200 道测试输入](experiment/eval_tests_v51.json)和[冻结的 LoRA 适配器](experiment/frozen-adapter)。在 Linux 上准备本地 Qwen3.5-27B 基模，指定其目录后，即可用归档适配器再次生成基模和适配器的回答：

```bash
CUDA_VISIBLE_DEVICES=0 python experiment/eval_task3_v51.py --model /path/to/Qwen3.5-27B --tests experiment/eval_tests_v51.json --adapter experiment/frozen-adapter --out experiment/replay-results
```

如需从训练集重新生成适配器，运行 `CUDA_VISIBLE_DEVICES=0 MODEL_PATH=/path/to/Qwen3.5-27B python experiment/pipeline.py`。原流水线在单张可见 GPU 上运行，启动时至少需要 22 GiB 空闲显存；训练记录中的版本为 PyTorch 2.6.0、Transformers 5.17.0、PEFT 0.21.2、bitsandbytes 0.50.2。输出目录须尚未创建。新生成回答需要重新做语义标注，CPU 命令复算的是冻结回答。

[返回项目主页](https://github.com/QiqiangLi/xuanyi-sysml/tree/main)
