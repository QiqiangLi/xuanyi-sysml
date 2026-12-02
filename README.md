# 子任务 3 · 识别建模问题的检索目标

给定建模问题和已有上下文，模型需要指出，为回答问题还要查找哪些信息。当题面已经提供所需信息时，预期输出为空目标。例如，若任务要求分析需求变更的影响，而题面缺少需求之间的追踪关系，这些关系就构成一个检索目标。

评测逐题比较模型输出与参考目标。需要检索的题目按命中数除以命中、漏报和多报数之和计分；无需检索的题目以有效空目标计满分。评分关注目标的含义和范围，允许措辞不同。

## 数据与训练

2026 年 10 月冻结的实验使用训练集 v2.1 和测试集 v5.1。训练集共 1,000 题，其中 517 题需要检索，483 题可以根据已有信息作答。模型通过 LoRA 监督微调学习输出检索目标。测试集共 200 题，其中 160 题需要检索，40 题无需检索。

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

### 运行方式

在 Linux 上准备本地 Qwen3.5-27B 模型、支持 CUDA 的 PyTorch、Transformers、PEFT 和 bitsandbytes。原流水线要求单张可见 GPU，启动时至少有 22 GiB 空闲显存。

将训练文件 `train_v21.json` 和测试输入 `eval_tests_v51.json` 放在 `experiment/` 下。训练文件是包含 `messages` 的样本列表；测试文件含 `version` 和 `tests`，每道测试题仅含 `id` 和 `prompt`。从仓库根目录运行：

```bash
CUDA_VISIBLE_DEVICES=0 MODEL_PATH=/path/to/Qwen3.5-27B python experiment/pipeline.py
```

适配器写入 `experiment/training/adapter-final/`，两组回答写入 `experiment/results/`。单独运行训练或推理时，可用对应脚本的 `--help` 查看参数。

要复算冻结版本的原始成绩，使用交付包中的参考答案及已有标注：

```bash
python experiment/aggregate_semantic.py --reference /path/to/测试集_v5.1_内部.json --review-dir /path/to/work/sysml-v21
```

评分目录需要包含 `semantic_review_queue.json`、`semantic_annotations.json`、`review_key.json` 和 `assessed_rows.json`。汇总结果写入该目录下的 `semantic_initial_scores.json`。本分支提供脚本，运行所需数据、标注与模型权重需另行准备。

[返回项目主页](https://github.com/QiqiangLi/xuanyi-sysml/tree/main)
