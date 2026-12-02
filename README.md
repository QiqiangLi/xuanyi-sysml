# 子任务 2 · 从建模需求生成工作计划

给定系统背景和建模目标，模型选择合适的方法，把目标拆成建模工作，并指出每项工作需要读取哪些前序产物。评测分别考察方法选择、工作内容和依赖关系。

本分支展示最终选定的 **V4 第 4 轮 LoRA 适配器**。实验使用 90 道训练题（227 条示范）、7 道验证题和 42 道测试题。可以从[结果与配置简报](子任务2/v4简报.md)开始，再查看[数据和脚本](子任务2/)以及[基模与适配器的逐题回答和评分](子任务2/生成结果/)。

实际训练使用 Qwen3.5-27B 的 8-bit 基模和 BF16，LoRA 作用于全部线性层，秩为 8、alpha 为 16、dropout 为 0.05，学习率为 0.00008，梯度累积 4 步。正式测试时，两组均使用 4-bit NF4 和 BF16，关闭思考，贪心生成，最多 2048 个新 token。

在本分支根目录运行以下命令（Bash、Python 3，无需 GPU），可分别复算基模和适配器的 42 题成绩：

```bash
for model in base adapter; do
  python 子任务2/评分脚本/评分脚本_v4.py --reference 子任务2/测试集/测试集_v4.json --answers 子任务2/生成结果/$model/runs.json --matches 子任务2/生成结果/$model/matches.json --reviews 子任务2/生成结果/$model/reviews.json --output 复算-$model.json
done
```

预期基模和适配器的方法命中分别为 0/42、39/42，工作 F1 为 63.98%、84.58%，依赖 F1 为 37.75%、72.66%。

[项目主页](https://github.com/QiqiangLi/xuanyi-sysml) · [V4 发布包](https://github.com/QiqiangLi/xuanyi-sysml/releases/tag/v4)
