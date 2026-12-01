# ETTh1 Meta7 固定内层轮数实验

配置在 `configs/etth1/<模型>.conf` 的 `[meta] inner_epochs`：

| 模型 | 内层 epoch |
|---|---:|
| RLinear | 100 |
| TSMixer | 300 |
| PatchTST | 280 |
| LSTM | 40 |
| Informer | 无配置，第一轮外层训练使用早停标定 |

无配置时，首轮内层最多运行 `--inner_epochs`（本次 1000），采用原来的 patience=10、delta=1e-6 早停。实际完成的 epoch 数作为后续外层迭代的固定训练长度；如果未触发早停，就采用上限。首轮照常计算外层损失和更新条件参数。标定结果保存到各模型的 `inner_budgets.json` 和检查点的 `fixed_inner_epochs`。恢复检查点时复用该值，配置与恢复值冲突时明确报错。

内层训练及其验证前向在独立的 PyTorch RNG 上下文内执行，每轮恢复相同 CPU/CUDA 随机种子，退出时恢复调用者状态。这样 Informer 的 ProbAttention 在每个对应训练步使用相同随机采样流，并不会只因其他外层操作消耗随机数而变化。

本次外层均为 200 轮，inner_lr=0.001、lr_cond=0.01，无外层早停和学习率调度；每轮从原 Meta6 的固定随机预测器参数出发。生成数量 65，复用对应模型的 eps/xt 噪声缓存。关闭 t-SNE，仅减少绘图开销；保留最终下游 A/B 评估。TimesNet 不运行。

训练入口：`run_batch.py`。它依次运行五个模型，完整命令与状态记录在 `status.json`，每个模型日志保存在 `logs/`。代码与配置快照保存在 `source_snapshot/`。运行完后执行 `analyze_results.py` 生成新旧损失对比图和 JSON/CSV 统计。

本轮只调整内层长度策略和随机序列控制。验证模式、预测器输入、优化器公式和生成器采样逻辑沿用现有 Meta7。历史 Meta6 日志不是同一时刻的完整受控重跑；新旧绝对损失差值还受固定训练长度等因素影响，不能单独归因于生成数据质量变化。
