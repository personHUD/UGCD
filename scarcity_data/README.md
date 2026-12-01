# 数据稀缺实验

所有新增代码及默认输出均在本目录，原有代码不修改。需要使用能运行原项目的 Python 环境（建议原 mamba 环境）。默认只打印计划，添加 --execute 才训练。

```powershell
python scarcity_data/run_scarcity_pipeline.py --datasets etth1 --models DLinear --fractions 0.5 --seeds 3407
python scarcity_data/run_scarcity_pipeline.py --datasets etth1 --models DLinear --fractions 0.5 --seeds 3407 --execute
python scarcity_data/run_scarcity_pipeline.py --datasets etth1 etth2 --models DLinear PatchTST --fractions 0.25 0.5 0.75 1 --seeds 3407 42 2026 --execute
```

阶段选择：--stages prepare / vae / ctd / baselines / meta / evaluate，可指定多个，依赖阶段必须先完成。--methods 控制对比方法，Meta 仍会生成以提供评估参考数量。--meta-args 放在命令最后，可传原引擎参数，例如 --outer_epoch 200 --lr_cond 0.01。默认采用 run_full_best 的架构表，full 模式、生成倍率1、DDIM50、保留梯度11步。

协议：每簇原训练索引按固定随机排列取 floor(N*r)，不同 r 嵌套，最后按原顺序排列。固定原验证和测试索引及原生成目标簇。缩减发生在归一化拟合之前。完整特征条件数据与预测特征数据共用相同索引。生成数量为缩减后的 train_g 数量，不是全部 train 数量。默认抽样种子随训练种子变化；--subset-seed 可固定抽样。

worker.py 只在子进程内替换 TSlib 的划分函数，结束即失效。VAE/CTD 复用原 sweep worker，Meta 复用 one_shot worker，评估复用正式 Adam evaluator。对比模型来自 GenDataCode/model。输出与 scaler 全部隔离。VAE/CTD/TimeGAN/Diffusion-TS 的 batch_size 不超过实际生成训练样本数；不足两条/簇立即报错。

每个任务有 manifest.json、split.json、counts.json、run.log、done.json。失败立即停止，可用原命令继续；仅完成任务跳过。配置/源码变更要求换 --output，避免混入旧检查点。失败的前置训练从头重训，未实现中途优化器恢复。汇总为 results.csv 和 summary.json，标准差采用样本标准差。

注意：这是固定验证预算的训练窗口稀缺实验，不声称设备级/时间块稀缺。上游窗口划分以及聚类过程仍沿用原项目。未增加普通 CTD/DDIM 无 Meta 对照。正式 GPU 全链路需要用户运行确认；dry-run 不代表训练成功。不要在 --meta-args 中覆盖 dataset、seed、num_gen、路径等协议参数。
