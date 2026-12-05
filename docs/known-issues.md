# 实现说明与已知局限

编号供 README、docs 与测试引用（`tests/test_known_issue_fixes.py` 与 `tests/test_networks.py` 覆盖第 8、9、12 条）。

## A. 论文与实现的口径

1. **训练超参**：`configs/algo.yaml` 即论文表 6 的来源（`max_iterations: 1000`、`entropy_coeff: 0.01`、`target_kl: 0.03`、
   `minibatch_size: 512`、`num_envs: 8`）；表 6 由 `make_tables.hyperparameters()` 从配置生成，没有随机动作阶段。
2. **流体剪枝**：`environment/simulator.py` 的候选集先取"工序阶段内全部空闲机器 × 有等待订单的工序类型"，再按 `env.fluid_mask`
   保留 u* > `fluid_mask_threshold` 的对（空集回退全部合法对）；流体解同时作为两列工序类型节点特征（`raw_opes[:, 8:10]`，
   `env.fluid_features` 开关）。消融 nfe / nm / nf 分别去掉特征 / 掩码 / 两者。
3. **学习型对比方法**：`agent/baselines/{hsddqn,a2c,dqn,ddqn}.py` 与 `configs/baselines/hgnn_ppo.yaml` 在同一仿真器上实现
   （`docs/baselines.md`）；论文表格用 HSDDQN 与 HGNN-PPO (adapted)，A2C / DQN / DDQN 为附加基线。
4. **规则基线**：`agent/baselines/rules.py`，候选集与策略相同（合法对 × top-k 订单），平局按（更早交期、更短加工时间、更小机器号、
   更小工序号、更小队列序）确定性打破；`order_top_k: 0` 可让规则看到整个队列。
5. **决策时间口径**：论文表格的时间为每次决策的平均时间；`eval_results.csv` 记录整条 episode 的墙钟 `infer_time_ms` 与决策次数，
   聚合时算 `decision_time_ms`，并按 `obs_ms`、`fluid_ms`、`policy_ms` 拆分。
6. **达成率分母**：`completed / total_orders`（丢弃订单计入分母），以 `environment/simulator.py` 的 `fulfillment_rate` 为准；
   `result/aggregate.py` 的整数一致性检查（S·K·η 为整数）防止口径混用。
7. **生成器与基准算例**：基准文件的订单到达间隔均值约 14.5–22 s，交期松弛集中在文件名的 DDT 附近；`data/generator.py` 的默认
   分布按这些统计（到达间隔 rand[1,40] s、每算例一个 DDT、松弛 [0.6,1.55]×DDT），论文表 5 由配置与 `params.yaml` 生成。

## B. 实现细节与已知局限

8. **特征只统计已到达订单**：`raw_opes[:, 6]` 的"未完成同产品订单数"不含尚未到达的订单。
9. **按单个观测归一化**：`agent/normalize.py` 对交期与加工率按观测归一化，同一观测在任何 batch 中得到相同 logits；
   `eval.py --batch-episodes` 默认 1，评测 episode 彼此独立。
10. **检查点口径**：`best_val_checkpoint.pt` 按两个验证算例的贪心均值选择（评测默认用它）；`best_greedy_checkpoint.pt` 按
    更新后策略在训练算例上的贪心目标值选择；`best_checkpoint.pt` 按本轮采样 episode 的达成率均值选择。
11. **`instance_selection` 的 `fixed` 与 `round_robin` 行为相同**（都按 `iteration % 算例数` 轮询）；单算例时无差别。
12. **非法动作抛错**：`step()` 对非法 (机器, 工序类型) 对与越界订单秩抛 `ValueError`；策略与规则的候选集与仿真器一致。
13. **多头注意力形状**：`num_heads` 的任何一项不为 1 时 GAT 层形状不匹配；配置固定为 `[1, 1]`。
14. **工业 3D 打印案例不可由本仓库复现**：案例数据与运行记录不在仓库中；案例工艺（`data/case/process.yaml`）只作为生成器能力保留。
15. **`episode_seconds` 虚高**：在同步向量化采样下，每条 episode 的秒数包含等待同批其它 episode 的时间。
16. **`train_metrics.csv` 追加语义**：训练器对已存在的 `train_metrics.csv` 追加而不清空，`log.csv` / `curve.csv` 在非续训时重建；
    跑干净的实验请删除该 run 目录（脚本用独立目录避免此问题）。
17. **`hgnn_no_fluid` 模型类型不存在**：`model_type` 只接受 `hgnn` 与 `mlp`；无流体消融用 `fluid_mode: off` 或 `fluid_features: off`。
18. **求解器**：流体 LP 与 MILP 一律用 scipy 的 HiGHS（单线程、确定性，跨机器数值一致）；`fluid_backend: gurobi` 只是未受支持的
    显式选项（无 gurobipy 时走启发式回退，`config_snapshot.yaml` 记录实际后端）。
19. **rollout 设备**：采集固定在 CPU（规避 Windows 显卡驱动 TDR 重启），PPO 更新在 `cuda:0`（不可用时 CPU）。
20. **多进程采集**：`env.collector_workers > 0` 时各 worker 进程独立求解 HiGHS，数值与进程内路径逐位一致
    （`tests/test_collector.py`）；DQN / DDQN 的采集器与贪心评估仍在训练进程内，该键对它们无效。
21. **检查点不入库**：`result/` 中的记录不含训练检查点。评测所用的策略导出为 `policy.pt` 并入库（权重与配置，不含优化器状态；
    `eval.py --ckpt` 可直接读取），据此可不重训而重复评测：24 次训练各有一个策略文件（`result/seeds/runs.csv` 的 `policy_file`
    列）。`run_07` 与 `run_10` 遇到已有的评测记录时原样保留，不要求检查点。
22. **run 与种子**：`result/<method>/run<k>/` 一律用种子 k（`scripts/_bootstrap.py` `run_seed`），写入快照；训练脚本对每个作业
    都显式传 `--seed`（`train.py` 不带参数时的缺省种子为 42，脚本不依赖它）。
23. **完成判定**：训练器在 `finally` 中写 `train_meta.yaml`，被中断或出错的 run 也有该文件；脚本按 `stop_reason`
    （`max_iterations` / `early_stop`）判断完成，其余情况重新执行命令时从 `last_checkpoint.pt` 续训。
24. **续训不是逐位复现**：续训时随机数流从种子重新开始，HSDDQN 的回放缓冲不随检查点保存；续训的 run 仍是该种子下的一次
    有效训练，`train_meta.yaml` 的 `start_iteration` 与 `result/seeds/runs.csv` 的 `resumed` 记录了这一点。
25. **代码指纹**：快照的 `git_commit` 在没有 git 的检出里为 `unknown`；`code_fingerprint` 是训练与评测代码文件的 SHA-256
    （`result/logger.py`，换行符归一），与是否有 git 无关，`python tools/code_fingerprint.py` 可在任何检出上重算。
26. **合并文件的浮点末位**：读入再写出 CSV 时，不同 pandas 版本可能改变浮点数最后一位的写法；合并与聚合脚本经
    `result/csvio.py` 写文件，表的内容不变（数值相对误差 1e-9 内）时保留原文件。
27. **首个评测算例的计时**：评测进程里第一条回合的计时包含 LP 求解器首次调用的一次性初始化，这部分记在 `fluid_ms` 里。
    评测按固定顺序进行，基准档的第一个算例是 `DDT500_num50`，所以带流体规划的方法在这一格的每决策时间偏高（FSHGRL 三次训练
    的均值 21.3 ms，其余十四个配置 13.3–14.2 ms）；不解 LP 的方法（NF、HGNN-PPO、HSDDQN）没有这一现象。论文正文说明了这一点。
28. **由策略文件重新评测与软件版本**：贪心解码取候选得分的最大者，得分接近时不同版本 PyTorch 的浮点末位差异会改变所选动作，
    此后整条回合随之不同。用记录的版本（Python 3.10、PyTorch 2.1.2）在另一台机器上重新评测仓库里的 24 个策略，
    792 条贪心回合的按期订单数与决策次数全部与记录相同（`result/seeds/policy_check.csv`）；换用 PyTorch 2.15 时 18 个策略仍
    逐回合相同，其余 6 个有回合的按期订单数不同：FSHGRL-NG 的 run 1、2、3 分别 28、23、24 条，FSHGRL-NF 的 run 2 有 14 条，
    FSHGRL-NM 的 run 1 有 2 条，FSHGRL-NA 的 run 1 有 1 条（`result/seeds/policy_check_pytorch215.csv`，共 792 条中 700 条相同）。
    因此一个策略文件在新版本下复现不出记录，并不说明它不是当时评测的策略；逐回合核验请用记录的版本
    （`tools/verify_policies.py`，README §12）。核验所用的版本随每个 run 的新评测记录写入 `versions.yaml`，
    `policy_check.csv` 的 `python`、`torch` 两列取自它，而不是汇总时所在机器的版本。
