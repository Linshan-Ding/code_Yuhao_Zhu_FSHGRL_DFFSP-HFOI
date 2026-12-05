# 实验设计规格（泛化型范式）

## 0. 问题、范式与声明

- 问题：DFFSP-HFOI，最大化订单按时达成率 `eta = N_c / S`（N_c 为整条 episode 结束时按期完成的订单数，S 为订单总数，丢弃订单计入分母）；
  契约目标值 `obj = 1 - eta`（最小化），`gap` 以各算例最优确定性规则（FIFO、MOR、MWKR）为参考（`data/instances/reference.csv`）。
- 训练范式：**泛化型（generalization）**。基础实验每个方法训练**一个**策略（run 1，固定种子 1 并记录；种子复现实验另加
  种子 2、3，见 §7）：1000 轮，第 k 轮用训练池的第 k 个
  生成算例（每个算例恰用一次，即论文"每个 epoch 一个新算例"），每轮 8 条完整 episode 后一次 PPO 更新。测试集是训练中从未见过的
  15 个基准算例与 6 个到达模式算例；所有表格报告未见算例上的零样本结果。
- 取点协议：每轮 PPO 更新后，当前策略在本轮训练算例上跑一次贪心 episode（`curve.csv`）；每 10 轮（`val_every`）在两个验证算例
  `DDT500_num50`、`DDT1200_num100`（图 7 的两个算例）上各跑一条贪心 episode（`val_curve.csv` = 图 7 的数据）。
- 模型选择：`best_val_checkpoint.pt`（两算例贪心均值最优轮）。这两个算例也在测试集内，论文 5.1 节如实写明。
- 流体引导：`fluid_features on` + `fluid_mask true`（u* > ε_f = 1e-5 的合法 (机器, 工序类型) 对，空集回退），`fluid_recompute decision`，
  后端 HiGHS（`fluid_backend: scipy`；`config_snapshot.yaml` 记录实际后端）。
- 不设预实验（`configs/pilot.yaml` `enabled: false`）；工业案例不由本仓库生成（案例数据不在仓库；现场使用文中的派工规则）。

## 1. 算例（`docs/reproduce.md` §2 的档位表）

基准 15 个外部文件；生成档位 train（1000）、arrival（6）、small（12）由 `configs/instance.yaml` `instance.pools` 定义，
`scripts/run_01_prepare_data.py` 生成，种子入库，`data/instances/index.csv` 1033 行。生成器默认分布按基准统计（到达间隔 rand[1,40] s、
每算例一个 DDT、松弛 [0.6,1.55]×DDT）；到达模型 uniform / exponential / bursty 以负荷率 ρ 参数化；small 档为基准结构下 S∈{6,8,10,12} ×
DDT∈{500,900,1500}。每个算例的 `params.yaml` 记录到达、松弛、负荷统计。

## 2. 方法与 run 矩阵（`docs/run-matrix.md`）

| 方法 id | run 数（`configs/runs.yaml`） | 评测档位 | 配置 |
|---|---|---|---|
| ours | 1 | benchmark, arrival, small | `configs/{instance,env,algo}.yaml` |
| nfe、nm、nf、ng、na | 各 1 | 同上 | `configs/ablation/*.yaml` |
| hsddqn、hgnn_ppo | 各 1 | 同上（流体引导关闭） | `configs/baselines/{hsddqn,hgnn_ppo}.yaml` |
| a2c、dqn、ddqn（附加，可省） | 各 1 | 同上 | `configs/baselines/*.yaml` |
| fifo、mor、mwkr | 1（确定性） | benchmark, arrival, small | `baselines/run_rules.py` |
| random、rrc | 10 | 同上 | 同上（RRC 的抽取池含最短加工时间打分，见 `docs/baselines.md`） |
| MILP（论文模型与可放弃变体） | — | small | `baselines/milp_exact.py` |
| ours @ ε_f ∈ {off, 1e-5, 0.05, 0.1, 0.2} | 评测（不重训） | small | `scripts/run_10_sensitivity.py` |
| 8 个学习型方法的 run 2、run 3（种子 2、3） | 各 2（`configs/runs.yaml` `replication`） | benchmark, arrival, small | 与 run 1 相同；`scripts/run_11`–`run_13`，§7 |

消融为流体引导的 2×2 因子设计（nfe：特征关、掩码开；nm：特征开、掩码关；nf：都关）加编码器（ng）与候选自注意力（na）。
对比方法的改编范围见 `docs/baselines.md`。

## 3. 训练参数表（`configs/algo.yaml`，`train_confirmed: true`）

| 参数 | 值 |
|---|---|
| 轮数 / 每轮 episode / 训练算例 | 1000 / 8 / 每轮一个新的训练池算例 |
| 学习率 / 调度 / 优化器 | 3e-4 / 无 / Adam (0.9, 0.999) |
| γ / GAE λ / PPO 轮次 / 截断 | 1.0 / 0.95 / 3 / 0.2 |
| c1 / c2 / c3 / 梯度裁剪 / 目标 KL | 1.0 / 0.5 / 0.01 / 0.5 / 0.03 |
| minibatch / 候选订单 k / 掩码阈值 | 512 / 5 / 1e-5 |
| 网络 | 嵌入 16/16，2 层 HGNN（1 头），隐藏 256，actor / order-actor / critic 3 × 128（tanh），候选自注意力 1 头 × 66 维 + 层归一化 |
| 验证 / 早停 | 每 10 轮，两个基准算例各一条贪心 episode；早停关闭 |
| 设备 | 采集 CPU，更新 cuda:0（不可用回退 CPU），`fluid_threads: 1` |

表 6 由 `paper_assets/scripts/make_tables.py` 的 `hyperparameters()` 直接从配置生成。

## 4. 评测协议（所有方法统一）

`eval.py`：每个方法的 `best_val_checkpoint.pt` 在快照 `eval_tiers` 的每个算例上跑贪心 1 条 + 采样 10 条（`batch_episodes 1`，逐条独立），
CPU 单线程；每决策时间 = episode 墙钟 / 决策次数（含 LP、观测构建、策略前向）。表格主值为贪心 η（单次训练），因此 S · η 为整数
（`result/integer_check.csv` 机检）；采样均值进附录。规则：确定性规则 1 条，Random / RRC 10 条。敏感性：同一策略在 small 档上按
5 个阈值评测，以 MILP 最优值为参照。

## 5. 统计

基准档 15 个配置上主方法对每个对比方法做配对 Wilcoxon 符号秩检验（精确枚举、零差剔除、平均秩、两侧），Holm 校正（家族 = 全部对比方法）；
Friedman 检验给平均秩；其它档位报告 `generalization.csv`（均值、与最优规则的胜/平/负）。单次训练下标准差列留空。

## 6. 落盘契约

数据侧：`data/instances/index.csv`、`<tier>/<id>/{<id>.txt,params.yaml}`、`reference.csv`。
run 侧（`result/<method>/run1/`）：`train_metrics.csv`、`curve.csv`、`val_curve.csv`（`epoch, instance_id, obj, fulfillment_rate,
completed, total_orders, wall_time_s`）、`log.csv`（含掩码统计与验证列）、`fixed_set_final.csv`、`config_snapshot.yaml`（范式、训练池大小、
验证设置、评测档位、实际流体后端、种子、git 提交）、`train_meta.yaml`、检查点（不入库）。
汇总侧：`eval_results.csv`、`incumbents.csv`、`rules.csv`、`integer_check.csv`、`stats_summary.csv`、`generalization.csv`、`paired_tests.csv`、
`ablation_results.csv`、`advantage_table.csv`、`friedman.csv`、`conv_<method>.csv`（验证目标值曲线）、`milp/milp_results.csv`、
`sensitivity/eps_<v>/eval_results.csv`、`sensitivity.csv`；表：`paper_assets/tables/*.tex`（每张表同时落 CSV）。

## 7. 种子复现实验（三个训练种子）

**设计。** 论文的 8 个学习型方法（ours、nfe、nm、nf、ng、na、hsddqn、hgnn_ppo）各有三个 run：run 1 是基础实验的记录（种子 1），
run 2、run 3 由 `scripts/run_11_train_seeds.py` 训练（种子 2、3）。同一方法的三个 run 使用同一训练池、同一算例顺序、同一套超参与
同一评测协议，只有种子（网络初始化与动作采样）不同；`run_11` 启动前把当前配置与 run 1 快照记录的 `train_paras` 逐项比对，
`result/seeds.py` 在统计前再核对每个 run 的种子等于 run 序号、配置与 run 1 相同，不满足即中止。规则没有训练种子，仍用
`result/rules.csv` 的记录。基础实验的文件不因补充实验而改变。

**三种读数**（同一批训练，不追加训练）：

1. *表格口径*：每个 run 的 `best_val_checkpoint.pt` 在 15 个基准配置上各一条贪心 episode（即论文表格的协议），取 15 个配置的
   均值为该 run 的值；另记录 10 条采样 episode 的均值。
2. *训练池读数*：每轮更新后，当前策略在该轮训练池算例上跑一条贪心 episode（`curve.csv`）。所有方法按同一顺序遇到同一批算例，
   取第 500–999 轮（`replication.curve_window`）共 500 个算例的均值。这一读数不经过检查点选择，算例数是表格口径的三十多倍，
   用来核对表格口径下的差别是否依赖于所选的检查点与 15 个配置。
3. *掩码统计*：每个 run 在训练期与基准评测中的剪枝比例、每条 episode 被去掉的候选对数、被触发的 episode 数。

**统计量。** 每个方法：三个 run 的值、均值、标准差（n − 1）、最小值与最大值。FSHGRL 对每个对比对象：均值之差；逐种子（同序号）
的差与胜/平/负；3 × 3 个种子配对中 FSHGRL 更高的个数与差值范围（不依赖于种子如何配对）；两组 run 值的区间是否分离
（FSHGRL 的最小值高于对方的最大值）；以及对每个配置的跨种子均值做的配对 Wilcoxon 检验（精确、Holm 校正）。流体引导的 2×2
设计（特征 × 掩码）给出五个效应与交互项：有特征时掩码的作用（ours − nm）、无特征时掩码的作用（nfe − nf）、有掩码时特征的
作用（ours − nfe）、无掩码时特征的作用（nm − nf）、两者合用（ours − nf），交互项为 (ours − nm) − (nfe − nf)；每个效应在三种
口径（基准档贪心、基准档采样、训练池窗口）下各算一遍。

**判读规则（先于补充实验的结果确定）。** 对任一比较"A 高于 B"：

- 称为*跨种子一致*：表格口径与训练池读数下，A 的三个 run 值都高于 B 的三个 run 值（9 个配对全为正）；
- 称为*方向一致、幅度与种子波动同量级*：两种读数下均值之差为正，但两组 run 值的区间有重叠；
- 称为*未成立*：任一读数下均值之差不为正。

三种口径的数值对每个比较全部报告，不因结果取舍。关于流体掩码：只有 ours − nm 跨种子一致时，才把增益表述为"在已有流体特征时
掩码仍带来的增益"；若只有 nfe − nf 跨种子一致，则表述为"掩码单独即可带来流体引导的收益、与特征携带的信息重叠"；流体引导
整体的结论以 ours − nf 为准。三个种子只能粗略估计种子间的波动，标准差与区间按此理解，表注如实写明 run 数。

**产物。** `result/seeds/*.csv`、`paper_assets/tables/seed_*.tex`、`paper_assets/figures/generated/seed_*`（清单见 README §11.3）。
论文的表图取三次训练的均值：`scripts/run_15_paper_seeds.py` 用基础实验的同一套生成程序读入 `result/seeds/eval_results.csv`，
写出 `result/seeds/paper/`、`paper_assets/tables/seeds/`、`paper_assets/figures/generated/seeds/`（README §8、§12）。
可选诊断 `scripts/run_14_mask_switch.py`：FSHGRL 的各 run 在 15 个基准配置上评测期关掉掩码（不重训）与正常评测的对比。

## 8. 变更记录

| 日期 | 变更 | 理由 |
|---|---|---|
| 2026-10 | 流体候选掩码与 `fluid_features` 开关；HiGHS 后端 | 论文描述的剪枝在实现中可复现、可开关 |
| 2026-10 | 泛化型范式：训练池 / 验证集、`round_robin` 选例、验证钩子、`best_val_checkpoint.pt` | 一个策略在未见算例上评测 |
| 2026-10 | 修复 known-issues 8、9、12 | 数值行为与论文描述一致 |
| 2026-10 | 变体 nfe / nm / na；生成器到达模型、结构与案例工艺 | 消融的 2×2 设计与到达模式实验 |
| 2026-10 | HSDDQN（层级 DDQN）与 HGNN-PPO (adapted)；对比方法一律关闭流体引导 | 可复现的学习型对比方法 |
| 2026-10 | `baselines/milp_exact.py`：MILP、验证器、回放、穷举 | 模型正确性检查 |
| 2026-10 | 整数一致性检查、`generalization.csv`、超参表与算例统计表由配置 / 参数生成 | 表格数字可追溯 |
| 2026-10-30 | 规模定稿：1000 轮、每方法 1 run、训练池 1000（每轮一个）、验证 = 两个基准算例每 10 轮、档位 train/arrival/small、无预实验、无案例实验、敏感性为评测期阈值扫描；流体 LP 与 MILP 一律用 HiGHS | 最小代价完成全部实验 |
| 2026-12 | 种子复现实验：run k 固定用种子 k；`scripts/run_11`–`run_13`、`result/seeds.py`、三种读数与判读规则（§7）；训练完成按 `train_meta.yaml` 的停止原因判断；评测记录在没有检查点时保留；合并与聚合文件内容不变时不重写；快照记录代码指纹；评测所用策略导出为 `policy.pt` | 估计种子间的波动；基础实验的文件不因追加训练而改变 |
