# FSHGRL for DFFSP-HFOI —— 论文代码与实验结果

论文：*Fluid-Guided Sparse Heterogeneous Graph Reinforcement Learning for the Dynamic Flexible Flow Shop
Scheduling Problem with High-Frequency Order Insertion*（FSHGRL）。本仓库是论文实验的代码、算例、评测记录与全部表图的
生成链，按 `opt-paper-codegen` 技能的五大模块骨架（configs / data / environment / agent / result）组织：

- `result/`：论文实验的完整记录——每个方法、每次训练一个 run 文件夹 `result/<method>/run<k>/`（训练曲线、验证曲线、日志、
  配置快照、评测记录；run k 固定用种子 k），规则、敏感性与精确求解的记录，以及根级聚合（`eval_results.csv`、
  `paired_tests.csv` 等，对应基础实验 run 1）和三种子补充实验的聚合 `result/seeds/`。训练检查点不入库。
- `paper_assets/`：表图生成链（`scripts/make_tables.py`、`figures/src/*.py`）及其产物（`tables/*.tex|csv`、
  `figures/generated/*.pdf|png`）；论文仓库只复制产物。论文的表图取三次训练的均值，这一版在 `tables/seeds/`、
  `figures/generated/seeds/` 与 `tables/seed_*`、`figures/generated/seed_*`（§8、§12）；`tables/`、`figures/generated/`
  根目录下的同名文件是单次训练（run 1）的版本。
- `docs/`：复现手册 `reproduce.md`、实验设计规格 `experiment-spec.md`、run 矩阵 `run-matrix.md`、对比方法 `baselines.md`、
  实现说明与已知局限 `known-issues.md`、论文结论与数据文件的对应 `claim-verdicts.md`、论文要素与代码的对应
  `paper-code-map.md`。

实验规模：基础实验每个方法训练 1 次（run 1，种子 1）、1000 轮，验证集为基准算例 `DDT500_num50` 与 `DDT1200_num100`，
测试集为 15 个基准算例 + 6 个到达模式算例，12 个小算例做精确求解与阈值敏感性（§4–§7）。补充实验为 8 个学习型方法各再
训练 2 次（种子 2、3），得到三个训练种子的结果；**命令见 §11**。

## 1. 问题与假设

**问题**：高频插单柔性流水车间（DFFSP-HFOI）。订单按到达时间动态进入，每个订单有交期；目标是**最大化订单按时达成率**
`eta = N_c / S`（N_c 为整条 episode 结束时按期完成的订单数，S 为订单总数，丢弃订单计入分母）。实验契约文件统一用
**最小化**的目标值 `obj = 1 - eta`，`gap` 以各算例最优确定性规则（FIFO、MOR、MWKR）为参考解（`data/instances/reference.csv`）。

**MDP**（`environment/simulator.py`，NumPy 离散事件仿真）：
- 决策点：出现"空闲机器 + 该机器所属工序有等待订单"时；候选动作 = 合法 (机器, 工序类型) 对 × 该工序类型按交期排序的前
  `order_top_k`（5）个订单；
- 流体引导（`configs/env.yaml`）：每个新状态求解一次容量分配 LP（按状态签名缓存），其解有两种用法——`fluid_features`
  两列工序类型节点特征，`fluid_mask` 候选掩码（只保留 u* > `fluid_mask_threshold` = 1e-5 的合法对，空集回退全部合法对，
  回退次数记入 `log.csv`）；求解后端 `fluid_backend: scipy`：HiGHS（`scipy.optimize.linprog`，精确、无许可证、单线程确定性），
  实际后端写入 `config_snapshot.yaml`；
- 状态：工序类型节点（12 维）与机器节点（5 维）的异质图，另有候选订单的剩余交期，交期与加工率**按单个观测**归一化；
- 奖励：`(完成增量 - discard_penalty × 丢弃增量) / S`，整条 episode 的累计奖励等于 `2 eta - 1`（`tests/test_rules.py`）；
  订单一旦无法按期完成即被丢弃；非法动作抛错。

**训练范式**：`generalization`（泛化型，`configs/instance.yaml`）。基础实验每个方法训练**一个**策略（run 1，固定种子 1 并记录）：
1000 轮，第 k 轮用训练池的第 k 个生成算例（1000 个，每个恰用一次），采集 8 条完整 episode 做一次 PPO 更新；每 10 轮在两个
基准验证算例 `DDT500_num50`、`DDT1200_num100`（图 7 的两个算例）上各跑一条贪心 episode（`val_curve.csv`），验证均值
最优的检查点 `best_val_checkpoint.pt` 用于评测；评测档位是 15 个基准算例、6 个到达模式算例与 12 个小算例，所有表格报告
零样本结果（两个验证算例同时在测试集内，论文 5.1 节写明）。逐算例范式（`paradigm: per_instance`）仍可用。

**方法**（方法 id 用于目录名与 `eval_results.csv` 的 `method` 列）：

| id | 方法 | 配置 | 说明 |
|---|---|---|---|
| `ours` | FSHGRL：PPO + 流体特征 + 流体掩码 + 稀疏异质图策略（候选自注意力） | `configs/{instance,env,algo}.yaml` | |
| `nfe`、`nm`、`nf` | 流体引导的 2×2 消融：去特征 / 去掩码 / 都去 | `configs/ablation/{nf_feature,nf_mask,nf}.yaml` | |
| `ng`、`na` | 逐节点 MLP 编码器替代图编码 / 去候选自注意力 | `configs/ablation/{ng,no_sparse_attn}.yaml` | |
| `hsddqn`、`hgnn_ppo` | 层级 Double DQN（改编）、HGNN-PPO (adapted) | `configs/baselines/{hsddqn,hgnn_ppo}.yaml` | 流体引导关闭，`docs/baselines.md` |
| `a2c`、`dqn`、`ddqn` | 附加学习型基线 | `configs/baselines/*.yaml` | 可省（`run_05` 的 `EXTRA`），不在论文表格中 |
| `fifo` `mor` `mwkr` `random` `rrc` | 调度规则 | `baselines/run_rules.py` | 与策略相同的候选集；RRC 每条 episode 从 FIFO、MOR、MWKR 与最短加工时间打分中随机抽一条 |
| MILP | 论文 3.2 节的模型（另含可放弃变体的核对） | `baselines/milp_exact.py` | small 档精确求解 |
| ours @ ε_f | 剪枝阈值敏感性（评测期，不重训） | `configs/sensitivity/*.yaml` | `scripts/run_10` |
| 8 个学习型方法 × 种子 2、3 | 三种子补充实验：与 run 1 相同的配置，只换种子 | `configs/runs.yaml` 的 `replication` | `scripts/run_11`–`run_13`，§11 |

训练参数表即 `configs/algo.yaml`（`train_confirmed: true`），论文表 6 由配置生成（§8）。

## 2. 环境配置

Python 3.10 以上（本次验证 3.13）；CPU 即可运行，有 NVIDIA GPU 时 PPO 更新默认放在 `cuda:0`（CUDA 不可用自动回退 CPU）。
流体 LP 与 MILP 都用 scipy 自带的 HiGHS；可选依赖：`visdom`、`psutil`。

```
pip install -r requirements.txt
```

安装自检（单元测试约 95 个，本机约 4 分钟）：

```
python -m pytest tests
```

实测耗时（本机：4 核 CPU、无 GPU、Python 3.13、torch 2.14 CPU 版、每作业 1 个 BLAS 线程、HiGHS 后端）：

| 步骤 | 实测 |
|---|---|
| §3 冒烟 `run_00` | 约 3 min（含三种子补充实验的整条链路；HiGHS 掩码下每个决策解一次 LP） |
| 一次 PPO 迭代（8 个环境 + 贪心评估，S=50 到 150） | 20–90 s；每 10 轮两条验证 episode 约 3 s |
| 单个 run，1000 轮 | 作者平台约 7 h（FSHGRL）到 11.5 h（NG），见 `docs/run-matrix.md` |
| §5 规则基线 `run_06`（33 个评测算例） | 约 5 min |
| §5 精确求解 `run_08`（12 个小算例，两个变体） | 约 1 min（本机 24 次求解全部最优，单次 ≤ 2.6 s） |
| §6 评测，每个检查点（33 算例 × 贪心 + 10 次采样） | 约 30 min；敏感性 `run_10` 约 10 min |
| §11 补充实验：16 个训练作业 + 16 个检查点的评测 | 训练单作业 11–19 h（run 1 各方法训练日志的墙钟）；三台机器各 3 个并发作业时约一天半；评测约 8 CPU·h（可并行）；统计出表出图约 10 s |

## 3. 冒烟自检（先跑这条，约 3 分钟）

泛化型布局的整条链路（`configs/smoke.yaml`：3 个训练池算例 × 2 轮 × 2 个环境，两个基准验证算例，评测、规则、聚合、出图出表），
随后是三种子补充实验的同一条链路（`run_11`–`run_13` 与可选的 `run_14`，两个方法 × run 1、2，各 2 轮），最后是单元测试；
产物在 `result/smoke/`（不入库），不触碰论文数据：

```
python scripts/run_00_smoke.py
```

## 4. 数据准备

```
python scripts/run_01_prepare_data.py
```

生成 `configs/instance.yaml` `instance.pools` 的全部档位（种子固定，重跑逐字节相同），为每个算例写 `params.yaml`
（订单数、到达间隔均值与变异系数、负荷率 ρ、交期松弛、加工时间统计），重建 `data/instances/index.csv`（1033 行）：
benchmark 15（外部文件，不重新生成）、train 1000（种子 1000–1999）、arrival 6、small 12；各档位的生成设定见 `docs/reproduce.md` §2。
验证集不是生成档位，而是 `configs/instance.yaml` 指定的两个基准文件。
单独生成算例：`python -m data.generator --help`（到达模型 uniform / exponential / bursty、负荷率 `--rho`、结构覆盖、案例工艺）。

## 5. 训练、规则与精确求解

预实验关闭（`configs/pilot.yaml` `enabled: false`，`run_02` 打印 SKIP），正式训练直接开始；每个方法 1 个作业，
布局 `result/<method>/run1/`，种子 1（训练参数表未确认时拒绝启动；种子 2、3 的训练见 §11）：

```
python scripts/run_03_train_ours.py
python scripts/run_04_train_ablations.py
python scripts/run_05_train_learned_baselines.py
```

产物：`result/<method>/run1/`，内含 `train_metrics.csv`（逐迭代记录）、`curve.csv`（逐轮贪心目标值）、
`val_curve.csv`（每 10 轮两个验证算例的贪心达成率，图 7 的数据）、`log.csv`（训练诊断：`approx_kl`、掩码统计、验证均值等）、
`best_val_checkpoint.pt`（§6 评测默认用它）、`best_greedy_checkpoint.pt`、`best_checkpoint.pt`、`last_checkpoint.pt`
（断点续训；检查点不入库）、`config_snapshot.yaml`（生效配置、范式、训练池大小、验证设置、评测档位、实际流体后端、种子、git 提交）、
`train_meta.yaml`、`fixed_set_final.csv`。作业是否完成按 `train_meta.yaml` 的停止原因判断（`max_iterations`）：被中断的作业
重跑同一条命令时从 `last_checkpoint.pt` 续训，已完成的作业自动跳过。实时曲线：另开终端
`python -m visdom.server` 并把 `configs/algo.yaml` 的 `viz.viz` 置 true。多进程采集（`configs/env.yaml` 的 `collector_workers`）
与进程内路径逐位一致，开启前用 `tools/profile_collector.py` 实测。

规则基线与精确求解是纯 CPU 作业，`run_all.py` 让它们与训练重叠：

```
python scripts/run_06_run_rules.py
python scripts/run_08_milp_check.py
```

产物：`result/rules/<rule>/eval_results.csv`、`result/rules.csv`（benchmark、arrival、small 三档）与 `data/instances/reference.csv`；
`result/milp/milp_results.csv`（small 档的最优值、状态、求解时间、验证器与仿真器回放核对，论文模型 A 与可放弃变体 B 各一行）。

## 6. 评测、敏感性与实验数据生成

```
python scripts/run_07_eval_main.py
python scripts/run_10_sensitivity.py
```

`run_07` 对 `result/<method>/run1/best_val_checkpoint.pt` 按该 run 快照的 `eval_tiers`（benchmark + arrival + small）各跑贪心 1 条
+ `eval.sampled_episodes`（10）条采样 episode（逐条独立），带决策时间分项，再与规则结果合并。已有 `eval_results.csv` 的 run
不再评测、其记录原样合并（不需要检查点）；合并后的表没有变化时文件保持原样。`run_10` 用 `ours/run1` 在 small 档上
以 ε_f ∈ {off, 1e-5, 0.05, 0.1, 0.2} 评测（不重训）。

产物：`result/eval_results.csv`，每行一个 (算例, 方法, run, 解码方式, episode)，契约列 `instance_id, method, run_id, tier,
scale, obj_model, obj_ref, gap, feasible, infer_time_ms`，其后 `decode, episode, eval_batch, fulfillment_rate, completed,
discarded, total_orders, decision_count, policy_ms, obs_ms, fluid_ms, sim_ms, fluid_backend, candidate_pairs_mean,
masked_pairs_mean, mask_fallback_rate, ddt, checkpoint, checkpoint_iteration`；聚合时另算每次决策的时间
`decision_time_ms = infer_time_ms / decision_count`（论文的"time"口径）。另有 `result/incumbents.csv`、
`result/sensitivity/eps_<v>/eval_results.csv` 与 `result/sensitivity.csv`（含 `threshold` 列）。
单个检查点的评测：`python eval.py --help`（`--tiers` 指定档位，`--config` 叠加评测期覆盖层）。

## 7. 统计聚合

```
python scripts/run_09_aggregate_stats.py
```

环境变量 `FSHGRL_EXCLUDE_METHODS`（逗号分隔的方法 id）可把方法留在表格、检验与图之外，它们的记录仍在 `result/`；默认为空。
`run_09` 只聚合基础实验（run 1）：补充实验的 run 2、run 3 不进入下列文件，由 `run_13` 另行聚合到 `result/seeds/`（§11）。

产物：`result/integer_check.csv`（每 (算例, 方法, 解码) 组 S × episode 数 × 平均 η 必为按期订单数，违反即中止）、
`result/stats_summary.csv`、`result/generalization.csv`（方法 × 档位：η 均值、`completed_mean`、每决策时间、最优确定性规则与
逐算例胜/平/负）、`result/paired_tests.csv`（基准档 15 个配置的配对 Wilcoxon：精确 p 值、Holm 校正）、`result/ablation_results.csv`、
`advantage_table.csv`、`friedman.csv`、`conv_<method>.csv`（验证目标值随轮数）；
图：`paper_assets/figures/generated/`；表（`paper_assets/tables/`，每张表同时落 CSV）：
`ablation.tex`、`comparison_pdr.tex`（及分组表头版 `_grouped`）、`comparison_drl.tex`、`wilcoxon.tex`（基准档）、
`generalization_arrival.tex`、`generalization_small.tex`（零样本档位）、`hyperparameters.tex`（表 6，由配置生成）、
`generator_settings.tex`、`instance_statistics.tex`（表 5，由配置与 `params.yaml` 生成）、`milp_small.tex`（全表）与
`milp_small_compact.tex`（附录 A）、`sampled_decoding.tex`（附录 C）、`sensitivity.tex`（表 12）、`evaluation_statistics`、
`training_statistics`（正文引用的统计量）。

一键跑完 §4–§7（按依赖并发调度：数据 → 训练三组作业 ‖ 规则 ‖ 精确求解 → 评测 ‖ 敏感性 → 聚合）：

```
python scripts/run_all.py
```

## 8. 产物与论文表格的对应

论文的学习型方法各有三次训练（种子 1、2、3），表图取三次的均值。下表按稿件的编号列出每张表、每幅图的文件与生成脚本；
`tables/seeds/` 指 `paper_assets/tables/seeds/`，`tables/` 指 `paper_assets/tables/`，图同理。

| 论文 | 表体 / 图 | 数据 | 生成脚本 |
|---|---|---|---|
| 表 5（生成设定与算例统计） | `tables/generator_settings.tex`、`tables/instance_statistics.tex` | 配置、`params.yaml` | run_01、run_09 |
| 表 6（设置） | `tables/seeds/hyperparameters.tex` | 配置文件 | run_15 |
| 表 7（消融）、图 9 | `tables/seeds/ablation.tex`、`figures/generated/seeds/ablation_paired_gains` | `result/seeds/eval_results.csv` | run_15 |
| 表 8、图 13（各次训练） | `tables/seed_replication.tex`、`figures/generated/seed_replication` | `result/seeds/seed_summary.csv`、`seed_paired.csv` | run_13 |
| 表 9（2×2 效应）、图 8（训练池曲线） | `tables/seed_factorial.tex`、`figures/generated/seed_training_fluid` | `result/seeds/seed_factorial.csv`、`seed_training_curve.csv` | run_13 |
| 表 10、11（规则、学习型对比）、图 10–12 | `tables/seeds/comparison_pdr_grouped.tex`、`comparison_drl_grouped.tex`、`figures/generated/seeds/decision_time_configurations`、`quality_time_tradeoff`、`baseline_advantage_heatmap` | `result/seeds/eval_results.csv` | run_15 |
| 表 12（配对检验） | `tables/seeds/wilcoxon.tex` | `result/seeds/paper/paired_tests.csv`、`friedman.csv` | run_15 |
| 表 13（到达模式） | `tables/seed_generalization_arrival.tex` | `result/seeds/seed_summary.csv` | run_13 |
| 表 14、图 14（阈值敏感性，run 1 的策略） | `tables/sensitivity.tex`、`figures/generated/sensitivity_threshold` | `result/sensitivity.csv` | run_10、run_09 |
| 表 15（掩码的作用量） | `tables/seed_mask_summary.tex` | `result/seeds/seed_mask_stats.csv`、`mask_switch.csv` | run_13、run_14 |
| 图 7（验证曲线，每个验证算例一个面板，三次训练叠放） | `figures/generated/seeds/train_curve` | `result/ours/run<k>/val_curve.csv`、`train_meta.yaml` | run_15 |
| 附录 A（精确求解） | `tables/seeds/milp_small_compact.tex` | `result/milp/milp_results.csv`、`result/seeds/eval_results.csv` | run_08、run_15 |
| 附录 C（采样解码） | `tables/seeds/sampled_decoding.tex` | `result/seeds/eval_results.csv` | run_15 |
| 附录 E（训练池读数） | `tables/seed_training_window.tex` | `result/seeds/seed_training_window.csv` | run_13 |
| 工业案例表 | 案例数据不在本仓库（现场使用文中的派工规则，表中最优规则结果即现场做法） | — | — |

论文要素（公式、设置）与代码文件、函数、配置键、测试的对应见 `docs/paper-code-map.md`。

## 9. 启动方式与并发度

### 9.1 命令行启动（默认方式，跨平台）

§3–§7 的命令零参数照抄即可，每条用脚本内置的默认并发度。想改并发路数时在命令后加一个数字（bash 与 PowerShell
写法一致）：

```
python scripts/run_04_train_ablations.py 3
python scripts/run_all.py 1
```

这个数字是**上限而非承诺**：脚本按 CPU 核数、可用内存（有 GPU 时按空闲显存）把它夹到设备撑得住的路数并打印理由，
例如 `[PARALLEL] requested 4, clamped to 3: 4 cores - 0 environment workers - 1`；作业因内存不足失败时并发度自动降
一档并重排该作业，下限 1 路。传 `1` 即全串行，排障时用。每个作业写自己的 `result/<作业名>/stdout.log`，控制台只打印
进度表。一次改全部脚本的默认值就改 `configs/parallel.yaml`（`max_concurrent`，以及每作业的 BLAS 线程数
`threads_per_job`，默认 1 以保证各作业耗时可比）。三台 RTX 5060 台式机的分配建议见 `docs/reproduce.md` §8。

| 步骤 | 可并行 | 资源 | 默认路数 |
|---|---|---|---|
| §4 数据准备 | 否 | — | 1 |
| §5 训练（ours、消融、对比方法） | 是（作业彼此独立） | CPU/GPU | 2 |
| §5 规则基线、精确求解 | 是，且与训练重叠 | CPU | 1（脚本内串行） |
| §6 评测、敏感性 | 是（每检查点 / 每阈值一个作业） | CPU | 3 |
| §7 统计聚合 | 否 | — | 1 |
| §11 补充实验：训练 `run_11` | 是（16 个独立作业；`--part i/n` 分给多台机器） | CPU/GPU | 2 |
| §11 补充实验：评测 `run_12`、统计 `run_13` | 评测是（每检查点一个作业）；统计否 | CPU | 3 / 1 |

### 9.2 在 PyCharm 中手动启动

所有 `scripts/run_*.py` 都是零参数脚本，PyCharm 里无需任何配置即可运行。

**方式 A（推荐）**：Project 视图里右键目标脚本（如 `scripts/run_03_train_ours.py`）→ **Run**。长训练建议用这种方式：
Run 窗口可随时停止、看完整输出、加断点。

**方式 B（手动新建运行配置）**：Run → Edit Configurations → `+` → Python，逐字段填：

| 字段 | 取值 |
|---|---|
| Name | run_03_train_ours |
| Script path | 工程根目录下的 `scripts/run_03_train_ours.py` |
| Parameters | **留空**即默认并发度；要改并发就填一个数字（如 `3`） |
| Working directory | **工程根目录**（不是 `scripts/`） |
| Python interpreter | 项目虚拟环境解释器 |
| Environment variables | `PYTHONUNBUFFERED=1`；多卡机器另加 `CUDA_VISIBLE_DEVICES=0` |

visdom 面板单独建一个配置：Script path 下拉切换为 **Module name**，填 `visdom.server`，Parameters 留空。

**常见坑**：Working directory 填成 `scripts/` 会让相对路径全部找不到（脚本内已 `os.chdir` 到工程根兜底，但配置仍应
填对）；PyCharm 内置终端在 Windows 上是 PowerShell，本 README 的命令已避开 bash 专有语法，照抄即可；解释器别选成
系统 Python；工程路径含空格不影响以上命令。

## 10. 产物对照表（终检）

| 实验数据文件 | 生成脚本（节号） | 服务论文哪张表/图 |
|---|---|---|
| `data/instances/benchmark/<id>/<id>.txt` | 随仓库发布 | 固定测试集；其中两个兼作验证集 |
| `data/instances/{train,arrival,small}/<id>/{<id>.txt,params.yaml}`、`index.csv` | run_01（§4） | 训练池；到达模式档；精确求解 / 敏感性档；算例统计表 |
| `data/instances/reference.csv`、`result/rules.csv` | run_06（§5） | 规则对比表（表 8）、到达 / small 档的规则列、所有 `gap` 的参考解 |
| `result/<method>/run1/{train_metrics,curve,val_curve,log}.csv` | run_03–05（§5） | 图 7（`val_curve.csv`）、收敛曲线、模型选择记录 |
| `result/<method>/run1/config_snapshot.yaml`、`train_meta.yaml`（检查点 `*.pt` 不入库） | run_03–05 | 复现记录（配置、后端、种子、提交、停止原因） |
| `result/milp/milp_results.csv` | run_08（§5） | 附录 A（`milp_small_compact.tex`） |
| `result/eval_results.csv`、`incumbents.csv` | run_07（§6） | 表 7–11 的达成率与决策时间列；决策时间图 |
| `result/sensitivity.csv` | run_10（§6） | 表 12（`sensitivity.tex`） |
| `result/integer_check.csv`、`stats_summary.csv`、`generalization.csv` | run_09（§7） | 整数一致性机检；均值；表 11 |
| `result/paired_tests.csv`、`friedman.csv`、`ablation_results.csv`、`advantage_table.csv`、`conv_<method>.csv` | run_09（§7） | 表 10；表 7；优势热力图；收敛曲线 |
| `paper_assets/figures/generated/*.pdf`、`paper_assets/tables/*.tex|csv` | run_09（§7） | 论文图表成品（源脚本在 `paper_assets/figures/src/`、`paper_assets/scripts/`） |
| `result/<method>/run{2,3}/`（与 run 1 相同的文件，另有 `policy.pt`） | run_11、run_12（§11） | 三种子补充实验的训练与评测记录 |
| `result/seeds/*.csv` | run_12、run_13（§11） | 三种子的合并评测记录与统计（各种子均值、均值 ± 标准差、配对检验、流体引导 2×2 效应、训练池读数、掩码统计） |
| `paper_assets/tables/seed_*.tex|csv`、`paper_assets/figures/generated/seed_*.pdf|png` | run_13（§11） | 三种子补充实验的表图成品 |
| `result/seeds/paper/*.csv`、`paper_assets/tables/seeds/*.tex|csv`、`paper_assets/figures/generated/seeds/*.pdf|png` | run_15（§12） | 论文表图的三次训练均值版（表 6、7、10–13、A.1、C.1，图 7、9–12） |
| `result/seeds/policy_check.csv`、`result/seeds/policy_check/` | `tools/verify_policies.py`（§12） | 由策略文件重新评测与记录的逐回合比对 |

`result/` 中已入库的记录是论文实验的记录；每个 run 的 `config_snapshot.yaml` 按运行当时的配置文件记录生效参数。

## 11. 补充实验：三个训练种子

基础实验（§4–§7）每个方法训练 1 次（run 1，种子 1）。补充实验为论文的 8 个学习型方法（FSHGRL、五个变体 NFe / NM / NF / NG / NA、
HSDDQN、HGNN-PPO）各再训练 2 次：run 2 用种子 2，run 3 用种子 3，共 16 个训练作业。同一方法的三个 run 配置完全相同
（同一训练池、同一算例顺序、同一套超参），只有种子不同；启动前脚本会把当前配置与 run 1 快照里记录的配置逐项比对，有差异即中止。
run 1 直接使用仓库里已有的记录，不重训、不重评，也不需要它的检查点。基础实验的数据文件与表图（`result/*.csv`、
`paper_assets/` 下原有的表图）不会被改动，补充实验的全部产物都是新文件。

**运行环境**尽量与 run 1 一致（run 1：Python 3.10、PyTorch 2.1.2）；每个 run 的 Python、PyTorch、设备与代码指纹都记录在它的
`config_snapshot.yaml` 里，并汇总到 `result/seeds/runs.csv`。

先跑冒烟自检（约 3 分钟），它会把下面三步在小规模上完整走一遍：

```
python scripts/run_00_smoke.py
```

### 11.1 一台机器

一条命令跑完训练、评测与统计（数字是并发作业数，按机器的核数取，可省略，默认 2）：

```
python scripts/run_all_seeds.py 3
```

等价的分步命令：

```
python scripts/run_11_train_seeds.py 3
python scripts/run_12_eval_seeds.py
python scripts/run_13_aggregate_seeds.py
```

### 11.2 三台机器分摊训练

三台机器各执行下面三条中的一条（`--part i/3` 表示本机取作业矩阵的第 i、i+3、i+6 个作业，三台合起来正好 16 个；作业顺序
把流体引导 2×2 的四个方法排在前面）：

```
python scripts/run_11_train_seeds.py 3 --part 1/3
python scripts/run_11_train_seeds.py 3 --part 2/3
python scripts/run_11_train_seeds.py 3 --part 3/3
```

加上 `--list` 只列出本机的作业、种子与状态（待训练 / 待续训 / 已完成），不启动训练，开跑前可以先看一眼：

```
python scripts/run_11_train_seeds.py --list --part 1/3
```

每台训练结束后在本机评测自己的 run（评测要用本机的检查点；评测后每个 run 会导出 `policy.pt`）：

```
python scripts/run_12_eval_seeds.py
```

然后把各台机器的 `result/<method>/run2/`、`result/<method>/run3/` 文件夹汇总到同一台机器的 `result/` 下（保留仓库里已有的
`run1/`；各种 `*checkpoint*.pt` 不必拷贝，评测记录与 `policy.pt` 已经够用），在这台机器上合并并统计：

```
python scripts/run_12_eval_seeds.py
python scripts/run_13_aggregate_seeds.py
```

三条脚本都可以重复执行：已完成的训练与已有的评测记录会被跳过，被中断的训练从 `last_checkpoint.pt` 续训；还没跑完或不在本机的
run 会以 `[WAIT]` 列出，统计表按已有的 run 计算，并在末尾打印 `[SEEDS] n of 24 runs trained and evaluated`。全部完成时应为
`24 of 24`。

### 11.3 每一步做什么

| 步骤 | 命令 | 产物 | 耗时 |
|---|---|---|---|
| 训练 | `run_11_train_seeds.py` | `result/<method>/run2/`、`run3/`：与 run 1 相同的文件（`train_metrics.csv`、`curve.csv`、`val_curve.csv`、`log.csv`、`config_snapshot.yaml`、`train_meta.yaml` 与检查点） | 单作业 11–19 h（按 run 1 的日志） |
| 评测与合并 | `run_12_eval_seeds.py` | 每个新 run 的 `eval_results.csv`（与基础实验相同的协议：`best_val_checkpoint.pt`，benchmark + arrival + small 共 33 个算例，贪心 1 条 + 采样 10 条，CPU 单线程）与 `policy.pt`；`result/seeds/eval_results.csv`（8 个方法 × run 1–3 的全部评测行 + 规则行） | 每个检查点约 30 min |
| 统计、出表、出图 | `run_13_aggregate_seeds.py` | `result/seeds/*.csv`、`paper_assets/tables/seed_*.tex`、`paper_assets/figures/generated/seed_*.pdf` | 约 10 s |

`result/seeds/` 的统计文件（`result/seeds.py`）：

| 文件 | 内容 |
|---|---|
| `runs.csv` | run 清单：种子、停止原因、轮数、选中的检查点、墙钟、Python / PyTorch / 设备、代码指纹、配置是否与 run 1 相同。种子不等于 run 序号、同一方法出现重复种子、或配置与 run 1 不同，统计脚本直接中止 |
| `integer_check.csv` | 每 (算例, 方法, run, 解码) 组 S × episode 数 × 平均 η 为整数 |
| `seed_summary.csv` | 每个档位、每种解码、每个方法：各 run 的达成率均值，及其跨种子的均值、标准差、最小值、最大值 |
| `seed_per_instance.csv` | 每个算例、每个方法：各 run 的贪心达成率与跨种子均值 |
| `seed_paired.csv` | FSHGRL 对每个对比对象（15 个基准配置）：逐种子的均值差与胜/平/负、3 × 3 种子配对中 FSHGRL 更高的个数与差值范围、两组种子均值的区间是否分离、对跨种子均值做的配对 Wilcoxon 检验（精确、Holm 校正） |
| `seed_friedman.csv` | 跨种子均值上的 Friedman 平均秩 |
| `seed_factorial.csv` | 流体引导 2×2（节点特征 × 候选掩码）：有 / 无特征时掩码的作用、有 / 无掩码时特征的作用、两者合用的作用与交互项，逐种子与均值，三种读数（基准档贪心、基准档采样、训练池窗口） |
| `seed_training_window.csv`、`seed_training_paired.csv`、`seed_training_curve.csv` | 训练池读数：每轮更新后当前策略在该轮训练池算例上的贪心达成率（`curve.csv`），取第 500–999 轮。所有方法按同一顺序遇到同一批算例，因此是不依赖检查点选择的配对观测；给出各 run 的窗口均值、对 FSHGRL 的配对差（按算例自助法区间）与曲线的分块均值 |
| `seed_mask_stats.csv` | 流体掩码在每个 run 中的实际干预：训练期与基准评测中的剪枝比例、每条 episode 去掉的候选对数、被触发的 episode 数 |

表（`paper_assets/tables/`，各带同名 CSV）：`seed_replication.tex`（各方法三个种子的基准档均值、均值、标准差、FSHGRL 的差值与
胜出的种子数）、`seed_paired.tex`、`seed_factorial.tex`、`seed_training_window.tex`、`seed_mask_statistics.tex`、
`seed_per_instance.tex`（15 个配置 × 8 个方法的跨种子均值）、`seed_generalization_arrival.tex`、`seed_generalization_small.tex`、
`seed_runs.tex`（24 次训练的清单，仓库记录，稿件不用）。图（`paper_assets/figures/generated/`）：`seed_replication`（各方法每个种子的基准档均值、范围与均值）、
`seed_training_fluid`（流体引导 2×2 四个方法的训练池曲线，线为跨种子均值、带为种子范围）、`seed_training_methods`
（其余四个方法分别对 FSHGRL 的小图）。读数的定义与事先约定的判读规则见 `docs/experiment-spec.md` §7。

### 11.4 跑完后的检查与入库

- `result/seeds/runs.csv`：24 行，`complete` 与 `evaluated` 全为 True，`seed` 等于 run 序号，`stop_reason` 为 `max_iterations`，
  `config_equals_first_run` 全为 True；
- `result/seeds/integer_check.csv` 全部 `ok`；
- 需要入库的新文件：`result/<method>/run2/`、`result/<method>/run3/`（含 `policy.pt`，每个 1–3.5 MB、16 个合计约 50 MB；
  run 1 的策略文件另有 8 个，24 次训练各有一个）；
  其余检查点已被 `.gitignore` 排除）、
  `result/seeds/`、`paper_assets/tables/seed_*`、`paper_assets/figures/generated/seed_*`。`policy.pt` 是评测所用策略的权重与配置，
  有了它可以不重训而重复评测，例如
  `python eval.py --ckpt result/ours/run2/policy.pt --decode both --method ours --run-id run2 --out result/check.csv`。

### 11.5 可选诊断：评测期关掉掩码

不属于三种子实验本身，一键命令也不会执行。它对每个有策略文件的 FSHGRL run 在 15 个基准配置上关掉流体掩码再评测一次（不重训），
与正常评测逐配置对比贪心达成率、决策次数与采样均值，产物 `result/seeds/mask_switch.csv` 与
`paper_assets/tables/seed_mask_switch.tex`，约 10 分钟：

```
python scripts/run_14_mask_switch.py
```

## 12. 论文表图与核验

### 12.1 论文表图（三次训练的均值）

论文的表图取三次训练的均值。`run_15` 用与基础实验相同的生成程序（`result/aggregate.py`、`make_tables.py`、图脚本），读入三次训练
合并后的评测记录 `result/seeds/eval_results.csv`：表中每格是三次训练的均值，配对检验在各配置的跨种子均值上进行，表 6 写明训练
次数与种子，训练统计逐次列出。脚本会核对它算出的配对检验与 Friedman 秩同 `result/seeds/` 的结果一致，不一致即中止。

```
python scripts/run_15_paper_seeds.py
```

产物在独立的文件夹里：`result/seeds/paper/`（聚合）、`paper_assets/tables/seeds/`、`paper_assets/figures/generated/seeds/`，约 10 s。
单次训练（run 1）的产物（`result/*.csv`、`paper_assets/tables/*.tex`、`paper_assets/figures/generated/*`）与 `result/seeds/` 的文件
都不会被改动。与训练次数无关的表（算例统计、生成设定）和 run 1 策略的阈值敏感性不在这里重复生成。

### 12.2 三个层次的核验

论文里的每个数字都可以从仓库里的代码和记录重新得到，按代价分三个层次：

| 层次 | 内容 | 需要 | 耗时 |
|---|---|---|---|
| 1 | 由评测记录与训练日志生成全部表图 | 不需要训练，不需要 GPU | 各脚本约 10 s |
| 2 | 由策略文件 `policy.pt` 重新评测，得到评测记录 | Python 3.10、PyTorch 2.1.2，CPU 即可 | 每个策略的贪心回合约 1 min |
| 3 | 由配置与种子重新训练，得到策略 | GPU | 每次训练 11–19 h |

**第 1 层。** 评测记录每条回合一行（算例、方法、run、解码方式、完成与丢弃的订单数、计时），24 次训练与规则共 9471 行。前两条
命令重新生成各次训练的统计与论文表图；第三条把两版表格（单次训练版与三次训练均值版）生成到临时文件夹，与仓库里的文件逐字节比对：

```
python scripts/run_13_aggregate_seeds.py
python scripts/run_15_paper_seeds.py
python -m pytest -q tests/test_paper_products.py
```

**第 2 层。** 对每个带策略文件的 run，在它已评测过的算例上各重跑一条贪心回合（CPU 单线程），与记录逐回合比对按期订单数与
决策次数，结果写入 `result/seeds/policy_check.csv`：

```
python tools/verify_policies.py
```

24 次训练的策略文件都在仓库里。仓库里的 `policy_check.csv` 是在训练集群以外的另一台机器上、用记录的版本（Python 3.10、
PyTorch 2.1.2）对这 24 个策略所做的核验：792 条贪心回合的按期订单数与决策次数全部与记录相同。每个 run 的新评测记录旁有
`versions.yaml`，记下核验所用的 Python 与 PyTorch 版本，表中 `python`、`torch` 两列取自它，换一台机器重新汇总不会改写已有的行。
换用 PyTorch 2.15 时，24 个策略中有 18 个仍逐回合相同，FSHGRL-NG 的三个策略、FSHGRL-NF 的 run 2 以及 FSHGRL-NA、FSHGRL-NM 的
run 1 有回合不同（`result/seeds/policy_check_pytorch215.csv`），所以逐回合核验要用记录的版本（`docs/known-issues.md` 第 28 条）。
加上采样回合一并比对（采样依赖随机数发生器，同样要用记录的版本）：

```
python tools/verify_policies.py --decode both --methods ours --runs 2
```

只核对指定算例（结果只打印、不写入仓库）：

```
python tools/verify_policies.py --methods ours --runs 1 --instances DDT500_num50 DDT1200_num100
```

**第 3 层。** 重新训练：run 1 用 §5 的命令，run 2、run 3 用 §11 的命令；每个 run 的种子、生效配置、软件版本记录在它的
`config_snapshot.yaml` 里，统计脚本在种子不等于 run 序号或配置与 run 1 不同时中止。在别的硬件上重新训练是重复同一过程，
不保证逐位复现同一条训练轨迹。
