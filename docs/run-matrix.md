# Run 矩阵与代价

单作业耗时按训练日志（作者平台 i5-14600KF + RTX 4060 Ti，每轮 8 episode）折算到 1000 轮；每轮耗时由 CPU 侧 Python 主导，
GPU 型号影响可忽略，每作业显存 0.3–0.4 GB。`result/` 中是论文实验的记录；本机（4 核 CPU、无 GPU）只验证冒烟、精确求解与机制测试。

| 脚本 | 作业 | 作业数 | 单作业 | 合计 |
|---|---|---|---|---|
| run_03 ours | ours × 1 run（run 1，种子 1） | 1 | 7 h | 7 h |
| run_04 消融 | nfe、nm、nf、ng、na × 1 run | 5 | 7 / 7 / 9 / 11.5 / 7 h | 41.5 h |
| run_05 对比方法 | hsddqn、hgnn_ppo × 1 run | 2 | 8 h | 16 h |
| run_05 附加基线 | a2c、dqn、ddqn × 1 run（可从 `EXTRA` 删除） | 3 | 8 h | 24 h |
| run_06 规则 | 5 条规则 × 33 个评测算例（Random/RRC 10 次） | 1 | 约 5 min（CPU） | 5 min |
| run_08 MILP | small 12 算例 × 两个变体 | 1 | 约 1 min（CPU，HiGHS；本机 24 次求解全部最优，单次 ≤ 2.6 s） | 1 min |
| run_07 评测 | 8（+3）个检查点 × 33 算例 × 11 episode | 8–11 | 约 30 min（CPU） | 约 4–6 h（可并行） |
| run_10 敏感性 | ours × 5 个阈值 × 12 算例 × 11 episode | 5 | 约 2 min（CPU） | 10 min |
| run_09 聚合 | — | 1 | 1 min | 1 min |
| run_11 种子复现：训练 | 8 个学习型方法 × run 2、run 3（种子 2、3） | 16 | 11–19 h（run 1 各方法训练日志的墙钟） | 约 240 h（三台机器各 3 个并发作业约 30–34 h） |
| run_12 种子复现：评测与合并 | 16 个检查点 × 33 算例 × 11 episode；合并 run 1–3 | 16 | 约 30 min（CPU） | 约 8 h（可并行） |
| run_13 种子复现：统计、表、图 | — | 1 | 约 10 s | 约 10 s |
| run_14 掩码开关（可选诊断） | ours 各 run × 15 个基准配置 × 11 episode，掩码关 | 2–3 | 约 5 min（CPU） | 约 10 min |

训练合计约 65 GPU·h（+24 h 附加基线）；三台 RTX 5060 台式机各跑 3 个并发作业时纯运行墙钟约 12 h（最长作业 ng），全部实验约 1 天。
减小预算：删除附加基线；`configs/algo.yaml` 的 `max_iterations`。分配建议与校准方法见 `docs/reproduce.md` §8。

种子复现实验（run_11–run_13）在基础实验之上追加训练，不改动基础实验的文件；作业顺序、三台机器的划分与检查清单见
`docs/reproduce.md` §10，设计与判读规则见 `docs/experiment-spec.md` §7。
