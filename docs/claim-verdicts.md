# 论文结论 ↔ 数据文件 ↔ 复核结论

论文的学习型方法各有三次训练（种子 1、2、3），表图取三次的均值。下表按三次训练的记录复核论文的每条结论；
`seeds/` 指 `result/seeds/`，表的文件在 `paper_assets/tables/seeds/` 与 `paper_assets/tables/seed_*`（README §8）。
判读规则见 `docs/experiment-spec.md` §7。

| 论文结论 | 数据文件 / 脚本 | 复核结论 |
|---|---|---|
| FSHGRL 在 15 个未见基准配置上的平均达成率最高（表 7、8，图 13） | `seeds/seed_summary.csv`、`seeds/seed_friedman.csv` | **成立**：三次训练均值 0.4587（0.4804 / 0.4367 / 0.4591，标准差 0.022）；Friedman 平均秩 2.40 为最优，其次 NM 3.03 |
| 流体引导带来增益（FSHGRL 对 NF；表 9） | `seeds/seed_paired.csv`、`seeds/seed_factorial.csv` | **成立**：+5.04 个百分点，W/T/L 14/0/1，Holm p = 0.0011，9 个种子配对中 8 个为正；训练池读数 +7.67 |
| 增益主要来自流体节点特征（FSHGRL 对 NFe；表 9） | 同上 | **跨种子一致**：+4.49，W/T/L 15/0/0，Holm p = 0.0007，三个种子都为正，9 个配对全为正；无掩码时特征的作用 +4.71；训练池读数 +4.30 与 +7.47 |
| 掩码单独的贡献（FSHGRL 对 NM；表 9、表 15） | 同上、`seeds/seed_mask_stats.csv`、`seeds/mask_switch.csv` | **方向为正、幅度小于种子波动**：有特征时 +0.33（逐种子 +4.91 / +0.73 / −4.64，W/T/L 9/0/6，Holm p = 0.76，9 个配对中 6 个为正），无特征时 +0.56；采样解码 +0.28 / +1.80；训练池读数 +0.19 / +3.36（无特征时三个种子 +5.76 / +4.26 / +0.08）。训练期剪掉 0.59–0.62% 的合法对，基准评测 0.44–0.80%；评测期关掉掩码改变 6 / 7 / 4 个配置的贪心回合（三个种子），均值差不超过 0.2 个百分点。论文不把增益归于掩码 |
| 图编码器与候选自注意力的作用（表 7、12） | `seeds/seed_paired.csv` | NG：+6.26，13/0/2，Holm p = 0.020，9/9 配对为正；NA：+3.00，12/0/3，Holm p = 0.020，7/9 配对为正 |
| FSHGRL 高于五条规则（表 10、12） | `paper_assets/tables/seeds/comparison_pdr.tex`、`seeds/seed_paired.csv` | **成立**：0.459 对 RRC 0.416 / FIFO 0.385 / MOR 0.347 / MWKR 0.284 / Random 0.266，差值 4.3–19.3，Holm p ≤ 0.021，三次训练各自都高于每条规则 |
| FSHGRL 高于学习型对比方法（表 11、12，附录 B） | `paper_assets/tables/seeds/comparison_drl.tex`、`seeds/seed_paired.csv` | **跨种子一致**：对 HSDDQN +6.04（14/0/1，Holm p = 0.0021），对 HGNN-PPO +5.73（14/0/1，Holm p = 0.0011），9 个配对全为正 |
| 配对检验（表 12） | `paper_assets/tables/seeds/wilcoxon.tex`、`seeds/paper/friedman.csv` | 12 个比较对象中 11 个 Holm 校正后 p < 0.05，例外是 NM（p = 0.76）；Friedman χ² = 102.5。检验的观测是 15 个配置的跨种子均值，不是种子间的检验 |
| 决策时间（表 10、11，图 10、11） | `paper_assets/tables/seeds/evaluation_statistics.csv` | 已测：FSHGRL 14.2 ms/决策（三次 13.5 / 14.6 / 14.6；观测构造占 50.5%，其中 LP 10.7 个百分点，策略前向 44.2%），HGNN-PPO 10.7 ms，HSDDQN 10.4 ms，规则约 0.6 ms（CPU 单线程）。首个评测算例 (500, 50) 含 LP 求解器的一次性初始化（21.3 ms，known-issues 27） |
| 验证曲线与检查点选择（图 7） | `result/ours/run<k>/val_curve.csv`、`train_meta.yaml` | 已生成：三次训练选中的轮次为 980 / 870 / 310，两个验证算例的值 0.34 / 0.36 / 0.38 与 0.76 / 0.74 / 0.77，其均值即表 7 的两格 |
| 训练池读数（图 8、表 E.2） | `seeds/seed_training_window.csv`、`seeds/seed_training_curve.csv` | 第 500–999 轮的窗口均值：FSHGRL 0.3665、NM 0.3646、NA 0.3584、NFe 0.3235、HGNN-PPO 0.3082、NF 0.2898、NG 0.2660、HSDDQN 0.2394；四个流体设计方法的次序与表格口径相同 |
| 到达模式（5.7 节，表 13） | `paper_assets/tables/seed_generalization_arrival.tex` | **部分成立**：六个算例均值 NM 0.498 最高，FSHGRL 0.489 次之（差值小于种子间标准差 0.020），最优规则 RRC 0.446；FSHGRL 在均匀到达的四个负载水平中三个最高或并列最高，指数到达与突发到达下不是最高 |
| 剪枝阈值敏感性（5.8 节，表 14、图 14） | `paper_assets/tables/sensitivity.tex`、`result/sensitivity.csv` | 已测（run 1 的策略，12 个小算例）：贪心 η 五个阈值相同（0.784）；采样 η 0.731（off）→ 0.749（0.2）；掩码平均去掉 0.13–0.31% 的合法对；每决策时间 13.41 → 13.00 ms |
| MILP 模型正确性（3.2 节、附录 A） | `paper_assets/tables/seeds/milp_small_compact.tex`、`result/milp/milp_results.csv` | **成立**：12 个算例全部最优（HiGHS ≤ 4.1 s），回放一致；最优值均值 0.886，FSHGRL 三次训练均值 0.774（0.784 / 0.801 / 0.735，达到最优的算例数 7 / 8 / 6） |
| 采样解码（附录 C） | `paper_assets/tables/seeds/sampled_decoding.tex` | FSHGRL 0.427、NM 0.424、NA 0.418 居前三，与贪心次序相同；采样均值比贪心低 1.1–12.9 个百分点 |
| 每条贪心回合 S·η 为整数 | `seeds/integer_check.csv` | **成立**：1749 组（run × 算例 × 方法 × 解码）全部通过 |
| 表格可由记录重新生成 | `tests/test_paper_products.py` | **成立**：单次训练版与三次训练均值版的表格逐字节重生成 |
| 评测记录可由策略文件重新得到 | `seeds/policy_check.csv`、`tools/verify_policies.py` | **成立**（仓库里的 22 个策略，记录的软件版本，另一台机器）：726 条贪心回合的按期订单数与决策次数全部相同；HSDDQN 与 HGNN-PPO 的 run 1 没有策略文件；版本的影响见 known-issues 28 |
| 各次训练只有种子不同 | `seeds/runs.csv` | **成立**：24 次训练的种子等于 run 序号，配置与 run 1 逐项相同 |
| 超参表（表 6） | `paper_assets/tables/seeds/hyperparameters.tex`（由配置生成） | 与代码一致 |
| 工业案例表 | 案例研究的原始记录（不由本仓库生成） | 不重做：现场使用文中的派工规则，表中最优规则结果即现场做法；表注说明该表的评估口径，其余表格为泛化型结果（known-issues 14） |
