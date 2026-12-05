# 论文 ↔ 代码对应表

论文中的每个方法要素、实验设置与表图，在本仓库中对应哪个文件、哪个函数或配置项、由哪个测试覆盖。
引用写成“文件::名称”的形式：Python 文件后面是函数、类或“类.方法”，YAML 文件后面是键路径，测试文件后面是测试函数。
`tests/test_docs.py` 检查本表引用的每个文件、函数、类、配置键和测试都存在，代码改名或删除后本表不更新测试即失败。
章节、公式与表图的编号按稿件。

## 1. 问题、模型与流体代理

| 论文 | 实现 | 配置 | 测试 |
|---|---|---|---|
| 3.2 节 MILP，式 (1)–(9) | `baselines/milp_exact.py::build_problem`、`baselines/milp_exact.py::build_model`、`baselines/milp_exact.py::solve_scipy` | 求解器 HiGHS（经 SciPy） | `tests/test_milp_exact.py::test_micro_optimum_both_variants_verify_replay_and_brute_force` |
| 附录 A：最优解的校验与在仿真器中回放 | `baselines/milp_exact.py::verify`、`baselines/milp_exact.py::replay` | — | `tests/test_milp_exact.py::test_verifier_rejects_cyclic_sequences_and_false_claims` |
| 3.3 节流体容量分配规划，式 (11)–(14) | `environment/simulator.py::TrainingSimulator._lp_data`、`environment/simulator.py::TrainingSimulator._solve_lp_scipy`、`environment/simulator.py::TrainingSimulator._solve_cached_lp` | `configs/env.yaml::env.fluid_mode`、`configs/env.yaml::env.fluid_backend`、`configs/env.yaml::env.fluid_recompute`、`configs/env.yaml::env.fluid_time_limit` | `tests/test_fluid_mask.py::test_scipy_lp_matches_a_hand_solved_optimum` |

## 2. 仿真环境、状态、动作与奖励

| 论文 | 实现 | 配置 | 测试 |
|---|---|---|---|
| 4.1 节离散事件仿真与丢弃规则 | `environment/simulator.py::TrainingSimulator.step`、`environment/simulator.py::TrainingSimulator._discard_expired_waiting_orders`、`environment/simulator.py::TrainingSimulator._advance_until_decision_or_done` | `configs/env.yaml::env.order_top_k` | `tests/test_known_issue_fixes.py::test_invalid_actions_raise` |
| 4.3 节节点特征，式 (19)–(21)；两列流体特征，式 (16)、(18) | `environment/simulator.py::TrainingSimulator.to_policy_obs`、`environment/simulator.py::TrainingSimulator._fluid_features` | `configs/env.yaml::env.fluid_features`、`configs/algo.yaml::algo.model.in_size_ope`、`configs/algo.yaml::algo.model.in_size_ma` | `tests/test_fluid_mask.py::test_feature_switch_and_legacy_off_mode`、`tests/test_known_issue_fixes.py::test_workload_feature_counts_arrived_orders_only` |
| 4.3 节每个观测内的特征归一化 | `agent/normalize.py::normalize_per_observation`、`agent/normalize.py::normalize_due_dates` | — | `tests/test_known_issue_fixes.py::test_normalisation_helpers_match_single_observation_statistics` |
| 4.5 节候选集、流体掩码（阈值 ε_f）与回退规则 | `environment/simulator.py::TrainingSimulator._eligible_pairs`、`environment/simulator.py::TrainingSimulator._apply_fluid_mask` | `configs/env.yaml::env.fluid_mask`、`configs/env.yaml::env.fluid_mask_threshold` | `tests/test_fluid_mask.py::test_mask_keeps_only_positively_allocated_pairs_and_falls_back` |
| 4.6 节奖励，式 (30)、(31)：按完成与丢弃订单数的变化计，不含其他项 | `environment/simulator.py::TrainingSimulator.step` | `configs/env.yaml::env.discard_penalty`（1.0）、`configs/env.yaml::env.progress_reward_coeff`（0.0） | `tests/test_rules.py::test_random_policy_episode_reward_identity`、`tests/test_rules.py::test_rules_complete_an_episode_and_satisfy_the_reward_identity` |

## 3. 策略网络与训练

| 论文 | 实现 | 配置 | 测试 |
|---|---|---|---|
| 4.4 节异构图编码器，式 (22)–(29) | `agent/hgnn.py::GATedge`、`agent/hgnn.py::MLPsim`、`agent/networks.py::HGNNScheduler` | `configs/algo.yaml::algo.model_type`、`configs/algo.yaml::algo.model.num_heads`、`configs/algo.yaml::algo.model.out_size_ope` | `tests/test_networks.py::test_policy_outputs_do_not_depend_on_the_batch_composition` |
| 4.7 节候选对自注意力、对级与订单级策略、价值函数，式 (32)–(37) | `agent/networks.py::HGNNScheduler._apply_sparse_attention`、`agent/networks.py::HGNNScheduler._sparse_pair_distribution`、`agent/networks.py::HGNNScheduler._sparse_order_distribution`、`agent/networks.py::HGNNScheduler.evaluate_batch` | `configs/algo.yaml::algo.attention.use_sparse_attention`、`configs/algo.yaml::algo.model.n_latent_actor` | `tests/test_fluid_mask.py::test_masked_episode_runs_end_to_end_with_profiling_and_policy` |
| 4.8 节 PPO，式 (38)–(42)，算法 1 | `agent/ppo.py::PPO.update_rollout`、`rollout.py::collect_vectorized_rollouts`、`train.py::main` | `configs/algo.yaml::algo.train.K_epochs`、`configs/algo.yaml::algo.train.eps_clip`、`configs/algo.yaml::algo.train.gamma`、`configs/algo.yaml::algo.train.entropy_coeff`、`configs/algo.yaml::algo.train.num_envs`、`configs/algo.yaml::algo.train.max_iterations` | `tests/test_generalization.py::test_generalization_training_run_with_validation` |
| 5.1 节按验证集选择检查点（每 10 轮） | `result/validation.py::ValidationTracker`、`train.py::make_validation_tracker` | `configs/algo.yaml::algo.train.val_every`、`configs/instance.yaml::instance.val_instances` | `tests/test_generalization.py::test_validation_tracker_selects_saves_stops_and_resumes` |
| 表 6（由配置生成） | `paper_assets/scripts/make_tables.py::hyperparameter_rows` | `configs/env.yaml::env`、`configs/algo.yaml::algo`、`configs/runs.yaml::eval` | `tests/test_aggregate.py::test_hyperparameter_rows_follow_the_configuration`、`tests/test_config_bridge.py::test_train_paras_follow_the_yaml_values` |

## 4. 算例、评测与对比方法

| 论文 | 实现 | 配置 | 测试 |
|---|---|---|---|
| 5.1 节算例生成器与训练池、到达模式档、小算例档（表 5） | `data/generator.py::generate_instance`、`data/generator.py::generate_pools` | `configs/instance.yaml::instance.generator`、`configs/instance.yaml::instance.pools` | `tests/test_generator.py::test_pools_are_deterministic`、`tests/test_generator.py::test_arrival_models_and_load_ratio` |
| 5.1 节评测协议：每个算例一条贪心回合与十条采样回合，η = N_c/S | `eval.py::evaluate_checkpoint`、`rollout.py::run_episodes`、`environment/simulator.py::TrainingSimulator.fulfillment_rate` | `configs/runs.yaml::eval.sampled_episodes`、`configs/instance.yaml::instance.eval_tiers` | `tests/test_aggregate.py::test_point_estimates_carry_completed_and_total_orders` |
| 5.1 节 S·η 为整数的机检 | `result/aggregate.py::integer_check`、`result/seeds.py::integer_check_runs` | — | `tests/test_aggregate.py::test_integer_check_passes_on_consistent_rows_and_flags_a_tampered_mean` |
| 5.1 节三个训练种子（run k 使用种子 k） | `scripts/_bootstrap.py::seed_args`、`scripts/_bootstrap.py::replication_jobs`、`result/seeds.py::check_inventory` | `configs/runs.yaml::replication.runs`、`configs/runs.yaml::replication.methods` | `tests/test_seeds.py::test_every_run_has_its_own_recorded_seed` |
| 5.3 节变体 NFe、NM、NF、NG、NA | 同一套代码加覆盖配置 | `configs/ablation/nf_feature.yaml::env.fluid_features`、`configs/ablation/nf_mask.yaml::env.fluid_mask`、`configs/ablation/nf.yaml::env.fluid_mask`、`configs/ablation/ng.yaml::algo.model_type`、`configs/ablation/no_sparse_attn.yaml::algo.attention.use_sparse_attention` | `tests/test_config_bridge.py::test_ablation_overlays_change_only_their_keys` |
| 5.4 节五条派工规则 | `agent/baselines/rules.py::rule_score`、`agent/baselines/rules.py::RulePolicy`、`agent/baselines/rules.py::run_rule_episode` | `configs/runs.yaml::rules_random` | `tests/test_rules.py::test_rule_scores_follow_the_legacy_directions`、`tests/test_rules.py::test_rules_are_reproducible` |
| 5.5 节与附录 B：HSDDQN | `agent/baselines/hsddqn.py::HierarchicalQScheduler`、`agent/baselines/hsddqn.py::HSDDQNAgent` | `configs/baselines/hsddqn.yaml::algo.algorithm` | `tests/test_learned_baselines.py::test_hsddqn_hierarchical_actions_are_feasible_and_two_level_td_update_runs` |
| 5.5 节与附录 B：HGNN-PPO | 同一套编码器与 PPO，去掉全部 FSHGRL 要素 | `configs/baselines/hgnn_ppo.yaml::env.fluid_mask`、`configs/baselines/hgnn_ppo.yaml::env.order_top_k`、`configs/baselines/hgnn_ppo.yaml::algo.attention.use_sparse_attention` | `tests/test_learned_baselines.py::test_comparator_overlays_switch_off_fluid_guidance_and_hgnn_ppo_has_pair_actions` |
| 5.8 节阈值敏感性与评测期关掉掩码 | `scripts/run_10_sensitivity.py`、`scripts/run_14_mask_switch.py`、`result/seeds.py::mask_switch_table` | `configs/sensitivity/eps_off.yaml::env.fluid_mask` | `tests/test_sensitivity.py::test_sensitivity_overlays_change_only_the_mask`、`tests/test_seeds.py::test_mask_switch_table` |

## 5. 统计、表与图

| 论文 | 实现 | 数据 | 测试 |
|---|---|---|---|
| 5.6 节配对 Wilcoxon 检验（精确）、Holm 校正、Friedman 检验 | `result/stats.py::wilcoxon_exact`、`result/stats.py::holm`、`result/stats.py::friedman`、`result/stats.py::paired_table` | `result/seeds/eval_results.csv` | `tests/test_stats.py::test_wilcoxon_ties_and_rounding`、`tests/test_stats.py::test_friedman_matches_scipy` |
| 表 8、图 13：各次训练的均值、标准差与种子配对 | `result/seeds.py::seed_summary`、`result/seeds.py::seed_paired`、`result/seeds.py::pairings` | `result/seeds/seed_summary.csv`、`result/seeds/seed_paired.csv` | `tests/test_seeds.py::test_aggregate_seeds_writes_every_table_and_the_tables_and_figures_follow` |
| 表 9：流体特征与掩码的 2×2 效应 | `result/seeds.py::factorial_effects` | `result/seeds/seed_factorial.csv` | `tests/test_seeds.py::test_aggregate_seeds_writes_every_table_and_the_tables_and_figures_follow` |
| 图 8、表 E.1：训练池读数 | `result/seeds.py::training_curves`、`result/seeds.py::training_window_tables`、`result/seeds.py::curve_blocks` | `result/seeds/seed_training_window.csv`、`result/seeds/seed_training_curve.csv` | `tests/test_seeds.py::test_training_window_readout` |
| 表 15：掩码的作用量 | `result/seeds.py::mask_statistics`、`paper_assets/scripts/make_seed_tables.py::seed_mask_summary` | `result/seeds/seed_mask_stats.csv`、`result/seeds/mask_switch.csv` | `tests/test_seeds.py::test_aggregate_seeds_writes_every_table_and_the_tables_and_figures_follow` |
| 表 6、7、10–13、A.1、C.1 与图 7、9–12（三次训练的均值） | `scripts/run_15_paper_seeds.py`、`paper_assets/scripts/make_tables.py::main`、`result/aggregate.py::aggregate` | `result/seeds/eval_results.csv` → `paper_assets/tables/seeds/`、`paper_assets/figures/generated/seeds/` | `tests/test_paper_products.py::test_tables_over_the_training_runs_regenerate_byte_for_byte` |
| 由策略文件重新评测并与记录比对 | `tools/verify_policies.py::compare`、`agent/checkpoint.py::load_policy` | `result/seeds/policy_check.csv` | `tests/test_seeds.py::test_policy_check_compares_recorded_and_new_episodes`、`tests/test_seeds.py::test_recorded_policy_check_covers_every_run_that_holds_a_policy` |
| 每次训练的记录：种子、生效配置、软件版本、代码指纹 | `result/logger.py::RunLogger`、`result/logger.py::code_fingerprint`、`result/seeds.py::run_inventory` | `result/seeds/runs.csv` | `tests/test_logger.py::test_snapshot_and_meta_are_yaml` |

工业案例（5.9 节）的数据与记录不在本仓库。
