# 实验日志

每次运行追加一行。日期为输出目录中记录文件的日期；commit 为首次包含该入口脚本的提交（2026-11-26 之前的运行早于对应代码提交，提交后代码未改变实验逻辑）。

| 日期 | 实验 | 入口脚本 | 输出目录 | commit | 读取 Test |
|---|---|---|---|---|---|
| 未记录 | 原始数据检查（notebook 01 第 12 节等） | notebook | — | `8aeab4e` | 读取了 Test EDF 的文件头和状态通道（统计字符数），未读取 EEG |
| 未记录 | Static 实验（已删除） | — | 已删除 | — | 是，Test/Static；结果已查看，输出按要求删除 |
| 2026-11-24 | 因果预处理 pilot | `run_causal_pilot.py` | `outputs/causal_pilot` | `8aeab4e` | 否 |
| 2026-11-25 | 扩展训练 pilot | `run_expanded_pilot.py` | `outputs/expanded_pilot` | `8aeab4e` | 否 |
| 2026-11-25 | 三种 epoch 策略 | `compare_epoch_policies.py` | `outputs/three_policy_comparison` | `8aeab4e` | 否 |
| 2026-11-25 | 主波边界与恢复区间 | `refine_blink_boundaries.py` | `outputs/blink_boundary_localization_v1` | `8aeab4e` | 否 |
| 2026-11-25 | 局部突出度二次确认 | `run_bounded_prominence_secondary.py` | `outputs/bounded_prominence_secondary_v1` | `8aeab4e` | 否 |
| 2026-11-25 | 局部平台指标 | `measure_local_plateau_excursions.py` | `outputs/local_plateau_metrics_v1` | `8aeab4e` | 否 |
| 2026-11-25 | SWLDA 拒绝策略（v1） | `run_swlda_rejection_experiment.py` | `outputs/swlda_rejection_experiment_v1` | `8aeab4e` | 否 |
| 2026-11-25 | SWLDA 三 Session（v2） | `run_full_three_session_preprocessing.py` | `outputs/swlda_three_sessions_v2` | `8aeab4e` | 否 |
| 2026-11-25 | SWLDA 全部 StudyF（v3，主结果） | `run_all_studyf_preprocessing.py` | `outputs/swlda_all_studyf_v3` | `8aeab4e` | 否 |
| 2026-11-26 | SWLDA 校准预算 | `run_swlda_calibration_budget.py` | `outputs/swlda_calibration_budget_train_validation_v1` | `8514fdf` | 否 |
| 2026-11-26 | Session 漂移描述 | `check_session_drift.py` | `outputs/session_drift_descriptive_v1` | `03ff479` | 否 |
| 2026-11-26 | 历史数据量（探索性） | `run_history_amount_exploratory.py` | `outputs/history_amount_exploratory_v1` | `03ff479` | 否 |
| 2026-11-26 | EA 敏感性 | `run_ea_sensitivity.py` | `outputs/ea_sensitivity_v1` | `0ceb52f` | 否 |
| 2026-11-26 | 跨被试 SWLDA（留一被试，探索性，附加分析） | `run_cross_subject_swlda.py --stage controls`，随后 `--stage cross` | `outputs/cross_subject_swlda_exploratory_v1` | `88dd0e3`（协议预先提交于 `762ea1e`） | 0 次；仅读 Train 缓存，原始 EDF 读取也为 0 |
| 2026-12-07 | 全部 StudyF 预处理重建（Windows，PhysioNet 重新下载 90 个 Train EDF 并通过 SHA256 校验；上游清单为表头占位，见 `outputs/full_three_session_preprocessing/README_STUB.txt`；总 flash 68,004） | `run_all_studyf_preprocessing.py` | `outputs/studyf_all_preprocessing` | `b89c6db` | 否 |
| 2026-12-07 | SWLDA 全部 StudyF v3 重建（与 notebook 06 原始结果逐模型一致：142/138/124） | `run_swlda_rejection_experiment.py` | `outputs/swlda_all_studyf_v3` | `59de689` | 否 |
| 2026-12-07 | SWLDA 校准预算重建（以重建的 v3 为来源；与 notebook 07 原始结果一致：31 个宏平均 AUC、29 个正确字符数、50 个端点 AUC、48 个 log-loss） | `run_swlda_calibration_budget.py` | `outputs/swlda_calibration_budget_train_validation_v1` | `c1f7398` | 否 |
| 2026-12-08 | SWLDA 历史数据量重建（以重建的校准预算为来源；与 notebook 08 原始输出一致：宏平均 AUC 与区间、相对仅当前的配对差值、S2−S1 对比、10 名被试 × 27 格 AUC、字符准确率；独立审计 2,550 个模型通过） | `run_history_amount_exploratory.py` | `outputs/history_amount_exploratory_v1` | `ad69a6f` | 否 |
| 2026-12-08 | EEGNet 校准预算（冻结协议；10 名被试 × 5 个种子 × 7 个方案 = 350 个模型，CPU 单线程；训练/验证 flash 数与 SWLDA 校准预算逐项一致；冒烟测试与全量逐 flash 一致） | `run_eegnet_calibration_budget.py` | `outputs/eegnet_calibration_budget_v1` | `51ab73c` | 否 |
| 2026-12-07 | 眨眼敏感性（A8、AT） | `run_swlda_rejection_experiment.py` | `outputs/swlda_all_studyf_blink_sensitivity_v1` | `b89c6db` | 否 |
| 2026-12-09 | EEGNet 历史数据量（探索性；固定 E_k = 78/87/80/84，无内部验证；10 名被试 × 27 格 × 5 个子集 = 1,350 个模型，CPU 单线程，195 CPU 小时；子集、E_k、字符数与验证 flash 逐项核对通过，flash 数与 SWLDA 同子集一致；冒烟测试 27 个模型与全量逐 flash、逐权重一致；会话中断导致的最后 1 个模型单独补跑） | `run_eegnet_history_amount.py` | `outputs/eegnet_history_amount_v1` | `49f2ad4` | 否 |
| 2026-12-09 | AT 稳健性 实验 1：SWLDA 校准预算（AT，tanh 软限幅；docs/at_robustness_protocol.md；7 格 × 10 名被试 = 70 个模型，CPU；m、c 只用各模型的训练 epoch 估计；原始 epoch 重算的特征与缓存一致；不计算加权 log-loss；与临时目录冒烟运行逐 flash 一致） | `run_swlda_calibration_budget.py` | `outputs/at_swlda_calibration_budget_v1` | `af28780` | 否 |
| 2026-12-09 | AT 稳健性 实验 2：SWLDA 历史数据量（AT；docs/at_robustness_protocol.md；10 名被试 × 256 个组合/预算，2,550 个模型，CPU，5 个进程按被试并行后单独汇总；子集、训练字符、flash 数与 A 逐项一致；70 项与实验 1 的端点核对通过） | `run_history_amount_exploratory.py` | `outputs/at_swlda_history_amount_v1` | `af28780` | 否 |
| 2026-12-09 | AT 稳健性 实验 3a：EEGNet 校准预算 A-GPU（A 规则不变，仅换到 GPU，RTX 4070，确定性设置；7 格 × 10 名被试 × 5 个种子 = 350 个模型，4 个进程按被试并行（与 3b 共用 GPU），8.7 GPU 小时；训练字符、训练 epoch 与验证 flash 数与 CPU 版逐项一致；与 CPU 版 A 的逐被试 AUC 平均差在各格绝对值均不超过 0.005，95% 区间都包含 0；E_k = 74/79/73/83） | `run_eegnet_calibration_budget.py` | `outputs/eegnet_calibration_budget_a_gpu_v1` | `af28780` | 否 |
| 2026-12-09 | AT 稳健性 实验 3b：EEGNet 校准预算 AT-GPU（AT，tanh 软限幅后再标准化，m、c 只用各模型及各内部折的训练 epoch 估计；docs/at_robustness_protocol.md；350 个模型，GPU，与 3a 同时运行，8.8 GPU 小时；训练字符与 flash 数与 A 逐项一致；与 SWLDA 的比较使用实验 1 的 AT 输出；E_k = 82/76/69/77） | `run_eegnet_calibration_budget.py` | `outputs/eegnet_calibration_budget_at_gpu_v1` | `af28780` | 否 |
| 2026-12-10 | AT 稳健性 实验 4a：EEGNet 历史数据量 A-GPU（A 规则，固定 E_k = 74/79/73/83，来自实验 3a，无内部验证；10 名被试 × 27 格 × 5 个子集 = 1,350 个模型，GPU，4 个进程按被试并行（与 4b 共用 GPU），8.1 GPU 小时；子集、训练字符、训练 epoch 与验证 flash 数与 CPU 版逐项一致；与 CPU 版的逐被试 AUC 平均差在各格绝对值均不超过 0.0032） | `run_eegnet_history_amount.py` | `outputs/eegnet_history_amount_a_gpu_v1` | `b630f75` | 否 |
| 2026-12-10 | AT 稳健性 实验 4b：EEGNet 历史数据量 AT-GPU（AT，固定 E_k = 82/76/69/77，来自实验 3b；1,350 个模型，GPU，与 4a 同时运行，8.1 GPU 小时；子集、训练字符与 flash 数与 A 逐项一致；SWLDA 同子集对照使用实验 2 的 AT 输出） | `run_eegnet_history_amount.py` | `outputs/eegnet_history_amount_at_gpu_v1` | `b630f75` | 否 |
| 2026-12-10 | AT 稳健性 汇总：C1–C5 配对比较与 C1/C2/C3 判定（只读已保存的实验 1–4 与 A 输出，不读 EEG；与各运行脚本保存的配对差值逐项一致；结果见 docs/at_robustness_results.md） | `summarize_at_robustness.py` | `outputs/at_robustness_summary_v1` | 与本行同一提交（运行时脚本未提交） | 否 |
| 2026-12-10 | Test 评估 重建核对 v1（只用 Train：重建 1,230 个已保存模型并给其 Train 验证 flash 重新打分，全部在 CPU 上推断；CPU 训练的 605 个模型差为 0，GPU 训练的 EEGNet 差最大 8.1e-4，超过预设 1e-4，未通过；未写模型清单，保留作记录） | `run_test_evaluation.py check` | `outputs/test_evaluation_reconstruction_v1` | 与本行同一提交（运行时脚本未提交） | 否 |
| 2026-12-10 | Test 评估 重建核对 v2（只用 Train；每个模型在训练设备上推断，`bigp3bci-gpu` 环境，容差统一 1e-6；1,230/1,230 通过，最大差 1.1e-16；写出 `configs/test_evaluation_models.csv`，2,354 个文件的 SHA-256） | `run_test_evaluation.py check` | `outputs/test_evaluation_reconstruction_v2` | 与本行同一提交（运行时脚本未提交） | 否 |
| 2026-12-10 | Test 评估 第 0 步盘点（先从 PhysioNet bigP3BCI 1.0.0 下载 10 名被试 SE003 Test/Static 与 Test/Dyn 共 40 个 EDF，SHA-256 与 PhysioNet 公布值全部一致；本地 90 个 Train EDF 也与该版本一致。盘点只读文件名、SHA-256 和 5 个状态通道，不解码 EEG；Static 每人 12 个字符，F_21 Static_Test01 有 1 个字符只有 36 个 flash；Dyn 每人 12 个字符。下载前的一次盘点因本地无 Test 文件而全为 0，已移到 `outputs/test_evaluation_inventory_empty_before_download.csv`） | `run_test_evaluation.py inventory` | `configs/test_evaluation_inventory.csv` | 与本行同一提交 | 是，仅文件名、SHA-256 和状态通道 |
| 2026-12-10 | Test 评估 正式运行（唯一一次；`bigp3bci-gpu` 环境，每个模型在训练设备上推断；10 名被试 SE003 Test/Static（主分析）与 Test/Dyn（核对，只看 AUC）共 40 个文件，1,230 个已冻结模型只打分不拟合；启动前核对模型清单与盘点清单均未改变；Static 120 个字符中 119 个有效（F_21 一个 36 flash 字符按规则排除），Dyn 120 个全部有效；代码与冻结提交 f370b56 相同） | `run_test_evaluation.py run --confirm-test-read` | `outputs/test_evaluation_v1` | 与本行同一提交 | 是 |
| 2026-12-10 | 历史数据量 Test 评估 重建核对（只用 Train：policy A 的 SWLDA 2,550 个、EEGNet 1,350 个历史数据量模型，在 Train 验证 flash 上重新打分，3,900/3,900 通过，最大差 0；记录 5,250 个模型文件的 SHA-256） | `run_test_history_amount.py check` | `outputs/test_history_amount_check_v1` | `fc92aa2` | 否 |
| 2026-12-11 | 历史数据量 Test 评估（事后分析，Test 的第二次使用；只用 SE003 Test/Static 和 policy A；不打开 Test EDF，只读正式运行保存的预处理 epoch 和 A 规则掩码；每名被试先重建正式运行的 4 个模型，40/40 与其保存的 Test 分数一致，差为 0；3,900 个模型只打分不拟合；计划与代码先冻结于 fc92aa2） | `run_test_history_amount.py run --confirm-test-read` | `outputs/test_history_amount_v1` | `fc92aa2` | 是，Test/Static（已保存的 epoch） |

跨被试附加分析：10 名被试全部保留，先重算 30 个仅当前对照，再拟合 40 个跨被试模型。
对照 AUC、字符准确率及逐 flash 分数与原 notebook 11（现 07）完全一致，最大差为 0。
无调参、无被试排除，不改变主比较表、主图或主设计。k=3/6/12 的 X−C 宏平均
AUC 差依次为 −0.042472、−0.080191、−0.091591；按被试 bootstrap 10,000 次的
95% 区间依次为 [−0.073878, −0.005008]、[−0.121428, −0.035858]、
[−0.130375, −0.043919]。这是未作多重比较校正的探索性描述；直接混合其他被试的
S1/S2 数据在本设置下没有改善平均校准效果。所有逐被试差异保留在独立输出目录。


## 文档修订说明（2026-12-11）

本次更新主报告、README 及相关结果文档，补入个体差异分析和历史数据量的事后 Test 曲线。
正式评估仍指 2026-12-10 的一次冻结运行；2026-12-11 的历史数据量分析是正式评估之后的
第二次使用，早期已看过的 Static 实验也保留在接触史中。策略 C 的定义统一为 A 加眨眼重叠
剔除，不含 B 的 150 µV 上限；原 Test 计划中的 B→C 累加措辞属于文字错误，已注明更正。
眨眼协议保留原始解读规则并附当前报告限定。没有改变实验配置、运行代码、模型、判定规则或
历史日志行，也没有新增实验、重跑或重新打分 Test。
