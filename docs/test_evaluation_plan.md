# 正式 Test 评估计划（2026-12-10 冻结；Static 此前已看过）

本计划在本次正式评估读取 Test EEG 之前写定。范围已于 2026-12-10 确认；代码完成并经确认后，与配置一起提交，提交即冻结。正式评估只运行一次；此处不表示 Static 在此前从未被使用。

**文档更正与范围说明（2026-12-11）**：本次只修正 Test 接触史和策略 C 的文字，冻结方案以
`f370b56` 为准，没有改动运行代码、阈值、模型清单、比较或判定规则。原文把 C 误写成
“B 加眨眼规则”；训练脚本的断言和正式评估调用的 `evaluate_policies` 均定义 C 为
“A 加眨眼规则”，不含 B 的 150 µV 上限。正式评估之后另有历史数据量的事后分析，复用了
保存的 Static epoch，见 [`test_history_amount_plan.md`](test_history_amount_plan.md) 和
[`test_history_amount_results.md`](test_history_amount_results.md)；它不属于本冻结计划。

## 目的

用 Test 数据检验 Train 内验证得到的主要结论能否复现。模型拟合和内部 checkpoint 选择只用
Train；本次正式评估不在 Test 上选模型、调参、挑方案或挑被试。此前 Static 的结果已经看过，
因此不能把整个开发过程描述为对 Static 完全盲的独立验证。

## Test 的接触史（如实记录）

见 `docs/experiment_log.md` 的前两行：

- notebook 01 读取过 Test EDF 的文件头和状态通道，用于统计字符数；没有读取 EEG。
- 早先的 Static 实验读取过 Test/Static 的数据，结果已经看过，输出已按要求删除。
- 在本次正式运行之前，Dyn 和 DynBigram 的 EEG 从未读取过。

**由此，主分析不是盲的。** 主分析用 Static，是用户的决定（2026-12-10）。Static 的数据在早先的实验中看过，所以所有 Static 结果都标注“Static 已看过”。Dyn 在本次运行前未读取过，作为盲的核对。

## 范围（已决定）

| 项目 | 决定 |
|---|---|
| 主分析 | SE003 的 Test/Static |
| 核对 | SE003 的 Test/Dyn，只算 flash ROC-AUC，不算字符准确率 |
| 不使用 | Test/DynBigram，SE001 和 SE002 的 Test |
| v3 拒绝策略 A/B/C 和 A8 | 加入，作为次要分析（V 组），只在 Static 上评估 |
| Dyn 的离线字符准确率 | 不报告 |

## 模型：不重新训练，直接用已报告的模型

Test 只做推断，使用 Train 内验证中已保存并已报告的模型。

**校准预算设计（T 组）**

| 模型 | 来源 | 数量 |
|---|---|---|
| SWLDA，A | `outputs/swlda_calibration_budget_train_validation_v1/models` | 每名被试 7 个 |
| EEGNet，A（CPU，主结果） | `outputs/eegnet_calibration_budget_v1/jobs/*.pt`，最终权重 | 每名被试 7 个，各 5 个种子 |
| SWLDA，AT | `outputs/at_swlda_calibration_budget_v1/models` 和 `soft_clip_parameters.csv` | 每名被试 7 个 |
| EEGNet，A-GPU 和 AT-GPU | `outputs/eegnet_calibration_budget_{a,at}_gpu_v1/jobs/*.pt` | 两种条件各为每名被试 7 个，各 5 个种子 |

7 个格与校准预算设计相同：

- 仅当前：k = 3、6、12；
- 历史 S1+S2＋当前：k = 0、3、6、12。

**v3 设计（V 组）**

| 模型 | 来源 | 数量 |
|---|---|---|
| SWLDA，A、B、C | `outputs/swlda_all_studyf_v3/models`（只读，不改动 v3） | SE003 每名被试每种策略 1 个 |
| SWLDA，A8 | `outputs/swlda_all_studyf_blink_sensitivity_v1/models` | SE003 每名被试 1 个 |

v3 的模型按被试和 Session 分别训练，各用该 Session 前 12 个 Train 字符。这里只用 SE003 的模型。

**推断时的预处理参数**

- EEGNet 的标准化均值和标准差、EEGNet AT 的 m 和 c 都没有随权重保存。它们按原规则从该模型自己的训练 epoch 重新计算。这些 epoch 只来自 Train，计算是确定性的。
- 测试时的拒绝规则与该模型训练时一致：
  - A：只排除基本故障。
  - B：在 A 的基础上，加 150 µV 峰峰值上限。
  - C：在 A 的基础上，加眨眼重叠规则，不含 B 的 150 µV 上限。B 和 C 是对 A 的两个独立扩展。用已冻结的眨眼检测器（`docs/blink_detector_freeze.md`）在 Test 上运行，不改任何阈值。
- 被排除的 flash 不给分数，处理方式与 v3 相同。
- 每个模型在它训练时所用的设备上推断：SWLDA、v3 和 EEGNet A 用 CPU；EEGNet A-GPU 和 AT-GPU 用 GPU，确定性设置与训练时相同。全部在 `bigp3bci-gpu` 环境中运行。

**重建核对（在读取 Test 之前完成）**

- 用重建后的每个模型，重新给它原来的 Train 验证字符打分。
- 结果必须与已保存的验证分数一致：被打分的 flash 相同，且最大绝对差不超过 1e-6（所有模型）。对照的已保存分数如下：

  | 模型 | 已保存的验证分数 |
  |---|---|
  | SWLDA，预算设计 | `flash_predictions.csv` |
  | EEGNet | `jobs/*_flashes.csv` |
  | v3 和 A8 | `epoch_scores.csv` |

- 任一模型不一致，就停下来，不读取 Test。
- 修订（2026-12-10，本次正式评估读取 Test EEG 之前）：第一次核对（`outputs/test_evaluation_reconstruction_v1`，保留作记录）把所有模型都放在 CPU 上推断，GPU 训练的容差预设为 1e-4。结果 CPU 训练的 605 个模型全部精确复现（差为 0），GPU 训练的 EEGNet 在 CPU 上差异最大 8.1e-4，未通过。单独检查确认差异只来自推断设备：在训练时所用设备上推断，两类模型的差都为 0。因此改为每个模型在训练设备上推断，容差统一为 1e-6，核对重跑到 `outputs/test_evaluation_reconstruction_v2`。没有放宽容差。

**不进入本次正式 Test 评估的分析**

历史数据量 H 网格、EA、跨被试 SWLDA，以及 v3 设计下的 AT。AT 已经在 T 组中检验。历史数据量后来另做了事后分析，见上方的文档说明，不属于本冻结计划。

## Test 数据与预处理

- 10 名 StudyF 被试，SE003。
- 预处理与 Train 完全相同：因果滤波、0–800 ms epoch、按模型使用 16 个或 8 个通道。不用 Test 数据估计任何参数。
- 字符边界和 event-QC 只用状态通道，并在读取 EEG 之前完成：
  - Static 用与 Train 相同的固定标准：每个字符 126 个 flash，其中 14 个目标 flash。
  - Dyn 用实际呈现的全部 flash。一个字符要算有效，需同时满足以下条件：
    - `CurrentTarget` 恒定；
    - `StimulusType` 只取 0 或 1；
    - `StimulusCode` 合法；
    - 至少有 1 个目标 flash。
- 第 0 步盘点：只读文件名和状态通道，不读 EEG，与 notebook 01 已经做过的相同。统计每名被试 SE003 的 Static 和 Dyn 的文件数、字符数和 flash 数，写入配置并提交后，才进行后续步骤。
- 缺少 SE003 Static 的被试从全部分析中排除并记录，不用其他 Session 替代。只缺 Dyn 的被试只从核对中排除。

## 指标与统计

**T 组**

- 主指标：Static flash ROC-AUC，逐被试计算后做宏平均。EEGNet 先在被试内对 5 个种子取均值。
- 次要指标：
  - Static 的类别加权 flash log-loss。EEGNet 直接用输出概率；SWLDA A 用 Train 分析中已保存的、只用训练数据拟合的 Platt 校准；SWLDA AT 没有保存校准，不报告 log-loss。
  - Static 的离线字符准确率，用本项目 Train 分析的同一解码规则（`decode_character`）：对 36 个字符，计算“该字符被闪烁时的平均分数 − 未被闪烁时的平均分数”，取最大者。闪烁成员关系来自 EDF 中的字符状态通道。被排除的 flash 不参与，策略确认时间未到的字符不输出。
  - 在线反馈 `SelectedTarget` 不作为指标。
- 核对：Dyn flash ROC-AUC，算法与主指标相同。
- 统计：被试内配对差值，被试 bootstrap 10,000 次，种子 20261126，取百分位 95% 区间。

**V 组**

与 v3 的报告方式相同：

- Static 的字符准确率：成对比较，用精确二项检验；
- 宏平均 flash ROC-AUC：同时报告共同有效 epoch 和各自有效 epoch 两种口径。

## 预先声明的比较

| 代号 | 比较 | 格 | 地位 |
|---|---|---|---|
| T1 | EEGNet − SWLDA（A） | 7 格 | 主要 |
| T2 | 历史＋当前 − 仅当前（A），SWLDA 和 EEGNet 分别比较 | k = 3、6、12 | 主要 |
| T3 | 同 T1 和 T2，但用 AT 模型：SWLDA 用 AT，EEGNet 用 AT-GPU | 同上 | 次要 |
| T4 | AT − A（SWLDA）；AT-GPU − A-GPU（EEGNet）；A-GPU − A（EEGNet） | 7 格 | 描述 |
| T5 | 同一模型的 Test AUC − Train 验证 AUC | 每个模型 | 描述 |
| V1 | 字符准确率和 AUC：B − A、C − A、C − B | SE003 | 次要 |
| V2 | A8 − A | SE003 | 次要 |

T1–T3 先在 Static 上判定，再在 Dyn 上用同样的规则核对。

## 判定规则

**T 组**

只对 Train 验证中区间不含 0 的格下判定：

| Test 结果 | 判定 |
|---|---|
| 同号，区间不含 0 | 复现 |
| 同号，区间含 0 | 未确认 |
| 反号 | 不一致 |

- Train 验证中区间已经含 0 的格只描述，不下判定。这些格是 SWLDA 的 T2 k=12，以及 EEGNet 的 T2 全部三格。
- Static 与 Dyn 的判定不同时，两者都报告。结论以 Static 为准，并写明 Dyn 不支持。

**V 组**

只对 v3 中 p < 0.05 的比较下判定，即 C − A 和 C − B：

- 同号且 p < 0.05：复现；
- 同号但 p ≥ 0.05：未确认；
- 反号：不一致。

B − A 和 A8 − A 在 Train 上不显著，只描述。

**两组共同的规定**

- 不做多重比较校正。
- 报告全部格，不挑选。

## 程序约束

- 本冻结计划中只有一处代码会读取 Test EDF：新脚本 `scripts/run_test_evaluation.py`。它必须带 `--confirm-test-read` 参数才会运行。
  - `bigp3bci_data_policy` 新增 `require_test_edf`，只允许读取 SE003 的 Static 和 Dyn，并且只允许这个脚本调用。
  - `tests/test_data_policy.py` 继续检查 Test 读取入口；后续事后脚本只允许读取保存的 Static epoch，不打开 Test EDF。
- 配置文件 `configs/test_evaluation.json` 记录被试、Session、条件、模型来源和比较。重建核对写出 `configs/test_evaluation_models.csv`（所有模型文件的 SHA-256），第 0 步盘点写出 `configs/test_evaluation_inventory.csv`（Test 文件名、SHA-256 和计数）。两者都在冻结时提交；正式运行前逐一核对，任何文件变化都会拒绝运行。
- 输出写到 `outputs/test_evaluation_v1`。如果目录已经存在，脚本拒绝运行，不覆盖。
- 正式运行只做一次。如果看到结果后发现了会影响结果的错误，修复后重跑，两次的结果和错误说明都报告。不因为结果不理想而改动任何东西。
- 运行完成后，在 `docs/experiment_log.md` 追加一行，“读取 Test”一栏填“是”。
- 只做推断，不训练。预计耗时主要在 Test EDF 的预处理和眨眼检测上，在几小时以内。

## 执行顺序

脚本分三步，每一步单独运行：

| 步骤 | 命令 | 读取 Test |
|---|---|---|
| 重建核对 | `python scripts/run_test_evaluation.py check` | 否；带 `--confirm-test-read` 会被拒绝 |
| 第 0 步盘点 | `python scripts/run_test_evaluation.py inventory --confirm-test-read` | 只读状态通道 |
| 正式运行 | `python scripts/run_test_evaluation.py run --confirm-test-read` | 是 |

1. 写代码和单元测试（已完成，未运行）。
2. 你同意后，运行单元测试和重建核对（只用 Train），全部通过后写出模型清单。
3. 你确认本计划和代码后提交，计划从此冻结。
4. 第 0 步盘点，清单提交。
5. 正式运行，只运行一次。
6. 写结果文档，提交前问你。

## 已确认（2026-12-10）

- **E1**：只用 Dyn 作核对，不用 DynBigram。
- **E2**：V 组也只用 SE003，与 D2 一致。
