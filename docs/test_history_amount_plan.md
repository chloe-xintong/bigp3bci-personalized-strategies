# 历史数据量的 Test 评估（事后分析）

本计划写于 2026-12-10，在正式的 Test 评估（[`test_evaluation_plan.md`](test_evaluation_plan.md)，结果见 [`test_evaluation_results.md`](test_evaluation_results.md)）运行之后。用户在看过那次结果后，决定把历史数据量的学习曲线也放到 Test 上看。

**这是事后分析，也是对 Test 的第二次使用。**
- 正式计划规定该正式评估运行一次，历史数据量的子集模型不在当时冻结的模型清单里。
- 本分析在看过第一次 Test 结果之后才决定，因此只作描述，不做复现判定，也不改变正式评估的任何结论。
- 报告和幻灯片中必须标明“事后分析，Test 的第二次使用”。

文档说明（2026-12-11）：“第二次”指在冻结的正式评估之后再次使用 Test，
不包括此前已经看过结果的早期 Static 实验，也不表示 Static 总共只被接触过两次。
运行结果和解读边界见 [`test_history_amount_results.md`](test_history_amount_results.md)。

## 范围

| 项目 | 决定 |
|---|---|
| 条件 | 只用 SE003 的 Test/Static。Static 在更早的实验里已经被读过 |
| 不使用 | Test/Dyn、Test/DynBigram，以及 SE001、SE002 的 Test |
| 拒绝策略 | 只用 A（只排除基本故障）。不用 AT，也不用 GPU 复跑的模型 |
| SWLDA | `outputs/history_amount_exploratory_v1`：6 个历史文件的全部子集，H = 0–6，k = 0、3、6、12，每名被试 255 个模型，共 2,550 个 |
| EEGNet | `outputs/eegnet_history_amount_v1`：每个 H 有 5 个带种子的子集，固定 E_k，CPU 训练，每名被试 135 个模型，共 1,350 个 |
| 指标 | flash ROC-AUC；EEGNet 另记加权 log-loss。不报告字符准确率 |

## 数据：不重新读取 Test EDF

- 只读取正式运行已保存的预处理结果：`outputs/test_evaluation_v1/preprocessing/static/*/epochs_all.npz`。
- 打分所用的 flash 和 A 规则掩码也来自正式运行，取自 `outputs/test_evaluation_v1/scores/*_static.npz`。
  - flash 集合：有效字符中的全部 flash。
  - SWLDA 掩码：正式运行中 SWLDA A 模型有分数的 flash。
  - EEGNet 掩码：正式运行中 EEGNet A 模型有分数的 flash。
- 每个文件的 `processing_record.json` 用 `require_test_record` 检查，它的源文件 SHA-256 必须与冻结的盘点清单一致。
- 没有任何参数在 Test 上拟合。每个模型只用自己 Train 训练时的参数：SWLDA 的权重，EEGNet 的权重和标准化参数。EEGNet 的标准化参数按原规则从该模型自己的训练 epoch 重新计算。

## 步骤（`scripts/run_test_history_amount.py`，配置 `configs/test_history_amount.json`）

1. **`check`，只用 Train。**
   - 重建全部 3,900 个模型，在 Train 验证字符上重新打分，与原运行保存的分数比较，容差为 1e-6。
   - 记录每个模型文件的 SHA-256。
   - 任何一个模型不通过，就不读 Test。
2. **`run --confirm-test-read`。**
   - 先检查模型文件与 `check` 时相同。
   - 每名被试先重建正式运行中的 4 个模型（SWLDA A 和 EEGNet A，各取仅当前 k=3 和历史＋当前 k=12），用保存的 epoch 和掩码打分。分数必须与正式运行保存的 Test 分数一致，否则停止。
   - 然后给全部历史数据量模型打分。
   - 输出写到 `outputs/test_history_amount_v1`。目录已存在时拒绝运行，不重跑，也不覆盖。

## 汇总（与 Train 上的分析相同）

- **SWLDA**：每名被试在同一 (H, k) 下对全部子集取平均，再对被试取宏平均。
- **EEGNet**：每名被试对 5 个 (子集, 种子) 模型取平均，再对被试取宏平均。
- **配对比较**：
  - EEGNet − SWLDA：SWLDA 取与 EEGNet 相同的 5 个子集，重复的子集保留。
  - EEGNet H − H0。
  - SWLDA H − H0。
- **区间**：被试 bootstrap，10,000 次，种子 20261126，百分位 95% 区间。只作描述。
