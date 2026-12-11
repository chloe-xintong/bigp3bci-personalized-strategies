# 历史数据量的 Test 结果（2026-12-11；事后分析，Test 的第二次使用）

本分析在正式 Test 结果已经看过之后提出，规则见
[`test_history_amount_plan.md`](test_history_amount_plan.md)。计划和代码先提交于 `fc92aa2`，
随后于 2026-12-11 运行；图和运行记录提交于 `ce14ac7`。这属于正式评估之后的第二次使用，
不代表此前从未接触过 Static：更早的 Static 实验也已看过，见
[`experiment_log.md`](experiment_log.md)。

**以下结果只作描述，不下复现判定，不增加正式评估的复现格数。** 运行前提交事后计划，
不能使在看过 Test 结果之后提出的比较成为确认性分析。

## 数据、模型与汇总口径

- 10 名 StudyF 被试，SE003 Test/Static，policy A。使用正式评估保存的 epoch、有效字符集合
  和 A 规则掩码，119/120 个字符有效；不重新打开 Test EDF，不复用 Dyn，也不拟合 Test 参数。
- SWLDA：6 个历史文件的全部子集，H=0–6，k=0、3、6、12，共 2,550 个已保存模型。
- EEGNet：每个 H 的 5 个带种子的子集，同样的 k，共 1,350 个已保存模型；使用历史数据量
  训练时固定的 E_k=78/87/80/84，不使用正式评估中按模型内部验证选 E 的权重。
- H=0、k=0 没有训练数据，因此总计 27 个 H×k 格。每个历史文件包含 6 个字符。
- 图中的 EEGNet 和 SWLDA 在相同的 5 个子集上配对，重复子集保留。先在被试内平均，再对
  被试取宏平均。SWLDA 的全部子集均值另存，不能与图中的配对曲线混为一谈。
- 主指标为 flash ROC-AUC；EEGNet 另保存类别加权 log-loss，不报告字符准确率。
  配对差的 95% 区间来自 10,000 次被试 bootstrap（种子 20261126），未作多重比较校正。

## 描述性结果

![历史数据量的 Test Static 曲线；事后分析，Test 的第二次使用](figures/test_history_amount_auc.png)

图由 `scripts/plot_test_history_amount.py` 从已保存的 `overall_results.csv` 和
`paired_differences.csv` 绘制。上排为两种模型的宏平均 AUC，下排为 EEGNet−SWLDA 的配对差
及 95% 区间。已提交的图显示：

- k=0、3、6 时，增加历史数据总体伴随 AUC 上升；k=12 时曲线较平。
- EEGNet 在全部 27 格高于同子集 SWLDA，图示差值区间均在 0 以上。
- k=3、6 时，EEGNet 在 H=3 之后仍有提高，但不能把曲线解释为每增加一个文件都必然受益。

这些趋势与 Train 验证中的观察方向相近。下排区间检验的是 EEGNet−SWLDA，不能据此判断
H−H0 是否显著，也不能证明历史数据与增加当前校准等效。正式 Test 评估使用另一套 EEGNet
停止规则，因此本图的端点不应直接当作正式评估的同一模型结果。

## 运行与核对

[`experiment_log.md`](experiment_log.md) 记录：

| 核对 | 已记录结果 |
|---|---|
| 重建模型的 Train 验证分数 | 3,900/3,900 通过，最大绝对差为 0 |
| 重建核对记录的模型文件 | 5,250 个文件的 SHA-256 |
| 正式 Test 分数的锚点核对 | 40/40 通过，最大绝对差为 0 |
| 历史数据量模型 | 3,900 个，只打分、不拟合 |

输出位于 `outputs/test_history_amount_check_v1` 和 `outputs/test_history_amount_v1`。
本次文档更新依据已提交的图、脚本、配置和运行日志，没有重跑或重新打分 Test。
`data/` 和 `outputs/` 不在 git 中；本 checkout 无对应 CSV，因此这里不从图估读逐格精确值，
逐格数值和哈希复核需要原始输出。

## 解读边界

- Static 在更早的实验中已经看过，本分析又是在正式 Test 结果之后决定的，不是独立盲评估。
- 27 格复用同一批被试和 Test 字符，并非 27 次独立重复实验；区间只作描述。
- 只覆盖 policy A、SE003 Static，不能外推到 AT、Dyn、新被试或在线使用。
- AUC 的改善不能直接换算为字符准确率、校准时间或用户收益。

持有原始输出时，可用 `python scripts/plot_test_history_amount.py` 画图；已有图时脚本拒绝覆盖。
该命令只读汇总 CSV，不重跑 Test。正式评估结果仍见
[`test_evaluation_results.md`](test_evaluation_results.md)。
