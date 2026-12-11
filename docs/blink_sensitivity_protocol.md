# 眨眼敏感性分析规则（运行前冻结）

## 要回答的问题

v3 中策略 A（只剔除技术故障）的字符准确率最高（78.9%），而剔除眨眼候选的策略 C 降到 68.9%。C 的下降几乎全部来自 F_05 和 F_25，这两名被试的眨眼候选重叠比例最高。本分析检查：A 的成绩是否依赖眨眼伪迹，而不是 P300。

## 条件

配置为 `configs/swlda_all_studyf_blink_sensitivity.json`。除下列新增条件外，其余设置与 v3（`configs/swlda_all_studyf.json`）完全相同：数据、划分、特征、SWLDA 参数和字符解码规则都一样。

| 条件 | 保留的 epoch | 改变的内容 |
|---|---|---|
| A、B、C | 与 v3 相同 | 无；必须逐模型、逐字符精确复现 v3 |
| A8 | 与 A 相同 | 只用 8 个通道的特征：Fz、Cz、P3、Pz、P4、PO7、PO8、Oz（共 128 维）。保留的额区通道只有 Fz |
| AT | 与 A 相同 | 16 个通道都用，但在计算时间窗均值之前，对每个通道的滤波后样本做 tanh 软限幅 |

AT 的具体规则：

- 公式为 x' = m + c·tanh((x − m)/c)。
- m 是该通道样本的中位数。c = 3 × 1.4826 × MAD，其中 MAD 是该通道样本的中位数绝对偏差，1.4826 × MAD 是对标准差的稳健估计。
- m 和 c 按模型（被试 × Session）、按通道分别估计。只用该模型训练字符中被 A 保留的 epoch，每个 epoch 用全部 205 个样本；epoch 互相重叠，重叠的样本会重复计入。
- 同一组 m 和 c 用于该模型的全部训练和验证 epoch。
- |x − m| 远小于 c 时，x' ≈ x：例如幅度为 0.5c 时只缩小约 8%。大幅波动则被压到 m ± c 以内。

8 个通道和倍数 3 在运行前固定，运行后不再根据结果更改。如果原论文使用的 8 个通道与此不同，要在第一次运行之前修改配置和本文件，并在下面记录。

## 指标与报告

- 主指标是字符准确率（180 个验证字符），报告总体值和逐被试值；同时报告每个模型的验证 flash ROC-AUC（取宏平均）。
- 配对比较为 A vs A8 和 A vs AT，用现有脚本的配对精确二项检验，只作描述。
- F_05 和 F_25 是预先指定的重点被试：选它们的依据是 README 中的眨眼候选重叠比例，不是本分析的结果。逐被试结果全部报告，不删除任何被试。

## 原始解读规则（运行前写定，保留原文）

**报告限定（2026-12-11）**：以下原始规则保留以便追溯，数据处理和主设计不变。
原文“主要来自 P300”超出了这两个敏感性检查所能识别的来源范围。当前报告只将结果解释为
降低对大幅额区伪迹驱动成绩的担忧；不显著不等于等效，AT 保留时间信息，A8 仍有 Fz，
因此不能排除眨眼贡献。下列来源归因措辞不作为当前结论。

- A8 和 AT 的准确率都与 A 接近，且 F_05、F_25 仍保持高准确率：A 的成绩主要来自 P300，主设计继续使用 A。
- A8 或 AT 的准确率明显低于 A，且下降集中在 F_05、F_25：A 的成绩有一部分来自眨眼，报告中要如实说明，并考虑把校正后的版本作为主设计。
- 这里的"接近"和"明显"只作描述，不作显著性判断。每名被试只有 18 个验证字符，一个字符就是 5.6 个百分点。

## 限制

- 本分析只用 Train 数据，不读取 Test。
- Train 数据此前已用于预处理和检测器开发，因此这是开发阶段的敏感性分析，不是独立评估。
- 软限幅压低的是幅度，不是时间信息。即使 AT 与 A 接近，也不能排除分类器利用了眨眼和目标 flash 在时间上的关联；A8 对这一点的检验更直接。

## 运行

```bash
python scripts/run_swlda_rejection_experiment.py --config configs/swlda_all_studyf_blink_sensitivity.json --output outputs/swlda_all_studyf_blink_sensitivity_v1
python scripts/audit_swlda_saved_experiment.py outputs/swlda_all_studyf_blink_sensitivity_v1 --reference outputs/swlda_all_studyf_v3
python scripts/plot_swlda_all_studyf_accuracy.py --output outputs/swlda_all_studyf_blink_sensitivity_v1
```

审计带 `--reference` 时，会逐模型检查 A/B/C 的权重和字符预测与 v3 完全一致，不一致就报错。运行后在 `docs/experiment_log.md` 追加一行。
