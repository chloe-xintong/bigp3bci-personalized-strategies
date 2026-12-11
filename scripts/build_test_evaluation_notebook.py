"""Report notebook 12: the formal Test evaluation (one formal run), read from its saved outputs (no rescoring, no EDF access)."""
from pathlib import Path
import nbformat as nb

ROOT = Path(__file__).resolve().parents[1]


def main():
    md = nb.v4.new_markdown_cell
    code = nb.v4.new_code_cell
    cells = [md('''# 12 · 正式 Test 评估（正式运行一次）

用 Test 检验 Train 验证得到的结论。规则在本次正式评估读取 Test EEG 之前冻结于 `docs/test_evaluation_plan.md`：计划、代码和模型清单在 `f370b56`，盘点清单在 `f567dc0`。正式运行在 2026-12-10 只做了一次，结果文档见 `docs/test_evaluation_results.md`。

本 notebook 只读取 `outputs/test_evaluation_v1` 中已保存的结果，不读取任何 EDF，也不重新打分。
文档说明（2026-12-11）：之后历史数据量模型另用了保存的 Static epoch，属于事后分析、Test 的第二次使用，见 `docs/test_history_amount_results.md`。它不属于本 notebook 的正式判定，也不增加复现格数；更早的 Static 接触仍需披露。

## 范围与接触史

- 只用 SE003。主分析是 Test 的 Static 条件，核对是 Dyn 条件（只看 flash AUC）；不使用 DynBigram。
- **Static 已看过**：早先的一个实验读过 Static 的数据，所以主分析不是盲的。Dyn 的 EEG 在本次运行前从未读取过，是盲核对。
- 不重新训练：所有模型都是 Train 验证中已保存的模型，包括：
  - SWLDA A 与 AT；
  - EEGNet A（CPU）、A-GPU 与 AT-GPU，各 5 个种子；
  - v3 的 A/B/C 与 A8。

  共 1,230 个。每个模型在训练时所用的设备上推断。读取 Test 前，先用 Train 验证分数核对重建：1,230 个模型全部一致，最大差 1.1e-16。
- 判定规则：
  - T 组（AUC）只对 Train 区间不含 0 的格判定：同号且区间不含 0 为“复现”，同号但区间含 0 为“未确认”，反号为“不一致”。
  - V 组（字符准确率）只对 v3 中 p < 0.05 的比较判定。
'''), code('''from pathlib import Path
import json
import pandas as pd
from IPython.display import display, Image
ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / 'configs/test_evaluation.json').exists())
OUT = ROOT / 'outputs/test_evaluation_v1'
FIG = ROOT / 'docs/figures'
if not (OUT / 'completion.json').exists():
    raise FileNotFoundError('outputs/test_evaluation_v1 不完整。正式 Test 评估运行一次，本 notebook 不会启动它。')
display(pd.Series(json.loads((OUT / 'completion.json').read_text())).astype(str).to_frame('audit'))
'''), md('''## 数据核对

每名被试每个条件 2 个文件、12 个字符。Static 中 F_21 有一个字符只有 36 个 flash，按预先规定的“每字符 126 个 flash”规则排除，所以 Static 有效字符为 119/120；Dyn 为 120/120。
'''), code('''audit = pd.read_csv(OUT / 'data_audit.csv')
display(audit)
display(audit.groupby('condition')[['files', 'flashes', 'characters', 'valid_characters']].sum())
'''), md('''## 判定汇总（T1–T3）
'''), code('''comparisons = pd.read_csv(OUT / 'comparisons.csv')
judged = comparisons[comparisons.verdict.notna()]
display(judged.assign(verdict=judged.verdict.where(~judged.verdict.str.startswith('not judged'), 'not judged'))
        .pivot_table(index='verdict', columns='condition', values='k', aggfunc='count', fill_value=0))
'''), code('''display(Image(filename=str(FIG / 'test_evaluation_verdicts.png')))
'''), md('''灰色空心圆为 Train 验证，蓝色菱形为 Test Static，橙色三角为 Test Dyn。
- 灰底并标 “no verdict” 的浅色格：Train 区间已含 0，不作判定。
- 空心的 Test 标记：未确认，即同号但区间含 0。

## T1 与 T3：EEGNet − SWLDA
'''), code('''cols = ['code', 'comparison', 'condition', 'scheme', 'k', 'train_mean', 'train_ci_low', 'train_ci_high',
        'mean_difference', 'ci_low', 'ci_high', 'subjects_positive', 'verdict']
display(comparisons[comparisons.code.isin(['T1', 'T3']) & comparisons.scheme.notna()][cols]
        .sort_values(['code', 'condition', 'scheme', 'k']).round(4))
'''), md('''## T2 与 T3：历史＋当前 − 仅当前
'''), code('''display(comparisons[comparisons.scheme.isna()][cols].sort_values(['condition', 'comparison', 'k']).round(4))
'''), md('''## Test 的宏平均 AUC
'''), code('''overall = pd.read_csv(OUT / 'overall_results.csv')
for condition in ['static', 'dyn']:
    display(overall[overall.condition.eq(condition)]
            .pivot_table(index=['scheme', 'k'], columns='family', values='macro_flash_roc_auc').round(3)
            .rename_axis(columns=f'{condition} AUC'))
display(overall[overall.condition.eq('static')]
        .pivot_table(index=['scheme', 'k'], columns='family', values='macro_accuracy').round(3)
        .rename_axis(columns='static character accuracy'))
'''), md('''## T4、T5 与 V 组
'''), code('''t4 = comparisons[comparisons.code.eq('T4')]
display(t4.groupby(['condition', 'comparison']).mean_difference.agg(['count', 'min', 'max']).round(4))
t5 = pd.read_csv(OUT / 'test_minus_validation_auc.csv')
display(t5.groupby('family').mean_difference.agg(['count', 'min', 'max']).round(3).rename_axis('T5 Test - validation'))
display(Image(filename=str(FIG / 'test_evaluation_secondary.png')))
display(pd.read_csv(OUT / 'v3_policy_results.csv').round(3))
display(pd.read_csv(OUT / 'v3_paired_comparisons.csv'))
'''), md('''## 结论

1. **EEGNet 高于 SWLDA 的多数可判定格在正式 Test 评估中复现**：
   - Static（此前已看过）：主要比较 A 下 7 格中 6 格复现，次要比较 AT 下 7 格全部复现；
   - Dyn：T1 和 T3 各 7 格中 5 格复现。

   没有复现的格都是同号、区间下限略低于 0，没有任何一格方向相反。
2. **历史＋当前−仅当前的可判定格全部复现**：这 3 格（SWLDA A 的 k=3、k=6，SWLDA AT 的 k=3）在 Static 和 Dyn 上都复现。其余 9 格的 Train 区间含 0，不判定，它们在 Test 上的差全部为正。
3. **AT 和设备的影响很小**：T4 的各项差都在 ±0.006 以内。
4. **Static Test 的 AUC 比验证集低约 0.02**（T5：−0.015 到 −0.033），EEGNet−SWLDA 各格仍为正，但效应量和区间有所变化；此范围不适用于 Dyn。
5. **v3 策略**：C − A 与 C − B 复现，C 的 Static 字符准确率为 63.9%，A 为 78.2%、B 为 74.8%。B − A 与 A8 − A 在 Train 上不显著，只描述。

局限：
- Static 不是盲的；
- 只有 10 名被试、一个 Session；
- 没有做多重比较校正，各格复用相同被试和字符，并非独立重复实验；
- Dyn 不报告字符准确率。

重画图：`python scripts/plot_test_evaluation.py`；重建本报告：`python scripts/build_test_evaluation_notebook.py`。**正式运行不能重跑。**
''')]
    n = nb.v4.new_notebook(cells=cells, metadata={'kernelspec': {'name': 'bigp3bci', 'display_name': 'Python (bigp3bci)',
                                                                 'language': 'python'},
                                                  'language_info': {'name': 'python'}})
    path = ROOT / 'notebooks/12_test_evaluation.ipynb'
    nb.validate(n)
    nb.write(n, path)
    print(path)


if __name__ == '__main__':
    main()
