"""Report notebook 11: AT (tanh soft clip) robustness of the EEGNet and history conclusions (saved outputs only)."""
from pathlib import Path
import nbformat as nb

ROOT = Path(__file__).resolve().parents[1]


def main():
    md = nb.v4.new_markdown_cell
    code = nb.v4.new_code_cell
    cells = [md('''# 11 · AT 稳健性（次要分析）

检验前面两条结论在另一种伪迹处理下是否仍然成立：
1. EEGNet 高于 SWLDA；
2. 当天校准数据少时，历史数据帮助最大。

AT 是眨眼敏感性分析中的 tanh 软限幅。规则冻结于 `docs/at_robustness_protocol.md`（`348953d`，E_k 修订于 `b630f75`），详细结果见 `docs/at_robustness_results.md`。只用 Train 数据。本 notebook 只读取 `outputs/at_robustness_summary_v1`，不重新拟合。

## 设计

- AT 逐模型应用：限幅参数 m、c 只用该模型自己保留的训练 epoch 估计（EEGNet 还按内部折分别估计），再用于它的训练和验证 epoch。SWLDA 在限幅后取窗口均值；EEGNet 在限幅后标准化。
- 重复校准预算设计（7 格）和历史数据量设计（27 格）。SWLDA 共 70 + 2,550 个模型；EEGNet 共 2 × (350 + 1,350) 个模型。
- EEGNet 在 GPU 上运行，因此把 A 也在 GPU 上重跑（A-GPU），AT-GPU 与它比较。A 在 CPU 上的结果仍是主结果。
- 比较与判定：
  - C1：EEGNet − SWLDA；
  - C2：历史＋当前 − 仅当前；
  - C3：H − H0。

  只对 A 下区间不含 0 的格下判定：AT 下仍不含 0 为“成立”，同号但区间含 0 为“减弱”，反号为“不成立”。
- C4（AT − A）与 C5（A-GPU − A-CPU）只作描述，用来衡量 AT 本身和换设备本身的影响。
'''), code('''from pathlib import Path
import json
import pandas as pd
from IPython.display import display, Image
ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / 'docs/at_robustness_protocol.md').exists())
OUT = ROOT / 'outputs/at_robustness_summary_v1'
FIG = ROOT / 'docs/figures'
if not (OUT / 'completion.json').exists():
    raise FileNotFoundError('请先运行 scripts/summarize_at_robustness.py；本 notebook 不重新拟合。')
display(pd.Series(json.loads((OUT / 'completion.json').read_text())).astype(str).to_frame('audit'))
'''), md('''## 判定汇总
'''), code('''display(pd.read_csv(OUT / 'verdict_counts.csv'))
'''), code('''display(Image(filename=str(FIG / 'at_robustness_verdicts.png')))
'''), md('''图中蓝色圆点为 A，橙色菱形为 AT；淡色格在 A 下区间已含 0，不作判定；浅色底标出减弱的格。

## 逐格判定
'''), code('''verdicts = pd.read_csv(OUT / 'verdicts.csv')
cols = ['code', 'decoder', 'design', 'scheme', 'H', 'k', 'a_mean', 'a_ci_low', 'a_ci_high',
        'at_mean', 'at_ci_low', 'at_ci_high', 'at_subjects_positive', 'verdict']
display(verdicts[verdicts.code.isin(['C1', 'C2'])][cols].round(4))
display(verdicts[verdicts.code.eq('C3') & ~verdicts.verdict.str.startswith('A interval includes 0')][cols].round(4))
'''), md('''## AT 本身的影响
'''), code('''display(Image(filename=str(FIG / 'at_robustness_effect_size.png')))
paired = pd.read_csv(OUT / 'paired_comparisons.csv')
for code_, name in [('C4', 'AT - A'), ('C5', 'A-GPU - A-CPU')]:
    part = paired[paired.code.eq(code_)]
    display(part.groupby('decoder').mean_difference.agg(['count', 'min', 'max']).round(4).rename_axis(f'{code_} {name}'))
'''), md('''## 结论

- **C1（EEGNet 高于 SWLDA）在 AT 下成立**：校准预算 7 格、历史数据量 27 格，AT 下区间全部不含 0，方向与 A 相同。
- **C2（历史在当前数据少时帮助最大）基本成立**：
  - SWLDA 在 k=3 成立（+0.073 [+0.036, +0.103]）。k=6 减弱，从 +0.028 [+0.001, +0.052] 变为 +0.022 [−0.008, +0.050]，主要由 F_07 和 F_23 造成，与眨眼较多的 F_05、F_25 无关。
  - EEGNet 在 A 下三个 k 的区间都已含 0，AT 下仍然如此，不作判定。
- **C3**：A 下区间不含 0 的 22 格中，21 格在 AT 下成立；减弱的 1 格是同一个 SWLDA H=6、k=6 的格。没有任何一格方向相反。
- **AT 的影响很小**：C4 的逐格差 SWLDA 在 −0.0028 到 +0.0044，EEGNet 在 −0.0030 到 +0.0037。C5（只换 GPU）在 −0.0032 到 +0.0050，量级相同，所以 EEGNet 的 C4 不能单独归于 AT。

## 核对

- 训练字符、flash 数和子集与 A 的运行逐个模型一致。
- AT 限幅尺度中位数 22.5 µV；超过 c 的训练样本中位数为 0.7%。
- `summarize_at_robustness.py` 与各运行脚本自己保存的配对差逐项一致（最大差为 0）。
- EEGNet 每个条件和设计约 8–9 GPU 小时，A 的 CPU 版本分别为 139 和 195 CPU 小时。

复现见 README 的 AT 部分；汇总：`python scripts/summarize_at_robustness.py`；画图：`python scripts/plot_at_robustness.py`；重建本报告：`python scripts/build_at_robustness_notebook.py`。
''')]
    n = nb.v4.new_notebook(cells=cells, metadata={'kernelspec': {'name': 'bigp3bci', 'display_name': 'Python (bigp3bci)',
                                                                 'language': 'python'},
                                                  'language_info': {'name': 'python'}})
    path = ROOT / 'notebooks/11_at_robustness.ipynb'
    nb.validate(n)
    nb.write(n, path)
    print(path)


if __name__ == '__main__':
    main()
