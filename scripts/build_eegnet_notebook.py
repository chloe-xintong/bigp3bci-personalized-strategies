"""Report notebook 10: EEGNet calibration budget and EEGNet historical data amount (reads saved outputs only)."""
from pathlib import Path
import nbformat as nb

ROOT = Path(__file__).resolve().parents[1]


def main():
    md = nb.v4.new_markdown_cell
    code = nb.v4.new_code_cell
    cells = [md('''# 10 · EEGNet：校准预算与历史数据量

EEGNet-8,2 与 SWLDA 的比较，使用 Train 验证，不读取 Test。规则在第一次训练前冻结于 `docs/eegnet_protocol.md`（`c1f7398`），历史数据量部分的固定 epoch 修订见同一文件。本 notebook 只读取已保存的输出，不启动任何训练。

## 设计

- 数据与 SWLDA 校准预算（notebook 07）完全相同：策略 A 的 epoch（来自 `outputs/swlda_all_studyf_v3`），相同的训练字符，固定验证为每名被试 SE003 Train 的最后 6 个字符，只评估一次。
- 输入为 16 通道 × 205 个采样点（µV），按通道用训练 epoch 的统计量标准化。
- Adam（1e-3）、batch 64、类别加权交叉熵；CPU、单线程、确定性算法。
- **校准预算（主分析）**：仅当前 k = 3、6、12；历史 S1+S2＋当前 k = 0、3、6、12；每格 5 个种子，共 350 个模型。epoch 数 E 是 3 个内部折最佳 epoch 的中位数（flash log-loss 早停，patience 30，最多 300 epoch）。
- **历史数据量（探索性）**：H = 0–6 个历史文件、k ∈ {0, 3, 6, 12}，每个 H 用 `eegnet_subset_plan.csv` 固定的 5 个子集，共 1,350 个模型。不做内部验证，每个模型训练固定的 E_k = 78 / 87 / 80 / 84 个 epoch（k = 0 / 3 / 6 / 12），E_k 在训练前由主分析的内部验证结果确定。SWLDA 对照是 notebook 08 中相同子集的模型。
'''), code('''from pathlib import Path
import json
import pandas as pd
from IPython.display import display, Image
ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / 'configs/eegnet_calibration_budget.json').exists())
BUDGET = ROOT / 'outputs/eegnet_calibration_budget_v1'
HISTORY = ROOT / 'outputs/eegnet_history_amount_v1'
FIG = ROOT / 'docs/figures'
for out in (BUDGET, HISTORY):
    if not (out / 'completion.json').exists():
        raise FileNotFoundError(f'{out} 不完整；本 notebook 不启动训练。')
display(pd.DataFrame({'budget': pd.Series(json.loads((BUDGET / 'completion.json').read_text())),
                      'history': pd.Series(json.loads((HISTORY / 'completion.json').read_text()))}).astype(str))
'''), md('''## 一、校准预算（主分析）

宏平均验证 flash ROC-AUC（EEGNet 为每名被试 5 个种子的均值），以及 EEGNet − SWLDA 的配对差和被试 bootstrap 95% 区间（10,000 次）。
'''), code('''overall = pd.read_csv(BUDGET / 'overall_results.csv')
display(overall[['scheme', 'k', 'macro_flash_roc_auc', 'flash_roc_auc_ci_low', 'flash_roc_auc_ci_high',
                 'macro_weighted_log_loss', 'macro_accuracy']].round(3))
paired = pd.read_csv(BUDGET / 'paired_differences.csv')
display(paired[paired.metric.eq('flash_roc_auc')].round(4))
'''), code('''display(Image(filename=str(FIG / 'eegnet_calibration_budget_auc.png')))
'''), md('''左：EEGNet（实线）与 SWLDA（虚线）的宏平均 AUC；中、右：每个 k 下各被试的 EEGNet − SWLDA，阴影行为宏平均及其 95% 区间。
'''), code('''display(Image(filename=str(FIG / 'eegnet_calibration_budget_subjects.png')))
subjects = pd.read_csv(BUDGET / 'subject_results.csv')
display(subjects.pivot_table(index='subject_id', columns=['scheme', 'k'], values='flash_roc_auc').round(3))
'''), md('''**结果**

- EEGNet 在全部 7 格都高于 SWLDA，区间全部不含 0。差值在当前数据最少时最大：仅当前 k=3 为 +0.052 [+0.027, +0.077]（0.801 对 0.749）；历史＋当前 k=12 为 +0.026（0.857 对 0.832）。
- EEGNet 内部，历史＋当前 − 仅当前在 k = 3 / 6 / 12 为 +0.038 / +0.021 / +0.012，8–9/10 名被试为正，但区间都含 0。
- 字符准确率是次要描述指标，很多被试两种模型都是 6/6。EEGNet 的加权 log-loss 对每名被试都更低，但这主要反映 SWLDA 的 Platt 校准跨 session 迁移不好，而不是排序能力。
- F_07 的历史数据不能迁移：20 次历史＋当前运行中有 19 次内部折选出 E = 1–4，验证 AUC 0.49–0.65，低于它的仅当前。F_06 与 F_23 两种模型都偏弱。

## 二、历史数据量（探索性）

EEGNet 与 SWLDA 在相同子集上的宏平均 AUC，按历史字符数（6H）和 k 排列。
'''), code('''hist = pd.read_csv(HISTORY / 'overall_results.csv')
table = hist.assign(EEGNet=hist.macro_flash_roc_auc, SWLDA=hist.macro_swlda_matched_flash_roc_auc)
display(table.pivot_table(index='H', columns='k', values=['SWLDA', 'EEGNet']).round(3))
hp = pd.read_csv(HISTORY / 'paired_differences.csv')
display(hp[hp.comparison.str.startswith('EEGNet - SWLDA') & hp.metric.eq('flash_roc_auc')]
        .pivot_table(index='H', columns='k', values='mean_difference').round(3).add_prefix('EEGNet-SWLDA k='))
display(hp[hp.comparison.str.startswith('EEGNet H - H0') & hp.metric.eq('flash_roc_auc')].round(4))
'''), code('''display(Image(filename=str(FIG / 'eegnet_history_amount_auc.png')))
display(Image(filename=str(FIG / 'eegnet_history_amount_subjects.png')))
'''), md('''**结果**

- 全部 27 格 EEGNet 都高于相同子集上的 SWLDA（+0.022 到 +0.052），区间都不含 0。
- 历史数据在当前数据少时帮助最大。EEGNet 的 H6 − H0：k=3 为 +0.054 [+0.027, +0.081]，k=6 为 +0.027，k=12 为 +0.012（区间下限约为 0）。
- 只用 6 个历史文件、没有当前字符（k=0）时，EEGNet 达到 0.840，介于仅当前 k=6（0.831）与 k=12（0.856）之间。
- 从 H=3 到 H=6，EEGNet 仍有增益（k=0 / 3 / 6 / 12：+0.021 / +0.016 / +0.009 / +0.004），SWLDA 基本持平，说明 EEGNet 能从更多历史数据中持续获益。
- 这是 27 格的探索性比较，没有做多重比较校正。

## 三、固定 epoch 与内部验证（事后，描述性）

H = 0 与 H = 6 的格与主分析使用相同的训练数据、验证 flash 和种子，只有 epoch 规则不同，因此 350 个模型一一配对。
'''), code('''display(Image(filename=str(FIG / 'eegnet_fixed_vs_inner_epochs.png')))
'''), md('''- 固定 E_k 时，7 格中有 6 格宏平均 AUC 高 +0.010 到 +0.017（仅当前 k=3 为 −0.001）。
- 差异来自内部验证提前停止的模型：所选 E 与 E_k 相差 ±10 以内的模型平均只差 +0.0003；少训练至少 30 个 epoch 的 97 个模型平均高 +0.040。主要来源是 F_07 的历史＋当前，以及较弱被试的仅当前 k=6、12。
- 这一比较是在运行后才看到的，不改变任何规则。主协议和 AT 分析仍用内部验证，因此主分析中的 EEGNet 结果偏保守。

## 核对

- 校准预算：训练与验证的字符数、flash 数与 SWLDA 运行逐项一致；固定验证字符没有进入训练或选择；F_05 种子 0 冒烟运行与正式运行的 flash 概率完全一致。用时 139 CPU 小时。
- 历史数据量：1,350 个作业的子集、E、训练字符数、验证 flash 与标签都按计划核对；从作业文件重算的宏平均与汇总一致到 1e-16。用时 195 CPU 小时。

复现：`python scripts/run_eegnet_calibration_budget.py`、`python scripts/run_eegnet_history_amount.py`（见 README）；重画图：`python scripts/plot_eegnet_calibration_budget.py`、`python scripts/plot_eegnet_history_amount.py`；重建本报告：`python scripts/build_eegnet_notebook.py`。
''')]
    n = nb.v4.new_notebook(cells=cells, metadata={'kernelspec': {'name': 'bigp3bci', 'display_name': 'Python (bigp3bci)',
                                                                 'language': 'python'},
                                                  'language_info': {'name': 'python'}})
    path = ROOT / 'notebooks/10_eegnet.ipynb'
    nb.validate(n)
    nb.write(n, path)
    print(path)


if __name__ == '__main__':
    main()
