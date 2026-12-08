# EEGNet 协议

本协议在任何 EEGNet 训练之前写定。下列“已确定”的条目与 SWLDA 实验保持一致；“训练前确定”的条目必须在第一次训练前填写并提交，提交后不再根据验证结果修改。

修订（2026-12-02，在任何 EEGNet 训练之前）：“停止点”原定按 SE003 最后 6 个验证字符的加权 log-loss 选 checkpoint。由于报告指标也在这组字符上计算，这样会使 EEGNet 结果偏乐观，而 SWLDA 没有类似的选择，因此改为训练字符内部的分组验证，验证字符只用于报告。

修订（2026-12-07，在任何 EEGNet 训练之前）：补充三点，不改变方法。字符准确率作为次要指标报告，以便与 SWLDA 对比；CPU 线程数固定为 1，保证跨机器可复现；在“已知限制”中写明小训练集内部验证的不稳定性，规则本身不变。

修订（2026-12-08，主方案完成后、历史数据量探索的任何训练之前）：写明 E_k 的取整规则为四舍五入（.5 进位），并填入由主方案结果算出的数值。主方案只用训练字符的内部验证选 E，因此这些数值不含任何验证字符的信息。

## 已确定

| 项目 | 规定 |
|---|---|
| 数据 | 只用 Train 文件（`bigp3bci_data_policy.require_train_edf`）；Test、Static、Dyn、DynBigram 不读取 |
| 划分 | 与 SWLDA 相同：SE003 Train 前 12 个字符为校准池，最后 6 个字符为固定验证集；SE001、SE002 全部 Train 为历史数据 |
| 预处理 | 与 SWLDA 相同的因果滤波、0–800 ms epoch、A 质量规则；被排除的 flash 不给分数 |
| 输入通道 | 预先固定的 16 个通道 |
| 训练方案 | 仅当前、历史 S1+S2＋当前，k∈{0,3,6,12}；历史子集按 `outputs/history_amount_exploratory_v1/eegnet_subset_plan.csv`（每个 H 种子 0–4） |
| 标准化 | 只用该模型的训练数据计算 |
| 类别加权 | 训练权重由 `bigp3bci_probability.binary_class_weights(training_labels)` 计算，只用该模型的训练标签 |
| 主指标 | 验证集 flash ROC-AUC，逐被试计算后宏平均；同时报告类别加权 flash log-loss。字符准确率（每名被试 6 个验证字符）只作次要描述，不参与任何选择 |
| 停止点 | 只用训练字符做按字符分组的内部 3 折验证，SE003 最后 6 个验证字符不参与任何选择。分折方式：该模型的训练字符（历史字符和前 k 个当前字符）在各自 Session 内按采集顺序编号 i，第 i 个字符分到第 i mod 3 折，因此每折都包含各 Session 的字符。每折用另外两折训练，标准化和类别权重只用这两折计算；用 `FlashLogLossEarlyStopping` 按留出折的加权 log-loss 早停，并记录该折的 best_epoch 和 AUC，被 A 规则排除的 flash 不参与。E 取 3 折 best_epoch 的中位数（epoch 从 1 计，不按训练集大小换算）。最后用全部训练字符和同一种子重新训练 E 个 epoch，取最后一个 epoch 的权重，再在验证集上评估一次。字符准确率不参与选择 |
| 评估 | `model.eval()`，关闭梯度 |
| 统计 | 按被试 bootstrap 10,000 次，种子 20261126，百分位 95% 区间；比较为被试内配对差值 |

## 训练前确定

| 项目 | 取值 |
|---|---|
| 网络结构与超参数（F1、D、F2、卷积核长度、dropout） | EEGNet-8,2（Lawhern 等，2018），不调参。输入为 1×16×205（256 Hz，不降采样，预处理与 SWLDA 相同）。F1=8，D=2，F2=16。时间卷积核长度 128（=fs/2；原文在 128 Hz 下取 64），same padding。depthwise 空间卷积 (16,1)，max-norm 1。BatchNorm，ELU。AvgPool (1,4)。可分离卷积核 (1,32)（原文在 128 Hz 下取 16，对应约 500 ms）。AvgPool (1,8)。展平后得到 16×6=96 维，接 2 类全连接层（max-norm 0.25），softmax 后的目标类概率作为 flash 分数。dropout=0.5（原文被试内取 0.5）。损失为类别加权交叉熵，权重见“类别加权” |
| 优化器、学习率、batch size | Adam，学习率 1e-3，betas=(0.9, 0.999)，weight decay 0，不使用学习率调度。batch size 64，每个 epoch 重新打乱，`drop_last=True`（最小的训练集是仅当前 k=3 的内部折，含 2 个字符、252 个 flash，不会出现空 batch） |
| 最大 epoch 数与 patience | 内部折训练最多 300 个 epoch，使用 `FlashLogLossEarlyStopping(patience=30, min_delta=0)`，每个 epoch 结束后在留出折上评估一次。该折的 best_epoch 是加权 log-loss 最低的 epoch，并列时取较早的；到达 300 个 epoch 仍未触发停止时同样取最低点。最终模型不早停，训练满 E 个 epoch（E ≤ 300） |
| 随机种子（网络初始化） | 种子 {0,1,2,3,4}，同时用于网络初始化和 batch 打乱；同一种子下的 3 个内部折和最终模型都用这个种子。每个（被试、训练方案、k）训练 5 次（每次含 3 个内部折和 1 个最终模型），不挑选最好的种子：先在被试内对 5 个种子的指标取均值，再做宏平均和 bootstrap。各种子的结果都保存。在 CPU 上训练，并设置 `torch.use_deterministic_algorithms(True)` 和 `torch.set_num_threads(1)`（可同时运行多个进程，每个进程只用 1 个线程）。仅当前方案没有 k=0 的模型（与 SWLDA 相同） |
| 历史数据量探索（notebook 08 计划）是否采用固定 epoch 数而不早停；若是，epoch 数 | 是。每个 k 用一个固定的 epoch 数 E_k，取主方案“历史 S1+S2＋当前”在同一 k 下 50 个模型（10 名被试 × 5 个种子）内部验证得到的 E 的中位数（四舍五入，.5 进位），因此 E_k 不含任何验证字符的信息。同一 k 下所有 H 都用 E_k，不做内部验证：用全部训练字符训练满 E_k 个 epoch，取最后一个 epoch 的权重。网络种子等于子集计划中的种子 s。该分析要在主方案完成之后才能运行。数值（来自 `outputs/eegnet_calibration_budget_v1/seed_results.csv`，代码 `51ab73c`）：k=0 中位数 78 → E_0=78；k=3 中位数 86.5 → E_3=87；k=6 中位数 80 → E_6=80；k=12 中位数 83.5 → E_12=84 |

## 已知限制

- 小训练集的内部验证不稳定。仅当前 k=3 时只有 3 个训练字符，每个内部折只留出 1 个字符（约 126 个 flash，其中目标 flash 只有十几个），据此选出的 best_epoch 噪声很大，E 取 3 折中位数只能部分缓解。规则对所有方案保持一致，不为小训练集另设 E；报告 k=3 的结果时要说明这一点。

## 输出

每次运行在 `outputs/` 下新建目录，保存配置快照、来源哈希、内部分折清单、各内部折的 best_epoch 与留出折指标、E、最终模型权重、逐 flash 分数和逐被试指标，并在 `docs/experiment_log.md` 追加一行。
