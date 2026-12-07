# csaudit 中文说明

`csaudit` 用三个门控检验公民科学数据中的关联对观测努力、公众关注度和采样稀疏程度有多敏感。[English](README.md)

| 门控 | 做法 | 结果怎么看 |
| --- | --- | --- |
| 1 · 观测努力 | 在实体和时间双向固定效应模型中，将对数努力比值拆为分子、分母两个对数项，再加入各自的平方项。同时估计处理变量与两个努力分量的直接关联。 | 对比处理系数、实体聚类标准误和样本量。可用工具变量、剔除零填补记录、按观察者数量分层来复核。 |
| 2 · 关注度偏差 | 按空间组留出整组数据，在训练折内标准化并拟合岭回归。比较原始值 B0、扣除基础努力预测后的残差 B1，以及进一步扣除关注度影响后的残差 B2。 | 检查折外 R²、残差与关注度的 Spearman 相关，以及相对 B0 的绝对相关降幅。可传入独立基准检验残差信号。 |
| 3 · 采样充分性 | 按固定个体数或共同样本覆盖度稀释物种丰富度，统计同时达到记录数和单位面积记录密度门槛的单元比例。 | 目标超过可达到的样本量或覆盖度时返回 NaN。统计达标比例时，保留零记录单元。 |

## 安装与运行

在项目目录使用 Python 3.10 或更高版本运行

```sh
pip install .
csaudit demo
python -m examples.quickstart_three_gates
```

示例包含 180 个合成的“地点 × 时段”单元。每行给出处理变量、结果、观测努力、观察者人数、空间组、关注度、记录总数、面积和四个物种的个体数。密度的单位取决于面积列的单位。

## Python 示例

```python
import json
from pathlib import Path
import pandas as pd
import csaudit as cs

d = pd.read_csv("examples/sample_panel.csv")
cfg = json.loads(Path("examples/audit_config.json").read_text(encoding="utf-8"))

g1 = cs.unpack_effort_ratio_stress_test(d, **cfg["gate1"], observer_strata=[10])
print(g1.table[["analysis", "specification", "beta", "se", "N"]])

g2 = cs.aasbc_calibrate(d, **cfg["gate2"])
print(g2.table[["protocol", "effort_model_oof_R2", "rho_attention_leak"]])
print(g2.residuals.head())

counts = d.filter(like="taxon_").iloc[0].to_numpy()
print(cs.fixed_k_rarefaction(counts, ks=(50, 100)))
print(cs.coverage_rarefaction(counts, subset_mask=[1, 1, 0, 0]))
print(cs.density_safe_operating_space(d["count"], d["area"]))

report = cs.audit_panel(d, cfg)
print(report.to_dataframe()[["study", "verdict", "failure_modes"]])
report.to_csv("scorecard.csv")
```

门控 1 默认对正分母计算 `log1p(分子 / 分母)`，也可用 `ratio_col` 指定已变换的比值列。三个主模型使用共同完整样本。`zero_imputed_col` 接受布尔值或 0/1 标记，1 表示经过零填补。`iv` 指定排除型工具变量，结果包含第一阶段系数和 F 统计量。门控 2 可通过 `truth_col` 指定独立基准。覆盖度稀释返回总体丰富度和指定物种子集在同一抽样规模下的丰富度。

## 命令行一键诊断

```sh
csaudit audit --csv examples/sample_panel.csv --config examples/audit_config.json --format markdown --out audit.md
csaudit gate1 --csv examples/sample_panel.csv --outcome outcome --treatment exposure --effort-num effort --effort-den observers --entity site --time period --controls habitat
csaudit gate2 --csv examples/sample_panel.csv --outcome outcome --base-covs habitat --attention-covs attention --group block --out-json calibration.json
csaudit gate3 --csv examples/sample_panel.csv --count-col count --area-col area --min-count 100 --min-density 10
```

`demo` 和 `audit` 可导出 Markdown、JSON 或 CSV，各门控可通过 `--out-json` 保存结果。门控 2 的 JSON 包含逐行折外残差和折号。统一报告列出判定阈值、模型结果和失败原因。

## 判读结果

示例配置要求拆分模型、二次项模型的处理系数相对基线的变化均不超过 30%，B2 残差与关注度的绝对相关不超过 0.20，且至少 80% 的单元同时达到 100 条记录和每单位面积 10 条记录。应用于实际研究时，应根据研究设计设置这些阈值。稀释、平衡检验和独立基准可用于制定自己的判定规则。

| 结果 | 含义 |
| --- | --- |
| `SURVIVES` | 三个门控均通过，且可选的效应保留标记允许该结果。 |
| `CONFOUNDED` | 努力或关注度门控失败。三个门控均通过但显式标记效应消失时，也归入此类。 |
| `UNDER-SAMPLED` | 努力和关注度门控通过，采样门控失败。 |

`failure_modes` 保留同时发生的多个问题。例如，努力混杂与采样不足并存时，主标签为 `CONFOUNDED`，原因列表同时包含 `effort_confounding` 和 `under_sampling`。

## 引用与协议

Wang, Chenchen（2026）。*csaudit*，版本 1.0.0。[代码仓库](https://github.com/chengqing198-lang/csaudit) · [引用元数据](CITATION.cff) · [MIT 协议](LICENSE)
