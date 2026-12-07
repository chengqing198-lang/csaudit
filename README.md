# csaudit

Three diagnostics for citizen-science analyses. Use them to check how much an estimated association depends on observer effort, whether a spatial signal still tracks public attention, and where observations support comparisons. [中文说明](README.zh-CN.md)

| Gate | Diagnostic | What to read |
| --- | --- | --- |
| 1 · Effort | Compare two-way fixed-effects treatment estimates under log effort ratio, separate log numerator and denominator, and additional squared log terms. Fit treatment-to-effort regressions. | Compare coefficient sign, magnitude, clustered uncertainty and sample size. Optional IV, observed-only and observer-count fits probe specific mechanisms. |
| 2 · Attention | Hold out entire spatial groups. Compare raw observations (B0), effort residuals (B1), and effort-plus-attention residuals (B2). Scale features and fit Ridge within each training fold. | Read out-of-fold effort-model R² alongside residual Spearman correlation with attention and an optional independent benchmark. Leakage reduction is the percentage decrease in absolute correlation from B0. |
| 3 · Sampling | Compare species richness at common sample size or sample coverage. Count units meeting record-count and areal-density thresholds. | An unattainable rarefaction target returns NaN. The density fraction uses all supplied units, including zero-count units. |

## Install and run

Use Python 3.10 or later. From the release directory, run

```sh
pip install .
csaudit demo
python -m examples.quickstart_three_gates
```

The example contains 180 synthetic site-periods. Each row gives a treatment, outcome, effort numerator and observer count, spatial block, attention measure, total records, area, and four taxon counts. Area units determine density units.

## Python quickstart

```python
import json
from pathlib import Path
import pandas as pd
import csaudit as cs

panel = pd.read_csv("examples/sample_panel.csv")
cfg = json.loads(Path("examples/audit_config.json").read_text(encoding="utf-8"))

g1 = cs.unpack_effort_ratio_stress_test(panel, **cfg["gate1"], observer_strata=[10])
print(g1.table[["analysis", "specification", "beta", "se", "N"]])

g2 = cs.aasbc_calibrate(panel, **cfg["gate2"])
print(g2.table[["protocol", "effort_model_oof_R2", "rho_attention_leak"]])
print(g2.residuals.head())  # Same row index as the calibration sample

species = panel.filter(like="taxon_").iloc[0].to_numpy()
print(cs.fixed_k_rarefaction(species, ks=(50, 100)))
richness, subset_richness = cs.coverage_rarefaction(species, subset_mask=[1, 1, 0, 0])
print(cs.density_safe_operating_space(panel["count"], panel["area"]))

report = cs.audit_panel(panel, cfg)
print(report.to_dataframe()[["study", "verdict", "failure_modes"]])
report.to_csv("scorecard.csv")
```

Gate 1 computes `log1p(numerator / denominator)` for positive denominators. Supply an already transformed term via `ratio_col`. The main comparison uses common complete cases. Pass a boolean or 0/1 imputation flag via `zero_imputed_col` to repeat fits on observed exposures. `fit_twfe_iv` uses a direct sparse fixed-effects projection, recursively drops OLS singletons by default and retains IV singletons. IV output includes the excluded instrument's first-stage coefficient, clustered uncertainty and F statistic.

`lopo_effort_cv` compares held-group RMSE using training-fold clipping and scaling, a group bootstrap and held-label permutation. `standardized_mean_differences` reports pooled-variance SMD and Welch p. `concentration_metrics` and `lorenz_curve` quantify uneven coverage. `fit_hc3_ols` takes an outcome already on the specified log, log1p or share scale. `fit_profiled_nb2_cr1` takes integer responses, a slope matrix, group identifiers and a fixed positive NB2 dispersion.

## Command line

```sh
csaudit audit --csv examples/sample_panel.csv --config examples/audit_config.json --format markdown --out audit.md
csaudit gate1 --csv examples/sample_panel.csv --outcome outcome --treatment exposure --effort-num effort --effort-den observers --entity site --time period --controls habitat
csaudit gate2 --csv examples/sample_panel.csv --outcome outcome --base-covs habitat --attention-covs attention --group block --attention-probe attention --out-json calibration.json
csaudit gate3 --csv examples/sample_panel.csv --count-col count --area-col area --min-count 100 --min-density 10
```

`demo` and `audit` accept `--format markdown|json|csv` and `--out`. Each individual gate accepts `--out-json`. Gate 2 JSON includes row-level residuals and fold assignments. Scorecard JSON includes gate metrics and diagnostic tables. CSV stores structured fields as JSON within each study row.

## Interpret a verdict

The example policy allows a maximum 30% coefficient change relative to the absolute ratio-model coefficient, across both adjusted fits. It requires absolute B2 attention correlation ≤ 0.20, and at least 80% of units with ≥ 100 records and ≥ 10 records per area unit. These are illustrative limits. Set study-specific thresholds in the configuration. Optional fits, rarefaction, SMDs and benchmark correlations supply additional evidence for a custom policy.

| Verdict | Decision |
| --- | --- |
| `SURVIVES` | All three gates pass and the optional effect-survival flag permits the result. |
| `CONFOUNDED` | Effort or attention fails. Explicit effect loss with three passing gates also receives this label. |
| `UNDER-SAMPLED` | Effort and attention pass while sampling fails. |

`failure_modes` retains concurrent failures, including under-sampling alongside confounding. To apply your own decision rule, pass three `GateEvaluation(passed, metrics)` objects to `StudyDiagnostic(study, gate1, gate2, gate3, effect_survives=None)`, then call `build_scorecard([study])`. The verdict describes sensitivity under the chosen checks.

## Citation and license

Wang, Chenchen (2026). *csaudit* (version 1.0.0). [Repository](https://github.com/chengqing198-lang/csaudit) · [Citation metadata](CITATION.cff) · [MIT License](LICENSE)
