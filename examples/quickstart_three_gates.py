"""Run from the release directory after installation, or as python -m examples.quickstart_three_gates."""

import json
from pathlib import Path

import pandas as pd

from csaudit import audit_panel, coverage_rarefaction, fixed_k_rarefaction


def main():
    here = Path(__file__).resolve().parent
    panel = pd.read_csv(here / "sample_panel.csv")
    config = json.loads((here / "audit_config.json").read_text(encoding="utf-8"))
    report = audit_panel(panel, config)
    study = report.evaluations[0]
    print("Gate 1 · Ratio and unpacked treatment coefficients",
          study.gate1.metrics["beta_ratio"], study.gate1.metrics["beta_unpacked"])
    print("Gate 2 · Out-of-fold attention calibration")
    print(pd.DataFrame(study.gate2.metrics["table"]).to_string(index=False))
    print("Gate 3 · Fraction clearing count and density thresholds", study.gate3.metrics["fraction_safe"])

    # Each taxon column counts individuals of one species in the same site-period.
    counts = panel.filter(like="taxon_").iloc[0].to_numpy()
    print("Rarefied richness at k=50", fixed_k_rarefaction(counts, ks=(50,))["rare50"])
    print("Expected richness at 80% coverage", coverage_rarefaction(counts)[0])
    print(report.to_dataframe()[["study", "verdict", "failure_modes"]].to_string(index=False))
    # A serialized scorecard can be passed directly to another analysis.
    exported = json.loads(report.to_json())
    assert exported[0]["verdict"] == "SURVIVES"


if __name__ == "__main__":
    main()
