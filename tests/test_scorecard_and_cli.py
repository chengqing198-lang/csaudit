import csv
import io
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from csaudit import GateEvaluation, StudyDiagnostic, build_scorecard, classify_verdict

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "examples" / "sample_panel.csv"
CONFIG = SAMPLE.with_name("audit_config.json")


@pytest.mark.parametrize("g1,g2,g3", itertools.product([False, True], repeat=3))
def test_all_verdicts(g1, g2, g3):
    expected = "CONFOUNDED" if not g1 or not g2 else ("SURVIVES" if g3 else "UNDER-SAMPLED")
    assert classify_verdict(g1, g2, g3) == expected
    study = StudyDiagnostic("Panel", *(GateEvaluation(g) for g in (g1, g2, g3)))
    assert study.verdict == expected
    assert len(study.failure_modes) == 3-sum((g1, g2, g3))


def test_effect_loss_and_reports(tmp_path):
    assert classify_verdict(True, True, True, False) == "CONFOUNDED"
    assert classify_verdict(True, True, False, False) == "UNDER-SAMPLED"
    with pytest.raises(ValueError):
        classify_verdict("false", True, True)
    study = StudyDiagnostic("Mixed | sample", *(GateEvaluation(False, {"missing": float("nan")})
                                                for _ in range(3)))
    report = build_scorecard([study])
    row = json.loads(report.to_json())[0]
    assert row["failure_modes"] == ["effort_confounding", "attention_imbalance", "under_sampling"]
    assert row["gate2_metrics"]["missing"] is None
    assert report.to_dataframe().iloc[0].verdict == "CONFOUNDED"
    assert r"Mixed \| sample" in report.to_markdown()
    path = tmp_path/"card.csv"
    report.to_csv(path)
    assert json.loads(next(csv.DictReader(io.StringIO(path.read_text(encoding="utf-8"))))["failure_modes"]) == row["failure_modes"]


def cli(*args):
    return subprocess.run([sys.executable, "-m", "csaudit.cli", *map(str, args)], cwd=ROOT,
                          capture_output=True, text=True, check=True, encoding="utf-8",
                          env={**os.environ, "PYTHONIOENCODING": "utf-8"}).stdout


def test_demo_actual_audits():
    rows = json.loads(cli("demo", "--format", "json"))
    assert [r["verdict"] for r in rows] == ["SURVIVES", "CONFOUNDED", "UNDER-SAMPLED"]
    assert all(r["gate1_metrics"]["N"] == 180 for r in rows)


@pytest.mark.parametrize("fmt", ["json", "csv", "markdown"])
def test_unified_cli(tmp_path, fmt):
    path = tmp_path/f"report.{fmt}"
    assert cli("audit", "--csv", SAMPLE, "--config", CONFIG, "--format", fmt, "--out", path) == ""
    output = path.read_text(encoding="utf-8")
    assert "SURVIVES" in output
    if fmt == "json":
        row = json.loads(output)[0]
        assert len(row["gate2_metrics"]["table"]) == 3
    elif fmt == "csv":
        assert next(csv.DictReader(io.StringIO(output)))["verdict"] == "SURVIVES"
    else:
        assert "| study |" in output


def test_gate_subcommands(tmp_path):
    g1 = cli("gate1", "--csv", SAMPLE, "--outcome", "outcome", "--treatment", "exposure",
             "--effort-num", "effort", "--effort-den", "observers", "--entity", "site",
             "--time", "period", "--controls", "habitat")
    assert json.loads(g1)["summary"]["N"] == 180
    path = tmp_path/"residuals.json"
    cli("gate2", "--csv", SAMPLE, "--outcome", "outcome", "--base-covs", "habitat",
        "--attention-covs", "attention", "--group", "block", "--out-json", path)
    assert len(json.loads(path.read_text(encoding="utf-8"))["residuals"]) == 180
    assert json.loads(cli("gate3", "--csv", SAMPLE, "--count-col", "count",
                          "--area-col", "area"))["fraction_safe"] == 1
