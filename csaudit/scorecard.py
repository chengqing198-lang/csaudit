"""Three-gate decisions and portable scorecard exports."""

from dataclasses import dataclass, field
import json

import numpy as np
import pandas as pd


def _boolean(value):
    if not isinstance(value, (bool, np.bool_)):
        raise ValueError("Gate decisions must be boolean")
    return bool(value)


def classify_verdict(gate1_pass, gate2_pass, gate3_pass, effect_survives=None):
    """Confounding takes precedence when confounding and sparsity coexist."""
    g1, g2, g3 = map(_boolean, (gate1_pass, gate2_pass, gate3_pass))
    effect = True if effect_survives is None else _boolean(effect_survives)
    if not (g1 and g2):
        return "CONFOUNDED"
    if not g3:
        return "UNDER-SAMPLED"
    return "SURVIVES" if effect else "CONFOUNDED"


@dataclass
class GateEvaluation:
    passed: bool
    metrics: dict = field(default_factory=dict)

    def __post_init__(self):
        _boolean(self.passed)


@dataclass
class StudyDiagnostic:
    study: str
    gate1: GateEvaluation
    gate2: GateEvaluation
    gate3: GateEvaluation
    effect_survives: bool | None = None

    @property
    def verdict(self):
        return classify_verdict(self.gate1.passed, self.gate2.passed, self.gate3.passed,
                                self.effect_survives)

    @property
    def failure_modes(self):
        modes = [name for gate, name in ((self.gate1, "effort_confounding"),
                                         (self.gate2, "attention_imbalance"),
                                         (self.gate3, "under_sampling")) if not gate.passed]
        if self.effect_survives is not None and not self.effect_survives:
            modes.append("effect_loss")
        return modes


def _plain(value):
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _json(value):
    return json.dumps(_plain(value), ensure_ascii=False, allow_nan=False, indent=2)


def _markdown_table(rows):
    headers = list(dict.fromkeys(key for row in rows for key in row))

    def cell(v):
        if v is None:
            return "—"
        if isinstance(v, float):
            return f"{v:.5g}"
        if isinstance(v, (list, tuple)):
            v = ", ".join(map(str, v))
        return str(v).replace("|", r"\|").replace("\n", " ")

    lines = [headers, ["---"] * len(headers)]
    lines.extend([cell(row.get(key)) for key in headers] for row in rows)
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)


@dataclass
class ScorecardReport:
    evaluations: tuple[StudyDiagnostic, ...]

    def _records(self):
        return [_plain(dict(study=s.study, verdict=s.verdict, failure_modes=s.failure_modes,
                            effect_survives=s.effect_survives,
                            **{f"gate{i}_pass": g.passed for i, g in enumerate(
                                (s.gate1, s.gate2, s.gate3), 1)},
                            **{f"gate{i}_metrics": g.metrics for i, g in enumerate(
                                (s.gate1, s.gate2, s.gate3), 1)})) for s in self.evaluations]

    def to_dataframe(self):
        return pd.DataFrame(self._records())

    def to_json(self):
        return _json(self._records())

    def to_csv(self, path=None):
        """Write UTF-8 CSV, or return CSV text when path is omitted."""
        rows = self._records()
        for row in rows:
            for key in ("failure_modes", "gate1_metrics", "gate2_metrics", "gate3_metrics"):
                row[key] = json.dumps(row[key], ensure_ascii=False, allow_nan=False)
        return pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8", lineterminator="\n")

    def to_markdown(self):
        records = self._records()
        summary = [{k: v for k, v in r.items() if not k.endswith("_metrics")} for r in records]
        parts = [_markdown_table(summary)]
        for row in records:
            for i in (1, 2, 3):
                metrics = row[f"gate{i}_metrics"]
                if metrics:
                    parts.append(f"### {row['study']} · Gate {i}")
                    parts.append(_markdown_table([{k: v for k, v in metrics.items() if k != "table"}])
                                 if any(k != "table" for k in metrics) else "")
                    if metrics.get("table"):
                        parts.append(_markdown_table(metrics["table"]))
        return "\n\n".join(p for p in parts if p)


def build_scorecard(evaluations):
    """Build a report from one or more StudyDiagnostic instances."""
    studies = tuple(evaluations)
    if not studies or not all(isinstance(s, StudyDiagnostic) for s in studies):
        raise ValueError("Expected at least one StudyDiagnostic")
    return ScorecardReport(studies)
