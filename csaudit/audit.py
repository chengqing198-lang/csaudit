"""Apply a declared decision policy to a three-gate panel audit."""

import numpy as np

from .gate1_effort import unpack_effort_ratio_stress_test
from .gate2_aasbc import aasbc_calibrate
from .gate3_sparsity import density_safe_operating_space
from .scorecard import GateEvaluation, StudyDiagnostic, build_scorecard


def audit_panel(df, config):
    """Run all gates using API keyword dictionaries and explicit decision limits."""
    g1 = unpack_effort_ratio_stress_test(df, **config["gate1"])
    g2 = aasbc_calibrate(df, **config["gate2"])
    density = config["gate3"].copy()
    counts = df[density.pop("count_col")]
    area_col = density.pop("area_col", None)
    g3 = density_safe_operating_space(counts, None if area_col is None else df[area_col], **density)

    limits = config["thresholds"]
    shift = limits["max_relative_beta_change"]
    leak = limits["max_abs_attention_rho"]
    fraction = limits["min_fraction_safe"]
    if not np.isfinite(shift) or shift < 0 or not 0 <= leak <= 1 or not 0 <= fraction <= 1:
        raise ValueError("Invalid audit thresholds")
    baseline = g1.summary["beta_ratio"]
    difference = max(abs(g1.summary[key]-baseline) for key in ("beta_unpacked", "beta_quadratic"))
    relative = difference / abs(baseline) if baseline else (np.inf if difference else 0.)
    rho = g2.table.iloc[-1]["rho_attention_leak"]
    if not np.isfinite(rho) or not np.isfinite(g3["fraction_safe"]):
        raise ValueError("Verdict requires a defined attention correlation and sampling fraction")

    study = StudyDiagnostic(
        config["study"],
        GateEvaluation(relative <= shift, dict(**g1.summary, relative_change=relative,
                                              max_relative_beta_change=shift,
                                              table=g1.table.to_dict("records"))),
        GateEvaluation(abs(rho) <= leak, dict(max_abs_attention_rho=leak,
                                             table=g2.table.to_dict("records"))),
        GateEvaluation(g3["fraction_safe"] >= fraction, dict(**g3, min_fraction_safe=fraction)),
        config.get("effect_survives"),
    )
    return build_scorecard([study])
