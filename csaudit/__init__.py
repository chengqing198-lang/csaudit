"""Diagnostics for effort, attention bias and sampling completeness."""

from .audit import audit_panel
from .gate1_effort import Gate1Result, absorb_twfe, fit_twfe_iv, lopo_effort_cv, unpack_effort_ratio_stress_test
from .gate2_aasbc import AASBCResult, aasbc_calibrate, concentration_metrics, lorenz_curve, standardized_mean_differences
from .gate3_sparsity import (
    coverage_rarefaction, density_safe_operating_space, fit_hc3_ols, fit_profiled_nb2_cr1,
    fixed_k_rarefaction, miss_probability,
)
from .scorecard import GateEvaluation, ScorecardReport, StudyDiagnostic, build_scorecard, classify_verdict

__version__ = "1.0.0"
__all__ = [
    "__version__", "AASBCResult", "Gate1Result", "GateEvaluation", "ScorecardReport", "StudyDiagnostic",
    "aasbc_calibrate", "absorb_twfe", "audit_panel", "build_scorecard", "classify_verdict",
    "concentration_metrics", "coverage_rarefaction", "density_safe_operating_space", "fit_hc3_ols",
    "fit_profiled_nb2_cr1", "fit_twfe_iv", "fixed_k_rarefaction", "lopo_effort_cv",
    "lorenz_curve", "miss_probability", "standardized_mean_differences", "unpack_effort_ratio_stress_test",
]
