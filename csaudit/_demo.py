"""Small reproducible panels for the command-line demonstration."""

import numpy as np
import pandas as pd

from .audit import audit_panel
from .scorecard import build_scorecard


def sample_panel():
    rng = np.random.default_rng(1701)
    n = 180
    site = np.repeat(np.arange(18), 10)
    time = np.tile(np.arange(10), 18)
    attention = rng.normal(size=n)
    observers = rng.integers(2, 32, n)
    effort = observers * rng.integers(1, 15, n)
    exposure = np.log1p(observers) + rng.normal(0, .35, n)
    habitat = rng.normal(size=n)
    outcome = 2*exposure + .3*habitat + .2*attention + rng.normal(0, .18, n)
    panel = pd.DataFrame(dict(site=site, period=time, block=site//3,
                             exposure=exposure.round(4), outcome=outcome.round(4),
                             effort=effort, observers=observers, habitat=habitat.round(4),
                             attention=attention.round(4), count=rng.integers(105, 175, n),
                             area=rng.integers(3, 10, n)))
    counts = np.array([rng.multinomial(total, [.55, .28, .14, .03]) for total in panel["count"]])
    panel[["taxon_a", "taxon_b", "taxon_c", "taxon_d"]] = counts
    return panel


def sample_config():
    return dict(study="Synthetic panel",
                gate1=dict(outcome="outcome", treatment="exposure", effort_num_col="effort",
                           effort_den_col="observers", controls=["habitat"],
                           entity_col="site", time_col="period"),
                gate2=dict(outcome_col="outcome", base_covariates=["habitat"],
                           attention_covariates=["attention"], group_col="block"),
                gate3=dict(count_col="count", area_col="area"),
                thresholds=dict(max_relative_beta_change=.30, max_abs_attention_rho=.20,
                                min_fraction_safe=.80))


def demo_report():
    d = sample_panel()
    scenarios = {"Stable association": d,
                 "Effort-driven association": d.assign(outcome=np.log1p(d.observers) + .01*d.outcome),
                 "Sparse sampling": d.assign(count=d["count"] // 10)}
    studies = []
    for name, panel in scenarios.items():
        config = sample_config()
        config["study"] = name
        studies.extend(audit_panel(panel, config).evaluations)
    return build_scorecard(studies)
