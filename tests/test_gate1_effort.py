from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from csaudit import absorb_twfe, fit_twfe_iv, lopo_effort_cv, unpack_effort_ratio_stress_test


def test_clustered_small_sample_correction():
    path = Path(__file__).resolve().parents[1]/"examples"/"sample_panel.csv"
    d = pd.read_csv(path)
    fit = fit_twfe_iv(d, "outcome", "exposure", ["habitat"], "site", "period")
    assert (fit["N"], fit["counties"], fit["year_months"]) == (180, 18, 10)
    np.testing.assert_allclose(
        [fit["beta"], fit["se"], fit["p"], fit["within_R2"]],
        [1.9706877658557374, .03748943082425151, 2.9217689336659446e-20, .9628793125899113],
        rtol=1e-10, atol=0,
    )


def panel():
    rng = np.random.default_rng(214)
    n = 480
    g, t = np.repeat(np.arange(40), 12), np.tile(np.arange(12), 40)
    z, noise = rng.normal(size=(2, n))
    obs = rng.integers(2, 30, size=n)
    ln = np.log1p(obs)
    x = ln + z + noise * .10
    return pd.DataFrame(dict(id=g, year=t, province=g//5, z=z, x=x, obs=obs,
                             effort=obs*rng.integers(2, 14, n), flag=t % 5 == 0,
                             clean=1.5*x + g - t + noise*.02,
                             biased=2*ln + g - t + noise*.02))


def test_projection_unbalanced_and_disconnected():
    g = np.array([0, 0, 1, 1, 1, 2, 2, 3, 3])
    t = np.array([0, 1, 0, 1, 2, 3, 4, 3, 4])
    x = np.arange(18.).reshape(9, 2)**2
    residual, rank = absorb_twfe(x, g, t)
    design = np.column_stack((np.eye(4)[g], np.eye(5)[t]))
    expected = x - design @ np.linalg.lstsq(design, x, rcond=None)[0]
    np.testing.assert_allclose(residual, expected, atol=1e-11)
    assert rank == 3
    np.testing.assert_allclose(design.T @ residual, 0, atol=1e-11)


def test_iv_ols_singletons_and_absorbed_controls():
    d = panel()
    d.loc[len(d)] = d.iloc[-1]
    d.loc[d.index[-1], "id"] = 99
    d["static"] = d.id
    ols = fit_twfe_iv(d, "clean", "x", ["static"])
    iv = fit_twfe_iv(d, "clean", "x", ["static"], iv="z")
    assert ols["N"] == len(d)-1 and iv["N"] == len(d)
    assert ols["omitted_absorbed"] == "static"
    assert 1.49 < iv["beta"] < 1.51
    assert iv["first_stage_F"] == iv["first_stage_t"]**2
    with pytest.raises(ValueError, match="Absorbed treatment"):
        fit_twfe_iv(d, "clean", "static", [])


@pytest.mark.parametrize("outcome", ["clean", "biased"])
def test_effort_unpacking(outcome):
    d = panel()
    before = d.copy()
    r = unpack_effort_ratio_stress_test(d, outcome, "x", "effort", "obs", [], "id", "year",
                                        iv="z", zero_imputed_col="flag", observer_strata=[10, 999])
    pd.testing.assert_frame_equal(d, before)
    expected = 1.5 if outcome == "clean" else 0.
    assert abs(r.summary["beta_unpacked"] - expected) < .01
    if outcome == "biased":
        assert r.summary["beta_ratio"] > .25
    assert len(r.table.query("analysis == 'iv'")) == 2
    assert r.table.query("analysis == 'observed_only'").N.max() < len(d)
    assert r.table.query("analysis == 'obs>=999'").status.notna().all()
    assert r.table.query("analysis == 'direct_effort'").shape[0] == 2


def test_lopo_holdout_and_bootstrap():
    d = panel()
    d["ln"] = np.log1p(d.obs)
    d["response"] = 4*d.ln + np.random.default_rng(5).normal(0, .15, len(d))
    r = lopo_effort_cv(d, "response", "x", [], ["ln"], "province", "id", "year", n_boot=199)
    assert r.summary["label_flip_drift"] == 0
    assert r.summary["ci_low"] > 0
    assert r.table.N.sum() == len(d)
    gains = r.table.gain.to_numpy()
    draws = np.random.default_rng(20261206).choice(gains, (199, len(gains))).mean(axis=1)
    np.testing.assert_array_equal([r.summary["ci_low"], r.summary["ci_high"]], np.quantile(draws, [.025, .975]))
