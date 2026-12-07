import numpy as np
import pandas as pd
import pytest
from scipy import stats

from csaudit import aasbc_calibrate, concentration_metrics, lorenz_curve, standardized_mean_differences


def test_grouped_ridge_matches_independent_fold_solutions():
    rng = np.random.default_rng(44)
    groups = np.repeat(np.arange(6), [17, 15, 12, 6, 5, 4])
    x = rng.normal(size=(len(groups), 2)) + groups[:, None]
    y = x @ [2, 4] + rng.normal(size=len(x))
    d = pd.DataFrame(dict(b=x[:, 0], a=x[:, 1], g=groups, y=y, truth=y-x[:, 1]*4))
    result = aasbc_calibrate(d, "y", ["b"], ["a"], "g", n_splits=3, truth_col="truth")
    assert result.folds.groupby(d.g).nunique().eq(1).all()
    expected_folds = np.array([0, 1, 2, 2, 1, 0])[groups]
    np.testing.assert_array_equal(result.folds, expected_folds)
    np.testing.assert_array_equal(result.residuals.iloc[:, 0], y)
    for fold in range(3):
        te = expected_folds == fold
        train = x[~te]
        mean, sd = train.mean(axis=0), train.std(axis=0, ddof=0)
        design = np.column_stack((np.ones(len(train)), (train-mean)/sd))
        beta = np.linalg.solve(design.T @ design + np.diag([0, 5, 5]), design.T @ y[~te])
        expected = beta[0] + (x[te]-mean)/sd @ beta[1:]
        np.testing.assert_allclose(y[te]-result.residuals.iloc[te, 2], expected)
        changed = d.copy()
        changed.loc[te, "y"] += 1000.
        shuffled = aasbc_calibrate(changed, "y", ["b"], ["a"], "g", n_splits=3)
        np.testing.assert_allclose(changed.y[te]-shuffled.residuals.iloc[te, 2], expected)
    rho_b0, rho_b1, rho_b2 = result.table.rho_attention_leak.abs()
    assert rho_b2 < rho_b1 < rho_b0 and result.table.iloc[-1].leakage_reduction_pct > 35
    low_reg = aasbc_calibrate(d, "y", ["b"], ["a"], "g", n_splits=3, alpha=0.1)
    assert low_reg.table.iloc[-1].leakage_reduction_pct > 75
    assert result.table.iloc[-1].rho_truth == stats.spearmanr(result.residuals.iloc[:, 2], d.truth).statistic


def test_metrics_missing_probe_and_invalid_groups():
    d = pd.DataFrame(dict(y=[0, 2, 1, 3, 4, 2], a=[0, 0, 0, 1, 1, 1], g=[1, 2, 3]*2,
                          probe=[np.nan, 1, 2, 3, 4, 1]))
    r = aasbc_calibrate(d, "y", [], ["a"], "g", n_splits=2, attention_probe_col="probe")
    assert list(r.table.N) == [6]*3
    with pytest.raises(ValueError, match="n_splits"):
        aasbc_calibrate(d, "y", [], ["a"], "g", n_splits=4)


def test_smd_and_welch():
    a, b = np.array([1., 3, 4, 5]), np.array([7., 6, 4])
    d = pd.DataFrame(dict(g=[0]*4+[1]*3, x=np.r_[a, b]))
    row = standardized_mean_differences(d, "g", ["x"], 0, 1).iloc[0]
    assert row.standardized_difference == (b.mean()-a.mean())/np.sqrt((a.var(ddof=1)+b.var(ddof=1))/2)
    assert row.welch_p == stats.ttest_ind(b, a, equal_var=False).pvalue


def test_lorenz_tail_interpolation():
    v = [0, 0, 0, 8]
    metrics = concentration_metrics(v)
    assert metrics["gini"] == .75
    assert metrics["top01"] == pytest.approx(.04)
    assert metrics["top05"] == pytest.approx(.20)
    np.testing.assert_array_equal(lorenz_curve(v, 4).cumulative_share, [0, 0, 0, 1])
    assert np.isnan(concentration_metrics([0])["gini"])
    with pytest.raises(ValueError):
        concentration_metrics([-1])
