from math import comb

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from statsmodels.api import GLM, OLS, add_constant, families

from csaudit import (
    coverage_rarefaction, density_safe_operating_space, fit_hc3_ols, fit_profiled_nb2_cr1,
    fixed_k_rarefaction, miss_probability,
)


def test_coverage_against_combinatorial_interpolation():
    counts = np.array([1, 2, 5])
    n = counts.sum()

    def miss(pop, a, m):
        return comb(pop-a, m) / comb(pop, m)

    for m in range(n+1):
        np.testing.assert_allclose(miss_probability(n, counts, m), [miss(n, a, m) for a in counts])
    target = .80
    coverage = [1-sum(a*miss(n-1, a-1, m) for a in counts)/n for m in range(n)]
    hi = next(i for i, c in enumerate(coverage) if c >= target)
    w = (target-coverage[hi-1])/(coverage[hi]-coverage[hi-1])
    seen = np.array([1-(1-w)*miss(n, a, hi-1)-w*miss(n, a, hi) for a in counts])
    richness = coverage_rarefaction([0, *counts], subset_mask=[0, 1, 0, 1])
    np.testing.assert_allclose(richness, (seen.sum(), seen[[0, 2]].sum()))
    assert all(np.isnan(coverage_rarefaction([1]*30)))
    assert all(np.isnan(coverage_rarefaction([])))
    with pytest.raises(ValueError):
        coverage_rarefaction([.5, 2])


def test_shared_fixed_k_draws_and_seed():
    counts = [0, 3, 2, 4]
    mask = np.array([False, True, False, False])
    actual = fixed_k_rarefaction(counts, ks=(3, 9, 12), seed=17, n_draws=24, subset_mask=mask)
    rng = np.random.default_rng(17)
    individuals = np.repeat(np.arange(4), counts)
    draws = [np.unique(rng.choice(individuals, 3, replace=False)) for _ in range(24)]
    assert actual["rare3"] == np.mean([len(s) for s in draws])
    assert actual["share3"] == pytest.approx(np.mean([mask[s].mean() for s in draws]))
    assert actual["rare9"] == 3 and np.isnan(actual["rare12"])
    assert actual["share9"] == pytest.approx(1/3)


def test_profiled_nb2_matches_explicit_intercept_glm():
    rng = np.random.default_rng(166)
    groups = np.tile(np.arange(12), 36)
    x = rng.normal(size=(len(groups), 2))
    mu = np.exp(.1*groups + x @ [.4, -.2])
    y = rng.negative_binomial(2, 2/(2+mu))
    y[groups == 3] = 0
    rows, info = fit_profiled_nb2_cr1(y, x, ["a", "b"], groups, .5)
    keep = groups != 3
    g = groups[keep]
    full = np.column_stack((x[keep], pd.get_dummies(g, dtype=float)))
    fit = GLM(y[keep], full, family=families.NegativeBinomial(alpha=.5)).fit(tol=1e-12)
    score = fit.model.score_obs(fit.params)
    bread = np.linalg.inv(-fit.model.hessian(fit.params, observed=True))
    scores = np.array([score[g == label].sum(axis=0) for label in np.unique(g)])
    n, k = full.shape
    cov = (bread @ scores.T @ scores @ bread) * 11/10 * (n-1)/(n-k)
    assert info["zero_count_county_rows"] == 36 and info["counties"] == 11
    assert 1 <= info["iterations"] < 60
    for j, name in enumerate(["a", "b"]):
        assert rows[name]["beta"] == pytest.approx(fit.params[j], abs=2e-7)
        assert rows[name]["se"] == pytest.approx(np.sqrt(cov[j, j]), abs=2e-7)
        assert rows[name]["p"] == 2*stats.t.sf(abs(rows[name]["t"]), 10)
    dup, _ = fit_profiled_nb2_cr1(y, x[:, [0, 0, 1]], ["a", "alias", "b"], groups, .5)
    assert np.isnan(dup["a"]["beta"]) and np.isfinite(dup["b"]["beta"])
    with pytest.raises(ValueError, match="convergence"):
        fit_profiled_nb2_cr1(y, x, ["a", "b"], groups, .5, max_iter=1)


def test_hc3_with_fixed_effects_and_marginal_contrast():
    rng = np.random.default_rng(432)
    d = pd.DataFrame(dict(g=np.tile(["A", "D"], 30), place=np.repeat(["a", "b", "c"], 20),
                          z=rng.normal(size=60)))
    d["y"] = 1 + .3*d.g.eq("D") + .2*d.z + rng.normal(0, .3, len(d))
    result = fit_hc3_ols(d, "y", "g", "A", ["z"], "place", scale="log1p")
    design = add_constant(pd.concat([d.g.eq("D").rename("D"), pd.get_dummies(d.place, drop_first=True),
                                     d.z], axis=1).astype(float))
    fit = OLS(d.y, design).fit(cov_type="HC3")
    assert result["status"] == "ok"
    assert result["se_D"] == pytest.approx(fit.bse["D"])
    assert result["pct_D_vs_A"] == pytest.approx(100*np.expm1(fit.params["D"]))
    base = fit.fittedvalues - d.g.eq("D")*fit.params["D"]
    marginal = 100*(np.expm1(base + fit.params["D"]).mean()/np.expm1(base).mean()-1)
    assert result["pct_D_vs_A_original_scale"] == pytest.approx(marginal)


def test_density_counts_and_area_thresholds():
    result = density_safe_operating_space([100, 99, 150, 0], [10, 1, 30, 1])
    assert result["fraction_safe"] == .25 and result["fraction_count"] == .5
    assert result["fraction_density"] == .5
    assert density_safe_operating_space([100, 0])["fraction_safe"] == .5
    with pytest.raises(ValueError, match="positive area"):
        density_safe_operating_space([100], [0])
