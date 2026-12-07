"""Rarefaction, clustered count models and sampling-density diagnostics."""

import numpy as np
import pandas as pd
from scipy import linalg, special, stats


def _counts(values):
    x = np.asarray(values)
    if (x.ndim != 1 or x.dtype.kind not in "iuf" or not np.isfinite(x).all()
            or (x < 0).any() or (x != np.floor(x)).any()
            or (x >= 2**63).any()):
        raise ValueError("Counts must be a vector of finite nonnegative integers")
    return x.astype(np.int64, copy=False)


def _assemblage(counts, subset_mask):
    x = _counts(counts)
    mask = np.ones(len(x), dtype=bool) if subset_mask is None else np.asarray(subset_mask)
    if mask.shape != x.shape or not np.isin(mask, [0, 1]).all():
        raise ValueError("Expected one boolean subset flag per species")
    return x[x > 0], mask.astype(bool)[x > 0]


def miss_probability(n, abundance, m):
    """Probability of missing each species in m draws without replacement."""
    abundance = _counts(abundance)
    if int(n) != n or int(m) != m or not 0 <= m <= n or (abundance > n).any():
        raise ValueError("Require 0 <= m <= n and abundances <= n")
    possible = n - abundance >= m
    prob = np.zeros(len(abundance))
    a = abundance[possible]
    prob[possible] = np.exp(special.gammaln(n-a+1) - special.gammaln(n-a-m+1)
                            + special.gammaln(n-m+1) - special.gammaln(n+1))
    return prob.clip(0, 1)


def coverage_rarefaction(counts, target_coverage=0.80, subset_mask=None):
    """Expected (total, subset) richness at shared coverage, or (nan, nan).

    Species abundances describe one assemblage. Interpolate between adjacent
    sample sizes up to the bias-corrected Good–Turing endpoint.
    """
    if not 0 < target_coverage <= 1:
        raise ValueError("target_coverage must be in (0, 1]")
    counts, mask = _assemblage(counts, subset_mask)
    n = int(counts.sum())
    if n < 2:
        return np.nan, np.nan
    a, idx, freq = np.unique(counts, return_inverse=True, return_counts=True)
    subset_freq = np.bincount(idx, weights=mask, minlength=len(a))
    f1, f2 = (int(np.sum(counts == j)) for j in (1, 2))
    numerator = (n-1) * (f1 if f2 else max(f1-1, 0))
    adj = numerator / (numerator + (2*f2 if f2 else 2))
    endpoint = 1 - f1 / n * adj
    if endpoint < target_coverage:
        return np.nan, np.nan

    def coverage(m):
        if m == n:
            return endpoint
        return 1 - np.dot(freq * a, miss_probability(n-1, a-1, m)) / n

    lo, hi = 0, n
    while hi-lo > 1:
        mid = (lo+hi) // 2
        if coverage(mid) >= target_coverage:
            hi = mid
        else:
            lo = mid
    low_c, high_c = coverage(lo), coverage(hi)
    w = np.clip((target_coverage-low_c) / (high_c-low_c), 0, 1)
    seen = 1 - ((1-w)*miss_probability(n, a, lo) + w*miss_probability(n, a, hi))
    return float(freq @ seen), float(subset_freq @ seen)


def fixed_k_rarefaction(counts, ks=(50, 100), n_draws=100, seed=20261206,
                        subset_mask=None, rng=None):
    """Return mean richness and subset richness share in shared fixed-size draws."""
    counts, mask = _assemblage(counts, subset_mask)
    if not isinstance(n_draws, (int, np.integer)) or n_draws < 1:
        raise ValueError("n_draws must be a positive integer")
    rng = np.random.default_rng(seed) if rng is None else rng
    result = {}
    n = counts.sum()
    ends = counts.cumsum()
    for k in ks:
        if not isinstance(k, (int, np.integer)) or k < 1:
            raise ValueError("Draw sizes must be positive integers")
        richness = shares = np.nan
        if n >= k:
            sums = np.zeros(2)
            for _ in range(n_draws):
                species = np.unique(ends.searchsorted(rng.choice(n, k, replace=False), side="right"))
                sums += (len(species), mask[species].mean())
            richness, shares = sums / n_draws
        result[f"rare{k}"] = richness
        result[f"share{k}"] = shares
    return result


def fit_hc3_ols(df, outcome, group_col, ref_group, controls=(), fe_col=None, scale="log"):
    """Fit HC3 OLS to an already transformed response column or aligned series.

    Return contrasts for every observed nonreference group. The original-scale
    contrasts average inverse-transformed counterfactual predictions.
    """
    from statsmodels.regression.linear_model import OLS
    from statsmodels.tools.tools import add_constant

    transforms = {"log": np.exp, "log1p": np.expm1, "share": np.asarray}
    if scale not in transforms:
        raise ValueError("scale must be log, log1p or share")
    cols = [group_col, *controls] + ([] if fe_col is None else [fe_col])
    response = df[outcome] if isinstance(outcome, str) else outcome
    key = object()
    s = df[cols].copy()
    s[key] = response
    s = s.replace([np.inf, -np.inf], np.nan).dropna()
    ans = dict(N=len(s), response_scale=scale, controls=" ".join(controls))
    grades = pd.get_dummies(s[group_col], dtype=float)
    grades = grades.loc[:, grades.any()]
    for label in grades:
        ans[f"n_{label}"] = int(grades[label].sum())
    if ref_group not in grades or len(grades.columns) < 2:
        return dict(**ans, status="insufficient group support")
    grades = grades.drop(columns=ref_group)
    blocks = [grades]
    if fe_col is not None:
        blocks.append(pd.get_dummies(s[fe_col], drop_first=True, dtype=float))
    blocks.append(s[list(controls)])
    x = add_constant(pd.concat(blocks, axis=1), has_constant="add")
    # Positional coefficients support overlapping group, predictor and FE names.
    x.columns = range(x.shape[1])
    if np.linalg.matrix_rank(x) < x.shape[1] or len(s) <= x.shape[1]:
        return dict(**ans, status="rank deficient")
    fit = OLS(s[key], x).fit(cov_type="HC3")
    coefs = fit.params.iloc[1:1+grades.shape[1]].copy()
    coefs.index = grades.columns
    base = np.asarray(fit.fittedvalues - grades @ coefs)
    inverse = transforms[scale]
    mean_ref = inverse(base).mean()
    ans[f"adjusted_{ref_group}"] = mean_ref
    for i, label in enumerate(grades, start=1):
        delta = coefs[label]
        mean_group = inverse(base+delta).mean()
        marginal = 100*(mean_group/mean_ref-1) if mean_ref > 0 else np.nan
        contrast = f"{label}_vs_{ref_group}"
        ans.update({f"beta_{label}": delta, f"se_{label}": fit.bse.iloc[i],
                    f"p_{label}": fit.pvalues.iloc[i], f"adjusted_{label}": mean_group,
                    f"pct_{contrast}": marginal if scale == "share" else 100*np.expm1(delta),
                    f"pct_{contrast}_original_scale": marginal,
                    f"percentage_point_{contrast}": 100*delta if scale == "share" else np.nan})
    return dict(**ans, R2=fit.rsquared, status="ok")


def fit_profiled_nb2_cr1(y, x_matrix, predictor_names, group_codes, alpha, max_iter=60):
    """Profile group intercepts in a log-link NB2 GLM with fixed dispersion.

    Return (coefficient mapping, fit metadata). All-zero groups have zero
    limiting slope information. Stable grouping preserves order within groups.
    """
    from statsmodels.genmod.families import NegativeBinomial
    from statsmodels.genmod.generalized_linear_model import GLM

    y = _counts(y).astype(float)
    all_n = len(y)
    names = list(predictor_names)
    x = np.asarray(x_matrix, dtype=float)
    labels = np.asarray(group_codes)
    if (x.shape != (all_n, len(names)) or labels.shape != y.shape or not names
            or len(set(names)) != len(names) or not np.isfinite(x).all() or pd.isna(labels).any()):
        raise ValueError("Invalid or misaligned NB2 design, predictor names or group codes")
    if not np.isfinite(alpha) or alpha <= 0 or max_iter < 1:
        raise ValueError("Require positive dispersion and iteration limit")
    g = pd.factorize(labels)[0]
    keep = np.bincount(g, weights=y)[g] > 0
    order = np.flatnonzero(keep)[np.argsort(g[keep], kind="stable")]
    y, x = y[order], x[order]
    g = pd.factorize(g[order])[0]
    groups = len(np.unique(g))
    if groups < 2:
        raise ValueError("Need at least two positive-count groups")
    starts = np.flatnonzero(np.r_[True, np.diff(g) != 0])
    sizes = np.diff(np.r_[starts, len(g)])
    # County centering and scaling are changes of basis only; undo scaling for output.
    x -= (np.add.reduceat(x, starts, axis=0) / sizes[:, None])[g]
    scale = np.sqrt(np.mean(x*x, axis=0))
    # A sparse draw can alias a nuisance interaction. Parameterize just the
    # identifiable subspace, and report which original coefficients are estimable.
    scale[scale < 1e-12] = 1.
    x /= scale
    eig, vectors = linalg.eigh(x.T @ x)
    independent = eig > eig[-1]*1e-12
    if not independent.any():
        raise ValueError("No within-group predictor variation")
    if len(y) <= groups + independent.sum():
        raise ValueError("Insufficient residual degrees of freedom")
    rotation = None
    estimable = np.ones(len(names), dtype=bool)
    if not independent.all():
        rotation = vectors[:, independent]
        estimable = np.linalg.norm(vectors[:, ~independent], axis=1) < 1e-8
        x = x @ rotation
    x = np.asfortranarray(x)
    county = np.log(np.add.reduceat(y, starts) / sizes)
    b = np.zeros(x.shape[1])
    glm = GLM(y, x, family=NegativeBinomial(alpha=alpha))

    def kernel(eta):
        return np.sum(y*eta - (y+1/alpha)*np.logaddexp(0, np.log(alpha)+eta))

    for iteration in range(1, max_iter + 1):
        eta = glm.predict(b, offset=county[g], which="linear")
        mu = glm.family.link.inverse(eta)
        denominator = 1 + alpha*mu
        score = (y-mu) / denominator
        weight = (mu/denominator) * ((1+alpha*y)/denominator)
        wx = weight[:, None]*x
        sw = np.add.reduceat(weight, starts)
        sx = np.add.reduceat(wx, starts, axis=0)
        center = sx / sw[:, None]
        h = x.T @ wx - sx.T @ center
        sg = np.add.reduceat(score, starts)
        step = linalg.solve(h, x.T @ score - center.T @ sg, assume_a="pos")
        step_fe = sg/sw - center @ step
        direction = x @ step + step_fe[g]
        if np.max(np.abs(direction)) < 1e-7:
            break
        # NB2 log likelihood is concave. Backtracking handles large initial steps.
        length = 1.
        old = kernel(eta)
        while kernel(eta + length*direction) < old - 1e-9:
            length *= .5
            if length <= 1e-12:
                raise ValueError("NB2 line search stalled")
        b += length * step
        county += length * step_fe
    else:
        raise ValueError(f"No NB2 convergence after {max_iter} steps")
    grouped_score = np.add.reduceat(score[:, None]*x, starts, axis=0) - sg[:, None]*center
    influence = linalg.solve(h, grouped_score.T, assume_a="pos")
    n, k = x.shape
    cr1 = groups/(groups-1) * (n-1)/(n-k-groups)
    if rotation is not None:
        b = rotation @ b
        influence = rotation @ influence
    se = np.sqrt(cr1*np.sum(influence**2, axis=1)) / scale
    rows = {}
    for j, term in enumerate(names):
        if not estimable[j] or se[j] <= 0:
            rows[term] = dict(beta=np.nan, se=np.nan, t=np.nan, p=np.nan,
                              status="non-estimable coefficient or cluster variance")
            continue
        beta = b[j]/scale[j]
        rows[term] = dict(beta=beta, se=se[j], t=beta/se[j],
                          p=2*stats.t.sf(abs(beta/se[j]), groups-1), status="ok")
    return rows, dict(N=n, selected_N=all_n, zero_count_county_rows=all_n-n,
                      counties=groups, iterations=iteration)



def density_safe_operating_space(counts, area=None, min_count=100, min_density=10.0):
    """Fraction of units meeting inclusive count and (when area is supplied) density limits."""
    x = _counts(counts)
    if not np.isfinite([min_count, min_density]).all() or min_count < 0 or min_density < 0:
        raise ValueError("Thresholds must be finite and nonnegative")
    count_ok = x >= min_count
    passing = count_ok.copy()
    density_fraction = None
    if area is not None:
        area = np.asarray(area, dtype=float)
        if area.shape != x.shape or not np.isfinite(area).all() or (area <= 0).any():
            raise ValueError("Each count needs one finite positive area")
        dense = x / area >= min_density
        density_fraction = dense.mean() if len(x) else np.nan
        passing &= dense
    return dict(N=len(x), n_safe=int(passing.sum()), fraction_safe=passing.mean() if len(x) else np.nan,
                fraction_count=count_ok.mean() if len(x) else np.nan, fraction_density=density_fraction,
                min_count=min_count, min_density=min_density if area is not None else None)
