"""Effort specification diagnostics for panels with two fixed effects."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import linalg, sparse, stats


@dataclass
class Gate1Result:
    table: pd.DataFrame
    summary: dict


def _group_sum(x, group):
    return np.column_stack([np.bincount(group, weights=v) for v in x.T])


def absorb_twfe(x, entity_codes, time_codes, tol=1e-11, max_iter=5000):
    """Return projected values and time-effect rank. The direct solve needs no iterations.

    tol and max_iter are accepted for compatibility with iterative demeaning APIs.
    Codes must be dense, nonnegative integer indices starting at zero.
    """
    x = np.asarray(x, dtype=float)
    vector = x.ndim == 1
    x = x[:, None] if vector else x
    g, t = map(np.asarray, (entity_codes, time_codes))
    if x.ndim != 2 or not len(x) or not np.isfinite(x).all():
        raise ValueError("Expected a nonempty finite design")
    for codes in (g, t):
        if (codes.shape != (len(x),) or codes.dtype.kind not in "iu"
                or codes.min() != 0 or codes.max() >= len(x) or not np.bincount(codes).all()):
            raise ValueError("Expected contiguous group codes aligned to the design")
    sizes = np.bincount(g)
    incidence = sparse.csr_matrix((np.ones(len(x)), (g, t)))
    shares = incidence.multiply(1. / sizes[:, None]).tocsr()
    within = x - (_group_sum(x, g) / sizes[:, None])[g]
    gram = np.diag(np.bincount(t)) - (incidence.T @ shares).toarray()
    inv, rank = linalg.pinvh(gram, return_rank=True)
    effects = inv @ _group_sum(within, t)
    projected = within - effects[t] + (shares @ effects)[g]
    return (projected[:, 0] if vector else projected), rank


def fit_twfe_iv(df, outcome, treatment, controls, entity_col="id", time_col="year",
                iv=None, drop_singletons=True):
    """Fit complete-case TWFE OLS or just-identified IV with entity-clustered errors.

    OLS recursively removes singletons by default. IV retains them. Supply an
    excluded instrument column name for IV. Absorbed controls are reported.
    """
    cols = [outcome, treatment, *controls] + ([] if iv is None else [iv])
    s = df[[entity_col, time_col, *cols]].replace([np.inf, -np.inf], np.nan).dropna()
    while len(s):
        g, t = (pd.factorize(s[c])[0] for c in (entity_col, time_col))
        keep = (np.bincount(g)[g] > 1) & (np.bincount(t)[t] > 1)
        if iv is not None or not drop_singletons or keep.all():
            break
        s = s.loc[keep]
    if s.empty:
        raise ValueError("Empty TWFE sample")
    orig = s[cols].to_numpy(dtype=float)
    a, rank_month = absorb_twfe(orig, g, t)
    y, x = a[:, 0], a[:, 1:2 + len(controls)]
    alive = np.linalg.norm(x, axis=0) > 1e-10 * np.maximum(
        np.linalg.norm(orig[:, 1:1 + x.shape[1]], axis=0), 1)
    if not alive[0]:
        raise ValueError(f"Absorbed treatment {treatment}")
    omitted = [name for name, ok in zip([treatment, *controls], alive) if not ok]
    x = x[:, alive]
    n, k = x.shape
    clusters = len(np.bincount(g))

    def regress(response, design, fitted_x=None, iv_stage=False):
        proj = design if fitted_x is None else fitted_x
        q, r = linalg.qr(proj, mode="economic")
        if k > n or np.linalg.matrix_rank(r) != k:
            raise ValueError(f"Unidentified {outcome} on {treatment}")
        b = linalg.solve_triangular(r, q.T @ response)
        residual = response - design @ b
        scores = _group_sum(q * residual[:, None], g)
        influence = linalg.solve_triangular(r, scores.T)
        dof = n - k - rank_month - int(not iv_stage)
        if clusters < 2 or dof <= 0:
            raise ValueError("Insufficient degrees of freedom for clustered inference")
        scale = clusters / (clusters - 1) * (n - 1) / dof
        se = np.sqrt(scale * np.sum(influence[0] ** 2))
        with np.errstate(divide="ignore", invalid="ignore"):
            z = b[0] / se
            r2 = 1 - residual @ residual / (response @ response)
        return dict(beta=b[0], se=se, t=z, p=2 * stats.t.sf(abs(z), clusters - 1),
                    within_R2=r2), b

    first = {}
    fitted = None
    if iv is not None:
        z = np.column_stack((a[:, -1], x[:, 1:]))
        stage, coefficients = regress(x[:, 0], z)
        first = {f"first_stage_{key}": stage[key] for key in ("beta", "se", "t", "p")}
        first["first_stage_F"] = stage["t"] ** 2
        fitted = np.column_stack((z @ coefficients, x[:, 1:]))
    result, _ = regress(y, x, fitted, iv_stage=iv is not None)
    return dict(**result, **first, N=n, counties=clusters, year_months=t.max() + 1,
                omitted_absorbed=",".join(omitted))


def unpack_effort_ratio_stress_test(df, outcome, treatment, effort_num_col, effort_den_col,
                                    controls, entity_col, time_col, ratio_col=None, iv=None,
                                    zero_imputed_col=None, observer_strata=None):
    """Compare effort specifications on a common sample.

    ratio_col supplies an already transformed baseline term. zero_imputed_col is
    a boolean or 0/1 flag. observer_strata is a sequence of inclusive lower
    bounds for the denominator. Unsupported subset fits have a status message.
    """
    d = df.copy()
    num, den = (d[c].astype(float) for c in (effort_num_col, effort_den_col))
    if (num < 0).any() or (den < 0).any():
        raise ValueError("Effort must be nonnegative")
    # Fresh names also allow callers to use any of the conventional log names.
    prefix = "_effort_"
    while any(str(c).startswith(prefix) for c in d):
        prefix += "_"
    ratio, nlog, dlog, nsq, dsq = (prefix + s for s in ("ratio", "num", "den", "num2", "den2"))
    d[ratio] = d[ratio_col] if ratio_col is not None else np.log1p(num / den.where(den > 0))
    d[nlog], d[dlog] = np.log1p(num), np.log1p(den)
    d[nsq], d[dsq] = d[nlog] ** 2, d[dlog] ** 2
    specs = {"ratio": [ratio], "unpacked": [nlog, dlog], "quadratic": [nlog, dlog, nsq, dsq]}
    cols = [outcome, treatment, *controls, entity_col, time_col, ratio, nlog, dlog]
    d = d.replace([np.inf, -np.inf], np.nan).dropna(subset=cols)
    rows = []

    def run(sample, analysis, spec, response, terms, instrument=None, optional=False):
        try:
            fit = fit_twfe_iv(sample, response, treatment, [*controls, *terms],
                              entity_col, time_col, iv=instrument)
        except ValueError as exc:
            if not optional:
                raise
            fit = {"status": str(exc)}
        rows.append(dict(analysis=analysis, specification=spec, **fit))

    for spec, terms in specs.items():
        run(d, "main", spec, outcome, terms)
    for spec, response in (("numerator", nlog), ("denominator", dlog)):
        run(d, "direct_effort", spec, response, [])
    if iv is not None:
        for spec in ("ratio", "unpacked"):
            run(d, "iv", spec, outcome, specs[spec], iv)
    subsets = []
    if zero_imputed_col is not None:
        flag = d[zero_imputed_col]
        if not flag.dropna().isin([0, 1]).all():
            raise ValueError("Expected a boolean or 0/1 imputation flag")
        subsets.append(("observed_only", d.loc[flag.eq(0)]))
    for threshold in (() if observer_strata is None else observer_strata):
        subsets.append((f"{effort_den_col}>={threshold}", d.loc[d[effort_den_col] >= threshold]))
    for label, sample in subsets:
        for spec in ("ratio", "unpacked"):
            run(sample, label, spec, outcome, specs[spec], optional=True)
    table = pd.DataFrame(rows)
    baseline, adjusted = rows[0]["beta"], rows[1]["beta"]
    return Gate1Result(table, dict(beta_ratio=baseline, beta_unpacked=adjusted,
                                   beta_quadratic=rows[2]["beta"], beta_change=adjusted-baseline,
                                   N=rows[0]["N"]))


def lopo_effort_cv(df, outcome, treatment, baseline_controls, adjusted_controls, group_col,
                   entity_col, time_col, n_boot=10000, seed=20261206, *, diagnostic_flags=None):
    """Compare ridge predictions for unseen groups. Give each held group equal weight.

    Baseline terms and outcomes use training-only 1st/99th percentile cutoffs.
    The drift check recomputes held-out predictions after permuting outcome labels.
    An optional diagnostic_flags(frame) returns a flag or tuple of flags to
    check under the same permutation, e.g. low observer counts or imputation.
    Entity and time identifiers define eligible panel rows, not ridge predictors.
    """
    base = [treatment, *baseline_controls]
    adjusted = [treatment, *adjusted_controls]
    cols = list(dict.fromkeys([outcome, group_col, entity_col, time_col, *base, *adjusted]))
    d = df.replace([np.inf, -np.inf], np.nan).dropna(subset=cols)
    if d[group_col].nunique() < 2 or n_boot < 1:
        raise ValueError("Need at least two folds and a positive bootstrap count")
    if outcome in base + adjusted:
        raise ValueError("Outcome cannot be a predictor")
    rng = np.random.default_rng(seed)
    rows = []
    for group, held in d.groupby(group_col, sort=True, observed=True):
        tr, te = d.loc[d[group_col] != group].copy(), held.copy()
        for col in [*base, outcome]:
            bounds = np.quantile(tr[col], [.01, .99], method="averaged_inverted_cdf")
            tr[col], te[col] = tr[col].clip(*bounds), te[col].clip(*bounds)
        y = tr[outcome].to_numpy(float)
        shuffled = te.assign(**{outcome: rng.permutation(te[outcome])})
        rmse = []
        changed = (diagnostic_flags is not None and
                   not np.array_equal(diagnostic_flags(te), diagnostic_flags(shuffled)))
        for predictors in (base, adjusted):
            x = tr[predictors].to_numpy(float)
            mean, sd = x.mean(axis=0), x.std(axis=0)
            sd[sd < 1e-8] = 1
            x = (x - mean) / sd
            b = linalg.solve(x.T @ x + 10 * np.eye(len(sd)), x.T @ (y - y.mean()),
                             assume_a="pos")
            pred = y.mean() + ((te[predictors].to_numpy(float) - mean) / sd) @ b
            flipped = y.mean() + ((shuffled[predictors].to_numpy(float) - mean) / sd) @ b
            changed = changed or not np.array_equal(pred, flipped)
            rmse.append(np.sqrt(np.mean((te[outcome] - pred) ** 2)))
        rows.append(dict(group=group, N=len(te), rmse_baseline=rmse[0], rmse_adjusted=rmse[1],
                         gain=rmse[0]-rmse[1], label_flip_drift=int(changed)))
    table = pd.DataFrame(rows)
    gains = table.gain.to_numpy()
    rng = np.random.default_rng(seed)
    # Bound peak memory while preserving the seeded bootstrap draw sequence.
    batch = max(1, 1000000 // len(gains))
    means = np.concatenate([rng.choice(gains, (min(batch, n_boot-i), len(gains))).mean(axis=1)
                            for i in range(0, n_boot, batch)])
    lo, hi = np.quantile(means, [.025, .975])
    return Gate1Result(table, dict(groups=len(gains), gain=gains.mean(), ci_low=lo, ci_high=hi,
                                   wins=(gains > 1e-12).sum(), ties=(abs(gains) <= 1e-12).sum(),
                                   losses=(gains < -1e-12).sum(),
                                   label_flip_drift=table.label_flip_drift.sum()))
