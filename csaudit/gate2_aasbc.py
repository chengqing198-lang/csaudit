"""Grouped out-of-fold attention calibration and sampling-balance diagnostics."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import linalg, stats


@dataclass
class AASBCResult:
    table: pd.DataFrame
    residuals: pd.DataFrame
    folds: pd.Series


def _group_folds(groups, n_splits):
    """Assign largest groups first to the smallest fold, preserving whole groups."""
    labels, inverse = np.unique(groups, return_inverse=True)
    if not 2 <= n_splits <= len(labels):
        raise ValueError("n_splits must be between 2 and the number of distinct groups")
    sizes = np.bincount(inverse)
    load = np.zeros(n_splits, dtype=int)
    assignment = np.empty(len(labels), dtype=int)
    for group in np.argsort(sizes)[::-1]:
        fold = load.argmin()
        load[fold] += sizes[group]
        assignment[group] = fold
    return assignment[inverse]


def _ridge_predict(train, y, test, alpha):
    mean = train.mean(axis=0)
    sd = train.std(axis=0, ddof=0)
    sd = np.where(sd > 1e-9, sd, 1.)
    x = (train - mean) / sd
    # The unpenalized intercept requires centering even after standardization.
    offset = x.mean(axis=0)
    x -= offset
    center = y.mean()
    if alpha == 0:
        beta = linalg.lstsq(x, y - center)[0]
    elif x.shape[1] > len(x):
        gram = x @ x.T
        gram.flat[::len(gram)+1] += alpha
        beta = x.T @ linalg.solve(gram, y-center, assume_a="pos")
    else:
        gram = x.T @ x
        gram.flat[::len(gram)+1] += alpha
        beta = linalg.solve(gram, x.T @ (y-center), assume_a="pos")
    return ((test - mean) / sd) @ beta + (center - offset @ beta)


def _rho(values, probe):
    if probe is None:
        return np.nan
    b = np.asarray(probe, dtype=float)
    valid = np.isfinite(b)
    a, b = values[valid], b[valid]
    if len(b) < 2 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return np.nan
    return stats.spearmanr(a, b).statistic


def aasbc_calibrate(df, outcome_col, base_covariates, attention_covariates, group_col,
                    n_splits=5, alpha=5.0, attention_probe_col=None, truth_col=None):
    """Return protocol metrics, indexed OOF residuals and held-out fold assignments.

    All models share complete cases for the predictors, outcome and group.
    Missing benchmark/probe values affect only their respective correlations.
    By default the first attention covariate is the leakage probe.
    """
    if not np.isfinite(alpha) or alpha < 0:
        raise ValueError("alpha must be finite and nonnegative")
    base, attention = list(base_covariates), list(attention_covariates)
    predictors = base + attention
    if len(set(predictors)) != len(predictors) or outcome_col in predictors or group_col in predictors:
        raise ValueError("Provide distinct predictors separate from outcome and group")
    if not attention:
        raise ValueError("At least one attention covariate is required")
    d = df.replace([np.inf, -np.inf], np.nan).dropna(subset=[outcome_col, group_col, *predictors])
    y = d[outcome_col].to_numpy(dtype=float)
    folds = _group_folds(d[group_col].to_numpy(), n_splits)
    probe = d[attention_probe_col if attention_probe_col is not None else attention[0]]
    truth = None if truth_col is None else d[truth_col]
    raw_rho = _rho(y, probe)
    total = np.sum((y - y.mean()) ** 2)
    residuals, rows = {}, []
    for protocol, cols in (("B0_Raw_Unadjusted", None), ("B1_EffortResid_StdSDM", base),
                           ("B2_EffortResid_AASBC", predictors)):
        resid = y.copy()
        r2 = 0.
        if cols is not None:
            x = d[cols].to_numpy(dtype=float)
            for fold in range(n_splits):
                te = folds == fold
                tr = ~te
                pred = (_ridge_predict(x[tr], y[tr], x[te], alpha)
                        if cols else y[tr].mean())
                resid[te] = y[te] - pred
            errors = y - (y - resid)
            r2 = 1 - np.sum(errors ** 2) / total if total else float(not errors.any())
        leak = _rho(resid, probe)
        reduction = 100 * (1 - abs(leak) / abs(raw_rho)) if raw_rho else np.nan
        residuals[protocol] = resid
        rows.append(dict(protocol=protocol, N=len(y), effort_model_oof_R2=r2,
                         rho_attention_leak=leak, leakage_reduction_pct=reduction,
                         rho_truth=_rho(resid, truth)))
    return AASBCResult(pd.DataFrame(rows), pd.DataFrame(residuals, index=d.index),
                       pd.Series(folds, index=d.index, name="fold"))


def standardized_mean_differences(df, group_col, covariates, ref_val, target_val):
    """Compute target minus reference SMD and two-sided Welch p per covariate."""
    rows = []
    for col in covariates:
        a, b = (df.loc[df[group_col].eq(val), col].dropna() for val in (ref_val, target_val))
        delta = b.mean() - a.mean()
        sd = np.sqrt((a.var() + b.var()) / 2)
        smd = delta/sd if sd > 0 else (0 if delta == 0 else np.inf)
        enough = min(len(a), len(b)) >= 2
        rows.append(dict(variable=col, n_ref=len(a), n_target=len(b), mean_ref=a.mean(),
                         mean_target=b.mean(), difference=delta,
                         standardized_difference=smd if enough else np.nan,
                         welch_p=stats.ttest_ind(b, a, equal_var=False).pvalue if enough else np.nan))
    return pd.DataFrame(rows)


def _ordered(values):
    x = np.sort(np.asarray(values, dtype=float))
    if x.ndim != 1 or not np.isfinite(x).all() or (x < 0).any():
        raise ValueError("Expected a finite nonnegative vector")
    return x


def concentration_metrics(values):
    """Gini and interpolated upper-tail shares on the empirical Lorenz curve."""
    x = _ordered(values)
    total = x.sum()
    if not len(x) or total == 0:
        return dict(gini=np.nan, top01=np.nan, top05=np.nan)
    shares = np.r_[0., x.cumsum() / total]
    n = len(x)
    return dict(gini=1 - (2 * shares[1:-1].sum() + 1) / n,
                top01=1 - np.interp(.99 * n, np.arange(n + 1), shares),
                top05=1 - np.interp(.95 * n, np.arange(n + 1), shares))


def lorenz_curve(values, n_points=20):
    """Return population fractions 1/n_points through 1 and cumulative shares."""
    x = _ordered(values)
    if not isinstance(n_points, (int, np.integer)) or n_points < 1:
        raise ValueError("n_points must be a positive integer")
    fraction = np.arange(1, n_points+1)/n_points
    cumul = np.r_[0., x.cumsum()]
    share = (np.interp(fraction*len(x), np.arange(len(cumul)), cumul/cumul[-1])
             if cumul[-1] else np.full(n_points, np.nan))
    return pd.DataFrame(dict(fraction=fraction, cumulative_share=share))
