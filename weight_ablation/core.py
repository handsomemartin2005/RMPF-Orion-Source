"""Causal position-weight ablation; no model or metric claims are synthesized."""
from functools import lru_cache
import numpy as np
from scipy.optimize import linprog

VARIANTS = ('none', 'uniform', 'tail7', 'tail7_exp', 'linear')


def position_weights(kind, length=30):
    if length < 3:
        raise ValueError('Window must have at least three points')
    if kind in ('none', 'uniform'):
        return np.ones(length)
    if kind == 'linear':
        return np.arange(1, length + 1, dtype=float)
    if kind not in ('tail7', 'tail7_exp'):
        raise ValueError(kind)
    w = np.zeros(length)
    tail = min(7, length)
    w[-tail:] = 1. if kind == 'tail7' else np.exp(-np.arange(tail - 1, -1, -1, dtype=float)**2)
    return w


@lru_cache(None)
def _trend_constraints(n):
    # Source get_reg uses scale_free=True with x=arange(n)/10.
    # This is the difference of adjacent slopes: 10*second difference.
    eye = np.eye(n)
    d2 = np.diff(eye, n=2, axis=0) * 10.
    z = np.zeros((n, n-2))
    a = np.block([[eye, -eye, z], [-eye, -eye, z],
                  [d2, np.zeros((n-2, n)), -np.eye(n-2)],
                  [-d2, np.zeros((n-2, n)), -np.eye(n-2)]])
    return a


def fit_window_trend(y, alpha=.3):
    """L1 trend-filter LP matching source MAE/alpha2/norm1, on history ONLY.

    c = 1/sqrt(1 + (.01*median(abs(y)))**2), as in source get_obj_func_model.
    min_s c*sum(abs(s-y)) + alpha*sum(abs(10*D2@s)).
    """
    y = np.asarray(y, float)
    n = len(y)
    if n < 3 or not np.isfinite(y).all():
        raise ValueError('Trend input must be a finite historical window')
    c = 1. / np.sqrt(1. + (.01*np.median(np.abs(y)))**2)
    result = linprog(np.r_[np.zeros(n), np.full(n,c), np.full(n-2,alpha)],
                     A_ub=_trend_constraints(n), b_ub=np.r_[y,-y,np.zeros(2*(n-2))],
                     bounds=[(None,None)]*n + [(0,None)]*(2*n-2), method='highs')
    if not result.success:
        raise RuntimeError(result.message)
    return result.x[:n]


def soft_weights(scores, train_mask, quantile=.9):
    scores = np.asarray(scores, float)
    if not np.isfinite(scores).all() or (scores < 0).any():
        raise ValueError('Invalid anomaly scores')
    train = scores[np.asarray(train_mask, bool)]
    if not len(train):
        raise ValueError('Missing training scores')
    tau = float(np.quantile(train, quantile))
    weights = np.where(scores <= tau, 1., np.clip(tau/(scores+1e-12),0.,1.))
    return weights, tau
