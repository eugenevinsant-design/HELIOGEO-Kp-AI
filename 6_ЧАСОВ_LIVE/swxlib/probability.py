"""Shared verification and mixture utilities for discrete Kp distributions."""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from sklearn.metrics import average_precision_score, f1_score
from .point_decision import optimal_point,tolerance_mass,point_metrics

KP_VALUES = np.arange(28, dtype=float) / 3.0


def normalize_mass(mass):
    p = np.asarray(mass, dtype=float)
    if p.ndim < 1 or p.shape[-1] != 28 or not np.isfinite(p).all() or (p < -1e-10).any():
        raise ValueError('Invalid Kp probability mass')
    p = np.maximum(p, 0.0)
    total = p.sum(axis=-1, keepdims=True)
    if (total <= 0).any():
        raise ValueError('Empty Kp probability mass')
    return p / total


def summarize_mass(mass, *, thresholds=None, point_mass=None):
    p = normalize_mass(mass)
    if p.ndim != 1:
        raise ValueError('Expected one probability distribution')
    cdf = p.cumsum()
    def quantile(q):
        return float(KP_VALUES[min(27, int(np.searchsorted(cdf, q)))])
    kp=float(optimal_point(p if point_mass is None else normalize_mass(point_mass))[0])
    within=float(tolerance_mass(p)[int(round(kp*3))])
    result = {'kp': kp, 'kp_median':quantile(0.5), 'kp_mean': float(p @ KP_VALUES), 'point_rule':'maximize_probability_within_0_5_on_kp_grid','point_tolerance':0.5,'p_within_0_5_model_estimate':within,'q05': quantile(0.05), 'q95': quantile(0.95), 'p_quiet': float(p[:12].sum()), 'p_active': float(p[12:15].sum()), 'p_storm': float(p[15:].sum()), 'p_strong': float(p[21:].sum()), 'kp_distribution': p.tolist(), 'g_level': f'G{min(5, int(kp)-4)}' if kp >= 5 else None}
    if thresholds is not None:
        for level, key in [(5, 'storm'), (7, 'strong')]:
            threshold = thresholds.get(str(level))
            result[f'alert_g{level-4}'] = None if threshold is None else bool(result[f'p_{key}'] >= threshold)
    return result


def apply_temperature(mass, temperature):
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError('Invalid temperature')
    p = normalize_mass(mass)
    logits = np.log(np.maximum(p, 1e-12)) / temperature
    logits -= logits.max(axis=-1, keepdims=True)
    return normalize_mass(np.exp(logits))


def fit_temperature(mass, truth):
    p = normalize_mass(mass)
    y = np.rint(np.asarray(truth)*3).astype(int)
    if len(y) < 100:
        return 1.0
    best = (float('inf'), 1.0)
    for t in np.unique(np.r_[1.0, np.geomspace(0.5, 4.0, 41)]):
        z = apply_temperature(p, t)
        nll = float(-np.log(np.maximum(z[np.arange(len(y)), y], 1e-15)).mean())
        best = min(best, (nll, float(t)))
    return best[1]


def fit_threshold(y, p):
    y = np.asarray(y, dtype=bool)
    if y.sum() < 5 or (~y).sum() < 5:
        return None
    best = max((float(f1_score(y, p >= t, zero_division=0)), float(t)) for t in np.linspace(0.01, 0.99, 99))
    return best[1] if best[0] > 0 else None


def decision_thresholds(p, truth):
    p = normalize_mass(p)
    return {str(k): fit_threshold(np.asarray(truth) >= k, p[:, k*3:].sum(axis=-1)) for k in (5, 7)}


def event_metrics(y, p, threshold):
    y = np.asarray(y, dtype=bool)
    p = np.asarray(p, dtype=float)
    r = {'positives': int(y.sum()), 'negatives': int((~y).sum()), 'brier': float(np.mean((p-y)**2)), 'average_precision': float(average_precision_score(y,p)) if y.any() and (~y).any() else None, 'threshold': threshold}
    if threshold is None:
        return r
    a = p >= threshold
    tp, fp, fn, tn = [int(x.sum()) for x in (a&y, a&~y, ~a&y, ~a&~y)]
    recall = tp/(tp+fn) if tp+fn else None
    fpr = fp/(fp+tn) if fp+tn else None
    hss_den = (tp+fn)*(fn+tn)+(tp+fp)*(fp+tn)
    r.update(tp=tp, fp=fp, fn=fn, tn=tn, precision=tp/(tp+fp) if tp+fp else None, recall=recall, false_alarm_ratio=fp/(tp+fp) if tp+fp else None, f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None, tss=recall-fpr if recall is not None and fpr is not None else None, hss=2*(tp*tn-fp*fn)/hss_den if hss_den else None)
    return r


def distribution_metrics(mass, truth, thresholds, *, point_mass=None):
    p = normalize_mass(mass)
    truth = np.asarray(truth, dtype=float)
    if p.ndim != 2 or truth.shape != (len(p),) or not np.isfinite(truth).all() or (truth<0).any() or (truth>9).any():
        raise ValueError('Invalid verification targets')
    cls = np.rint(truth*3).astype(int)
    cdf = p.cumsum(axis=-1)[:, :-1]
    actual = cls[:,None]<=np.arange(27)
    return {'samples':len(p), **point_metrics(p,truth,point_mass=point_mass),'kp_crps':float(np.sum((cdf-actual)**2,axis=-1).mean()/3.0), 'kp_nll':float(-np.log(np.maximum(p[np.arange(len(p)),cls],1e-15)).mean()), 'g1':event_metrics(truth>=5,p[:,15:].sum(axis=-1),thresholds.get('5')), 'g3':event_metrics(truth>=7,p[:,21:].sum(axis=-1),thresholds.get('7'))}


def fit_mixture_weights(candidates, truth):
    """Convex linear pool fitted on held-out distributions, not training rows."""
    p = normalize_mass(candidates)
    truth = np.asarray(truth, dtype=float)
    if p.ndim != 3 or len(p) != len(truth) or not len(p) or not np.isfinite(truth).all():
        raise ValueError('Expected matched validation rows [time,model,28]')
    cls = np.rint(truth*3).astype(int)
    cdf_res = p.cumsum(axis=-1)[...,:-1] - (cls[:,None,None]<=np.arange(27))
    g1_res = p[...,15:].sum(-1) - (truth[:,None]>=5)
    g3_res = p[...,21:].sum(-1) - (truth[:,None]>=7)
    n, m, _ = p.shape
    q = np.einsum('nmk,njk->mj',cdf_res,cdf_res)/(n*27) + 0.5*(g1_res.T@g1_res)/n + (g3_res.T@g3_res)/n
    if m == 1:
        return np.ones(1)
    result = minimize(lambda w:float(w@q@w), np.full(m,1/m), jac=lambda w:2*q@w, bounds=[(0.,1.)]*m, constraints=[{'type':'eq','fun':lambda w:w.sum()-1.,'jac':lambda w:np.ones_like(w)}], method='SLSQP', options={'ftol':1e-12,'maxiter':200})
    if not result.success:
        raise RuntimeError(f'Mixture optimization failed: {result.message}')
    w = np.maximum(result.x,0.)
    return w/w.sum()


def mix_available(distributions, weights):
    """Renormalize validated weights over available models; never insert zeros."""
    used = {name:float(w) for name,w in weights.items() if name in distributions and distributions[name] is not None and w>0}
    if not used:
        raise ValueError('No positively weighted model available')
    total = sum(used.values())
    used = {name:w/total for name,w in used.items()}
    return normalize_mass(sum(w*normalize_mass(distributions[name]) for name,w in used.items())), used
