"""Optimal Kp point decisions for the primary +/-0.5 verification metric."""
from __future__ import annotations
import numpy as np
from scipy.stats import binomtest

KP_GRID=np.arange(28,dtype=float)/3.0
TOLERANCE=0.5


def tolerance_mass(mass,tolerance=TOLERANCE):
    p=np.asarray(mass,dtype=float)
    if p.ndim<1 or p.shape[-1]!=28 or not np.isfinite(p).all() or (p<-1e-10).any() or not np.isfinite(tolerance) or tolerance<0:
        raise ValueError('Invalid distribution or tolerance')
    p=np.maximum(p,0.)
    total=p.sum(axis=-1,keepdims=True)
    if (total<=0).any():
        raise ValueError('Empty distribution')
    p=p/total
    utility=(np.abs(KP_GRID[:,None]-KP_GRID[None,:])<=tolerance+1e-10).astype(float)
    return p@utility


def _argmax_near_median(utility,mass):
    best=utility.max(axis=-1,keepdims=True)
    candidates=np.isclose(utility,best,rtol=0.,atol=1e-12)
    p=mass/mass.sum(axis=-1,keepdims=True)
    median=np.minimum(27,(p.cumsum(axis=-1)<0.5).sum(axis=-1))
    distance=np.abs(np.arange(28)-median[...,None])
    return np.argmin(np.where(candidates,distance,np.inf),axis=-1)


def optimal_point(mass,tolerance=TOLERANCE):
    p=np.asarray(mass,dtype=float)
    utility=tolerance_mass(p,tolerance)
    idx=_argmax_near_median(utility,np.maximum(p,0.))
    return KP_GRID[idx],np.take_along_axis(utility,idx[...,None],axis=-1)[...,0]


def point_metrics(mass,truth,point_mass=None):
    p=np.asarray(mass,dtype=float)
    y=np.asarray(truth,dtype=float)
    points,_=optimal_point(p if point_mass is None else point_mass)
    if points.shape!=y.shape or not np.isfinite(y).all():
        raise ValueError('Point and verification truth shapes differ')
    err=np.abs(points-y)
    median=KP_GRID[np.minimum(27,((p/p.sum(axis=-1,keepdims=True)).cumsum(axis=-1)<0.5).sum(axis=-1))]
    return {'kp_mae':float(err.mean()),'kp_accuracy_0_5':float((err<=0.5+1e-6).mean()),'kp_accuracy_1_5':float((err<=1.5+1e-6).mean()),'kp_median_mae':float(np.abs(median-y).mean()),'kp_median_accuracy_0_5':float((np.abs(median-y)<=0.5+1e-6).mean()),'point_rule':'maximize_probability_within_0_5_on_kp_grid'}


def fit_point_weights(candidates,truth,reference_weights):
    """Deterministic bounded simplex search on validation accuracy only.

    Probability-pool weights remain separate. Starts include the proper-score
    pool and each individual model; ties favor lower MAE and the reference.
    """
    p=np.asarray(candidates,dtype=float)
    y=np.asarray(truth,dtype=float)
    ref=np.asarray(reference_weights,dtype=float)
    if p.ndim!=3 or y.shape!=(len(p),) or not len(p) or not np.isfinite(y).all() or ref.shape!=(p.shape[1],) or (ref<0).any() or not np.isfinite(ref).all() or ref.sum()<=0:
        raise ValueError('Invalid validation mixture data')
    util=tolerance_mass(p)
    p=p/p.sum(axis=-1,keepdims=True)
    ref=ref/ref.sum()
    m=len(ref)
    def evaluate(w):
        mixed=np.einsum('nmk,m->nk',p,w)
        u=np.einsum('nmk,m->nk',util,w)
        idx=_argmax_near_median(u,mixed)
        error=np.abs(KP_GRID[idx]-y)
        return (int((error<=0.5+1e-6).sum()),-float(error.mean()),-float(np.square(w-ref).sum()))
    choices=[ref,np.full(m,1.0/m)]+list(np.eye(m))
    best=max(choices,key=evaluate).copy(); rank=evaluate(best)
    for step in (0.20,0.10,0.05):
        for _ in range(4):
            selected=best; selected_rank=rank
            for i in range(m):
                for j in range(m):
                    if i==j or best[i]<1e-10:
                        continue
                    w=best.copy(); move=min(step,w[i]); w[i]-=move; w[j]+=move
                    score=evaluate(w)
                    if score>selected_rank:
                        selected,selected_rank=w,score
            if selected_rank<=rank:
                break
            best,rank=selected,selected_rank
    return best/best.sum()


def select_point_weights(candidates,truth,reference_weights,times,alpha=0.05):
    """Validation-only temporal guard for separately optimized +/-0.5 weights.

    Fits candidate point weights on all validation rows, then checks them with
    leave-one-month-out validation: the candidate is accepted only when its
    out-of-fold +/-0.5 accuracy significantly beats the proper-score reference
    pool (one-sided paired binomial/McNemar test, p < alpha). Otherwise the
    reference weights are retained, because raw validation accuracy of a
    discontinuous decision rule overfits easily.
    """
    p=np.asarray(candidates,dtype=float)
    y=np.asarray(truth,dtype=float)
    ref=np.asarray(reference_weights,dtype=float)
    if p.ndim!=3 or y.shape!=(len(p),) or ref.shape!=(p.shape[1],) or not len(p) or not np.isfinite(y).all() or (ref<0).any() or not np.isfinite(ref).all() or ref.sum()<=0:
        raise ValueError('Invalid point-weight selection data')
    months=np.asarray(times).astype('datetime64[M]')
    if len(months)!=len(p):
        raise ValueError('Times do not match validation rows')
    ref=ref/ref.sum()
    candidate=fit_point_weights(p,y,ref)
    unique=np.unique(months)
    if len(unique)<2:
        return ref.copy(),{'accepted':False,'reason':'insufficient_temporal_folds','candidate':candidate.tolist(),'reference':ref.tolist(),'folds':int(len(unique))}
    hit_candidate=np.zeros(len(y),dtype=bool)
    hit_reference=np.zeros(len(y),dtype=bool)
    for month in unique:
        test=months==month
        train=~test
        w=fit_point_weights(p[train],y[train],ref)
        for hit,weights in ((hit_candidate,w),(hit_reference,ref)):
            mass=np.einsum('nmk,m->nk',p[test],weights)
            points,_=optimal_point(mass)
            hit[test]=np.abs(points-y[test])<=TOLERANCE+1e-6
    b=int((hit_candidate&~hit_reference).sum())
    c=int((~hit_candidate&hit_reference).sum())
    pvalue=1.0 if b+c==0 else float(binomtest(b,b+c,0.5,alternative='greater').pvalue)
    accepted=bool(b>c and pvalue<alpha)
    info={'accepted':accepted,'candidate':candidate.tolist(),'reference':ref.tolist(),'folds':int(len(unique)),'cv_accuracy_candidate':float(hit_candidate.mean()),'cv_accuracy_reference':float(hit_reference.mean()),'cv_gain_points':b-c,'discordant_candidate_only':b,'discordant_reference_only':c,'p_value_greater':pvalue,'alpha':float(alpha),'rule':'leave-one-month-out validation; accept candidate only if paired one-sided binomial p < alpha'}
    return (candidate if accepted else ref.copy()),info
