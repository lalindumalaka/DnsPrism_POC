import numpy as np
from scipy.stats import spearmanr

def deletion_gain(prob_fn, x, attr, baseline, rng=None, random_rank=False):
    """Drop in attack prob as features are masked (to baseline) most-important-first.
    Returns the mean drop over the deletion path (area-style)."""
    order = rng.permutation(len(x)) if random_rank else np.argsort(-attr)
    xm = x.copy(); p0 = float(prob_fn(xm)[0]); ps = []
    for j in order:
        xm[j] = baseline[j]; ps.append(float(prob_fn(xm)[0]))
    return p0 - float(np.mean(ps))

def retention(gain_fast, gain_ref):
    return float(gain_fast / gain_ref) if gain_ref > 1e-9 else float("nan")

def topk_jaccard(a, b, k=5):
    A, B = set(np.argsort(-np.abs(a))[:k]), set(np.argsort(-np.abs(b))[:k])
    return len(A & B) / len(A | B)

def stability(explainer, prob_fn, x, noise=0.01, trials=5, rng=None, k=5):
    """Perturb x slightly; keep only perturbations where the predicted class is unchanged."""
    base = explainer(x); cls = prob_fn(x)[0] > 0.5; js, rs = [], []
    for _ in range(trials * 3):
        xp = x + rng.normal(0, noise, size=x.shape)
        if (prob_fn(xp)[0] > 0.5) != cls: continue
        ap = explainer(xp); js.append(topk_jaccard(base, ap, k))
        r = spearmanr(base, ap).statistic; rs.append(0.0 if np.isnan(r) else r)
        if len(js) == trials: break
    return (float(np.mean(js)), float(np.mean(rs))) if js else (float("nan"), float("nan"))
