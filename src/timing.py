"""Timing harness. t0 sample received, t1 preprocessing done, t2 label returned, t3 attribution returned.
Controls: batch size 1, warm-up discarded, perf_counter_ns, single thread."""
import time, numpy as np, torch

def pin_single_thread():
    torch.set_num_threads(1)

def time_pipeline(raw_samples, scaler, prob_fn, explainer=None, warmup=100):
    rows = []
    for i, x in enumerate(raw_samples):
        t0 = time.perf_counter_ns()
        xs = scaler.transform(x.reshape(1, -1))[0]; t1 = time.perf_counter_ns()
        p = float(prob_fn(xs)[0]); t2 = time.perf_counter_ns()
        if explainer is not None and p > 0.5:
            explainer(xs); t3 = time.perf_counter_ns()
        else: t3 = t2
        if i >= warmup: rows.append((t1 - t0, t2 - t1, t3 - t2, t2 - t0, float(t3 > t2)))
    a = np.array(rows); a[:, :4] /= 1e6   # ms
    fl = a[:, 4] > 0   # explanation time is reported ONLY over flagged queries
    return {"prep_ms": a[:, 0], "detect_ms": a[:, 1], "explain_ms": a[fl, 2] if fl.any() else np.array([np.nan]),
            "e2e_verdict_ms": a[:, 3], "n": len(a), "n_flagged": int(fl.sum())}

def pct(a):
    return {"p50": float(np.percentile(a, 50)), "p95": float(np.percentile(a, 95)), "p99": float(np.percentile(a, 99))}
