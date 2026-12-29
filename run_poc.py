"""DNSPrism PoC pipeline. Usage:
  python run_poc.py --synthetic                      # pipeline smoke test ONLY (numbers are not results)
  python run_poc.py --csv data.csv --label-col L --session-col S [--category-col C]
"""
import argparse, json, numpy as np
from sklearn.metrics import f1_score, accuracy_score, roc_auc_score, precision_score, recall_score
from src import data, models, explain, timing, evaluate

ap = argparse.ArgumentParser()
ap.add_argument("--synthetic", action="store_true"); ap.add_argument("--csv"); ap.add_argument("--cic-dir"); ap.add_argument("--window-s", type=int, default=30)
ap.add_argument("--label-col"); ap.add_argument("--session-col"); ap.add_argument("--category-col")
ap.add_argument("--n-explain", type=int, default=30); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", default="results/poc_results.json")
a = ap.parse_args()
timing.pin_single_thread(); rng = np.random.default_rng(a.seed)

info = None
if a.cic_dir:
    from src import cic
    df, info = cic.load_cic(a.cic_dir, window_s=a.window_s)
elif a.synthetic: df = data.make_synthetic(seed=a.seed)
else: df = data.load_csv(a.csv, a.label_col, a.session_col, a.category_col)
parts = data.session_split(df, a.seed); report = data.audit_split(parts)
fc = [c for c in data.feature_cols(df) if c != "subclass"]
Xtr, ytr, Xva, yva, Xte, yte = (parts["train"][fc].values, parts["train"]["label"].values, parts["val"][fc].values,
                                parts["val"]["label"].values, parts["test"][fc].values, parts["test"]["label"].values)
sc = models.make_scaler(Xtr); Ztr, Zva, Zte = sc.transform(Xtr), sc.transform(Xva), sc.transform(Xte)

rf = models.fit_rf(Ztr, ytr, a.seed)
cnn = models.fit_torch(models.CNN1D(len(fc)), Ztr, ytr, Zva, yva, seed=a.seed)
mlp = models.fit_torch(models.MLP(len(fc)), Ztr, ytr, Zva, yva, seed=a.seed)
pf = {"RF": lambda X: rf.predict_proba(np.atleast_2d(X))[:, 1], "CNN1D": models.prob_fn_torch(cnn), "MLP": models.prob_fn_torch(mlp)}

res = {"synthetic": bool(a.synthetic), "dataset_info": info, "split": report, "detection": {}, "by_category": {}, "timing": {}, "explainers": {}}
cats = parts["test"]["category"].values
for n, f in pf.items():
    pred = (f(Zte) > 0.5).astype(int)
    res["detection"][n] = {"acc": float(accuracy_score(yte, pred)), "precision": float(precision_score(yte, pred, zero_division=0)), "recall": float(recall_score(yte, pred)), "f1": float(f1_score(yte, pred)), "auc": float(roc_auc_score(yte, f(Zte)))}
    res["by_category"][n] = {c: float((pred[cats == c] == yte[cats == c]).mean()) for c in np.unique(cats)}  # per-category accuracy (= recall for attack categories)

# --- explainers (CNN1D primary) ---
bg = Ztr[rng.choice(len(Ztr), 50, replace=False)]; base = bg.mean(0)
exps = {"KernelSHAP": explain.KernelExplainer(pf["CNN1D"], bg), "GradientSHAP": explain.GradientExplainer(cnn, bg)}
atk = np.where((yte == 1) & (pf["CNN1D"](Zte) > 0.5))[0]
sel = {c: rng.choice(atk[cats[atk] == c], min(a.n_explain, (cats[atk] == c).sum()), replace=False) for c in np.unique(cats[atk])}
for c, idx in sel.items():
    r = {}
    for en, e in exps.items():
        gains, rgains, jac, rho, ms = [], [], [], [], []
        for i in idx:
            x = Zte[i]; at = e(x)
            gains.append(evaluate.deletion_gain(pf["CNN1D"], x, at, base))
            rgains.append(evaluate.deletion_gain(pf["CNN1D"], x, at, base, rng, True))
            j, s = evaluate.stability(e, pf["CNN1D"], x, rng=rng, trials=3); jac.append(j); rho.append(s)
        r[en] = {"deletion_gain": float(np.mean(gains)), "random_gain": float(np.mean(rgains)),
                 "jaccard_top5": float(np.nanmean(jac)), "spearman": float(np.nanmean(rho)), "n": len(idx)}
    r["GradientSHAP"]["fidelity_retention_vs_KernelSHAP"] = evaluate.retention(r["GradientSHAP"]["deletion_gain"], r["KernelSHAP"]["deletion_gain"])
    res["explainers"][c] = r

# --- timing (CPU, 1 thread, batch 1, 100 warm-up discarded) ---
raw = Xte[:400]
for en, e in [("detect_only", None), ("+GradientSHAP", exps["GradientSHAP"]), ("+KernelSHAP", exps["KernelSHAP"])]:
    n = 400 if e is None or en == "+GradientSHAP" else 160
    t = timing.time_pipeline(raw[:n], sc, pf["CNN1D"], e, warmup=100 if n >= 400 else 30)
    res["timing"][en] = {k: timing.pct(v) for k, v in t.items() if k not in ("n", "n_flagged")}; res["timing"][en]["n_flagged"] = t["n_flagged"]
json.dump(res, open(a.out, "w"), indent=2)
print(json.dumps(res, indent=1)[:3500])
