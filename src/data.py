"""Data loading, synthetic stand-in, and session-level split audit.

REAL data: CIC-Bell-DNS-EXF-2021 CSVs. Column names differ between variants, so the
loader is configured (label/session/category columns) rather than hard-coded.
SYNTHETIC data: only for testing the pipeline. Never report its numbers as results.
"""
import numpy as np, pandas as pd

def make_synthetic(n_sessions=600, per_session=20, n_feat=20, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(n_sessions):
        label = int(rng.random() < 0.5)                 # 1 = exfiltration session
        cat = "heavy" if rng.random() < 0.5 else "light"
        shift = 0.0 if not label else (1.2 if cat == "heavy" else 0.6)  # light = subtler
        base = rng.normal(0, 0.3, n_feat)               # per-session offset (causes leakage if split by row)
        for _ in range(per_session):
            x = rng.normal(0, 1, n_feat) + base
            x[:4] += shift
            rows.append([*x, label, s, cat if label else "benign"])
    cols = [f"f{i}" for i in range(n_feat)] + ["label", "session", "category"]
    return pd.DataFrame(rows, columns=cols)

def load_csv(path, label_col, session_col, category_col=None, benign_values=("benign", "0", "Benign")):
    """Load a real CSV. Label is binarised: benign_values -> 0, everything else -> 1."""
    df = pd.read_csv(path)
    y = (~df[label_col].astype(str).isin(benign_values)).astype(int)
    out = df.select_dtypes(include=[np.number]).drop(columns=[c for c in (label_col, session_col) if c in df], errors="ignore")
    out = out.replace([np.inf, -np.inf], np.nan).fillna(0)
    out["label"] = y.values
    out["session"] = df[session_col].values
    out["category"] = df[category_col].values if category_col else np.where(y == 1, "attack", "benign")
    return out

def session_split(df, seed=0, frac=(0.70, 0.15, 0.15)):
    """Stratified split BY SESSION so no session appears in two partitions."""
    rng = np.random.default_rng(seed)
    sess = df.groupby("session").agg(label=("label", "max")).reset_index()
    part = {}
    for lab, g in sess.groupby("label"):
        ids = g["session"].to_numpy().copy(); rng.shuffle(ids)
        a, b = int(frac[0] * len(ids)), int((frac[0] + frac[1]) * len(ids))
        for i in ids[:a]: part[i] = "train"
        for i in ids[a:b]: part[i] = "val"
        for i in ids[b:]: part[i] = "test"
    p = df["session"].map(part)
    return {k: df[p == k].reset_index(drop=True) for k in ("train", "val", "test")}

def audit_split(parts):
    """Raise if any session leaks across partitions; return a report dict."""
    sets = {k: set(v["session"]) for k, v in parts.items()}
    for a in sets:
        for b in sets:
            if a < b and sets[a] & sets[b]:
                raise AssertionError(f"session leakage between {a} and {b}")
    return {k: dict(rows=len(v), sessions=len(sets[k]), attack_rate=round(float(v["label"].mean()), 3)) for k, v in parts.items()}

def feature_cols(df):
    return [c for c in df.columns if c not in ("label", "session", "category", "subclass")]
