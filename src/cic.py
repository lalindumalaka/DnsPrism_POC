"""Loader for the cleaned CIC-Bell-DNS-EXF-2021 parquet files (Kaggle: dhoogla/cicbelldnsexf2021).

Facts found by inspecting the files (not assumed):
- 'minimalistic-clean' has a timestamp; 'opinionated-clean' does NOT, so it cannot be split by session/time.
- Rows were captured in a few long contiguous blocks per class (7-9 class changes per file), so a random
  row split leaks heavily.
- minimalistic files are mostly exact-duplicate feature rows (e.g. ~84% in Heavy): dedupe BEFORE splitting.
- sld/subdomain are numeric in Light but domain-name strings in Heavy: only columns numeric in ALL files are used.
"""
import glob, os
import numpy as np, pandas as pd

def _find(dir_, variant, name):
    hits = glob.glob(os.path.join(dir_, f"*{variant}-clean-{name}.parquet"))
    if not hits: raise FileNotFoundError(f"no *{variant}-clean-{name}.parquet in {dir_}")
    return hits[0]

def load_cic(dir_, variant="minimalistic", window_s=30, dedupe=True):
    parts = {n: pd.read_parquet(_find(dir_, variant, n)) for n in ("Light", "Heavy", "BenignExtra")}
    common = set.intersection(*[set(d.select_dtypes("number").columns) for d in parts.values()])
    common -= {"label"}
    feats = sorted(common)
    frames = []
    for n, d in parts.items():
        out = d[feats].astype("float32").copy()
        out["label"] = d["GlobalClass"].astype(str).str.contains("Attack").astype(int).values
        out["subclass"] = d["SubClass"].astype(str).values
        out["category"] = np.where(out["label"] == 1, n.lower(), "benign")
        out["source"] = n
        if "timestamp" in d:
            t = pd.to_datetime(d["timestamp"].astype(str), errors="coerce")
            out["t"] = (t - pd.Timestamp("2020-11-01")).dt.total_seconds().values
        else:
            out["t"] = np.nan
        frames.append(out)
    df = pd.concat(frames, ignore_index=True)
    n0 = len(df)
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=feats)
    n_nan = n0 - len(df)
    n1 = len(df)
    if dedupe:   # exact duplicates (features + label) would otherwise appear on both sides of any split
        df = df.drop_duplicates(subset=feats + ["label"]).reset_index(drop=True)
    if df["t"].isna().any():
        raise ValueError("variant has no timestamps: cannot build time-block sessions (use 'minimalistic')")
    # session = (source file, subclass, fixed time window). Contiguous capture blocks -> contiguous windows.
    df["session"] = (df["source"] + "|" + df["subclass"] + "|" + (df["t"] // window_s).astype(int).astype(str))
    info = {"rows_raw": n0, "dropped_nan": n_nan, "rows_after_dedupe": len(df), "dup_removed": n1 - len(df),
            "window_s": window_s, "n_sessions": int(df["session"].nunique()), "features": feats}
    return df.drop(columns=["t", "source"]), info
