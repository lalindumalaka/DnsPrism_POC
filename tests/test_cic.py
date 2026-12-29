import numpy as np, pandas as pd
from src import cic, data

def _write(dir_, name, n, attack, t0, rng):
    df = pd.DataFrame({"f1": rng.integers(0, 50, n).astype("float32"), "f2": rng.random(n).astype("float32"),
                       "timestamp": [str(pd.Timestamp("2020-11-21") + pd.Timedelta(seconds=t0 + i)) for i in range(n)],
                       "GlobalClass": "Attack" if attack else "Benign", "SubClass": "x" if attack else "-"})
    pd.concat([df, df.head(20)]).to_parquet(dir_ / f"aaa-minimalistic-clean-{name}.parquet")   # 20 duplicate rows

def test_loader_dedupes_and_session_split_is_clean(tmp_path):
    rng = np.random.default_rng(0)
    _write(tmp_path, "Light", 600, True, 0, rng); _write(tmp_path, "Heavy", 600, True, 5000, rng)
    _write(tmp_path, "BenignExtra", 1200, False, 20000, rng)
    df, info = cic.load_cic(str(tmp_path), window_s=30)
    assert info["dup_removed"] > 0 and set(df.category) == {"light", "heavy", "benign"}
    rep = data.audit_split(data.session_split(df))
    assert sum(r["rows"] for r in rep.values()) == len(df)
