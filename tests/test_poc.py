import numpy as np, pytest
from src import data, evaluate, explain, models

def test_split_has_no_session_leak():
    df = data.make_synthetic(n_sessions=100)
    parts = data.session_split(df); rep = data.audit_split(parts)
    assert sum(r["rows"] for r in rep.values()) == len(df)

def test_audit_detects_leak():
    df = data.make_synthetic(n_sessions=50); p = data.session_split(df)
    p["val"] = p["train"].head(5)
    with pytest.raises(AssertionError): data.audit_split(p)

def test_jaccard_bounds():
    a = np.arange(10.0)
    assert evaluate.topk_jaccard(a, a) == 1.0
    assert evaluate.topk_jaccard(a, -a[::-1] * 0 + a[::-1]) < 1.0

def test_gradient_shap_runs_and_shape():
    df = data.make_synthetic(n_sessions=100); fc = data.feature_cols(df)
    X = df[fc].values; y = df.label.values
    m = models.fit_torch(models.CNN1D(len(fc)), X, y, X, y, epochs=2)
    at = explain.GradientExplainer(m, X[:20])(X[0]); assert at.shape == (len(fc),)

def test_deletion_gain_prefers_true_features():
    f = lambda X: 1 / (1 + np.exp(-np.atleast_2d(X)[:, 0] * 3))
    x = np.array([2.0, 0, 0]); good = evaluate.deletion_gain(f, x, np.array([1, 0, 0.]), np.zeros(3))
    bad = evaluate.deletion_gain(f, x, np.array([0, 1, 0.]), np.zeros(3))
    assert good > bad
