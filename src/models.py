import numpy as np, torch, torch.nn as nn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import StandardScaler

class CNN1D(nn.Module):
    """Small 1D-CNN over the ordered feature vector (features treated as a 1-channel sequence).
    NOTE: feature order is arbitrary for tabular data, so this is a deliberate, testable choice;
    the RF/MLP baselines exist to check whether convolution actually helps."""
    def __init__(self, n_feat, ch=16):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv1d(1, ch, 3, padding=1), nn.ReLU(),
                                  nn.Conv1d(ch, ch, 3, padding=1), nn.ReLU(), nn.AdaptiveMaxPool1d(4))
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(ch * 4, 32), nn.ReLU(), nn.Linear(32, 1))
    def forward(self, x):
        return self.head(self.conv(x.unsqueeze(1))).squeeze(-1)   # logit

class MLP(nn.Module):
    def __init__(self, n_feat):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_feat, 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))
    def forward(self, x): return self.net(x).squeeze(-1)

def fit_torch(model, X, y, Xv, yv, epochs=30, lr=1e-3, seed=0):
    torch.manual_seed(seed)
    y = np.asarray(y); opt = torch.optim.Adam(model.parameters(), lr=lr); lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(float((len(y) - y.sum()) / max(y.sum(), 1))).clamp(max=50))
    y_np = np.asarray(y); X, y = torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)
    Xv_t = torch.tensor(Xv, dtype=torch.float32)
    best, state = -1, None
    for ep in range(epochs):
        model.train(); perm = torch.randperm(len(X))
        for i in range(0, len(X), 256):
            idx = perm[i:i + 256]; opt.zero_grad()
            lossf(model(X[idx]), y[idx]).backward(); opt.step()
        model.eval()
        with torch.no_grad(): acc = balanced_accuracy_score(yv, (model(Xv_t) > 0).numpy())
        if acc > best: best, state = acc, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(state); model.eval()
    return model

def prob_fn_torch(model):
    def f(X):
        with torch.no_grad():
            return torch.sigmoid(model(torch.tensor(np.atleast_2d(X), dtype=torch.float32))).numpy()
    return f

def fit_rf(X, y, seed=0):
    return RandomForestClassifier(n_estimators=100, n_jobs=1, random_state=seed, class_weight='balanced').fit(X, y)

def make_scaler(X): return StandardScaler().fit(X)
