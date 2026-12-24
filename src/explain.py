"""Explainers. All return an attribution vector for the *attack* probability of ONE sample.
KernelSHAP is the slow reference (NOT ground truth). Gradient-based is the fast candidate."""
import numpy as np, torch, shap

class KernelExplainer:
    name = "KernelSHAP"
    def __init__(self, prob_fn, background, nsamples=200):
        self.e = shap.KernelExplainer(prob_fn, background); self.ns = nsamples
    def __call__(self, x):
        return np.asarray(self.e.shap_values(x.reshape(1, -1), nsamples=self.ns, silent=True)).reshape(-1)

class GradientExplainer:
    """Expected-gradients style (GradientSHAP): average of (x-b)*grad at random interpolations."""
    name = "GradientSHAP"
    def __init__(self, model, background, n=16, seed=0):
        self.m = model; self.bg = torch.tensor(background, dtype=torch.float32); self.n = n
        self.g = torch.Generator().manual_seed(seed)
    def __call__(self, x):
        x = torch.tensor(x, dtype=torch.float32).reshape(1, -1)
        b = self.bg[torch.randint(len(self.bg), (self.n,), generator=self.g)]
        a = torch.rand(self.n, 1, generator=self.g)
        pt = (b + a * (x - b)).requires_grad_(True)
        torch.sigmoid(self.m(pt)).sum().backward()
        return ((x - b) * pt.grad).mean(0).numpy()

class TreeExplainerWrap:
    name = "TreeSHAP(RF)"
    def __init__(self, rf): self.e = shap.TreeExplainer(rf)
    def __call__(self, x):
        v = self.e.shap_values(x.reshape(1, -1))
        v = np.asarray(v[1] if isinstance(v, list) else v)
        return (v[..., 1] if v.ndim == 3 else v).reshape(-1)
