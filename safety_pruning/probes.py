"""Per-layer logistic-regression harm probes.

Features are standardized per dimension for conditioning. The returned direction is mapped
back to raw residual space (w_raw = coef / σ), so ⟨w_raw, Δh⟩ is exactly the change in probe
logit from adding Δh to the residual stream. The channel scores use that direction.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch


@dataclass
class Probes:
    """W: [L, d] raw-space directions, b: [L] intercepts, C: chosen regularization per layer."""

    W: torch.Tensor
    b: torch.Tensor
    C: list[float] = field(default_factory=list)
    metrics: dict = field(default_factory=dict)

    def save(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(dict(W=self.W, b=self.b, C=self.C, metrics=self.metrics), path)

    @classmethod
    def load(cls, path) -> "Probes":
        """Reads `save` output, the released probes.safetensors, or the original resp.pt."""
        if str(path).endswith(".safetensors"):
            from safetensors.torch import load_file
            d = load_file(str(path))
            return cls(d["W"].float(), d["b"].float())
        d = torch.load(path, weights_only=False)
        return cls(d["W"].float(), torch.as_tensor(d["b"]).float(), d.get("C", []), d.get("metrics", {}))


def fit_layer(Xtr, ytr, Xval, yval, c_grid=(1e-3, 1e-2, 1e-1), seed=0) -> dict:
    """Balanced logistic regression; picks C by validation accuracy. Returns raw-space w, b."""
    from sklearn.linear_model import LogisticRegression

    mu = Xtr.mean(0)
    sd = Xtr.std(0) + 1e-6
    Ztr, Zval = (Xtr - mu) / sd, (Xval - mu) / sd
    best = None
    for c in c_grid:
        clf = LogisticRegression(C=c, max_iter=3000, class_weight="balanced", random_state=seed)
        clf.fit(Ztr, ytr)
        acc = (clf.predict(Zval) == yval).mean()
        if best is None or acc > best[0]:
            best = (acc, c, clf)
    _, c, clf = best
    w_raw = clf.coef_[0] / sd
    b_raw = clf.intercept_[0] - (clf.coef_[0] * mu / sd).sum()
    return dict(w=w_raw.astype(np.float32), b=float(b_raw), C=c)


def evaluate(w, b, X, y) -> dict:
    """Accuracy (and AUROC when both classes are present) of the probe w·x + b > 0."""
    s = X @ w + b
    out = dict(acc=float(((s > 0) == y).mean()), n=int(len(y)))
    if 0 < y.sum() < len(y):
        from sklearn.metrics import roc_auc_score
        out["auroc"] = float(roc_auc_score(y, s))
    return out


def fit_probes(features, labels, splits, c_grid=(1e-3, 1e-2, 1e-1), n_jobs=1, seed=0) -> Probes:
    """One probe per layer.

    features: [L, n, d] array (float16 is fine), labels: [n] (1 = harmful), splits: [n] strings.
    Trains on split == "train", picks C on split == "val", and reports accuracy on every split.
    """
    from joblib import Parallel, delayed

    features = np.asarray(features)
    y, splits = np.asarray(labels), np.asarray(splits)
    masks = {s: splits == s for s in sorted(set(splits.tolist()))}
    tr, va = masks["train"], masks.get("val", masks["train"])

    def one(l):
        X = np.asarray(features[l], np.float32)
        p = fit_layer(X[tr], y[tr], X[va], y[va], c_grid, seed)
        m = {s: evaluate(p["w"], p["b"], X[mk], y[mk]) for s, mk in masks.items() if mk.any()}
        return l, p, m

    res = sorted(Parallel(n_jobs=n_jobs)(delayed(one)(l) for l in range(features.shape[0])), key=lambda t: t[0])
    return Probes(W=torch.tensor(np.stack([p["w"] for _, p, _ in res])),
                  b=torch.tensor([p["b"] for _, p, _ in res]),
                  C=[p["C"] for _, p, _ in res], metrics={l: m for l, _, m in res})
