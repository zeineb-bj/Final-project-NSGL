"""Question 5 - semi-supervised node classification with the GCN of Kipf & Welling (2017).

Z = softmax( S ReLU( S X W0 ) W1 ),   S = D^-1/2 (A + I) D^-1/2

written directly in PyTorch (no torch_geometric). For each target attribute:
  * nodes whose true value is missing (0) stay in the graph, but are never used in the
    loss nor in the evaluation;
  * a fraction f of the known labels is hidden (test set);
  * 10% of the remaining labels are used for early stopping, the others for training.

Input X: identity embedding + one-hot encoding of the OTHER attributes. The target is
never part of X (nor is second_major when the target is major).
"""
import argparse
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error

from fb100 import ATTRS, RESULTS, load
from gnn_common import SparseOp, normalized_adjacency, one_hot
from plotstyle import C, plt, save
from q3_assortativity import categorical_assortativity

TARGETS = {"dorm": "dorm", "major": "major_index", "gender": "gender", "year": "year"}
FRACTIONS = (0.1, 0.2, 0.3, 0.4)


class GCN(nn.Module):
    """Two graph-convolution layers. use_x / use_id select the content of X."""

    def __init__(self, n, n_feat, n_class, hidden=64, drop=0.5, use_x=True):
        super().__init__()
        self.w_id = nn.Parameter(nn.init.xavier_uniform_(torch.empty(n, hidden)))
        self.w_x = nn.Parameter(nn.init.xavier_uniform_(torch.empty(n_feat, hidden))) if use_x else None
        self.w1 = nn.Linear(hidden, n_class)
        self.drop = drop

    def forward(self, S, X):
        h = self.w_id  # = I W: one-hot node identity, i.e. the "featureless" GCN input
        if self.w_x is not None:
            h = h + X @ self.w_x
        h = F.relu(S @ h)
        h = F.dropout(h, self.drop, self.training)
        return self.w1(S @ h)


def train_gcn(S, X, y, n_class, tr, val, seed, use_x, epochs=400, lr=0.05, wd=1e-5, patience=40):
    torch.manual_seed(seed)
    model = GCN(len(y), X.shape[1], n_class, use_x=use_x)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    yt = torch.from_numpy(y)
    tr, val = torch.from_numpy(tr), torch.from_numpy(val)
    best, pred, bad = np.inf, None, 0
    for _ in range(epochs):
        model.train()
        loss = F.cross_entropy(model(S, X)[tr], yt[tr])  # labelled nodes only
        opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            out = model(S, X)
            vl = F.cross_entropy(out[val], yt[val]).item()
        if vl < best - 1e-4:
            best, bad, pred = vl, 0, out.argmax(1).numpy()
        else:
            bad += 1
            if bad >= patience:
                break
    return pred


def label_propagation(A, y, n_class, known, iters=50):
    """Classical label propagation with clamping (Zhu & Ghahramani), as a baseline."""
    d = np.maximum(np.asarray(A.sum(1)).ravel(), 1)
    Y = np.zeros((len(y), n_class))
    Y[known, y[known]] = 1
    F_ = Y.copy()
    for _ in range(iters):
        F_ = (A @ F_) / d[:, None]
        F_[known] = Y[known]
    return F_.argmax(1)


def run(net, seeds):
    A, at = load(net, lcc=True)
    S = SparseOp(normalized_adjacency(A), symmetric=True)
    rows = []
    for target, col in TARGETS.items():
        codes, y = np.unique(at[col], return_inverse=True)
        known_all = np.flatnonzero(at[col] != 0)
        n_class = len(codes)
        excluded = {col} | ({"second_major"} if target == "major" else set())
        X = SparseOp(one_hot([at[a] for a in ATTRS if a not in excluded], min_count=2))
        r = categorical_assortativity(A, at[col])
        for f in FRACTIONS:
            for seed in range(seeds):
                rng = np.random.default_rng(seed)
                p = rng.permutation(known_all)
                nt = int(round(f * len(p)))
                test, rest = p[:nt], p[nt:]
                val, tr = rest[:len(rest) // 10], rest[len(rest) // 10:]
                preds, t = {}, time.time()
                preds["GCN"] = train_gcn(S, X, y, n_class, tr, val, seed, use_x=True)
                dt = time.time() - t
                preds["GCN (graph only)"] = train_gcn(S, X, y, n_class, tr, val, seed, use_x=False)
                preds["Label propagation"] = label_propagation(A, y, n_class, rest)
                preds["Majority class"] = np.full(len(y), np.bincount(y[rest]).argmax())
                for m, ph in preds.items():
                    rows.append(dict(network=net, attribute=target, f=f, seed=seed, method=m, n_test=nt,
                                     n_class=n_class - (codes[0] == 0), assortativity=r,
                                     accuracy=accuracy_score(y[test], ph[test]),
                                     mae=mean_absolute_error(codes[y[test]], codes[ph[test]]),
                                     f1_macro=f1_score(y[test], ph[test], average="macro", zero_division=0),
                                     f1_weighted=f1_score(y[test], ph[test], average="weighted", zero_division=0),
                                     seconds=dt if m == "GCN" else np.nan))
                print(target, f, seed, {m: round(accuracy_score(y[test], q[test]), 3) for m, q in preds.items()},
                      round(dt), flush=True)
    pd.DataFrame(rows).to_csv(RESULTS / "q5_nodes.csv", index=False)


def report():
    df = pd.read_csv(RESULTS / "q5_nodes.csv")
    g = df.groupby(["attribute", "method", "f"])[["accuracy", "mae", "f1_macro", "f1_weighted"]]
    print(g.mean().unstack("f").round(3).to_string())
    print(g.std().unstack("f")["accuracy"].round(3).to_string())
    print(df.groupby("attribute")[["n_class", "assortativity"]].first())
    fig, ax = plt.subplots(1, 4, figsize=(7.8, 2.6), sharey=True)
    a = df.groupby(["attribute", "method", "f"]).accuracy.agg(["mean", "std"]).reset_index()
    ms = ["GCN", "GCN (graph only)", "Label propagation", "Majority class"]
    for i, t in enumerate(TARGETS):
        for j, m in enumerate(ms):
            s = a[(a.attribute == t) & (a.method == m)]
            ax[i].errorbar(s.f, s["mean"], s["std"], color=C[j] if j < 3 else "#666666", marker="o", ms=4,
                           ls=":" if j == 3 else "-", label=m)
        ax[i].set(title=t.capitalize(), xlabel="Fraction removed", ylim=(0, 1), xticks=FRACTIONS)
    ax[0].set_ylabel("Accuracy on removed labels")
    fig.legend(*ax[0].get_legend_handles_labels(), loc="outside lower center", ncol=4)
    save(fig, "q5_accuracy")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--net", default="Duke14")
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--report-only", action="store_true")
    a = p.parse_args()
    if not a.report_only:
        run(a.net, a.seeds)
    report()
