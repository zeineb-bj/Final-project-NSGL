"""Question 4 (e) - link prediction with a graph neural network.

Encoder : 2 GraphSAGE-style layers on [one-hot node attributes + node-identity embedding]
Decoder : MLP on the element-wise product h_u * h_v (symmetric in u, v)
Variants (ablation):
  MLP (features)         attributes only, no message passing
  GNN (structure)        message passing on identity embeddings, no attributes
  GNN (feat.+struct.)    both                                  <- the model asked for
  GNN + overlap          both, and the decoder also sees CN and Adamic/Adar of the pair
"""
import argparse
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from fb100 import ATTRS, RESULTS, adjacency, edge_list, load, to_networkx
from gnn_common import SparseOp, normalized_adjacency, one_hot
from link_prediction import METRICS, K_VALUES, auc_ap, evaluate, remove_edges, sample_non_edges
from plotstyle import C, plt, save

NETS = {"Caltech36": "Caltech", "Swarthmore42": "Swarthmore", "Johns Hopkins55": "Johns Hopkins", "MIT8": "MIT"}
VARIANTS = {"MLP (features)": dict(feats=True, mp=False, overlap=False),
            "GNN (structure)": dict(feats=False, mp=True, overlap=False),
            "GNN (feat.+struct.)": dict(feats=True, mp=True, overlap=False),
            "GNN + overlap": dict(feats=True, mp=True, overlap=True)}


def take(h, i):
    return torch.index_select(h, 0, torch.from_numpy(i))


class LinkGNN(nn.Module):
    def __init__(self, n, n_feat, feats, mp, overlap, dim=64, drop=0.3):
        super().__init__()
        self.feats, self.mp, self.overlap = feats, mp, overlap
        if feats:
            self.lin_x = nn.Parameter(nn.init.xavier_uniform_(torch.empty(n_feat, dim)))
        if mp:
            self.emb = nn.Parameter(0.1 * torch.randn(n, dim))
        self.self_w = nn.ModuleList([nn.Linear(dim, dim) for _ in range(2)])
        self.nbr_w = nn.ModuleList([nn.Linear(dim, dim, bias=False) for _ in range(2)])
        self.norm = nn.ModuleList([nn.LayerNorm(dim) for _ in range(2)])
        self.dec = nn.Sequential(nn.Linear(dim + 2 * overlap, dim), nn.ReLU(), nn.Linear(dim, 1))
        self.drop = drop

    def encode(self, X, S):
        h = 0
        if self.feats:
            h = h + X @ self.lin_x
        if self.mp:
            h = h + self.emb
        for l in range(2):
            h = F.dropout(h, self.drop, self.training)
            z = self.self_w[l](h)
            if self.mp:
                z = z + self.nbr_w[l](S @ h)
            h = self.norm[l](z)
            if l == 0:
                h = F.relu(h)
        return h

    def decode(self, hu, hv, ov=None):
        p = hu * hv
        if self.overlap:
            p = torch.cat([p, ov], -1)
        return self.dec(p).squeeze(-1)


class Overlap:
    """log(1 + CN) and log(1 + AA) in a given graph."""

    def __init__(self, A):
        k = np.asarray(A.sum(1)).ravel()
        w = np.zeros_like(k)
        w[k >= 2] = 1 / np.log(k[k >= 2])
        self.A, self.Aw = A, A.multiply(w[None, :]).tocsr()

    def pairs(self, u, v):
        R = self.A[v]
        cn = np.asarray(self.A[u].multiply(R).sum(1)).ravel()
        aa = np.asarray(self.Aw[u].multiply(R).sum(1)).ravel()
        return torch.from_numpy(np.log1p(np.stack([cn, aa], 1)).astype(np.float32))

    def rows(self, rows):
        cn, aa = (self.A[rows] @ self.A).toarray(), (self.Aw[rows] @ self.A).toarray()
        return torch.from_numpy(np.log1p(np.stack([cn, aa], -1)).astype(np.float32))


def train(A_obs_edges, n, X, variant, seed, epochs=1000, lr=5e-3, batch_frac=0.1,
          max_pos=6000, patience=8):
    """Only observed edges are used. 5% of them form a validation set (early stopping).
    At each step the supervision edges are REMOVED from the message-passing graph:
    otherwise the network would read the answer from its input."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(1000 + seed)
    A_obs = adjacency(A_obs_edges, n)
    tr, val = remove_edges(A_obs_edges, 0.05, rng)
    A_tr = adjacency(tr, n)
    val_neg = sample_non_edges(A_obs, 50 * len(val) if len(val) < 4000 else 200000, rng)
    model = LinkGNN(n, X.shape[1], **variant)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    S_val, ov_val = SparseOp(normalized_adjacency(A_tr, False), symmetric=True), Overlap(A_tr)
    vp = np.r_[val, val_neg]
    ov_vp = ov_val.pairs(vp[:, 0], vp[:, 1]) if variant["overlap"] else None
    best, state, bad = -1, None, 0
    for ep in range(1, epochs + 1):
        model.train()
        keep, sup = remove_edges(tr, batch_frac, rng)
        A_msg = adjacency(keep, n)
        sup = sup[:max_pos]  # all are hidden from the graph, at most max_pos enter the loss
        neg = sample_non_edges(A_obs, 3 * len(sup), rng)
        P = np.r_[sup, neg]
        y = torch.cat([torch.ones(len(sup)), torch.zeros(len(neg))])
        ov = Overlap(A_msg).pairs(P[:, 0], P[:, 1]) if variant["overlap"] else None
        h = model.encode(X, SparseOp(normalized_adjacency(A_msg, False), symmetric=True))
        loss = F.binary_cross_entropy_with_logits(model.decode(take(h, P[:, 0]), take(h, P[:, 1]), ov), y)
        opt.zero_grad(); loss.backward(); opt.step()
        if ep % 10 == 0:
            model.eval()
            with torch.no_grad():
                h = model.encode(X, S_val)
                s = model.decode(h[vp[:, 0]], h[vp[:, 1]], ov_vp).numpy()
            ap = auc_ap(s[:len(val)], s[len(val):])[1]
            if ap > best:
                best, bad, state = ap, 0, {k: v.clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= patience:
                    break
    model.load_state_dict(state)
    model.eval()
    return model, A_obs, best, ep


def score_functions(model, A_obs, X):
    ov = Overlap(A_obs)
    with torch.no_grad():
        h = model.encode(X, SparseOp(normalized_adjacency(A_obs, False), symmetric=True))

    def rows(r, chunk=64):  # small chunks: the decoder needs |r| x n x dim floats
        with torch.no_grad():
            return np.concatenate([
                model.decode(h[c][:, None, :], h[None], ov.rows(c) if model.overlap else None).numpy()
                for c in np.split(r, range(chunk, len(r), chunk))])

    def pairs(p):
        with torch.no_grad():
            return model.decode(h[p[:, 0]], h[p[:, 1]], ov.pairs(p[:, 0], p[:, 1]) if model.overlap else None).numpy()
    return rows, pairs


def run(nets, seeds, fractions):
    out = []
    for net in nets:
        A, at = load(net, lcc=True)
        n, edges = A.shape[0], edge_list(A)
        X = SparseOp(one_hot([at[a] for a in ATTRS], min_count=2))
        for f in fractions:
            for seed in range(seeds):
                # same generator state as q4_metrics.py -> same removed edges
                rng = np.random.default_rng(seed)
                kept, removed = remove_edges(edges, f, rng)
                neg = sample_non_edges(A, len(removed), rng)
                A_obs = adjacency(kept, n)
                G = to_networkx(A_obs)

                def add(name, t_train, t_score, res, pos_s, neg_s, epochs=0):
                    auc, ap = auc_ap(pos_s, neg_s)
                    out.extend(dict(network=net, n=n, f=f, seed=seed, method=name, auc=auc, ap=ap, epochs=epochs,
                                    t_train=t_train, t_score=t_score, **r) for r in res)

                for name, cls in METRICS.items():
                    t = time.time(); m = cls(G).fit(); t1 = time.time()
                    res = evaluate(m.score_rows, A_obs, removed, rng)
                    add(name, t1 - t, time.time() - t1, res, m.predict(removed), m.predict(neg))
                for name, v in VARIANTS.items():
                    t = time.time()
                    model, Ao, _, ep = train(kept, n, X, v, seed)
                    t1 = time.time()
                    rows, pairs = score_functions(model, Ao, X)
                    res = evaluate(rows, Ao, removed, rng, ks=K_VALUES)
                    t2 = time.time()
                    add(name, t1 - t, t2 - t1, res, pairs(removed), pairs(neg), ep)
                    print(net, f, seed, name, ep, round(t1 - t), round(t2 - t1), [r["precision"] for r in res], flush=True)
                pd.DataFrame([r for r in out if r["network"] == net]).to_csv(RESULTS / f"q4_gnn_{net.replace(' ', '')}.csv", index=False)


def report():
    df = pd.concat([pd.read_csv(p) for p in sorted(RESULTS.glob("q4_gnn_*.csv"))])
    names = list(METRICS) + list(VARIANTS)
    a = df.groupby(["n", "network", "method", "k"]).mean(numeric_only=True).reset_index()
    print(a.pivot_table(index=["n", "network"], columns=["k"], values="precision").round(3))
    for q in ["precision", "auc", "ap", "t_train", "t_score"]:
        print(q); print(a[a.k == 100].pivot(index="method", columns="n", values=q).loc[names].round(3).to_string())
    print(a[a.k == 400].pivot(index="method", columns="n", values="precision").loc[names].round(3).to_string())
    fig, ax = plt.subplots(1, len(NETS), figsize=(7.8, 3), sharey=True)
    show = {"Adamic/Adar": (C[2], "-"), "Jaccard": (C[1], "-"), "Common neighbors": (C[0], "-"),
            "GNN (structure)": (C[3], "--"), "GNN (feat.+struct.)": (C[4], "--"), "GNN + overlap": (C[5], "--"),
            "MLP (features)": ("#666666", ":")}
    for i, (net, label) in enumerate(NETS.items()):
        for m in names:
            g = a[(a.network == net) & (a.method == m)]
            ax[i].plot(g.k, g.precision, color=show[m][0], ls=show[m][1], marker="o", ms=3.5, label=m)
        ax[i].set(title=label, xlabel="k", ylim=(0, 1))
    ax[0].set_ylabel("precision@k (10% removed)")
    fig.legend(*ax[0].get_legend_handles_labels(), loc="outside lower center", ncol=4)
    save(fig, "q4_gnn")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--nets", nargs="+", default=list(NETS))
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--fractions", nargs="+", type=float, default=[0.1])
    p.add_argument("--threads", type=int, default=torch.get_num_threads())
    p.add_argument("--report-only", action="store_true")
    a = p.parse_args()
    if not a.report_only:
        torch.set_num_threads(a.threads)
        run(a.nets, a.seeds, a.fractions)
    if a.report_only or set(a.nets) == set(NETS):
        report()
