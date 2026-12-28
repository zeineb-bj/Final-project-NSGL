"""Question 4 (b, c) - link prediction metrics and their evaluation.

The metrics inherit from LinkPrediction (Listing 1 of the assignment) and are
implemented from scratch: nothing from networkx.algorithms.link_prediction is used.

Each metric offers two equivalent computations:
  * score(u, v)       - direct transcription of the formula, one pair at a time;
  * score_rows(rows)  - the same quantity for whole rows of |V| x |V|, through sparse
                        matrix products. Needed to rank every pair of a large graph.
tests/test_metrics.py checks that both agree.
"""
from abc import ABC, abstractmethod

import networkx as nx
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

K_VALUES = (50, 100, 200, 300, 400)


class LinkPrediction(ABC):
    def __init__(self, graph):
        """graph : Networkx graph whose nodes are 0..N-1"""
        self.graph = graph
        self.N = len(graph)

    def neighbors(self, v):
        """Return the neighbors list of a node"""
        return list(self.graph.neighbors(v))

    def fit(self):
        """Pre-compute neighbour sets, degrees and the sparse adjacency matrix."""
        self.nbrs_ = [set(self.neighbors(v)) for v in range(self.N)]
        self.deg_ = np.array([len(s) for s in self.nbrs_], dtype=float)
        self.A_ = nx.to_scipy_sparse_array(self.graph, nodelist=range(self.N), format="csr", dtype=float)
        return self

    @abstractmethod
    def score(self, u, v):
        raise NotImplementedError("score must be implemented")

    @abstractmethod
    def score_rows(self, rows):
        raise NotImplementedError("score_rows must be implemented")

    def predict(self, pairs):
        """scikit-learn-like API: one score per (u, v) pair."""
        return np.array([self.score(u, v) for u, v in pairs], dtype=float)


class CommonNeighbors(LinkPrediction):
    """|N(u) & N(v)|"""

    def score(self, u, v):
        return len(self.nbrs_[u] & self.nbrs_[v])

    def score_rows(self, rows):
        return (self.A_[rows] @ self.A_).toarray()


class Jaccard(LinkPrediction):
    """|N(u) & N(v)| / |N(u) | N(v)|"""

    def score(self, u, v):
        union = len(self.nbrs_[u] | self.nbrs_[v])
        return len(self.nbrs_[u] & self.nbrs_[v]) / union if union else 0.0

    def score_rows(self, rows):
        cn = (self.A_[rows] @ self.A_).toarray()
        union = self.deg_[rows][:, None] + self.deg_[None, :] - cn
        return np.divide(cn, union, out=np.zeros_like(cn), where=union > 0)


class AdamicAdar(LinkPrediction):
    """Sum over common neighbours w of 1 / log(k_w)"""

    def fit(self):
        super().fit()
        # a common neighbour of two distinct nodes has degree >= 2, so log(k) > 0
        self.w_ = np.zeros(self.N)
        ok = self.deg_ >= 2
        self.w_[ok] = 1 / np.log(self.deg_[ok])
        self.Aw_ = self.A_.multiply(self.w_[None, :]).tocsr()
        return self

    def score(self, u, v):
        return sum(self.w_[w] for w in self.nbrs_[u] & self.nbrs_[v])

    def score_rows(self, rows):
        return (self.Aw_[rows] @ self.A_).toarray()


METRICS = {"Common neighbors": CommonNeighbors, "Jaccard": Jaccard, "Adamic/Adar": AdamicAdar}


def remove_edges(edges, f, rng):
    """Split an (m, 2) edge array into (kept, removed), |removed| = f m."""
    p = rng.permutation(len(edges))
    r = int(round(f * len(edges)))
    return edges[p[r:]], edges[p[:r]]


def top_k_pairs(score_rows, A_obs, k, rng, block=512):
    """The k best-scored unordered pairs among ALL pairs not linked in the observed
    graph. Ties are broken at random (common neighbours is integer-valued and Jaccard
    saturates at 1, so breaking ties by node id would bias the result)."""
    n = A_obs.shape[0]
    best_s, best_j, best_p = np.empty(0), np.empty(0), np.empty((0, 2), dtype=np.int64)
    for s in range(0, n, block):
        rows = np.arange(s, min(s + block, n))
        S = np.array(score_rows(rows), dtype=float)
        S[A_obs[rows].toarray() > 0] = -np.inf  # already observed
        S[np.arange(n)[None, :] <= rows[:, None]] = -np.inf  # each pair once, no self-pair
        flat = S.ravel()
        kth = np.partition(flat, len(flat) - k)[len(flat) - k]
        cand = np.flatnonzero((flat >= kth) & np.isfinite(flat))
        best_s = np.r_[best_s, flat[cand]]
        best_j = np.r_[best_j, rng.random(len(cand))]
        best_p = np.r_[best_p, np.stack([rows[cand // n], cand % n], 1)]
        o = np.lexsort((-best_j, -best_s))[:k]
        best_s, best_j, best_p = best_s[o], best_j[o], best_p[o]
    return best_p


def evaluate(score_rows, A_obs, removed, rng, ks=K_VALUES):
    """top@k (= precision@k) and recall@k against the removed edges."""
    n = A_obs.shape[0]
    top = top_k_pairs(score_rows, A_obs, max(ks), rng)
    truth = set((np.sort(removed, 1) @ [n, 1]).tolist())
    hit = np.array([c in truth for c in (top @ [n, 1]).tolist()])
    out = []
    for k in ks:
        tp = int(hit[:k].sum())
        out.append(dict(k=k, tp=tp, precision=tp / k, recall=tp / len(removed)))
    return out


def sample_non_edges(A_full, size, rng):
    """Uniform random pairs that are not linked in the complete graph."""
    n, got = A_full.shape[0], np.empty((0, 2), dtype=np.int64)
    while len(got) < size:
        p = rng.integers(0, n, (2 * size, 2))
        p = p[p[:, 0] != p[:, 1]]
        p = p[np.asarray(A_full[p[:, 0], p[:, 1]]).ravel() == 0]
        got = np.r_[got, p]
    return got[:size]


def auc_ap(pos, neg):
    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    s = np.r_[pos, neg]
    return roc_auc_score(y, s), average_precision_score(y, s)
