"""Cross-checks of our implementations against networkx (used here ONLY as an oracle).
Run with:  python -m pytest tests -q"""
import sys
from pathlib import Path

import networkx as nx
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Codes"))
from fb100 import adjacency, load, to_networkx
from link_prediction import METRICS, evaluate, top_k_pairs
from q2_structure import clustering
from q3_assortativity import categorical_assortativity, degree_assortativity

G = nx.powerlaw_cluster_graph(150, 5, 0.4, seed=1)
ORACLE = {"Jaccard": nx.jaccard_coefficient, "Adamic/Adar": nx.adamic_adar_index}


@pytest.mark.parametrize("name", list(METRICS))
def test_metric(name):
    m = METRICS[name](G).fit()
    pairs = list(nx.non_edges(G))
    s = m.predict(pairs)
    S = m.score_rows(np.arange(len(G)))
    assert np.allclose(s, [S[u, v] for u, v in pairs])
    ref = ([len(list(nx.common_neighbors(G, u, v))) for u, v in pairs] if name not in ORACLE
           else [p for _, _, p in ORACLE[name](G, pairs)])
    assert np.allclose(s, ref)


def test_top_k_is_the_exact_top_k():
    m = METRICS["Adamic/Adar"](G).fit()
    A = nx.to_scipy_sparse_array(G, format="csr", dtype=float)
    top = top_k_pairs(m.score_rows, A, 40, np.random.default_rng(0), block=17)
    assert len({tuple(p) for p in top}) == 40 and not any(G.has_edge(*p) for p in top)
    allp = np.sort(m.predict(list(nx.non_edges(G))))[::-1][:40]
    assert np.allclose(m.predict(top), allp)


def test_perfect_predictor():
    full = np.array([(i, j) for i in range(12) for j in range(i + 1, 12)])
    A = adjacency(full[:-10], 12)
    P = adjacency(full[-10:], 12).toarray()
    r = evaluate(lambda rows: P[rows], A, full[-10:], np.random.default_rng(0), ks=(5, 10))
    assert r[0]["precision"] == 1 and r[0]["recall"] == 0.5 and r[1]["recall"] == 1


def test_structure_and_assortativity():
    A, at = load("Caltech36")
    H = to_networkx(A)
    cg, cl, _ = clustering(A)
    assert np.isclose(cg, nx.transitivity(H)) and np.isclose(cl.mean(), nx.average_clustering(H))
    assert np.isclose(degree_assortativity(A), nx.degree_assortativity_coefficient(H))
    nx.set_node_attributes(H, {i: int(d) for i, d in enumerate(at["dorm"])}, "dorm")
    assert np.isclose(categorical_assortativity(A, at["dorm"], drop_missing=False),
                      nx.attribute_assortativity_coefficient(H, "dorm"))
    K = H.subgraph(np.flatnonzero(at["dorm"]).tolist())
    assert np.isclose(categorical_assortativity(A, at["dorm"]), nx.attribute_assortativity_coefficient(K, "dorm"))


def test_gnn_building_blocks():
    import torch
    from gnn_common import SparseOp, normalized_adjacency, one_hot
    from q4_gnn import VARIANTS, LinkGNN, score_functions
    A = nx.to_scipy_sparse_array(G, format="csr", dtype=float)
    # custom sparse product: same value and gradient as the dense product
    op, M = SparseOp(A[:40]), torch.tensor(A[:40].toarray(), dtype=torch.float32)
    H1 = torch.randn(150, 3, requires_grad=True)
    H2 = H1.detach().clone().requires_grad_()
    ((op @ H1) ** 2).sum().backward(); ((M @ H2) ** 2).sum().backward()
    assert torch.allclose(H1.grad, H2.grad, rtol=1e-4)
    # the all-pairs scorer agrees with the pair scorer and is symmetric
    X = SparseOp(one_hot([np.arange(150) % 7]))
    for v in VARIANTS.values():
        rows, pairs = score_functions(LinkGNN(150, X.shape[1], **v).eval(), A.tocsr(), X)
        S = rows(np.arange(150))
        p = np.array([(3, 77), (100, 5)])
        assert np.allclose(S[p[:, 0], p[:, 1]], pairs(p), atol=1e-4) and np.allclose(S, S.T, atol=1e-4)
