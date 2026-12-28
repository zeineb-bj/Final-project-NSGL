"""Loading utilities for the Facebook100 GML files.

networkx.read_gml needs several minutes and a lot of memory on the largest
networks, so the (very regular) files are parsed with regular expressions and
cached as compressed numpy arrays.

Missing attribute values are coded 0 in the dataset.
"""
import os
import re
from pathlib import Path

import networkx as nx
import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get("FB100_DIR", ROOT / "data" / "fb100_gml"))
CACHE_DIR = Path(os.environ.get("FB100_CACHE", ROOT / "data" / "cache"))
RESULTS, FIGURES = ROOT / "results", ROOT / "figures"
ATTRS = ["student_fac", "gender", "major_index", "second_major", "dorm", "year", "high_school"]


def list_networks():
    return sorted(p.stem for p in DATA_DIR.glob("*.gml"))


def _ints(pattern, raw):
    return np.array(re.findall(pattern, raw), dtype=np.int64)


def load(name, lcc=False):
    """Return (A, attrs): a symmetric 0/1 CSR adjacency matrix without
    self-loops, and a dict attribute -> integer array."""
    cache = CACHE_DIR / f"{name}.npz"
    if not cache.exists():
        raw = (DATA_DIR / f"{name}.gml").read_bytes()
        cut = raw.find(b"edge [")
        head, tail = raw[:cut], raw[cut:]
        ids = _ints(rb"\n    id (\d+)", head)
        n = len(ids)
        assert np.array_equal(ids, np.arange(n)), "node ids are not 0..n-1"
        out = {a: _ints(rb"\n    %s (-?\d+)" % a.encode(), head) for a in ATTRS}
        assert all(len(v) == n for v in out.values()), "attribute missing on a node"
        out["edges"] = np.stack([_ints(rb"source (\d+)", tail), _ints(rb"target (\d+)", tail)]).astype(np.int32)
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, **out)
    z = np.load(cache)
    attrs = {a: z[a] for a in ATTRS}
    n = len(attrs["gender"])
    A = adjacency(z["edges"].T, n)
    if lcc:
        _, lab = connected_components(A, directed=False)
        keep = np.flatnonzero(lab == np.bincount(lab).argmax())
        A = A[keep][:, keep]
        attrs = {a: v[keep] for a, v in attrs.items()}
    return A, attrs


def adjacency(edges, n):
    """Simple undirected adjacency matrix from an (m, 2) array of edges."""
    u, v = edges[:, 0], edges[:, 1]
    keep = u != v
    u, v = u[keep], v[keep]
    A = sp.coo_matrix((np.ones(2 * len(u)), (np.r_[u, v], np.r_[v, u])), shape=(n, n)).tocsr()
    A.data[:] = 1.0  # collapse possible multi-edges
    return A


def edge_list(A):
    """(m, 2) array with u < v."""
    U = sp.triu(A, k=1).tocoo()
    return np.stack([U.row, U.col], axis=1).astype(np.int64)


def to_networkx(A):
    return nx.from_scipy_sparse_array(sp.csr_array(A.astype(int)))
