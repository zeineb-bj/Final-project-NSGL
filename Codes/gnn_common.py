"""Building blocks shared by the link-prediction and node-classification GNNs."""
import warnings

import numpy as np
import scipy.sparse as sp
import torch

warnings.filterwarnings("ignore", message="Sparse")


def to_torch(M):
    M = sp.csr_matrix(M).astype(np.float32)
    M.sort_indices()
    return torch.sparse_csr_tensor(torch.from_numpy(M.indptr.astype(np.int64)),
                                   torch.from_numpy(M.indices.astype(np.int64)),
                                   torch.from_numpy(M.data), M.shape)


def normalized_adjacency(A, self_loops=True):
    """Kipf & Welling's D^-1/2 (A + I) D^-1/2."""
    if self_loops:
        A = A + sp.identity(A.shape[0], format="csr")
    d = np.asarray(A.sum(1)).ravel()
    w = np.divide(1, np.sqrt(d), out=np.zeros_like(d), where=d > 0)
    return (sp.diags(w) @ A @ sp.diags(w)).tocsr()


def one_hot(columns, min_count=1):
    """Sparse one-hot encoding of integer attributes. A missing value (0) gives an
    all-zero block. Categories seen fewer than min_count times are ignored."""
    blocks = []
    for x in columns:
        vals, cnt = np.unique(x[x != 0], return_counts=True)
        vals = vals[cnt >= min_count]
        i = np.flatnonzero(np.isin(x, vals))
        j = np.searchsorted(vals, x[i])
        blocks.append(sp.coo_matrix((np.ones(len(i)), (i, j)), shape=(len(x), len(vals))))
    return sp.hstack(blocks).tocsr()


class _SpMM(torch.autograd.Function):
    """Sparse-dense product with an explicit transpose for the backward pass.
    PyTorch's own CSR backward is much slower on CPU."""

    @staticmethod
    def forward(ctx, M, Mt, H):
        ctx.Mt = Mt
        return M @ H

    @staticmethod
    def backward(ctx, g):
        return None, None, ctx.Mt @ g


class SparseOp:
    """Constant sparse matrix usable as `op @ H` with H requiring gradients."""

    def __init__(self, M, symmetric=False):
        self.M = to_torch(M)
        self.Mt = self.M if symmetric else to_torch(sp.csr_matrix(M).T)
        self.shape = M.shape

    def __matmul__(self, H):
        return _SpMM.apply(self.M, self.Mt, H)
