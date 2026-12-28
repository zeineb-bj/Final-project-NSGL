"""Question 2 - degree distributions, clustering and density of three networks (LCC)."""
import numpy as np
import pandas as pd
from scipy.sparse.csgraph import shortest_path

from fb100 import RESULTS, load
from plotstyle import C, MUTED, plt, save

NETS = {"Caltech36": "Caltech", "MIT8": "MIT", "Johns Hopkins55": "Johns Hopkins"}


def clustering(A):
    """Return (global C, local C_i, degrees). C_i = 0 when degree < 2."""
    k = np.asarray(A.sum(1)).ravel()
    closed = np.asarray((A @ A).multiply(A).sum(1)).ravel()  # 2 x triangles through i
    wedges = k * (k - 1)
    local = np.divide(closed, wedges, out=np.zeros_like(closed), where=wedges > 0)
    return closed.sum() / wedges.sum(), local, k


def config_model_clustering(k):
    """Expected clustering of a random graph with the same degree sequence."""
    return ((k**2).mean() - k.mean()) ** 2 / (len(k) * k.mean() ** 3)


def path_lengths(A, block=256):
    """Mean shortest-path length and diameter of a connected graph (exact)."""
    n, total, longest = A.shape[0], 0.0, 0
    for s in range(0, n, block):
        D = shortest_path(A, unweighted=True, indices=np.arange(s, min(s + block, n)))
        total, longest = total + D.sum(), max(longest, D.max())
    return total / (n * (n - 1)), int(longest)


def main():
    rows, data = [], {}
    for net, label in NETS.items():
        A, _ = load(net, lcc=True)
        n, m = A.shape[0], A.nnz // 2
        cg, cl, k = clustering(A)
        data[label] = (k, cl)
        rho = pd.Series(k[k > 1]).corr(pd.Series(cl[k > 1]), method="spearman")
        mean_path, diameter = path_lengths(A)
        rows.append(dict(network=label, mean_path=mean_path, diameter=diameter, n=n, m=m, mean_degree=k.mean(), median_degree=np.median(k),
                         max_degree=int(k.max()), degree_cv=k.std() / k.mean(), density=2 * m / (n * (n - 1)),
                         global_clustering=cg, mean_local_clustering=cl.mean(),
                         config_model_clustering=config_model_clustering(k), spearman_k_c=rho))
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "q2_summary.csv", index=False)
    print(df.T)

    fig, ax = plt.subplots(1, 4, figsize=(7.8, 2.3))
    for i, (label, (k, _)) in enumerate(data.items()):
        ax[i].hist(k, bins=50, color=C[i], edgecolor="white", linewidth=0.3)
        ax[i].axvline(k.mean(), color=MUTED, ls="--", lw=1)
        ax[i].set(title=label, xlabel="Degree k", ylabel="Number of nodes" if i == 0 else "")
        ax[i].text(k.mean(), ax[i].get_ylim()[1] * 0.95, f" mean {k.mean():.0f}", color=MUTED, fontsize=8)
        s = np.sort(k)
        ax[3].loglog(s, 1 - np.arange(len(s)) / len(s), color=C[i], label=label)
    ax[3].set(title="Complementary CDF", xlabel="Degree k", ylabel="P(K ≥ k)")
    ax[3].legend(loc="lower left")
    save(fig, "q2_degree")

    fig, ax = plt.subplots(1, 3, figsize=(7.8, 2.7), sharey=True)
    for i, (label, (k, c)) in enumerate(data.items()):
        ax[i].scatter(k, c, s=7, color=C[i], alpha=0.3, linewidths=0)
        edges = np.unique(np.geomspace(2, k.max() + 1, 14).astype(int))
        b = np.digitize(k, edges)
        pts = [(np.median(k[b == j]), c[b == j].mean()) for j in range(1, len(edges)) if (b == j).sum() >= 5]
        ax[i].plot(*zip(*pts), color="#0b0b0b", lw=1.6, marker="o", ms=3.5, label="binned mean")
        ax[i].set(title=label, xlabel="Degree k", xscale="log")
    ax[0].set_ylabel("Local clustering coefficient")
    ax[0].legend()
    save(fig, "q2_degree_clustering")


if __name__ == "__main__":
    main()
