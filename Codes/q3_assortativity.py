"""Question 3 - assortativity of five vertex attributes on the 100 networks."""
import numpy as np
import pandas as pd

from fb100 import RESULTS, list_networks, load
from plotstyle import C, INK, plt, save

ATTR = {"status": "student_fac", "major": "major_index", "degree": None, "dorm": "dorm", "gender": "gender"}
TITLE = {"status": "Student/faculty status", "major": "Major", "degree": "Vertex degree", "dorm": "Dorm", "gender": "Gender"}


def categorical_assortativity(A, x, drop_missing=True):
    """Newman's r = (tr e - sum a^2) / (1 - sum a^2). Edges with a missing (0) endpoint
    are dropped unless drop_missing is False (0 is then an ordinary category)."""
    E = A.tocoo()  # both directions
    u, v = x[E.row], x[E.col]
    if drop_missing:
        ok = (u != 0) & (v != 0)
        u, v = u[ok], v[ok]
    a2 = ((np.bincount(u) / len(u)) ** 2).sum()
    return ((u == v).mean() - a2) / (1 - a2)


def degree_assortativity(A):
    k = np.asarray(A.sum(1)).ravel()
    E = A.tocoo()
    return np.corrcoef(k[E.row], k[E.col])[0, 1]


def main():
    rows = []
    for net in list_networks():
        A, at = load(net)
        row = dict(network=net, n=A.shape[0], m=A.nnz // 2, degree=degree_assortativity(A))
        for name, col in ATTR.items():
            if col:
                row[name] = categorical_assortativity(A, at[col])
                row[name + "_with_missing"] = categorical_assortativity(A, at[col], drop_missing=False)
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "q3_assortativity.csv", index=False)
    s = df[list(ATTR)].agg(["mean", "std", "min", "median", "max"]).T
    s["n_positive"] = (df[list(ATTR)] > 0).sum()
    s["spearman_with_n"] = [df[a].corr(df.n, method="spearman") for a in ATTR]
    s["mean_with_missing"] = [df.get(a + "_with_missing", df[a]).mean() for a in ATTR]
    s.to_csv(RESULTS / "q3_summary.csv")
    print(s.round(3))

    fig, ax = plt.subplots(5, 2, figsize=(7.6, 10.2))
    for i, a in enumerate(ATTR):
        lo, hi = min(df[a].min(), 0), max(df[a].max(), 0)
        pad = 0.12 * (hi - lo)
        ax[i, 0].scatter(df.n, df[a], s=18, color=C[0], edgecolor="white", linewidth=0.5)
        ax[i, 0].axhline(0, color=INK, ls="--", lw=1)
        ax[i, 0].set(xscale="log", xlim=(500, 60000), ylim=(lo - pad, hi + pad), title=TITLE[a], ylabel="Assortativity")
        ax[i, 1].hist(df[a], bins=np.linspace(lo - pad / 2, hi + pad / 2, 26), color=C[0], edgecolor="white", linewidth=0.8)
        ax[i, 1].axvline(0, color=INK, ls="--", lw=1)
        ax[i, 1].set(xlim=(lo - pad, hi + pad), title=TITLE[a], ylabel="Networks")
        ax[i, 1].yaxis.set_major_locator(plt.MaxNLocator(5, integer=True))
    ax[4, 0].set_xlabel("Network size n (log scale)")
    ax[4, 1].set_xlabel("Assortativity")
    save(fig, "q3_assortativity")


if __name__ == "__main__":
    main()
