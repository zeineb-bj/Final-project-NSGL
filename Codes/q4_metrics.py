"""Question 4 (c, d) - evaluate the three topological metrics on 16 networks."""
import argparse
import time

import numpy as np
import pandas as pd

from fb100 import RESULTS, adjacency, edge_list, load, to_networkx
from link_prediction import K_VALUES, METRICS, auc_ap, evaluate, remove_edges, sample_non_edges
from plotstyle import C, INK, MUTED, plt, save

NETS = ["Caltech36", "Reed98", "Haverford76", "Simmons81", "Swarthmore42", "Amherst41", "Bowdoin47",
        "Hamilton46", "Oberlin44", "Wellesley22", "Vassar85", "Rice31", "Brandeis99",
        "Johns Hopkins55", "MIT8", "Duke14"]
FRACTIONS = (0.05, 0.10, 0.15, 0.20)


def run(seeds):
    rows = []
    for net in NETS:
        A, _ = load(net, lcc=True)
        edges, n = edge_list(A), A.shape[0]
        for f in FRACTIONS:
            for seed in range(seeds):
                rng = np.random.default_rng(seed)
                kept, removed = remove_edges(edges, f, rng)
                A_obs = adjacency(kept, n)
                G = to_networkx(A_obs)
                neg = sample_non_edges(A, len(removed), rng)
                chance = len(removed) / (n * (n - 1) / 2 - len(kept))
                for name, cls in METRICS.items():
                    t = time.time()
                    m = cls(G).fit()
                    res = evaluate(m.score_rows, A_obs, removed, rng)
                    dt = time.time() - t
                    auc, _ = auc_ap(m.predict(removed), m.predict(neg))
                    rows += [dict(network=net, n=n, m=len(edges), f=f, seed=seed, metric=name, removed=len(removed),
                                  chance=chance, auc=auc, seconds=dt, **r) for r in res]
        print(net, n, flush=True)
    pd.DataFrame(rows).to_csv(RESULTS / "q4_metrics.csv", index=False)


def report():
    df = pd.read_csv(RESULTS / "q4_metrics.csv")
    a = df.groupby(["network", "n", "f", "metric", "k"], as_index=False).mean(numeric_only=True)
    print(a[a.f == 0.1].pivot_table(index=["n", "network"], columns=["metric", "k"], values="precision").round(2).to_string())
    print(a.pivot_table(index=["f", "metric"], columns="k", values=["precision", "recall"]).round(3).to_string())
    names = list(METRICS)
    ks = list(K_VALUES)
    fig, ax = plt.subplots(2, 4, figsize=(7.8, 4.2), sharex=True, sharey="row")
    for j, f in enumerate(FRACTIONS):
        for r, q in enumerate(["precision", "recall"]):
            for i, m in enumerate(names):
                g = a[(a.f == f) & (a.metric == m)].pivot(index="network", columns="k", values=q)[ks]
                ax[r, j].plot(ks, g.mean(), color=C[i], marker="o", ms=4, label=m)
                se = g.std() / np.sqrt(len(g))
                ax[r, j].fill_between(ks, g.mean() - se, g.mean() + se, color=C[i], alpha=0.15, lw=0)
        ax[0, j].set_title(f"{f:.0%} of edges removed")
        ax[1, j].set_xlabel("k")
        ax[0, j].set_ylim(0, 1)
    ax[0, 0].set_ylabel("top@k = precision@k")
    ax[1, 0].set_ylabel("recall@k")
    fig.legend(*ax[0, 0].get_legend_handles_labels(), loc="outside lower center", ncol=3)
    save(fig, "q4_curves")

    g = a[(a.f == 0.1) & (a.k == 100)].sort_values("n")
    lab = g.drop_duplicates("network")
    fig, ax = plt.subplots(figsize=(7.4, 3.2))
    for i, m in enumerate(names):
        s = g[g.metric == m]
        ax.plot(range(len(s)), s.precision, "o", ms=6, color=C[i], label=m)
    ax.set_xticks(range(len(lab)), [f"{x.rstrip('0123456789')}\n{n}" for x, n in zip(lab.network, lab.n)],
                  fontsize=6.5, rotation=45, ha="right")
    ax.set(ylabel="precision@100", ylim=(0, 1), xlabel="Network (number of nodes)")
    ax.legend(ncol=3, loc="lower right")
    save(fig, "q4_networks")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--report-only", action="store_true")
    a = p.parse_args()
    if not a.report_only:
        run(a.seeds)
    report()
