"""Question 6 - what organises friendship groups inside a class year?

Hypothesis: dorm is the main organiser for newly arrived students (class of 2009, who
enrolled around the September 2005 snapshot); its role declines, and that of the major
grows, with each year spent on campus.

For each university and class year 2006-2009 we take the subgraph of the students of that
class, detect communities and measure their adjusted mutual information (AMI) with dorm
and with major. AMI is 0 on average for unrelated partitions whatever the number and size
of groups, so dorm and major (very different numbers of categories) are comparable.
"""
import random
import sys

import igraph as ig
import leidenalg
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import wilcoxon
from sklearn.metrics import adjusted_mutual_info_score as ami

from fb100 import RESULTS, list_networks, load
from plotstyle import C, INK, plt, save
from q3_assortativity import categorical_assortativity

SELECTED = {"Caltech36": "Caltech", "Rice31": "Rice", "Johns Hopkins55": "Johns Hopkins",
            "MIT8": "MIT", "Duke14": "Duke", "UNC28": "UNC"}
COHORTS = [2009, 2008, 2007, 2006]
ALGOS = ["Leiden", "Louvain", "Label propagation"]


def to_igraph(A):
    U = sp.triu(A, k=1).tocoo()
    return ig.Graph(n=A.shape[0], edges=np.stack([U.row, U.col], 1).tolist())


def communities(g, algo, seed):
    if algo == "Leiden":
        return leidenalg.find_partition(g, leidenalg.ModularityVertexPartition, seed=seed).membership
    random.seed(seed)
    ig.set_random_number_generator(random)
    p = g.community_multilevel() if algo == "Louvain" else g.community_label_propagation()
    return p.membership


def agreement(member, x):
    """AMI over the nodes whose attribute is known."""
    ok = x != 0
    return ami(x[ok], np.asarray(member)[ok]) if ok.sum() > 30 else np.nan


def null_agreement(member, x, rng, reps=100):
    ok = x != 0
    x, m = x[ok], np.asarray(member)[ok]
    s = [ami(rng.permutation(x), m) for _ in range(reps)]
    return np.mean(s), np.std(s)


def analyse(net, algos, seeds, null=False):
    A, at = load(net, lcc=True)
    rows = []
    for c in COHORTS:
        sel = np.flatnonzero((at["year"] == c) & (at["student_fac"] == 1))
        if len(sel) < 100:
            continue
        g = to_igraph(A[sel][:, sel])
        keep = np.array(max(g.connected_components(), key=len))
        g = g.induced_subgraph(keep.tolist())
        at_c = {k: v[sel][keep] for k, v in at.items()}
        A_c = A[sel][:, sel][keep][:, keep]  # algorithm-free check: assortativity inside the cohort
        r_attr = {"r_" + a: categorical_assortativity(A_c, at_c[col])
                  for a, col in (("dorm", "dorm"), ("major", "major_index"), ("high_school", "high_school"))}
        for algo in algos:
            for s in range(seeds):
                m = communities(g, algo, s)
                r = dict(network=net, cohort=c, algorithm=algo, seed=s, n=len(keep), mean_degree=2 * g.ecount() / len(keep),
                         communities=len(set(m)), modularity=g.modularity(m),
                         dorm=agreement(m, at_c["dorm"]), major=agreement(m, at_c["major_index"]),
                         dorm_known=(at_c["dorm"] != 0).mean(), major_known=(at_c["major_index"] != 0).mean(),
                         high_school=agreement(m, at_c["high_school"]), **r_attr)
                if null and s == 0:
                    rng = np.random.default_rng(0)
                    for a, col in (("dorm", "dorm"), ("major", "major_index")):
                        r[a + "_null_mean"], r[a + "_null_sd"] = null_agreement(m, at_c[col], rng)
                rows.append(r)
    return rows


def whole_network(net):
    A, at = load(net, lcc=True)
    m = communities(to_igraph(A), "Leiden", 0)
    return dict(network=net, n=A.shape[0], communities=len(set(m)), **{k: agreement(m, at[c]) for k, c in
                (("year", "year"), ("dorm", "dorm"), ("major", "major_index"), ("gender", "gender"))})


def main():
    sel = pd.DataFrame([r for net in SELECTED for r in analyse(net, ALGOS, 5, null=True)])
    sel.to_csv(RESULTS / "q6_selected.csv", index=False)
    pd.DataFrame([whole_network(n) for n in SELECTED]).to_csv(RESULTS / "q6_whole.csv", index=False)
    pd.DataFrame([r for net in list_networks() for r in analyse(net, ["Leiden"], 1)]).to_csv(RESULTS / "q6_all.csv", index=False)


def report():
    sel, al = pd.read_csv(RESULTS / "q6_selected.csv"), pd.read_csv(RESULTS / "q6_all.csv")
    print(pd.read_csv(RESULTS / "q6_whole.csv").round(3).to_string())
    m = sel.groupby(["network", "cohort", "algorithm"]).mean(numeric_only=True).reset_index()
    print(m[m.algorithm == "Leiden"].round(3).to_string())
    print(m.pivot_table(index="algorithm", columns="cohort", values=["dorm", "major", "communities"]).round(3).to_string())
    print(al.groupby("cohort")[["dorm", "major", "high_school", "r_dorm", "r_major", "r_high_school", "dorm_known", "major_known"]].median().round(3).to_string())
    for a in ["dorm", "major", "high_school", "r_dorm", "r_major", "r_high_school"]:
        p = al.pivot(index="network", columns="cohort", values=a)[[2009, 2006]].dropna()
        d = p[2009] - p[2006]
        print(a, "2009 vs 2006: n", len(p), "2009 larger in", (d > 0).sum(), "median diff %.3f" % d.median(), "Wilcoxon p", wilcoxon(d).pvalue)

    fig, ax = plt.subplots(1, 6, figsize=(7.8, 2.3), sharey=True)
    x = range(4)
    for i, (net, lab) in enumerate(SELECTED.items()):
        for j, a in enumerate(["dorm", "major", "high_school"]):
            g = m[(m.network == net) & (m.algorithm == "Leiden")].set_index("cohort").reindex(COHORTS)
            ax[i].plot(x, g[a], color=C[j], marker="o", ms=5, label=a.capitalize().replace('_', ' '))
        ax[i].axhline(0, color=INK, lw=0.8, ls="--")
        ax[i].set(title=lab, ylim=(-0.05, 1), xlabel="Class")
        ax[i].set_xticks(x, ["'09", "'08", "'07", "'06"])
    ax[0].set_ylabel("AMI with Leiden communities")
    fig.legend(*ax[0].get_legend_handles_labels(), loc="outside lower center", ncol=3)
    save(fig, "q6_selected")

    f = al[al.cohort == 2009]
    print("first-years: high school beats dorm in", (f.high_school > f.dorm).sum(), "of", len(f), "| cohort size there (median)",
          f[f.high_school > f.dorm].n.median(), "elsewhere", f[f.high_school <= f.dorm].n.median())
    print("Spearman high-school AMI vs size %.2f, vs dorm AMI %.2f" % (f.high_school.corr(f.n, method="spearman"),
                                                                     f.high_school.corr(f.dorm, method="spearman")))

    fig, ax = plt.subplots(1, 3, figsize=(7.8, 2.6), sharey=True)
    for j, a in enumerate(["dorm", "major", "high_school"]):
        d = [al[al.cohort == c][a].dropna() for c in COHORTS]
        rng = np.random.default_rng(0)
        for i, v in enumerate(d):
            ax[j].scatter(i + rng.uniform(-0.18, 0.18, len(v)), v, s=9, color=C[j], alpha=0.45, linewidths=0)
            ax[j].plot([i - 0.3, i + 0.3], [v.median()] * 2, color=INK, lw=2)
        ax[j].set_xticks(x, ["2009\n(new)", "2008", "2007", "2006\n(senior)"])
        ax[j].set(title=f"{a.capitalize().replace('_', ' ')} (bar = median)", xlabel="Class year")
        ax[j].axhline(0, color=INK, lw=0.8, ls="--")
    ax[0].set_ylabel("AMI with Leiden communities")
    save(fig, "q6_all")


if __name__ == "__main__":
    if "--report-only" not in sys.argv:
        main()
    report()
