"""Discussion of questions 4 and 5"""
import numpy as np
import pandas as pd

from fb100 import RESULTS, adjacency, edge_list, load, to_networkx
from link_prediction import METRICS, remove_edges, top_k_pairs


def top_pairs_profile():
    rows = []
    for net in ["Swarthmore42", "MIT8", "Duke14"]:
        A, _ = load(net, lcc=True)
        rng = np.random.default_rng(0)
        kept, _ = remove_edges(edge_list(A), 0.1, rng)
        A_obs = adjacency(kept, A.shape[0])
        G, k = to_networkx(A_obs), np.asarray(A_obs.sum(1)).ravel()
        for name, cls in METRICS.items():
            top = top_k_pairs(cls(G).fit().score_rows, A_obs, 100, rng)
            rows.append(dict(network=net, metric=name, median_degree_top100=np.median(k[top]), median_degree_network=np.median(k)))
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "diag_top_pairs.csv", index=False)
    print(df)


def gender_mixing(net="Duke14", min_known=10):
    A, at = load(net, lcc=True)
    g = at["gender"]
    c1, c2 = (np.asarray(A @ (g == i).astype(float)).ravel() for i in (1, 2))
    ok = c1 + c2 >= min_known
    p = c1[ok] / (c1 + c2)[ok]
    binom = np.sqrt(np.mean(p.mean() * (1 - p.mean()) / (c1 + c2)[ok]))
    df = pd.DataFrame([dict(network=net, sd_observed=p.std(), sd_binomial=binom,
                            share_1_among_friends_of_1=p[g[ok] == 1].mean(), share_1_among_friends_of_2=p[g[ok] == 2].mean())])
    df.to_csv(RESULTS / "diag_gender_mixing.csv", index=False)
    print(df.T)


if __name__ == "__main__":
    top_pairs_profile()
    gender_mixing()
