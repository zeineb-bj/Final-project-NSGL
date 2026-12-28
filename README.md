# NET 4103/7431 - Final project: Facebook100

Code for the final project of *Network Science and Graph Learning*.

## Setup

```bash
uv venv && source .venv/bin/activate
uv pip install -r requirements.txt
```

The dataset is **not** in the repository (too large). Unzip `fb100_gml.zip` into `data/`, so that
`data/fb100_gml/Caltech36.gml` exists. The first read of each network creates a fast cache in `data/cache/`.

## Run

Run every command from the root of the repository.

| Question | Command | 
|---|---|---|
| 2 - degree, clustering, density | `python Codes/q2_structure.py` |
| 3 - assortativity, 100 networks | `python Codes/q3_assortativity.py` |
| 4c, d - topological link prediction, 16 networks | `python Codes/q4_metrics.py` |
| 4e - GNN link prediction, 4 networks | `python Codes/q4_gnn.py` |
| 5 - GCN node classification, Duke | `python Codes/q5_gcn.py` |
| 6 - community detection | `python Codes/q6_communities.py` |
| Measurements quoted in the discussion | `python Codes/diagnostics.py` |
| Tests | `python -m pytest tests -q` |

`q4_metrics.py`, `q4_gnn.py`, `q5_gcn.py` and `q6_communities.py` accept `--report-only`: figures are
rebuilt from the saved CSV files without recomputing. Quick trial: `python Codes/q4_gnn.py --nets Caltech36 --seeds 1`
(this overwrites `results/q4_gnn_Caltech36.csv`).

## Layout

- `Codes/fb100.py` - GML loading, cache, largest connected component
- `Codes/link_prediction.py` - `LinkPrediction` base class, the three metrics, evaluation protocol
- `Codes/gnn_common.py` - sparse operations shared by the GNNs
- `Codes/q*.py` - one script per question
- `results/` - raw results (CSV)
- `figures/` - created by the scripts
- `tests/` - checks against networkx, used only as a reference
