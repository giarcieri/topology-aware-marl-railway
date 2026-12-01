"""Zero-shot transfer: evaluate trained graph agents on a (larger, unseen) graph against the threshold policy,
on common test episodes.

usage: python scripts/evaluate_transfer.py --graph graphs/synthetic_test --episodes 20 \
           --agent gt:results/models/<run>/<step>/agent.th [--agent gcn:...]
"""
import argparse
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from railway_env.policies import ConstantPolicy, ThresholdPolicy, TorchPolicy, evaluate  # noqa: E402
from railway_env.graph_io import Graph  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--graph", default="graphs/synthetic_test")
ap.add_argument("--episodes", type=int, default=20)
ap.add_argument("--agent", action="append", default=[], help="alg:path/to/agent.th (alg = gt or gcn)")
a = ap.parse_args()
graph = os.path.join(ROOT, a.graph) if not os.path.isabs(a.graph) else a.graph
n = Graph.load_graph_json(graph).adj_matrix.shape[0]
pols = [ThresholdPolicy(), ConstantPolicy(2, "only_tamping")]
for spec in a.agent:
    alg, w = spec.split(":", 1)
    pols.append(TorchPolicy(alg, w, graph, n, name=f"{alg} ({os.path.basename(os.path.dirname(os.path.dirname(w)))})"))
res, N = evaluate(pols, graph, a.episodes)
base = res["threshold"][0]
print(f"graph {a.graph}: {N} sections, {a.episodes} common test episodes")
print(f"{'policy':45s} {'return':>12s} {'vs threshold':>14s} {'exceed./100 sect.':>18s}")
for k, (r, x) in res.items():
    d = r - base
    print(f"{k:45s} {r.mean():12.0f} {d.mean():+10.0f} ± {d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else 0:<6.0f}"
          f" {100 * x.mean() / N:10.2f}")
