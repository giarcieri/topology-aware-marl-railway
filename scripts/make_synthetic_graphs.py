"""Generate synthetic railway-like networks (no real data): chains of consecutive track sections that branch at
switches, with planar coordinates. Writes graphs/<name>/graph.json.

  synthetic_train : ~50 sections in several disconnected line segments (like a small training patch)
  synthetic_test  : ~300 sections, one connected network with switches (deployment network for zero-shot transfer)

usage: python scripts/make_synthetic_graphs.py [--seed 0]
"""
import argparse
import os
import sys

import networkx as nx
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from railway_env.graph_io import Graph  # noqa: E402

SECTION_KM = 0.15


class Builder:
    def __init__(self, rng):
        self.rng, self.xy, self.edges = rng, [], []

    def line(self, n, start=None, heading=None, attach=None):
        """Add a chain of n sections; if `attach` is a node index, the chain starts from that node (a switch)."""
        if attach is not None:
            x, y = self.xy[attach]
        else:
            x, y = start
        h = self.rng.uniform(0, 2 * np.pi) if heading is None else heading
        prev = attach
        for _ in range(n):
            h += self.rng.normal(0, 0.08)
            x, y = x + SECTION_KM * np.cos(h), y + SECTION_KM * np.sin(h)
            self.xy.append((x, y))
            i = len(self.xy) - 1
            if prev is not None:
                self.edges.append((prev, i))
            prev = i
        return h

    def graph(self, name):
        n = len(self.xy)
        A = np.zeros((n, n))
        for i, j in self.edges:
            A[i, j] = A[j, i] = 1
        xy = np.array(self.xy)
        return Graph(A, xy[:, 0], xy[:, 1], name)


def train_graph(rng, target=50):
    b = Builder(rng)
    while len(b.xy) < target:
        n = int(rng.integers(3, 12))
        n = min(n, target - len(b.xy))
        b.line(n, start=rng.uniform(0, 15, 2))
    return b.graph("synthetic_train")


def test_graph(rng, target=300, branch_prob=0.9):
    b = Builder(rng)
    h = b.line(60, start=(0.0, 0.0), heading=0.0)                 # main line
    deg = lambda: np.bincount(np.array(b.edges).ravel(), minlength=len(b.xy))
    while len(b.xy) < target:
        d = deg()
        cand = np.flatnonzero(d == 2) if rng.random() < branch_prob else np.flatnonzero(d == 1)
        node = int(rng.choice(cand))
        n = min(int(rng.integers(3, 12)), target - len(b.xy))
        base = np.arctan2(*(np.subtract(b.xy[node], b.xy[max(0, node - 1)])[::-1]))
        b.line(n, attach=node, heading=base + rng.choice([-1, 1]) * rng.uniform(0.3, 0.8))
    return b.graph("synthetic_test")


def describe(g):
    G = nx.from_numpy_array(g.adj_matrix.values)
    deg = np.array([d for _, d in G.degree()])
    return (f"{g.name}: {G.number_of_nodes()} sections, {G.number_of_edges()} connections, "
            f"{nx.number_connected_components(G)} components, {100 * np.mean(deg >= 3):.0f}% at switches")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    for g in (train_graph(rng), test_graph(rng)):
        g.save(os.path.join(ROOT, "graphs", g.name))
        print(describe(g))
