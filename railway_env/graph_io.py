"""Graph input format of the repository.

A graph is a directory containing `graph.json` with
    {"name": ..., "x": [...], "y": [...], "edges": [[i, j], ...]}
where node i is a track section, (x[i], y[i]) are planar coordinates of the section (any unit; they only enter
standardized static features), and `edges` lists the undirected connections between consecutive sections.

`Graph.load_graph_json(path)` returns an object with the two attributes used by the agents and the simulator:
`adj_matrix` (pandas DataFrame, N x N, 0/1) and `bins_df` (DataFrame with columns `lat`, `lon` holding y and x).
"""
import json
import os

import numpy as np
import pandas as pd


class Graph:
    def __init__(self, adj, x, y, name=""):
        n = adj.shape[0]
        self.name = name
        self.adj_matrix = pd.DataFrame(adj, index=range(n), columns=range(n))
        self.bins_df = pd.DataFrame({"lat": np.asarray(y, float), "lon": np.asarray(x, float)})

    @staticmethod
    def load_graph_json(path):
        f = path if path.endswith(".json") else os.path.join(path, "graph.json")
        with open(f) as fh:
            g = json.load(fh)
        n = len(g["x"])
        adj = np.zeros((n, n))
        for i, j in g["edges"]:
            adj[i, j] = adj[j, i] = 1.0
        return Graph(adj, g["x"], g["y"], g.get("name", ""))

    def save(self, path):
        os.makedirs(path, exist_ok=True)
        a = self.adj_matrix.values
        edges = [[int(i), int(j)] for i, j in zip(*np.nonzero(np.triu(a, 1)))]
        with open(os.path.join(path, "graph.json"), "w") as fh:
            json.dump({"name": self.name, "x": self.bins_df["lon"].tolist(), "y": self.bins_df["lat"].tolist(),
                       "edges": edges}, fh)
