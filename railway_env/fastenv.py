"""
Railway maintenance environment: graph-based deterioration model with economies of scale (vectorized simulator).

Model (see the paper, Sections 3-4 and Appendix A):
  * state of section i: condition indicators z_i = (D1, D2) >= 0 (standard deviation of the longitudinal level, mm)
  * initial state: two independent Gaussian processes on the graph (graph Matern kernel), truncated to z >= 0
  * transition: multivariate Student-t with mean k[a] z + mu[a] and scale K = K_point(action, indicator) (.) K_graph,
    truncated to z >= 0 by exact rejection sampling
  * graph Matern kernel on the combinatorial Laplacian, normalized so that the mean marginal variance equals sigma
  * point kernel: Matern-5/2 on (action code, indicator id) with length scales (ls_act, ls_ind)
  * cost: condition penalty Omega when (z1/4)^2.5 + (z2/5)^2.5 > 1, maintenance cost
    node_length * (c_f + c_v / k^beta) for tamping and renewal, k = size of the connected cluster of sections
    executing the same action; the mandatory re-tamping is not charged
  * masks: only do-nothing one step after a renewal, mandatory re-tamping two steps after a renewal, emergency
    renewal at the decision epoch following an exceedance
The model parameters (posterior means of the Bayesian model) are read from configs/env_params.json.

Action codes: 0 do-nothing, 1 re-tamping, 2 tamping, 3 renewal  (paper notation: a0, a2, a1, a3).
"""
import json, os, sys
import numpy as np
import pandas as pd
import networkx as nx
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from sklearn.gaussian_process.kernels import Matern

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
DEFAULT_PARAMS = os.path.join(ROOT, "configs", "env_params.json")
# normalized cost parameters (per metre of track; one section = node_length metres) and safety thresholds
REWARD_ARGS = {"thresholds": [4., 5.], "cost_threshold": 900, "n": 2.5,
               "fixed_cost_tamping": 0.017, "variable_cost_tamping": 0.030, "rate_of_decay_tamping": 0.55,
               "fixed_cost_renewal": 1, "variable_cost_renewal": 3.1, "rate_of_decay_renewal": 0.45}


def posterior_mean_params(params_file=None):
    with open(params_file or DEFAULT_PARAMS) as f:
        return {k: np.array(v) for k, v in json.load(f).items()}


def load_adj(graph_path):
    from railway_env.graph_io import Graph
    return Graph.load_graph_json(graph_path).adj_matrix.values.astype(float)


def graph_matern(eigvals, eigvecs, nu, kappa, sigma):
    S = np.power(eigvals + 2 * nu / kappa / kappa, -nu)
    S = S * (len(eigvals) / S.sum()) * sigma
    return (eigvecs * S) @ eigvecs.T


class FastEnv:
    def __init__(self, graph_json, params=None, reward_args=REWARD_ARGS, max_timesteps=50, node_length=150,
                 seed=0, batch_reject=256, params_file=None):
        self.params = posterior_mean_params(params_file) if params is None else params
        p = self.params
        adj_raw = load_adj(graph_json)
        g_nx = nx.from_numpy_array(adj_raw)
        L = nx.laplacian_matrix(g_nx).todense()
        self.eigvals, self.eigvecs = np.linalg.eigh(np.asarray(L, dtype=float))
        adj = adj_raw.copy(); np.fill_diagonal(adj, 0)
        self.adj = adj
        self.adj_sp = sp.csr_matrix(adj)
        self.N = adj.shape[0]
        self.T = max_timesteps
        self.node_length = node_length
        self.rng = np.random.default_rng(seed)
        self.batch_reject = batch_reject
        ra = reward_args
        self.a_ell, self.b_ell, self.n_ell = ra["thresholds"][0], ra["thresholds"][1], ra["n"]
        self.omega = ra["cost_threshold"]
        self.cost_par = {2: (ra["fixed_cost_tamping"], ra["variable_cost_tamping"], ra["rate_of_decay_tamping"]),
                         3: (ra["fixed_cost_renewal"], ra["variable_cost_renewal"], ra["rate_of_decay_renewal"])}
        # transition kernel pieces
        self.Kv = graph_matern(self.eigvals, self.eigvecs, float(p["nu_g"][0]), float(p["kappa_g"][0]), float(p["sigma_g"][0]))
        self.Kv2 = np.tile(self.Kv, (2, 2))
        pk = Matern(length_scale=[float(p["ls_act"][0]), float(p["ls_ind"][0])], nu=2.5)
        pts = np.array([[a, i] for i in (0, 1) for a in range(4)], dtype=float)   # index = i*4 + a
        self.Ptab = pk(pts)
        self.k = np.stack([p["k_d1"], p["k_d2"]])     # [2, 4]
        self.mu = np.stack([p["mu_d1"], p["mu_d2"]])
        self.df = float(p["nu_d1"][0])
        # initial-state kernels (no jitter)
        self.Kinit = [graph_matern(self.eigvals, self.eigvecs, float(p["nu_g_init_d1"][0]), float(p["kappa_g_init_d1"][0]), float(p["sigma_g_init_d1"][0])),
                      graph_matern(self.eigvals, self.eigvecs, float(p["nu_g_init_d2"][0]), float(p["kappa_g_init_d2"][0]), float(p["sigma_g_init_d2"][0]))]
        self.Linit = [np.linalg.cholesky(K + 0 * np.eye(self.N)) for K in self.Kinit]
        self.mu_init = [float(p["mu_init_d1"][0]), float(p["mu_init_d2"][0])]
        self.stats_reject = []

    # ---------------- covariance ----------------
    def cov(self, actions):
        idx = np.concatenate([actions, actions + 4])          # (action, indicator) code of each of 2N entries
        K = self.Ptab[np.ix_(idx, idx)] * self.Kv2 + 1e-6 * np.eye(2 * self.N)
        K[K < 1e-4] = 0.0
        return K

    # ---------------- sampling ----------------
    def _reject(self, draw_fn):
        tries = 0
        while True:
            X = draw_fn(self.batch_reject)
            ok = np.all(X >= 0.0, axis=1)
            tries += self.batch_reject
            if ok.any():
                i = int(np.argmax(ok))
                self.stats_reject.append(tries - self.batch_reject + i + 1)
                return X[i]

    def _reject_sequential(self, mean, Lc, scale_fn=None, B=20000, block=32):
        """Exact i.i.d. rejection sampling of x = mean + s * Lc g >= 0 (s = scale_fn per candidate, Student-t),
        built block-of-components by block and pruned as soon as one component is negative.
        Equivalent in distribution to drawing full vectors and rejecting (the accepted proposal is the
        first valid one of an i.i.d. sequence)."""
        d = len(mean)
        tried = 0
        while True:
            s = np.ones(B) if scale_fn is None else scale_fn(B)
            G = np.empty((B, d))
            alive = np.arange(B)
            for b0 in range(0, d, block):
                b1 = min(d, b0 + block)
                G[alive, b0:b1] = self.rng.standard_normal((len(alive), b1 - b0))
                X = mean[b0:b1] + s[alive, None] * (G[alive, :b1] @ Lc[b0:b1, :b1].T)
                alive = alive[np.all(X >= 0, axis=1)]
                if len(alive) == 0:
                    break
            if len(alive):
                i = alive[0]
                self.stats_reject.append(tried + i + 1)
                return mean + s[i] * (Lc @ G[i])
            tried += B

    def sample_initial(self):
        zs = []
        for d in range(2):
            Lc, m = self.Linit[d], self.mu_init[d]
            if self.N > 200:
                zs.append(self._reject_sequential(np.full(self.N, m), Lc))
            else:
                zs.append(self._reject(lambda B: m + self.rng.standard_normal((B, self.N)) @ Lc.T))
        return np.stack(zs, axis=1)

    def sample_transition(self, z, actions):
        K = self.cov(actions)
        Lc = np.linalg.cholesky(K)
        mean = np.concatenate([self.k[0, actions] * z[:, 0] + self.mu[0, actions],
                               self.k[1, actions] * z[:, 1] + self.mu[1, actions]])
        df = self.df

        def draw(B):
            g = self.rng.standard_normal((B, 2 * self.N)) @ Lc.T
            w = self.rng.chisquare(df, size=(B, 1)) / df
            return mean + g / np.sqrt(w)
        if self.N > 200:
            x = self._reject_sequential(mean, Lc, scale_fn=lambda B: 1.0 / np.sqrt(self.rng.chisquare(df, size=B) / df),
                                        B=256, block=128)
        else:
            x = self._reject(draw)
        return np.stack([x[:self.N], x[self.N:]], axis=1)

    # ---------------- costs ----------------
    def exceed(self, z):
        return ((z[:, 0] / self.a_ell) ** self.n_ell + (z[:, 1] / self.b_ell) ** self.n_ell) > 1

    def clusters(self, actions, a):
        nodes = np.flatnonzero(actions == a)
        if len(nodes) == 0:
            return nodes, np.array([], int), np.array([], int)
        sub = self.adj_sp[nodes][:, nodes]
        nc, lab = connected_components(sub, directed=False)
        sizes = np.bincount(lab)
        return nodes, lab, sizes

    def action_costs(self, actions):
        cost = np.zeros(self.N)
        info = {}
        for a in (2, 3):
            fix, var, beta = self.cost_par[a]
            nodes, lab, sizes = self.clusters(actions, a)
            if len(nodes):
                k = sizes[lab]
                cost[nodes] = np.round((var / np.power(k, beta) + fix) * self.node_length, 4)
                info[a] = (nodes, lab, sizes)
        return cost, info

    def unit_cost(self, a, k):
        fix, var, beta = self.cost_par[a]
        return (var / np.power(k, beta) + fix) * self.node_length

    def neighborhood_bonus(self, actions, info):
        """difference reward on maintenance cost: sum_{j in C_i \\ i} [r_j - r_j^{(-i)}] (>= 0 = savings given)."""
        bonus = np.zeros(self.N)
        for a, (nodes, lab, sizes) in info.items():
            for c in np.flatnonzero(sizes > 1):
                members = nodes[lab == c]
                k = len(members)
                base = self.unit_cost(a, k)
                sub = self.adj_sp[members][:, members]
                for ii, i in enumerate(members):
                    keep = np.delete(np.arange(k), ii)
                    nc, l2 = connected_components(sub[keep][:, keep], directed=False)
                    k2 = np.bincount(l2)[l2]
                    # r_j - r_j^{(-i)} = -(base) + unit_cost(k_j')  (costs are positive)
                    bonus[i] = np.sum(self.unit_cost(a, k2) - base)
        return bonus

    # ---------------- episode API ----------------
    def reset(self):
        self.t = 0
        self.z = self.sample_initial()
        self.flag = self.exceed(self.z)
        self.ren1 = np.zeros(self.N, bool)
        self.ren2 = np.zeros(self.N, bool)
        return self.z.copy()

    def avail(self):
        av = np.ones((self.N, 4))
        av[:, 1] = 0
        av[self.ren2, :] = 0; av[self.ren2, 1] = 1
        av[self.ren1, :] = 0; av[self.ren1, 0] = 1
        av[self.flag, :] = 0; av[self.flag, 3] = 1
        return av

    def step(self, actions, want_bonus=False):
        actions = np.asarray(actions, dtype=int)
        forced = self.flag.copy()                         # emergency renewals executed at this step
        self.ren2 = self.ren1
        self.ren1 = actions == 3
        self.flag = self.exceed(self.z)                   # flag on z_t (used by next step's mask)
        c_ems = self.omega * self.flag
        c_act, info = self.action_costs(actions)
        r = -(c_ems + c_act)
        out = {"exceed": self.flag.copy(), "forced": forced & (actions == 3), "cost_cond": c_ems, "cost_act": c_act,
               "clusters": info}
        if want_bonus:
            out["bonus"] = self.neighborhood_bonus(actions, info)
        self.z = self.sample_transition(self.z, actions)
        self.t += 1
        return self.z.copy(), r, self.t >= self.T, out
