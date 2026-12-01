"""Policies and common-random-number evaluation on the railway environment."""
import os
import sys

import numpy as np
import yaml

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
for p in (ROOT, os.path.join(ROOT, "epymarl", "src")):
    if p not in sys.path:
        sys.path.insert(0, p)
from railway_env.fastenv import FastEnv  # noqa: E402

TAMP, RENEW, DN = 2, 3, 0


def _respect_mask(a, av):
    bad = av[np.arange(len(a)), a] == 0
    a = a.copy()
    a[bad] = av[bad].argmax(1)          # imposed action (single admissible action)
    return a


class ThresholdPolicy:
    """Tamp a section when D1 > t1 or D2 > t2 (mm); renewals only when imposed by the mask (paper baseline)."""
    def __init__(self, t1=2.0, t2=2.5, name="threshold"):
        self.t1, self.t2, self.name = t1, t2, name

    def act(self, z, av, env):
        a = np.where((z[:, 0] > self.t1) | (z[:, 1] > self.t2), TAMP, DN)
        return _respect_mask(a, av)


class ConstantPolicy:
    def __init__(self, code, name):
        self.code, self.name = code, name

    def act(self, z, av, env):
        return _respect_mask(np.full(len(z), self.code), av)


def load_alg_args(alg, overrides=None):
    cfg = os.path.join(ROOT, "epymarl", "src", "config")
    with open(os.path.join(cfg, "default.yaml")) as f:
        a = yaml.safe_load(f)
    with open(os.path.join(cfg, "algs", f"{alg}.yaml")) as f:
        a.update(yaml.safe_load(f))
    a.update(overrides or {})
    return a


class TorchPolicy:
    """Greedy (argmax of the masked logits) execution of a trained GT or GCN actor on any graph."""
    def __init__(self, alg, weights, graph, n_agents, name=None, overrides=None):
        import torch as th
        from addict import Dict
        th.set_num_threads(1)
        self.th = th
        a = Dict(load_alg_args(alg, overrides))
        a.env_args = {"graph_file_json": graph, "n_obs": 2}
        a.n_agents, a.n_actions, a.use_cuda = n_agents, 4, False
        if a.agent == "actor_gnn":
            from modules.agents.actor_gnn import Actor_GNN
            self.net = Actor_GNN(2, a)
        elif a.agent == "actor_transformer":
            from modules.agents.actor_transformer import Actor_Transformer
            self.net = Actor_Transformer(2, a)
        else:
            raise ValueError(f"{alg}: only the transferable graph agents (gt, gcn) can be evaluated on a new graph")
        self.net.load_state_dict(th.load(weights, map_location="cpu"))
        self.net.eval()
        self.name = name or alg

    def act(self, z, av, env):
        th = self.th
        with th.no_grad():
            logits, _ = self.net(th.tensor(z, dtype=th.float32), None)
        logits = logits.clone()
        logits[th.tensor(av) == 0] = -1e10
        return logits.argmax(-1).numpy()


def run_episode(env, policy, e):
    """Episode e: initial state and transition noise drawn from seeds that depend only on e (common random numbers)."""
    env.rng = np.random.default_rng(1_000_000 + e)
    z = env.reset()
    env.rng = np.random.default_rng(3_000_000 + e)
    R, exc = 0.0, 0
    for t in range(env.T):
        av = env.avail()
        a = policy.act(z, av, env)
        z, r, done, o = env.step(a)
        R += r.sum()
        exc += int(o["exceed"].sum()) if t > 0 else 0
    return R, exc


def evaluate(policies, graph, episodes):
    """Return {policy name: array of episode returns} and exceedances, all policies on the same episodes."""
    env = FastEnv(graph)
    out = {}
    for p in policies:
        res = [run_episode(env, p, e) for e in range(episodes)]
        out[p.name] = (np.array([r for r, _ in res]), np.array([x for _, x in res]))
    return out, env.N
