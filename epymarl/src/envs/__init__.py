"""Environment registry: only the railway maintenance environment (railway_env.FastEnv) is registered."""
import os
import sys
from functools import partial

import numpy as np

from .multiagentenv import MultiAgentEnv

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
from railway_env.fastenv import FastEnv  # noqa: E402


def env_fn(env, **kwargs) -> MultiAgentEnv:
    return env(**kwargs)


REGISTRY = {}


class RailwayEnvWrapper(MultiAgentEnv):
    """One agent per track section. Observation of an agent: its two condition indicators (D1, D2).

    reward_mode: "local"        - per-section reward (default, used in the paper);
                 "global"       - every agent receives r_t / N;
                 "neighborhood" - local reward + difference reward on the maintenance cost of the cluster partners.
    """

    def __init__(self, graph_file_json, rewards_args, max_timesteps=50, node_length=150, params_file=None,
                 n_actions=4, n_obs=2, sum_rewards=False, seed=None, reward_mode="local", **unused):
        params_file = params_file if params_file is None or os.path.isabs(params_file) else os.path.join(_ROOT, params_file)
        graph = graph_file_json if os.path.isabs(graph_file_json) else os.path.join(_ROOT, graph_file_json)
        self.env = FastEnv(graph, params_file=params_file, reward_args=rewards_args, max_timesteps=max_timesteps,
                           node_length=node_length, seed=seed if seed is not None else 0)
        self.n_agents = self.env.N
        self.episode_limit = max_timesteps
        self.reward_mode = reward_mode
        self.sum_rewards = sum_rewards
        self._obs = None

    def step(self, actions):
        actions = np.asarray([int(a) for a in actions])
        self._obs, r, done, info = self.env.step(actions, want_bonus=(self.reward_mode == "neighborhood"))
        if self.reward_mode == "global":
            r = np.full(self.n_agents, r.sum() / self.n_agents)
        elif self.reward_mode == "neighborhood":
            r = r + info["bonus"]
        info_out = {"true_global_reward": float(info["cost_cond"].sum() * -1 - info["cost_act"].sum())}
        if self.sum_rewards:
            return float(r.sum()), done, info_out
        return r, done, info_out

    def get_obs(self):
        return [o for o in self._obs]

    def get_obs_agent(self, agent_id):
        return self._obs[agent_id]

    def get_obs_size(self):
        return 2

    def get_state(self):
        return np.concatenate(self._obs, axis=0).astype(np.float32)

    def get_state_size(self):
        return self.n_agents * 2

    def get_avail_actions(self):
        return self.env.avail().tolist()

    def get_total_actions(self):
        return 4

    def reset(self):
        self._obs = self.env.reset()
        return self.get_obs(), self.get_state()

    def get_stats(self):
        return {}


REGISTRY["railway"] = partial(env_fn, env=RailwayEnvWrapper)
