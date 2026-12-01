# Topology-aware multi-agent reinforcement learning for railway maintenance

Code accompanying the paper *Graph-Based Inference and Topology-Aware Multi-Agent Reinforcement Learning for
Large-Scale Railway Network Management* ([arXiv:2609.30150](https://arxiv.org/abs/2609.30150)).

The repository contains:

- **`railway_env/`**: the railway maintenance environment. Each track section is an agent; its state is the pair of
  condition indicators (D1, D2). Deterioration follows the graph-based Bayesian model of the paper (graph Matérn
  kernel, Student-t transitions truncated to non-negative values), and maintenance costs include economies of scale
  for contiguous sections that are maintained together.
- **`epymarl/`**: the multi-agent PPO implementation (a modified version of [EPyMARL](https://github.com/uoe-agents/epymarl))
  with the topology-aware actors and critics: Graph Convolutional Network (`gcn`) and Graph Transformer (`gt`), and
  the baselines CTDE-PS with agent IDs (`ctde_ps`), independent actor-critic (`iac_ps`) and CTCE-PS (`ctce_ps`).
- **`configs/env_params.json`**: the posterior means of the deterioration model parameters (Appendix A of the paper).
- **`scripts/`**: a generator of synthetic railway networks and the zero-shot transfer evaluation.
- **`graphs/`**: two synthetic networks: a 50-section training graph made of disconnected line segments, and a
  300-section connected network with switches for transfer.

**Data.** The monitoring, topology and intervention data used in the paper were provided by the Swiss Federal
Railways and are not included. The networks in `graphs/` are synthetic. The environment parameters and the cost
values are normalized as reported in the paper; no monetary values are included.

## Installation

```bash
conda create -n railway-marl python=3.8
conda activate railway-marl
pip install -r requirements.txt
```

## Quick start

```bash
./run_example.sh
```

This script runs the complete workflow on the synthetic networks:

1. It generates the synthetic graphs (`scripts/make_synthetic_graphs.py`).
2. It trains a GT agent on the 50-section graph.
3. It evaluates the trained agent zero-shot on the 300-section network, against the threshold policy, on common test
   episodes.

The default budget of 20,000 environment steps only checks that the workflow runs; at this budget the agent is not
yet trained. The paper uses 10^7 steps and 5 training seeds:

```bash
ALG=gt T_MAX=10000000 SEED=1 ./run_example.sh      # ALG=gcn for the GCN agent
```

## Training on your own network

A graph is a directory containing `graph.json`:

```json
{"name": "my_network", "x": [0.0, 0.15, ...], "y": [0.0, 0.0, ...], "edges": [[0, 1], [1, 2], ...]}
```

Each node is a track section (150 m in the paper). `x` and `y` are planar coordinates; they only enter
standardized static features. `edges` connects consecutive sections.

Train on such a graph:

```bash
export PYTHONPATH=$PWD/epymarl/src:$PWD
python -m epymarl.src.main --config=gt --env-config=railway with env_args.graph_file_json=graphs/my_network seed=1
```

- **Checkpoints** are written to `results/models/<run>/<step>/agent.th`.
- **Other agents:** `--config=gcn`, `ctde_ps`, `iac_ps` or `ctce_ps`. The algorithm settings in
  `epymarl/src/config/algs/` are those of the paper.
- **Environment settings** are in `epymarl/src/config/envs/railway.yaml`: costs, safety region, horizon, and the
  reward mode, which is `local` (paper), `global` or `neighborhood`.

Evaluate trained GT/GCN agents zero-shot on another graph:

```bash
python scripts/evaluate_transfer.py --graph graphs/synthetic_test --episodes 100 \
    --agent gt:results/models/<run>/<step>/agent.th --agent gcn:results/models/<run>/<step>/agent.th
```

The evaluation script supports the GT and GCN agents. The CTDE-PS agent (one-hot agent IDs) and the CTCE-PS agent
(concatenated network state) have inputs whose size depends on the number of sections, so they cannot be deployed on a
graph of a different size.

## Environment summary

| | |
|---|---|
| Actions (codes) | 0 do-nothing, 1 re-tamping, 2 tamping, 3 renewal (paper: a0, a2, a1, a3) |
| Decision interval / horizon | six months / 50 steps (25 years) |
| Admissible actions | only do-nothing one step after a renewal; mandatory re-tamping two steps after a renewal; emergency renewal at the step following a threshold exceedance |
| Condition penalty | 900 c.u. when (D1/4)^2.5 + (D2/5)^2.5 > 1 |
| Maintenance cost | 150 m × (c_f + c_v / k^β), with k the size of the contiguous cluster executing the same action; tamping c_f = 0.017, c_v = 0.030, β = 0.55; renewal c_f = 1, c_v = 3.1, β = 0.45 (per metre, normalized) |

## Citation

If you use this code, please cite:

```bibtex
@article{arcieri2026graph,
  title   = {Graph-Based Inference and Topology-Aware Multi-Agent Reinforcement Learning for Large-Scale Railway Network Management},
  author  = {Arcieri, Giacomo and Duth{\'e}, Gregory and Muller, Christophe and Papakonstantinou, Konstantinos G. and Straub, Daniel and Chatzi, Eleni},
  journal = {arXiv preprint arXiv:2609.30150},
  year    = {2026},
  url     = {https://arxiv.org/abs/2609.30150}
}
```

## License

The code is released under the MIT License (`LICENSE`). The `epymarl/` directory is derived from
[EPyMARL](https://github.com/uoe-agents/epymarl) and keeps its Apache 2.0 license (`epymarl/LICENSE`, `epymarl/NOTICE`).
