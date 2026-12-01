#!/bin/bash
# End-to-end example on synthetic networks: generate graphs -> train a GT agent on the small training graph ->
# evaluate it zero-shot on the larger, unseen network against the threshold policy.
# The default budget (T_MAX=20000 steps, a few minutes on a laptop) only checks that the workflow runs; the paper
# uses 1e7 steps (T_MAX=10000000) and 5 training seeds.
set -e
cd "$(dirname "$0")"
ALG=${ALG:-gt}            # gt or gcn
T_MAX=${T_MAX:-20000}
SEED=${SEED:-1}
export PYTHONPATH="$PWD/epymarl/src:$PWD" OMP_NUM_THREADS=1

python scripts/make_synthetic_graphs.py
python -u -m epymarl.src.main --config=$ALG --env-config=railway with \
    env_args.graph_file_json=graphs/synthetic_train t_max=$T_MAX save_model_interval=$T_MAX \
    test_interval=10000 seed=$SEED
RUN=$(ls -td results/models/${ALG}_seed${SEED}_* | head -1)
STEP=$(ls "$RUN" | sort -n | tail -1)
python scripts/evaluate_transfer.py --graph graphs/synthetic_test --episodes 20 --agent "$ALG:$RUN/$STEP/agent.th"
