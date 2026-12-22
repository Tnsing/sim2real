#!/usr/bin/env bash
# Run from the repository root, with the upstream Python environment activated.
set -euo pipefail
if [[ $# -ne 3 ]]; then
    echo 'Usage: bash scripts/tracking_experiment/qj4_t16000/replay.sh DATA BUNDLE OUTPUT' >&2
    exit 2
fi
DATA=$1
BUNDLE=$2
RESULTS=$3
VERIFY=scripts/tracking_experiment/qj4_t16000/verify.py
if [[ -e "$RESULTS" || -L "$RESULTS" ]]; then
    echo 'Choose a new output directory for the replay.' >&2
    exit 2
fi
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 CUDA_VISIBLE_DEVICES=""
export SIM2REAL_ORT_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python "$VERIFY" --datasets-root "$DATA" --bundle "$BUNDLE"
python scripts/tracking_experiment/run_motiondecode_eval.py \
    --datasets-root "$DATA" --splits locomotion manipulation ground dance \
    --policy "qj4_t16000=$BUNDLE/policy.yaml" --output-dir "$RESULTS" --max-workers 10
python "$VERIFY" --results "$RESULTS" --atol 0
