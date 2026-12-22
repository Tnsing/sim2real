#!/usr/bin/env bash
# Run under Linux in a directory separate from the source checkout.
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
sim=$(cd "$here/../../.." && pwd)
: "${FEEDBACK_DIR:?Set FEEDBACK_DIR to an absolute path for input files and experiment outputs}"
: "${PARTYMIMIC:?Set PARTYMIMIC to the PartyMimic checkout}"
[[ "$FEEDBACK_DIR" = /* && "$PARTYMIMIC" = /* ]]
export PYTHONPATH="$PARTYMIMIC/src:$PARTYMIMIC/tools:$sim:${PYTHONPATH:-}"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 SIM2REAL_ORT_NUM_THREADS=1
export ANY4HDMI_CACHE_BUILD_NUM_WORKERS=0 HF_HUB_DISABLE_TELEMETRY=1
export MOTION_DIR="$FEEDBACK_DIR/lafan1_g1"
cd "$FEEDBACK_DIR"
py=${PYTHON:-python}
printf '%s  %s\n' 0ea7ee91901c123a9768e17783e09e6c18c9c5193ed26a687db1ba01e2123f4b weights/g1_mlp.pt | sha256sum -c -
[[ $(find -L "$MOTION_DIR" -maxdepth 1 -name '*.csv' | wc -l) -eq 40 ]]
mkdir -p md_orig
if [[ ${1:-all} != replay ]];then
    CUDA_VISIBLE_DEVICES="" "$py" "$PARTYMIMIC/tools/export_deploy_onnx.py" weights/g1_mlp.pt md_orig/policy.onnx
    CUDA_VISIBLE_DEVICES="" "$py" "$here/md_collect.py" md_orig
fi
CUDA_VISIBLE_DEVICES="" "$py" "$here/md_fit.py" smooth
if [[ ${1:-all} != replay ]];then
    CUDA_VISIBLE_DEVICES="" "$py" "$here/md_extra.py" md_smooth 2
fi
"$py" "$here/md_feedback.py"
CUDA_VISIBLE_DEVICES="" "$py" "$here/md_damped.py"
sha256sum md_damped/policy.*
