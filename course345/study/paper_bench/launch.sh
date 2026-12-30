#!/usr/bin/env bash
set -euo pipefail
cd ~/cs182_work
export PYTHONPATH=".:runs/paper_bench"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export MKL_NUM_THREADS=2
P=/root/miniconda3/envs/sim311/bin/python
MODELS="vanilla_r50 ours_r50 ours_convnext sketch_r2cnn sketchxai_tiny sketchxai_base ours_coord sketchanet"

for B in 100 350 700 1400; do
  echo "===== BUDGET N=${B}/class START $(date '+%F %T') ====="
  "$P" -u runs/paper_bench/run_bench.py --budgets "$B" --models $MODELS --mem-frac 0.24
  "$P" -u runs/paper_bench/plot_curves.py runs/paper_bench/results runs/paper_bench/paper_bench_curves.png runs/paper_bench/summary.json || true
  echo "===== BUDGET N=${B}/class DONE  $(date '+%F %T') ====="
done
echo "ALL_DONE $(date '+%F %T')"
