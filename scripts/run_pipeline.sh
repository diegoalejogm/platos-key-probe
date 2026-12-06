#!/usr/bin/env bash
# Every step after state extraction, for one split seed. Usage: PK_SEED=0 bash scripts/run_pipeline.sh
# Seed 0 also runs M3 (key quality) and the fit-size curve. PK_SET, PK_SEED, PK_ROOT: see platoskey_probe/sets.py.
# Datasets: PK_DATASETS (default "xstest orbench"), run in parallel; G0 runs first, on all, because it writes one shared file.
# PK_FIT=cross: only the steps that fit a map next to a probe (joint, ridge_fixed, vs_own, gates), cross-fitted, into
# results/stage1_crossfit/; they read G0 and check 1 from results/stage1/, so run the default pipeline first.
set -euo pipefail
cd "$(dirname "$0")/.."
SEED=${PK_SEED:-0}
DATASETS=${PK_DATASETS:-"xstest orbench"}
MODELS=$(python -c "from platoskey_probe.sets import MODELS, RESULTS; RESULTS.mkdir(parents=True, exist_ok=True); print(' '.join(MODELS))")
STEPS="transfer controls bootstrap joint ridge_fixed overlap vs_own gates"
[ "$SEED" = 0 ] && STEPS="key transfer controls bootstrap fitsize joint ridge_fixed overlap vs_own gates"
if [ "${PK_FIT:-same}" = cross ]; then
  STEPS="joint ridge_fixed vs_own gates"
else
  for d in $DATASETS; do for m in $MODELS; do python scripts/run_g0.py --model "$m" --dataset "$d"; done; done
fi
pids=()
for d in $DATASETS; do
  ( for s in $STEPS; do python scripts/run_$s.py --dataset "$d"; done ) &
  pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done
