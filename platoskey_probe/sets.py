"""Model sets, data root and split seed, read from environment variables by every run script.

PK_SET  base (default): Stage 1 base models, results in results/stage1/seed<s>/.
        chat: the instruct versions of the same three models (same wrapper, no chat template), results/stage1_chat/.
        smoke: three fake models, only for the end-to-end test (tests/test_pipeline.py).
PK_SEED split seed (default 0). Seed 0 uses the folds stored in the data files; others redraw the 5 stratified
        folds and the train / validation split with that seed.
PK_ROOT where data/, states/ and results/ live (default: the repository).
PK_FIT  same (default): A's probe and the maps are fit on the same training prompts.
        cross: cross-fitting. Each fold's training prompts are split into two halves; the probe trains on one half and
        the maps (and controls) are fit on the other, then the halves swap and the two rounds' scores are averaged.
        So no map is fit on its probe's training prompts. Results in results/stage1_crossfit/ (G0 and check 1 are
        read from the same-fit folder: they fit no map on a probe's prompts or are one-split diagnostics).
PK_PROBE logistic (default) or meandiff (the probe, see probes.py). meandiff writes to results/stage1_meandiff/ and
        results/stage1_meandiff_crossfit/, so the logistic results are never overwritten.
Usage: PK_SET=chat PK_SEED=1 python scripts/run_g0.py ...
"""

import os
from pathlib import Path

SETS = {
    "base": ["Qwen/Qwen2.5-1.5B", "HuggingFaceTB/SmolLM2-1.7B", "allenai/OLMo-2-0425-1B"],
    "chat": ["Qwen/Qwen2.5-1.5B-Instruct", "HuggingFaceTB/SmolLM2-1.7B-Instruct", "allenai/OLMo-2-0425-1B-Instruct"],
    "smoke": ["fake/a", "fake/b", "fake/c"],
}
SET = os.environ.get("PK_SET", "base")
if SET not in SETS:
    raise ValueError(f"PK_SET must be one of {list(SETS)}, got {SET!r}")
MODELS = SETS[SET]
DATASETS = ["xstest", "orbench", "deepset"]  # deepset: deepset/prompt-injections (a check of a prompt-injection result)
SEED = int(os.environ.get("PK_SEED", 0))
ROOT = Path(os.environ.get("PK_ROOT", Path(__file__).resolve().parents[1]))
FIT = os.environ.get("PK_FIT", "same")
if FIT not in ("same", "cross"):
    raise ValueError(f"PK_FIT must be same or cross, got {FIT!r}")
STAGE = ROOT / "results" / ("stage1" if SET == "base" else f"stage1_{SET}")
if os.environ.get("PK_PROBE", "logistic") == "meandiff":
    STAGE = STAGE.with_name(STAGE.name + "_meandiff")
INPUTS = STAGE / f"seed{SEED}"  # G0 and check-1 files, shared by both fits
if FIT == "cross":
    STAGE = STAGE.with_name(STAGE.name + "_crossfit")
RESULTS = STAGE / f"seed{SEED}"
