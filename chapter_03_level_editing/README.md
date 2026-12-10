# Level editing

Two online curriculum interventions: the Lightweight Editor in Learning Bands and G12 in SFL.
Use the root Docker instructions and set `JAX_PLATFORMS=cuda`; all examples below run inside the container.

## Lightweight Editor

```bash
cd /repo/chapter_03_level_editing/bands_lightweight_editor
export PYTHONPATH="$PWD:/repo/vendor"
python train.py SEED=0
```

The trainer extends the 15/70/15 Learning Bands implementation in Chapter 2. Only Learning-band positions can be edited: up to 64 sources per refresh, eight three-cell candidates, 30 screening episodes per candidate and 50 fresh confirmation episodes per parent/child. Accept when distance to success probability 0.5 decreases by at least 0.03. Set `EDITOR_ENABLED=false SAVE_PATH=/work/chapter_03/bands_lightweight_editor/baseline_seed0` for the matched no-editor baseline.

Default outputs: `/work/chapter_03/bands_lightweight_editor/seed<SEED>/`. The output directory contains intermediate weights and final `checkpoints/model.safetensors`, `evaluations.jsonl`, `editor_metrics.jsonl`, and Hydra configuration/logs. Override `SAVE_PATH` to change the run directory. W&B is disabled by default.

## G12 continuation

Generate your own initial SFL weights and held-out levels using Chapter 2:

```bash
cd /repo/chapter_02_curriculum_curation/learning_bands
export PYTHONPATH="$PWD:/repo/vendor"
mkdir -p /work/chapter_03/inputs/seed0
CAPTURE_UPDATE=3400 CAPTURE_CHECKPOINT=/work/chapter_03/inputs/seed0/model_u03400.safetensors \
  python -m training.sfl SEED=0
python -m evaluation.generate_test_set --level-count 10000 --seed 1 \
  --output /work/chapter_03/inputs/sfl10k.pkl
```

Capture the weights at update 3400 without shortening the original learning-rate schedule. The continuation initializes a fresh Adam optimizer and starts its learning-rate schedule at the specified global update. The original protocol uses 200 continuation PPO updates in two blocks of 100, a 25,000-level raw pool, and a 1,000-slot selected curriculum. G12 considers every original position outside [0.4, 0.6], proposes 16 depth-six candidates, expands the best four with four depth-twelve children each, screens ten episodes per candidate, and selects the best of all 32 valid candidates. Independent 100-episode source/child evaluations are performed after the curriculum is frozen. The search quotas are fixed in search.py.

```bash
cd /repo/chapter_03_level_editing/sfl_g12
export PYTHONPATH="$PWD:/repo/vendor"
export JAX_PLATFORMS=cuda
export CK=/work/chapter_03/inputs/seed0/model_u03400.safetensors
export DATA=/work/chapter_03/inputs/sfl10k.pkl
python train.py SEED=0 experiment.arm=CONTROL experiment.checkpoint="$CK" experiment.test_set="$DATA"
G12_CONTROL_OUTPUT_DIR=/work/chapter_03/sfl_g12/seed0/CONTROL \
  python train.py SEED=0 experiment.arm=MUTATION experiment.checkpoint="$CK" experiment.test_set="$DATA"
```

Run CONTROL to completion first, then MUTATION with the same seed, checkpoint, held-out set and scientific parameters. The runtime verifies matching input hashes, configuration, source identity and each raw-pool identity. It configures deterministic CUDA math before importing JAX. Seeds are user-selectable. Optional SHA-256 fields can pin user-provided inputs. Default wall-time cap is 28,800 seconds; set `experiment.total_seconds` explicitly when needed. The journal only reuses committed operations; ambiguous STARTED operations cause a stop rather than an automatic retry. Resume uses `experiment.resume=true` with the same scientific configuration and output; a completed run cannot resume. End-to-end GPU execution and resume behavior have not been verified.

Default outputs: `/work/chapter_03/sfl_g12/seed<SEED>/<ARM>/`.

- `checkpoints/model_u03500.safetensors`, `model_u03600.safetensors`, `model.safetensors`: policy weights; `state_*.msgpack` and `outer_*.json`: training and RNG state.
- `curricula/C0_*.json`, `C1_*.json`: original and modified curricula.
- `evaluations/heldout_*.json`: 10,000 levels x 10 first-terminal episodes, including per-level successes; `prefab_u*.json`: post-update prefab results; `statistics_*.json`: independent post-selection source/child measurements.
- `training_metrics.jsonl`, `ledger.sqlite`, `manifest.json`, `exit.json`, `hydra/`: runtime records and configuration.

Set `experiment.output` to override the run directory. Generated outputs are not tracked by Git. Prefab evaluation uses the **post-PPO** state.

## Standalone evaluation

Both methods export compatible Safetensors policy weights. Use the Chapter 2 evaluator rather than duplicating it:

```bash
cd /repo/chapter_02_curriculum_curation/learning_bands
export PYTHONPATH="$PWD:/repo/vendor"
python -m evaluation.generate_test_set --level-count 100000 --seed 0 --output /work/chapter_03/sfl100k.pkl
python -m evaluation.evaluate_policy \
  --levels /work/chapter_03/sfl100k.pkl \
  --checkpoint /work/chapter_03/sfl_g12/seed0/MUTATION/checkpoints/model.safetensors \
  --output /work/chapter_03/evaluations/g12_seed0_rollout0.csv \
  --rollout-seed 0 --episodes-per-level 10 --chunk-size 10
```

For another method, change checkpoint and output paths. Repeat with independent rollout seeds. The 100k standalone evaluation is distinct from the 10k training-time held-out evaluation. All datasets must be generated locally. No analysis/plot-generation scripts are included.
