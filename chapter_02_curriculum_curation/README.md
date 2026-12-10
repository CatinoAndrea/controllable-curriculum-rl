# Curriculum curation

## Training

From the repository root, use the Docker environment described in the main README.
Inside the container:

```bash
export CURRICULUM_WORK_DIR=/work
export JAX_PLATFORMS=cuda
cd /repo/chapter_02_curriculum_curation/learning_bands
export PYTHONPATH="$PWD:/repo/vendor"
python -m training.sfl SEED=0
python -m training.bands SEED=0
python -m training.bands_fixed_capacity SEED=0
python -m training.limit_ablation SEED=0
python -m training.replay_ablation SEED=0 REPLAY_FRACTION=0.15

cd /repo/chapter_02_curriculum_curation/replay_ranking_ablation
export PYTHONPATH="$PWD:/repo/vendor"
python train.py RANKING=F_MAX SEED=0
python train.py RANKING=CURRENT_L SEED=0
python train.py RANKING=DELTA_L SEED=0
```

Learning Bands selects fresh limit-testing/learning levels and replay consolidation levels. The replay-ranking comparison holds the 0/85/15 proportions fixed and changes only the ranking score among eligible replay candidates. The default 3e8 nominal PPO budget is executed in complete 100-update blocks: 4,500 updates (294,912,000 PPO actor transitions). The learning-rate schedule uses the nominal 4,577-update budget.

## Outputs

Defaults are relative to CURRICULUM_WORK_DIR (default /work, mounted as the host repository's work directory in Docker). For a native installation, set CURRICULUM_WORK_DIR to an absolute writable directory.

- Learning Bands: /work/chapter_02/learning_bands/<method>/seed<SEED>/
- Replay Ranking: /work/chapter_02/replay_ranking/<RANKING>/seed<SEED>/
- Each run stores intermediate model_uNNNNN.safetensors and final model.safetensors in checkpoints/, plus evaluations.jsonl (local scalar training and prefab evaluation metrics). Hydra writes configuration/logging in hydra/. Ranking additionally records selection.jsonl and identity.json.
- SAVE_PATH overrides the whole run directory; choose a fresh path for each run. These are policy weights, not full optimizer/resume states. W&B is disabled by default; local metrics do not require a W&B account.
- SFL additionally supports CAPTURE_UPDATE and CAPTURE_CHECKPOINT for the G12 continuation. Capture must coincide with an evaluation block boundary; the original update-3400 capture uses the 100-update block size.

## Dataset generation and standalone evaluation

```bash
cd /repo/chapter_02_curriculum_curation/learning_bands
export PYTHONPATH="$PWD:/repo/vendor"
python -m evaluation.generate_test_set --level-count 100000 --seed 0
python -m evaluation.evaluate_policy \
  --levels /work/chapter_02/datasets/minigrid_solvable_100000_seed_0.pkl \
  --checkpoint /work/chapter_02/learning_bands/sfl/seed0/checkpoints/model.safetensors \
  --output /work/chapter_02/evaluations/sfl_seed0_rollout0.csv \
  --rollout-seed 0 --episodes-per-level 10 --chunk-size 10
```

The dataset generator accepts --output, and the evaluator requires --output.
Neither overwrites an existing file. Run the evaluator separately for each rollout seed and checkpoint. The generated dataset, checkpoints and CSVs are not distributed or tracked.


To additionally measure independently scored lower-tail success, add `--score-seed 1` to an evaluation with `--rollout-seed 0`. The evaluator performs two independent full passes and saves ranking/scoring CSVs and lower-tail metrics (default fractions 0.001, 0.01, 0.05 and 0.10). The first pass selects the lowest-scoring levels and the second estimates their success. Use `--tail-fraction` repeatedly for other fractions.
