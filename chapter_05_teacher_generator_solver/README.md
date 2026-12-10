# Teacher–Generator–Solver

This package implements the three main TGS methods and the shared Solver, curriculum and evaluation procedures used by the four additional methods. The CPU-only Generator lives in Chapter 4. The recurrent ActorCritic and parameter I/O are shared with Chapter 2. No external research repository is required.

## Setup

Use the Docker environment in the root README. All commands below run from the repository root inside the container.

```bash
cd /repo
export PYTHONPATH="/repo:/repo/vendor"
export CURRICULUM_WORK_DIR=/work
python -m chapter_04_controllable_generation.procedural_generator.generate_datasets --seed 7802
```

Generate FEEDBACK/TEST once, and use identical inputs for every method. Each split consists of 144 maps (three per target). The Generator excludes both split topologies from training pools. The Teacher uses FEEDBACK only; TEST outcomes are evaluated once training ends.

## Training

```bash
export JAX_PLATFORMS=cuda
python -m chapter_05_teacher_generator_solver.train --method uniform --seed 7802
python -m chapter_05_teacher_generator_solver.train --method teacher --seed 7802
python -m chapter_05_teacher_generator_solver.train --method teacher_replay --seed 7802
```

| Method | Selection of structural targets | Curriculum |
|---|---|---|
| uniform | Uniform group, then uniform target; one target per pool | 256 fresh |
| teacher | Hierarchical learnability-based sampling; one target per pool | 256 fresh |
| teacher_replay | Hierarchical learnability-based sampling; one target per pool | 218 fresh + 38 replay/fallback |

The default budget is 4,577 PPO updates with 256 actors and 256 steps per update (299,958,272 PPO transitions). Curriculum refresh occurs every 10 updates. Each refresh generates 2,000 topology-unique candidates and screens each with ten independent first episodes of at most 250 steps. The ranking is k(10-k), with ties broken by pool index. Each PPO update permutes the 256 selected slots and resets the recurrent actors. Separate FEEDBACK rollouts measure competence; the macro change is logged but not used to optimize a learned Teacher.

Adaptive selection uses the smoothed success rate (30p+1)/32 and its Bernoulli variance. Group scores are maximum target learnability; both group and conditional target distributions use temperature 0.05 and 15% uniform exploration. Uniform sampling is over groups first, so different group sizes do not change the group prior.

Replay uses an append-only buffer with success at insertion in [0.60,0.95], selecting up to 256 insertion candidates nearest 0.80. Reevaluation samples the stored entries in a random order in chunks of at most 5,000 (maximum three chunks), stopping when enough eligible forgotten levels are found. Forgetting must exceed 0.05; rank by descending forgetting. Fill remaining slots with fresh candidates nearest 0.70. Entries may repeat. The Replay stream is independent of the Teacher and PPO RNGs.

### Configuration

- configs/ppo.yaml: PPO learning rate, discount, clipping, GAE, epoch/minibatch count and value/gradient coefficients. The implementation uses 256 actors and 256 rollout steps.
- configs/curriculum.yaml: default seed, update budget, refresh interval, entropy and CPU workers.
- configs/replay.yaml: replay fraction and selection/evaluation parameters.
- configs/methods/: the three method configurations.

CLI options `--data`, `--output`, `--seed`, `--max-updates`, `--interval`, `--entropy-coef` and `--generator-workers` override defaults. The learning rate decays linearly over the chosen max-updates budget. Changing the budget or interval changes the experimental protocol. The geometry proposal namespace is fixed across training seeds; the Teacher, Solver and replay RNGs use the training seed. The four additional methods are documented in [extra_experiments](../extra_experiments/README.md).

### Generated training outputs

```text
work/chapter_05/training/<method>/seed<SEED>/
  checkpoints/
    model_u00763.safetensors
    model_u01526.safetensors
    model_u02289.safetensors
    model_u03052.safetensors
    model_u03815.safetensors
    model_u04577.safetensors
    model.safetensors
  states/
    state_*.pkl
  events/
    event_*_<phase>.json
  manifest.json
  feedback.jsonl
  test.json
  COMPLETE.json
```

The six checkpoint milestones are ceil(i * max_updates / 6), i=1..6 (deduplicated for small budgets). The final policy also has a stable filename. Full states include optimizer, Teacher, RNGs and replay state where applicable; only the latest two committed states are retained. Individual operation events retain raw pool/screening/FEEDBACK/TEST data and training metrics. At completion, the committed FEEDBACK and TEST records are exposed as feedback.jsonl and test.json. No cross-run reports or figures are generated.

Use a new output directory for each run. To stop at a committed operation boundary use `--stop-after-operations`. Resume with `--resume` and identical scientific inputs, source and configuration; an ambiguous uncommitted operation causes an explicit error. The exclusive run lock, pending marker, atomic state write and source/data hashes protect against concurrent runs and repeating uncommitted work. Only load trusted local pickle states. End-to-end GPU execution and interruption recovery have not been verified.

## Benchmark generation

From the repository root:

```bash
export PYTHONPATH="/repo:/repo/vendor"
JAX_PLATFORMS=cpu python -m chapter_05_teacher_generator_solver.evaluation.generate_tgs
JAX_PLATFORMS=cpu python -m chapter_05_teacher_generator_solver.evaluation.ood.generate
cd /repo/chapter_02_curriculum_curation/learning_bands
export PYTHONPATH="$PWD:/repo/vendor"
JAX_PLATFORMS=cuda python -m evaluation.generate_test_set --level-count 100000 --batch-size 10 --seed 0 --output /work/chapter_05/datasets/sfl100k.pkl
```

TGS100k generation automatically produces levels.jsonl, levels.npz, strata.npz, manifests and action-level generation records under /work/chapter_05/datasets/tgs100k. It allocates 20,000 levels to each structural property, balanced within each property across targets and compatible families. Levels are topology-unique and disjoint from FEEDBACK/TEST, but are not guaranteed disjoint from every transient training pool. Use --data for the selected FEEDBACK/TEST manifest, --output for a new output directory, --seed for the geometry seed and --workers for CPU workers. Incomplete generation can continue with the same contract.

The OOD generator creates nine DCD/Minimax families in /work/chapter_05/datasets/ood. The source geometries, seed procedures and horizons are defined locally. Nominally 726 levels and 960 episodes; overlaps with canonical prefab topologies are flagged and excluded from scoring.

## Solver evaluation

For example, after training Teacher seed 7802:

```bash
export CK=/work/chapter_05/training/teacher/seed7802/checkpoints/model.safetensors
export JAX_PLATFORMS=cuda
cd /repo/chapter_02_curriculum_curation/learning_bands
export PYTHONPATH="$PWD:/repo/vendor"
python -m evaluation.evaluate_policy --levels /work/chapter_05/datasets/sfl100k.pkl --checkpoint "$CK" \
  --output /work/chapter_05/evaluations/sfl100k/teacher_seed7802.csv --rollout-seed 0 --score-seed 1 --episodes-per-level 10 --chunk-size 100
python -m evaluation.evaluate_policy --levels /work/chapter_05/datasets/tgs100k/levels.npz --checkpoint "$CK" \
  --output /work/chapter_05/evaluations/tgs100k/teacher_seed7802.csv --rollout-seed 0 --score-seed 1 --episodes-per-level 10 --chunk-size 100

cd /repo
export PYTHONPATH="/repo:/repo/vendor"
python -m chapter_05_teacher_generator_solver.evaluation.evaluate_prefabs --checkpoint "$CK" \
  --output /work/chapter_05/evaluations/jaxued8/teacher_seed7802 --seed 7802 --label teacher --rollout-seed 20261030
python -m chapter_05_teacher_generator_solver.evaluation.ood.evaluate --checkpoint "$CK" \
  --dataset-dir /work/chapter_05/datasets/ood --output-dir /work/chapter_05/evaluations/ood/teacher_seed7802_r940950 \
  --seed 7802 --label teacher --rollout-master-seed 940950
```

For SFL100k/TGS100k the evaluator uses ten parallel actors per level with 250-step automatic replay, weighting outcomes by completed episode counts. With --score-seed it performs a second independent full pass, writing the ranking CSV, *_score.csv and *_metrics.json. For lower-tail fraction q, rank by success in the first pass (ties by environment ID), select max(1,floor(q*M)) levels, and average their successes measured in the independent second pass. Default fractions are 0.1%, 1%, 5%, 10%; --tail-fraction can be repeated to change them. These are independently scored lower-tail estimates, not the exact population CVaR.

JaxUED8 uses 1,000 independent first episodes per prefab. OOD uses family-specific horizons and raw episode outcomes; summary.json reports the episode-weighted overall success and each suite/family result. Use the same datasets and rollout seeds for matched policy comparisons; use a different rollout seed and output for independent repetitions. No statistical cross-method analysis or plotting scripts are included.

DCD corridor construction and the seed-compatible perfect-maze implementation are attributed to DCD; the relevant source-file Apache-2.0 and upstream CC BY-NC 4.0 texts are included in evaluation/ood/. Pending clarification of the scope of the source-file and repository notices, distribute and reuse the DCD-derived portions of definitions.py and generate.py only for noncommercial purposes with the required attribution and retained notices; seek separate permission or clarification before commercial reuse. The independent Apache-2.0 code is not subject to this additional caution. The other included third-party sources retain their respective licenses.
