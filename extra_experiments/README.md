# Additional TGS experiments

These experiments use the same Generator, PPO Solver, evaluation and committed-operation storage as Chapter 5. Their method YAML files specify the target policy, whether the pool is mixed across targets, and whether consolidation is enabled. No duplicate trainers are needed.

| Method | Target selection | Curriculum |
|---|---|---|
| uniform_replay | One uniformly sampled group/target per refresh | 218 fresh + 38 replay/fallback |
| uniform_mixed | Independently sample a uniform group/target per candidate | 256 fresh |
| uniform_mixed_replay | Independently sample a uniform group/target per candidate | 218 fresh + 38 replay/fallback |
| flat_adaptive_replay | One flat categorical distribution over 48 targets, corrected for group size, sampled per candidate | 218 fresh + 38 replay/fallback |

Mixed pools contain 2,000 candidates with global learnability ranking (no quota on selected target counts). Flat adaptive sampling uses the same smoothed competence and Bernoulli learnability as the hierarchical Teacher, weights exp((L-max(L))/0.05) divided by group size, and a 15% hierarchical-uniform exploration prior. The flat and uniform mixed policies are defined in policies.py.

Use the environment, FEEDBACK/TEST dataset and benchmark commands in [Chapter 5](../chapter_05_teacher_generator_solver/README.md). From the repository root:

```bash
export PYTHONPATH="/repo:/repo/vendor"
export JAX_PLATFORMS=cuda
python -m chapter_05_teacher_generator_solver.train --method uniform_replay --seed 7802
python -m chapter_05_teacher_generator_solver.train --method uniform_mixed --seed 7802
python -m chapter_05_teacher_generator_solver.train --method uniform_mixed_replay --seed 7802
python -m chapter_05_teacher_generator_solver.train --method flat_adaptive_replay --seed 7802
```

Generated training outputs default to /work/extra_experiments/training/<method>/seed<SEED>/. All checkpoint, resume and evaluation options follow Chapter 5. No datasets, checkpoints, results, figures or standalone analysis scripts are distributed.
