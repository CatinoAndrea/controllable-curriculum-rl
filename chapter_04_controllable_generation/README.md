# Controllable environment generation

The Generator is a CPU-only Python package shared by the seven TGS methods. It does not import JAX, a Solver or a Teacher and requires only the Python standard library (Python 3.10+).
Run the following commands from the repository root; inside Docker the work directory is mounted at /work. For native execution, set CURRICULUM_WORK_DIR to an absolute writable directory (e.g. "$PWD/work").

## Structural interface

The included configs/actions.json defines 48 actions in five groups:

| Property | Targets |
|---|---|
| Shortest path | 6, 10, 14, 18, 22, 26, 30, 34, 38, 42, 46, 50, 56, 64, 72, 80, 88 |
| Cycles | 0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20 |
| Dead ends | 2, 4, 6, 8, 10, 12 |
| Junctions | 4, 6, 8, 10, 12, 14, 16, 18 |
| Wall density | 0.15, 0.25, 0.30, 0.35, 0.45, 0.50 |

The three spanning-tree algorithms are recursive backtracker, randomized Prim and Kruskal. Rasterization maps the 6 x 6 logical grid to a 13 x 13 maze; extra passages control cycles. Ribbon paths avoid shortcuts, rooms are connected by corridors, and conditioned random walls fix the nearest attainable wall count. Density maps need a reachable start/goal pair but may have disconnected free regions. Other families produce connected geometries. Only one requested structural property is constrained. Nonmatching proposals are rejected, with at most 2,048 construction attempts per request.

## Optional calibration

```bash
python -m chapter_04_controllable_generation.procedural_generator.calibrate --seed 70000000
```

This procedure draws 256 unconditioned proposals per tree algorithm for dead-end and junction counts, 32 conditioned proposals per algorithm and path target up to 42, and 96 for path targets 46 and 50. It selects the maximum empirical hit count (ties use backtracker, Prim, Kruskal order). Direct cycle, long ribbon and density routes remain fixed. Output contains raw proposal records, a manifest and a newly calibrated actions.json. The included action configuration is ready to use; recalibration is optional and its empirical selections can vary by seed.

## Generate FEEDBACK and TEST

```bash
python -m chapter_04_controllable_generation.procedural_generator.generate_datasets --seed 7802
```

The two 144-level splits each contain three levels per action; wall layouts are unique within and across both splits. Their topology hashes are excluded from training pools. The manifest contains the action configuration, split hashes, exclusion hash and generator source hashes used for identity checks. Reuse the same generated directory across methods. Supply --actions with the path to a locally calibrated actions.json to use that routing. Supply --output to override the run directory.

## Evaluate the Generator

```bash
python -m chapter_04_controllable_generation.procedural_generator.evaluate_generator
```

The defaults issue 128 raw proposals for each compatible action/family combination (8,192 calls) and 96 target-matching requests per action (4,608 requests), cycling through compatible families. Raw proposals record returned/failed calls without an external target filter; target-matching requests use the full rejection procedure. The evaluator measures target accuracy, reachability, connectivity, wall-layout identity, outer proposal attempts, internal random-wall draw counts where applicable, and elapsed time. It records 256 sampled pairs per action (from successfully returned requests) with raw wall-cell differences. There are no plots or cross-method analysis scripts. Use --actions, --seed, --raw-proposals, --requests, --pairs and --output to change the protocol.

## Generated outputs

```text
work/chapter_04/
  calibration/seed70000000/
    actions.json
    proposals.jsonl
    manifest.json
  datasets/seed7802/
    feedback.json
    test.json
    excluded_topologies.json
    manifest.json
  evaluations/seed810000000000/
    raw_proposals.jsonl
    matched_requests.jsonl
    diversity_pairs.jsonl
    manifest.json
```

Every command requires a fresh output directory and does not overwrite existing outputs. No datasets, trained weights or measurements are distributed. The balanced TGS100k benchmark is generated in Chapter 5 using this same package.

## Package

- configs/actions.json and configuration.py: target definitions, validation and source identity.
- metrics.py: graph measurements, endpoint choice and target matching.
- spanning_tree.py: logical-tree construction and rasterization.
- geometry.py: target-conditioned tree proposals.
- density.py: solvable random maps with controlled wall counts.
- generators.py: ribbon, rooms and routing to compatible construction families.
- pool.py: exact target requests and parallel unique-topology pools for single-target and mixed-target refreshes. The method-specific action-selection policies remain in the corresponding experiment directories.
- calibrate.py, generate_datasets.py, evaluate_generator.py: executable CLI modules.
