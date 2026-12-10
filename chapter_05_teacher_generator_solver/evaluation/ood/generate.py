#!/usr/bin/env python3
# Includes a local adaptation of DCD maze construction and seed handling.
# Source: https://github.com/facebookresearch/dcd/blob/cefd88196f2696860e42405d7b32f47d3d12bbde/envs/multigrid/maze.py
# Original maze source: Copyright 2021 The Google Research Authors.
# The maze file declares Apache-2.0; the DCD repository declares CC BY-NC 4.0.
# See both LICENSE_DCD files; no broader redistribution permission is asserted.
"""Generate independent DCD and Minimax OOD benchmark levels."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from .definitions import FAMILIES, PREFABS, DCD_CORRIDOR_SIZES, corridor_walls, MASTER_SEED, level_to_record, verify_references, identity_hashes


def _level(walls, start, goal, direction=0):
    import numpy as np
    import jax.numpy as jnp
    from jaxued.environments.maze import Level
    walls = np.asarray(walls, dtype=bool)
    return Level(
        wall_map=jnp.asarray(walls), agent_pos=jnp.asarray(start, dtype=jnp.uint32),
        goal_pos=jnp.asarray(goal, dtype=jnp.uint32), agent_dir=jnp.asarray(direction, dtype=jnp.uint8),
        width=jnp.asarray(walls.shape[1], dtype=jnp.uint32), height=jnp.asarray(walls.shape[0], dtype=jnp.uint32),
    )


def _dcd_corridor_levels(family: str):
    import numpy as np
    walls = np.asarray(corridor_walls(DCD_CORRIDOR_SIZES[family]), dtype=bool)
    if family == "SmallCorridor":
        start = (0, 6)
        goals = [(x, y) for y in (5, 7) for x in (2, 4, 6, 8, 10)]
    else:
        start = (0, 9)
        # Official DCD columns 3,5,...,17 map to interior x=2,4,...,16.
        goals = [(x, y) for y in (8, 10) for x in range(2, 17, 2)]
    for goal in goals:
        yield _level(walls, start, goal, 0), None


def _kruskal_dcd(size: int, seed: int):
    """Source-faithful DCD MST construction and corner endpoints."""
    import numpy as np
    rng = _dcd_random_state(seed)
    n = (size - 1) // 2  # logical-cell axis length; size is canonical MiniGrid size
    height = width = size - 2
    logical = [(y, x) for y in range(n) for x in range(n)]
    # NetworkX 2.5 grid_graph([h,w]) iterates row-major nodes. For each node,
    # Graph.edges yields its down neighbor then its right neighbor when present.
    # Keep this explicit ordering because the subsequent in-place shuffle is
    # part of the frozen DCD seed-to-maze mapping.
    edges = []
    for y, x in logical:
        if y + 1 < n:
            edges.append(((y, x), (y + 1, x)))
        if x + 1 < n:
            edges.append(((y, x), (y, x + 1)))
    corners = [(1, 1), (size - 2, 1), (1, size - 2), (size - 2, size - 2)]
    # MSTMazeEnv.__init__ samples endpoints once before MultiGridEnv.__init__;
    # that initializer calls reset(), which samples them a second time while
    # generating the actual maze. Preserve both calls on the same RNG stream.
    rng.choice(range(4), size=(2,), replace=False)
    start_idx, goal_idx = rng.choice(range(4), size=(2,), replace=False)
    start = tuple(c - 1 for c in corners[int(start_idx)])
    goal = tuple(c - 1 for c in corners[int(goal_idx)])
    walls = np.ones((height, width), dtype=bool)
    walls[::2, ::2] = False
    parent = {node: node for node in logical}

    def find(node):
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    rng.shuffle(edges)
    for a, b in edges:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
            ay, ax = a
            by, bx = b
            walls[ay + by, ax + bx] = False
    return _level(walls, start, goal, 0)


def _gym_015_create_seed(seed: int, max_bytes: int = 8) -> int:
    """Gym 0.15.7 seeding.create_seed for an integer input."""
    return int(seed) % (2 ** (8 * max_bytes))


def _gym_015_hash_seed(seed: int) -> int:
    """Gym 0.15.7 SHA512 hash_seed, with native uint32 chunk semantics."""
    digest = hashlib.sha512(str(_gym_015_create_seed(seed)).encode("utf8")).digest()[:8]
    # Gym's _bigint_from_bytes views bytes as native unsigned 32-bit chunks.
    # The frozen reference host is x86 (little endian).
    chunks = [int.from_bytes(digest[i:i + 4], "little", signed=False) for i in (0, 4)]
    return sum(chunk << (32 * index) for index, chunk in enumerate(chunks))


def _gym_015_int_list_from_bigint(value: int) -> list[int]:
    """Gym 0.15.7 conversion used as the seed argument to RandomState."""
    words = []
    while value:
        words.append(value & 0xFFFFFFFF)
        value >>= 32
    return words or [0]


def _dcd_random_state(seed: int):
    """Create DCD's Gym 0.15.7 integer-seeded NumPy RandomState locally."""
    import numpy as np
    rng = np.random.RandomState()
    rng.seed(_gym_015_int_list_from_bigint(_gym_015_hash_seed(seed)))
    return rng


def _minimax_level(family: str, seed: int):
    """Generate through the exact pinned Minimax environment implementation."""
    import jax
    import numpy as np
    from minimax.envs.maze import maze_ood

    classes = {
        "FourRooms": maze_ood.FourRooms,
        "Crossing": maze_ood.Crossing,
        "PerfectMaze": maze_ood.PerfectMaze,
        "PerfectMazeMediumMinimax": maze_ood.PerfectMazeMedium,
    }
    env_cls = classes[family]
    if family == "FourRooms":
        env = env_cls(height=17, width=17, max_episode_steps=250)
    elif family == "Crossing":
        env = env_cls(height=9, width=9, n_crossings=5, max_episode_steps=484)
    elif family == "PerfectMaze":
        env = env_cls(height=13, width=13, max_episode_steps=450)
    else:
        env = env_cls(max_episode_steps=882)
    _, state = env.reset_env(jax.random.PRNGKey(seed))
    return _level(np.asarray(state.wall_map), np.asarray(state.agent_pos), np.asarray(state.goal_pos), int(np.asarray(state.agent_dir_idx)))


def _connected(walls: np.ndarray, start: tuple[int, int], goal: tuple[int, int]) -> bool:
    h, w = len(walls), len(walls[0])
    todo = [start]
    seen = {start}
    while todo:
        x, y = todo.pop()
        for nx, ny in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
            p = (nx, ny)
            if 0 <= nx < w and 0 <= ny < h and not walls[ny][nx] and p not in seen:
                seen.add(p)
                todo.append(p)
    return goal in seen


def _validate_level_payload(p: dict, require_tree: bool = False):
    """Validate a plain-Python level payload (also usable without JAX/NumPy)."""
    walls = p["wall_map"]
    h, w = len(walls), len(walls[0])
    ax, ay = p["agent_pos"]
    gx, gy = p["goal_pos"]
    if (w, h) != (p["width"], p["height"]) or min(ax, ay, gx, gy) < 0 or max(ax, gx) >= w or max(ay, gy) >= h:
        raise ValueError("Malformed level dimensions or position")
    if (ax, ay) == (gx, gy) or walls[ay][ax] or walls[gy][gx]:
        raise ValueError("Agent/goal invalid or placed in wall")
    if not _connected(walls, (ax, ay), (gx, gy)):
        raise ValueError("Generated level has no path from agent to goal")
    if require_tree:
        cell_h, cell_w = (h + 1) // 2, (w + 1) // 2
        nodes = [(y, x) for y in range(cell_h) for x in range(cell_w)]
        if any(walls[2*y][2*x] for y, x in nodes):
            raise ValueError("Perfect-maze logical cell unexpectedly blocked")
        edge_count = sum(
            not walls[y + y2][x + x2]
            for y, x in nodes
            for y2, x2 in ((y + 1, x), (y, x + 1))
            if y2 < cell_h and x2 < cell_w
        )
        if edge_count != len(nodes) - 1:
            raise ValueError(f"Logical-cell graph is not a tree: {edge_count} edges / {len(nodes)} vertices")


def _validate_level(level, require_tree: bool = False):
    from .definitions import level_payload
    _validate_level_payload(level_payload(level), require_tree=require_tree)


def _accept_unique_candidates(
    candidate_seeds,
    build_candidate,
    identify_candidate,
    *,
    target_count: int,
    family: str,
    max_attempts: int = 100_000,
):
    """Accept the first target_count unique identities from a deterministic seed stream.

    ``identify_candidate`` returns ``(full_hash, prefab_collision_names)``.
    Topology collisions are retained for explicit scoring exclusion; only a
    duplicate full-Level identity is rejected.
    """
    accepted = []
    seen_full = set()
    duplicate_full_rejections = 0
    prefab_topology_collisions = 0
    candidate_attempts = 0
    seeds = iter(candidate_seeds)

    while len(accepted) < target_count and candidate_attempts < max_attempts:
        try:
            seed = int(next(seeds))
        except StopIteration:
            break
        candidate_attempts += 1
        candidate = build_candidate(seed)
        full_hash, collision_names = identify_candidate(candidate)
        if full_hash in seen_full:
            duplicate_full_rejections += 1
            continue
        seen_full.add(full_hash)
        collisions = list(collision_names)
        prefab_topology_collisions += bool(collisions)
        accepted.append((seed, candidate, collisions))

    if len(accepted) != target_count:
        raise RuntimeError(
            f"Could not generate {target_count} unique full-Level identities for {family}: "
            f"accepted={len(accepted)}, candidate_attempts={candidate_attempts}, "
            f"duplicate_full_rejections={duplicate_full_rejections}, "
            f"prefab_topology_collisions={prefab_topology_collisions}, "
            f"max_attempts={max_attempts}"
        )
    stats = {
        "candidate_attempts": candidate_attempts,
        "duplicate_full_rejections": duplicate_full_rejections,
        "prefab_topology_collisions": prefab_topology_collisions,
    }
    return accepted, stats


def _prefab_topology_hashes():
    import jax
    from jaxued.environments.maze import Level
    levels=Level.load_prefabs(PREFABS)
    return {name:identity_hashes(jax.tree_util.tree_map(lambda x:x[i],levels))[1]
            for i,name in enumerate(PREFABS)}

def generate_families(selected: list[str], master_seed: int = MASTER_SEED) -> tuple[dict[str, list[dict]], dict[str, dict[str, int]]]:
    import numpy as np
    verify_references()
    prefab_hashes = _prefab_topology_hashes()
    datasets = {}
    generation_stats = {}
    for family in selected:
        meta = FAMILIES[family]
        children = np.random.SeedSequence(master_seed).spawn(len(FAMILIES))
        seed_rng = np.random.default_rng(children[list(FAMILIES).index(family)])
        records = []
        is_static = family in ("SmallCorridor", "LargeCorridor")
        if is_static:
            # These are exhaustive fixed sets; keep exactly their protocol rows.
            candidates = [(master_seed, level, []) for level, _ in _dcd_corridor_levels(family)]
            if len(candidates) != meta["n_levels"]:
                raise RuntimeError(f"Static {family} emitted {len(candidates)} levels, expected {meta['n_levels']}")
            stats = {
                "candidate_attempts": len(candidates),
                "duplicate_full_rejections": 0,
                "prefab_topology_collisions": 0,
            }
        else:
            def candidate_seeds():
                while True:
                    yield int(seed_rng.integers(0, 2**31 - 1, dtype=np.int64))

            def build(seed):
                if family in ("PerfectMazeMedium", "PerfectMazeLarge", "PerfectMazeXL"):
                    size = {"PerfectMazeMedium": 21, "PerfectMazeLarge": 51, "PerfectMazeXL": 101}[family]
                    level = _kruskal_dcd(size, seed)
                    _validate_level(level, require_tree=True)
                else:
                    level = _minimax_level(family, seed)
                    _validate_level(level, require_tree=family.startswith("PerfectMaze"))
                return level

            def identify(level):
                rec = level_to_record(level, family=family, index=0, generation_seed=0)
                collisions = []
                if (rec["width"], rec["height"]) == (13, 13):
                    collisions = [n for n, digest in prefab_hashes.items() if digest == rec["topology_sha256"]]
                return rec["level_sha256"], collisions

            candidates, stats = _accept_unique_candidates(
                candidate_seeds(), build, identify,
                target_count=meta["n_levels"], family=family,
            )

        for index, (seed, level, collision_names) in enumerate(candidates):
            generation_seed = master_seed if is_static else seed
            _validate_level(level, require_tree=(family.startswith("PerfectMaze") and not is_static))
            rec = level_to_record(level, family=family, index=index, generation_seed=generation_seed)
            if is_static and any(rec["level_sha256"] == prior["level_sha256"] for prior in records):
                raise ValueError(f"Duplicate full-Level identity in fixed static family {family}: {rec['level_sha256']}")
            # Defensive consistency check: preserve the identity used during acceptance.
            if not is_static:
                accepted_hash, accepted_collisions = identify(level)
                if accepted_hash != rec["level_sha256"] or accepted_collisions != collision_names:
                    raise RuntimeError(f"Candidate identity changed while recording {family} index {index}")
            collision_names = []
            if is_static and (rec["width"], rec["height"]) == (13, 13):
                collision_names = [n for n, digest in prefab_hashes.items() if digest == rec["topology_sha256"]]
            elif not is_static:
                collision_names = candidates[index][2]
            rec["prefab_topology_collisions"] = collision_names
            rec["excluded_from_scoring"] = bool(collision_names)
            records.append(rec)
        datasets[family] = records
        # Count only accepted output records, including retained prefab matches.
        stats["prefab_topology_collisions"] = sum(bool(row["prefab_topology_collisions"]) for row in records)
        generation_stats[family] = stats
    return datasets, generation_stats


def write_dataset(datasets: dict[str, list[dict]], output: Path, master_seed: int, generation_stats: dict[str, dict[str, int]] | None = None):
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty output directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema_version": 1,
        "master_seed": int(master_seed), "references_sha256": verify_references(),
        "dcd_rng_compatibility": {
            "target": {"gym": "0.15.7", "gym_minigrid": "1.0.1", "networkx": "2.5"},
            "implementation": "exact-seed local port for integer seeds; Gym SHA512/hash-seed RandomState initialization, both DCD corner draws, NetworkX 2.5 grid_graph edge iteration, then in-place edge shuffle",
        },
        "families": {},
    }
    for family, records in datasets.items():
        path = output / f"{family}.jsonl"
        path.write_text("".join(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n" for row in records))
        family_stats = (generation_stats or {}).get(family, {})
        manifest["families"][family] = {"file": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "levels": len(records), "excluded_prefab_collisions": sum(r["excluded_from_scoring"] for r in records), **family_stats, **FAMILIES[family]}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--master-seed", type=int, default=MASTER_SEED)
    parser.add_argument("--family", action="append", choices=tuple(FAMILIES), help="Repeat to select families; default generates all nine families")
    args = parser.parse_args()
    import os
    args.output=args.output or Path(os.environ.get("CURRICULUM_WORK_DIR","/work"))/"chapter_05/datasets/ood"
    if args.output.exists() and any(args.output.iterdir()):raise FileExistsError(args.output)
    if args.master_seed < 0 or (args.family and len(set(args.family)) != len(args.family)):
        parser.error("Use a nonnegative master seed and distinct families")
    datasets, generation_stats = generate_families(args.family or list(FAMILIES), args.master_seed)
    write_dataset(datasets, args.output, args.master_seed, generation_stats)
    print(json.dumps({f: len(rows) for f, rows in datasets.items()}, sort_keys=True))


if __name__ == "__main__":
    main()
