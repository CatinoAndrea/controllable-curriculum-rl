# Contains adaptations of Sampling for Learnability (Rutherford et al., 2024).
# Upstream: https://github.com/amacrutherford/sampling-for-learnability (Apache-2.0).
# Modified for this research: curriculum, training/evaluation interfaces and/or logging.
# See the component LICENSE for the upstream license.
"""Generate a fixed set of random, solvable MiniGrid Maze levels.

This is the first stage of the MiniGrid evaluation protocol. It preserves the
level distribution used by the original SFL implementation while exposing the
experiment settings through a command-line interface.
"""

from __future__ import annotations

import argparse
import os
import pickle
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from jaxued.environments.maze.env import Maze
from jaxued.environments.maze.env_solved import MazeSolved
from jaxued.environments.maze.util import make_level_generator
from tqdm.auto import tqdm


DEFAULT_LEVEL_COUNT = 1_000
DEFAULT_BATCH_SIZE = 10
DEFAULT_SEED = 0
DEFAULT_HEIGHT = 13
DEFAULT_WIDTH = 13
DEFAULT_WALL_COUNT = 60


def generate_solvable_levels(
    *,
    level_count: int,
    batch_size: int,
    seed: int,
    height: int,
    width: int,
    wall_count: int,
) -> tuple[object, object]:
    """Sample levels until ``level_count`` solvable instances are collected."""

    if level_count <= 0:
        raise ValueError("level_count must be positive")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")

    if height < 2 or width < 2 or not 0 <= wall_count <= height*width-2:
        raise ValueError("Invalid maze dimensions or wall count")
    if not 0 <= seed < 2**32:
        raise ValueError("Seed must be an unsigned 32-bit integer")
    environment = Maze(max_height=height, max_width=width)
    solved_environment = MazeSolved(max_height=height, max_width=width)
    sample_level = make_level_generator(height, width, wall_count)

    rng = jax.random.PRNGKey(seed)
    state_batches = []
    level_batches = []
    collected = 0

    progress = tqdm(total=level_count, desc="Generating solvable levels")
    while collected < level_count:
        requested = min(batch_size, level_count - collected)

        # As in the original script, oversample by a factor of two before
        # discarding levels whose goal cannot be reached.
        candidate_count = max(2 * requested, 2)
        rng, sample_rng = jax.random.split(rng)
        candidate_rngs = jax.random.split(sample_rng, candidate_count)

        levels = jax.vmap(sample_level)(candidate_rngs)
        _, states = jax.vmap(environment.reset_to_level)(
            candidate_rngs,
            levels,
        )
        _, solved_states = jax.vmap(solved_environment.reset_to_level)(
            candidate_rngs,
            levels,
        )

        minimum_steps = jax.vmap(solved_environment.min_steps_to_goal)(
            solved_states
        )
        valid_mask = jnp.isfinite(minimum_steps)
        valid_indices = jnp.nonzero(
            valid_mask,
            size=candidate_count,
            fill_value=0,
        )[0]
        valid_count = int(valid_mask.sum())
        take = min(requested, valid_count)

        if take == 0:
            continue

        selected_indices = valid_indices[:take]
        selected_states = jax.tree_util.tree_map(
            lambda value: value[selected_indices],
            states,
        )
        selected_levels = jax.tree_util.tree_map(
            lambda value: value[selected_indices],
            levels,
        )

        # Move accepted batches to host RAM immediately. Keeping every batch
        # as a JAX device array eventually exhausts GPU memory for 100k-level
        # evaluation sets.
        state_batches.append(
            jax.tree_util.tree_map(
                lambda value: np.asarray(jax.device_get(value)),
                selected_states,
            )
        )
        level_batches.append(
            jax.tree_util.tree_map(
                lambda value: np.asarray(jax.device_get(value)),
                selected_levels,
            )
        )
        collected += take
        progress.update(take)

    progress.close()

    states = jax.tree_util.tree_map(
        lambda *values: np.concatenate(values, axis=0),
        *state_batches,
    )
    levels = jax.tree_util.tree_map(
        lambda *values: np.concatenate(values, axis=0),
        *level_batches,
    )
    return states, levels


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate random solvable MiniGrid Maze levels.",
    )
    parser.add_argument("--level-count", type=int, default=DEFAULT_LEVEL_COUNT)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--height", type=int, default=DEFAULT_HEIGHT)
    parser.add_argument("--width", type=int, default=DEFAULT_WIDTH)
    parser.add_argument("--wall-count", type=int, default=DEFAULT_WALL_COUNT)
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=(
            "Output pickle path. Defaults to "
            "CURRICULUM_WORK_DIR/chapter_02/datasets/"
            "minigrid_solvable_<N>_seed_<SEED>.pkl."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output = args.output or (Path(os.environ.get("CURRICULUM_WORK_DIR", "/work")) / "chapter_02/datasets" / f"minigrid_solvable_{args.level_count}_seed_{args.seed}.pkl")

    if output.exists():
        raise FileExistsError(output)
    states, levels = generate_solvable_levels(
        level_count=args.level_count,
        batch_size=args.batch_size,
        seed=args.seed,
        height=args.height,
        width=args.width,
        wall_count=args.wall_count,
    )

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as file:
        pickle.dump(
            {
                "state": states,
                "level": levels,
                "metadata": {
                    "level_count": args.level_count,
                    "batch_size": args.batch_size,
                    "seed": args.seed,
                    "height": args.height,
                    "width": args.width,
                    "wall_count": args.wall_count,
                },
            },
            file,
        )

    print(f"Saved {args.level_count} solvable levels to {output}")


if __name__ == "__main__":
    main()
