"""Load user-generated solvable maze datasets."""
import pickle
from pathlib import Path
import jax
import numpy as np
from jaxued.environments.maze import Level

def load_levels(path: Path):
    """Load original SFL pickles or compact PCGRL ``levels.npz`` files."""

    if path.suffix == ".npz":
        with np.load(path) as payload:
            wall_maps = np.asarray(payload["wall_maps"], dtype=np.bool_)
            level_count, height, width = wall_maps.shape
            return Level(
                wall_map=wall_maps,
                goal_pos=np.asarray(
                    payload["goal_positions"], dtype=np.uint32
                ),
                agent_pos=np.asarray(
                    payload["agent_positions"], dtype=np.uint32
                ),
                agent_dir=np.asarray(
                    payload["agent_directions"], dtype=np.uint8
                ),
                width=np.full(level_count, width, dtype=np.uint32),
                height=np.full(level_count, height, dtype=np.uint32),
            )

    with path.open("rb") as file:
        payload = pickle.load(file)

    levels = payload["level"]
    if isinstance(levels, list):
        levels = jax.tree_util.tree_map(
            lambda *values: np.concatenate(
                [np.asarray(value) for value in values],
                axis=0,
            ),
            *levels,
        )
    else:
        levels = jax.tree_util.tree_map(np.asarray, levels)
    return levels
