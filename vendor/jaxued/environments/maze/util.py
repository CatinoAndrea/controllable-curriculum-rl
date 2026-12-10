# Derived from JaxUED by Samuel Coward (Apache-2.0; see package LICENSE).
# Modified for this distribution: reduced package exports and/or unused maze helpers.
import jax
import jax.numpy as jnp
import chex
from .level import Level
from .env import DIR_TO_VEC
from typing import Callable

def make_level_generator(height: int, width: int, n_walls: int) -> Callable[[chex.PRNGKey], Level]:
    """This takes in a height, width and number of walls and returns a function that takes in a PRNGKey and returns a level.

    Args:
        height (int):
        width (int):
        n_walls (int):
    """
    def sample(rng: chex.PRNGKey) -> Level:
        max_w, max_h = width, height
        all_pos = jnp.arange(max_w * max_h, dtype=jnp.uint32)
        valid_mask = (all_pos % max_w < width) & (all_pos < max_w * height)

        rng_wall, rng_agent_pos, rng_agent_dir, rng_goal = jax.random.split(rng, 4)
        # n_walls = jax.random.choice(rng_n_walls, n_walls+1)

        choices = jax.random.choice(rng_wall, max_w*max_h, shape=(max_w*max_h,), p=valid_mask, replace=True)
        choices = jnp.where(all_pos < n_walls, choices, choices[0])
        occupied_mask = jnp.zeros(max_w * max_h, dtype=jnp.bool_).at[choices].set(n_walls > 0) | ~valid_mask
        wall_map = occupied_mask.reshape(max_h, max_w)

        # Reset agent position + dir
        agent_idx = jax.random.choice(rng_agent_pos, all_pos, shape=(1,), p=(~occupied_mask).astype(jnp.float32))
        occupied_mask = occupied_mask.at[agent_idx].set(True)
        agent_pos = jnp.array([agent_idx%max_w, agent_idx//max_w], dtype=jnp.uint32).flatten()

        # Reset agent direction
        agent_dir = jax.random.choice(rng_agent_dir, jnp.arange(len(DIR_TO_VEC), dtype=jnp.uint8))

        # Reset goal position
        goal_idx = jax.random.choice(rng_goal, all_pos, shape=(1,), p=(~occupied_mask).astype(jnp.float32))
        goal_pos = jnp.array([goal_idx%max_w, goal_idx//max_w], dtype=jnp.uint32).flatten()

        return Level(wall_map, goal_pos, agent_pos, agent_dir, width, height)

    return sample
