# Contains adaptations of Sampling for Learnability (Rutherford et al., 2024).
# Upstream: https://github.com/amacrutherford/sampling-for-learnability (Apache-2.0).
# Modified for this research: curriculum, training/evaluation interfaces and/or logging.
# See the component LICENSE for the upstream license.
"""Evaluate one MiniGrid checkpoint on a fixed sampled level set.

The protocol matches the MiniGrid branch of SFL's ``EvalSampledRunner``:
each level is copied across several parallel actors, AutoReplay resets every
completed episode to the same level, and per-level outcomes are weighted by
the number of completed episodes. Evaluation is chunked to bound accelerator
memory and to make 10k/100k-level experiments practical.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
from pathlib import Path
from typing import NamedTuple

import distrax
import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from jaxued.environments import Maze
from jaxued.environments.maze import Level
from jaxued.wrappers import AutoReplayWrapper
from tqdm.auto import tqdm

from training.model import ActorCritic
from training.train_utils import load_params


MAX_EPISODES_PER_ACTOR = 100


class ActorOutcomes(NamedTuple):
    success_rate: jax.Array
    mean_return: jax.Array
    mean_episode_length: jax.Array
    num_episodes: jax.Array


class LevelOutcomes(NamedTuple):
    win_rates: jax.Array
    returns: jax.Array
    episode_lengths: jax.Array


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


def calculate_actor_outcomes(
    dones: jax.Array,
    rewards: jax.Array,
) -> ActorOutcomes:
    """Reproduce SFL's episode aggregation for every parallel actor."""

    rollout_steps = dones.shape[0]
    timestep_indices = jnp.arange(rollout_steps)

    def calculate_one(actor_dones, actor_rewards):
        done_indices = jnp.argwhere(
            actor_dones,
            size=MAX_EPISODES_PER_ACTOR,
            fill_value=rollout_steps,
        ).squeeze(axis=-1)
        valid = done_indices != rollout_steps
        start_indices = jnp.concatenate(
            [
                jnp.array([-1], dtype=done_indices.dtype),
                done_indices[:-1],
            ]
        )

        def calculate_episode(start, end):
            mask = (
                (timestep_indices > start)
                & (timestep_indices <= end)
                & (end != rollout_steps)
            )
            episode_return = jnp.sum(actor_rewards * mask)
            success = jnp.sum((actor_rewards > 0) * mask)
            episode_length = end - start
            return episode_return, success, episode_length

        episode_returns, successes, episode_lengths = jax.vmap(
            calculate_episode
        )(start_indices, done_indices)

        return ActorOutcomes(
            success_rate=successes.mean(where=valid),
            mean_return=episode_returns.mean(where=valid),
            mean_episode_length=episode_lengths.mean(where=valid),
            num_episodes=valid.sum(),
        )

    return jax.vmap(calculate_one, in_axes=(1, 1))(dones, rewards)


def evaluate_level_chunk(
    *,
    reset_rng: jax.Array,
    rollout_rng: jax.Array,
    levels,
    environment,
    network,
    parameters,
    episodes_per_level: int,
) -> LevelOutcomes:
    """Evaluate a fixed-size chunk using the official SFL protocol."""

    level_count = jax.tree_util.tree_leaves(levels)[0].shape[0]
    repeated_levels = jax.tree_util.tree_map(
        lambda value: jnp.repeat(
            value[:, None],
            episodes_per_level,
            axis=1,
        ).reshape(
            (level_count * episodes_per_level,) + value.shape[1:]
        ),
        levels,
    )
    actor_count = level_count * episodes_per_level

    observations, states = jax.vmap(
        environment.reset_to_level,
        in_axes=(0, 0, None),
    )(
        jax.random.split(reset_rng, actor_count),
        repeated_levels,
        environment.default_params,
    )

    hidden = ActorCritic.initialize_carry((actor_count,))
    initial_done = jnp.zeros(actor_count, dtype=bool)

    rollout_steps = environment.default_params.max_steps_in_episode
    actor_rngs = jax.random.split(rollout_rng, actor_count)
    step_rngs = jax.vmap(
        lambda key: jax.random.split(key, rollout_steps)
    )(actor_rngs)
    step_rngs = jnp.swapaxes(step_rngs, 0, 1)

    def step(carry, actor_step_rngs):
        hidden, observations, states, previous_done = carry

        model_input = jax.tree_util.tree_map(
            lambda value: value[None, ...],
            (observations, previous_done),
        )
        hidden, policy, _ = network.apply(
            parameters,
            model_input,
            hidden,
        )
        logits = policy.logits_parameter().squeeze(axis=0)

        first_splits = jax.vmap(lambda key: jax.random.split(key, 2))(
            actor_step_rngs
        )
        action_rngs = first_splits[:, 1]
        environment_splits = jax.vmap(
            lambda key: jax.random.split(key, 2)
        )(first_splits[:, 0])
        environment_rngs = environment_splits[:, 1]

        actions = jax.vmap(
            lambda actor_logits, actor_rng: distrax.Categorical(
                logits=actor_logits
            ).sample(seed=actor_rng)
        )(logits, action_rngs)

        observations, states, rewards, dones, _ = jax.vmap(
            environment.step,
            in_axes=(0, 0, 0, None),
        )(
            environment_rngs,
            states,
            actions,
            environment.default_params,
        )

        return (
            hidden,
            observations,
            states,
            dones,
        ), (dones, rewards)

    _, (dones, rewards) = jax.lax.scan(
        step,
        (
            hidden,
            observations,
            states,
            initial_done,
        ),
        xs=step_rngs,
    )

    actor_outcomes = calculate_actor_outcomes(dones, rewards)

    def aggregate(values):
        values = values.reshape(level_count, episodes_per_level)
        weights = actor_outcomes.num_episodes.reshape(
            level_count,
            episodes_per_level,
        )
        return jnp.where(weights > 0, values * weights, 0).sum(axis=1) / weights.sum(axis=1)

    return LevelOutcomes(
        win_rates=aggregate(actor_outcomes.success_rate),
        returns=aggregate(actor_outcomes.mean_return),
        episode_lengths=aggregate(actor_outcomes.mean_episode_length),
    )


def evaluate_in_chunks(
    *,
    rng: jax.Array,
    levels,
    environment,
    network,
    parameters,
    chunk_size: int,
    episodes_per_level: int,
) -> pd.DataFrame:
    """Evaluate all levels while keeping only one chunk on the GPU."""

    total_levels = jax.tree_util.tree_leaves(levels)[0].shape[0]
    win_rates = np.empty(total_levels, dtype=np.float32)
    returns = np.empty(total_levels, dtype=np.float32)
    episode_lengths = np.empty(total_levels, dtype=np.float32)

    @jax.jit
    def evaluate_compiled(reset_rng, rollout_rng, chunk_levels):
        return evaluate_level_chunk(
            reset_rng=reset_rng,
            rollout_rng=rollout_rng,
            levels=chunk_levels,
            environment=environment,
            network=network,
            parameters=parameters,
            episodes_per_level=episodes_per_level,
        )

    progress = tqdm(total=total_levels, unit="level", desc="Evaluating levels")
    for start in range(0, total_levels, chunk_size):
        stop = min(start + chunk_size, total_levels)
        # Preserve the two-split sequence used by the original rollout script:
        # one key constructs the runner, the next key performs the rollout.
        rng, reset_rng = jax.random.split(rng)
        rng, rollout_rng = jax.random.split(rng)
        chunk = jax.tree_util.tree_map(
            lambda value: value[start:stop],
            levels,
        )

        result = jax.device_get(
            evaluate_compiled(reset_rng, rollout_rng, chunk)
        )
        win_rates[start:stop] = np.asarray(result.win_rates)
        returns[start:stop] = np.asarray(result.returns)
        episode_lengths[start:stop] = np.asarray(result.episode_lengths)
        progress.update(stop - start)

        del chunk, result

    progress.close()
    return pd.DataFrame(
        {
            "env-id": np.arange(total_levels, dtype=np.int64),
            "win-rates": win_rates,
            "returns": returns,
            "episode-lengths": episode_lengths,
        }
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a MiniGrid SFL checkpoint on sampled levels.",
    )
    parser.add_argument("--levels", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rollout-seed", type=int, required=True)
    parser.add_argument("--score-seed", type=int,
                        help="Independent second rollout pass for lower-tail success")
    parser.add_argument("--tail-fraction", type=float, action="append",
                        help="Repeatable lower-tail fraction; default 0.001, 0.01, 0.05, 0.10")
    parser.add_argument("--episodes-per-level", type=int, default=10)
    parser.add_argument("--chunk-size", type=int, default=10)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.episodes_per_level <= 0:
        raise ValueError("episodes-per-level must be positive")
    if args.chunk_size <= 0:
        raise ValueError("chunk-size must be positive")

    for seed in (args.rollout_seed, args.score_seed):
        if seed is not None and not 0 <= seed < 2**32:
            raise ValueError("Rollout seeds must be unsigned 32-bit integers")
    if args.output.exists():
        raise FileExistsError(args.output)
    fractions = args.tail_fraction or [0.001, 0.01, 0.05, 0.10]
    if any(not 0 < q <= 1 for q in fractions):
        raise ValueError("tail-fraction must be in (0,1]")
    if args.tail_fraction and args.score_seed is None:
        raise ValueError("tail-fraction requires score-seed")
    score_path = args.output.with_name(args.output.stem + "_score.csv")
    summary_path = args.output.with_name(args.output.stem + "_metrics.json")
    if args.score_seed is not None:
        if args.score_seed == args.rollout_seed:
            raise ValueError("Ranking and scoring seeds must differ")
        for path in (score_path, summary_path):
            if path.exists(): raise FileExistsError(path)
    levels = load_levels(args.levels)
    walls = np.asarray(levels.wall_map)
    count = walls.shape[0]
    if walls.shape != (count, 13, 13) or count == 0:
        raise ValueError("Expected a nonempty collection of 13x13 maze levels")
    if not all(np.asarray(getattr(levels, name)).shape == (count,) for name in ("width", "height", "agent_dir")):
        raise ValueError("Invalid batched level dimensions")
    if not np.all(np.asarray(levels.width) == 13) or not np.all(np.asarray(levels.height) == 13):
        raise ValueError("Expected 13x13 level metadata")
    if not np.all((np.asarray(levels.agent_dir) >= 0) & (np.asarray(levels.agent_dir) < 4)):
        raise ValueError("Invalid agent directions")
    for pos in (levels.agent_pos, levels.goal_pos):
        pos = np.asarray(pos)
        if pos.shape != (count, 2) or np.any(pos < 0) or np.any(pos >= 13):
            raise ValueError("Invalid endpoint coordinates")
        if np.any(walls[np.arange(count), pos[:,1], pos[:,0]]):
            raise ValueError("Endpoint lies on a wall")
    if np.any(np.all(np.asarray(levels.agent_pos)==np.asarray(levels.goal_pos), axis=1)):
        raise ValueError("Start and goal must differ")
    environment = AutoReplayWrapper(Maze(normalize_obs=True))
    network = ActorCritic(
        action_dim=environment.action_space(environment.default_params).n,
    )
    parameters = load_params(args.checkpoint)

    results = evaluate_in_chunks(
        rng=jax.random.PRNGKey(args.rollout_seed),
        levels=levels,
        environment=environment,
        network=network,
        parameters=parameters,
        chunk_size=args.chunk_size,
        episodes_per_level=args.episodes_per_level,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.output, index=False, mode="x")
    if args.score_seed is not None:
        scores = evaluate_in_chunks(
            rng=jax.random.PRNGKey(args.score_seed),
            levels=levels, environment=environment, network=network,
            parameters=parameters, chunk_size=args.chunk_size,
            episodes_per_level=args.episodes_per_level,
        )
        ids = results["env-id"].to_numpy()
        if not np.array_equal(ids, scores["env-id"].to_numpy()):
            raise RuntimeError("Ranking and scoring passes differ in level order")
        rank = results["win-rates"].to_numpy()
        score = scores["win-rates"].to_numpy()
        if not len(rank) or not np.isfinite(rank).all() or not np.isfinite(score).all():
            raise ValueError("Nonfinite or empty evaluation")
        order = np.lexsort((ids, rank))  # ties by increasing environment id
        tails = {}
        for q in fractions:
            count = max(1, int(q * len(order)))
            tails[str(q)] = {"count": count, "success": float(score[order[:count]].mean())}
        scores.to_csv(score_path, index=False, mode="x")
        payload = {
            "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
            "dataset_sha256": hashlib.sha256(args.levels.read_bytes()).hexdigest(),
            "ranking_seed": args.rollout_seed, "scoring_seed": args.score_seed,
            "actors_per_level": args.episodes_per_level, "chunk_size": args.chunk_size,
            "levels": len(order), "rank_mean": float(rank.mean()), "score_mean": float(score.mean()),
            "lower_tail_success": tails, "tie_break": "env-id ascending",
        }
        with summary_path.open("x") as f:
            json.dump(payload, f, indent=2, allow_nan=False)
        print(f"Independent lower-tail results: {summary_path}")
    print(
        f"Saved {len(results)} evaluated levels to {args.output}\n"
        f"Mean win rate: {results['win-rates'].mean():.6f}\n"
        f"Mean return: {results['returns'].mean():.6f}"
    )


if __name__ == "__main__":
    main()
