# Contains adaptations of Sampling for Learnability (Rutherford et al., 2024).
# Upstream: https://github.com/amacrutherford/sampling-for-learnability (Apache-2.0).
# Modified for this research: curriculum, training/evaluation interfaces and/or logging.
# See the component LICENSE for the upstream license.
"""
Run SFL on Minigrid Maze using the JaxUED environment.
"""

from training.train_utils import prepare_output, append_metrics, save_model
import chex
import jax
import jax.experimental
import jax.numpy as jnp
import flax.linen as nn
import numpy as np
import optax
from flax.linen.initializers import constant, orthogonal
from typing import Sequence, NamedTuple, Any, Dict, Tuple
from flax.training.train_state import TrainState
import hydra
from omegaconf import OmegaConf
import os
from functools import partial
import time
import wandb

from jaxued.environments import Maze
from jaxued.wrappers import AutoReplayWrapper
from jaxued.environments.maze import Level, make_level_generator

import typing
import distrax

from flax.traverse_util import flatten_dict, unflatten_dict
from safetensors.flax import save_file, load_file

from jaxued.environments.underspecified_env import (
    EnvParams,
    EnvState,
    Observation,
    UnderspecifiedEnv,
)
from jaxued.linen import ResetRNN

def save_params(
    params: typing.Dict,
    filename: typing.Union[str, os.PathLike],
) -> None:
    flattened_dict = flatten_dict(params, sep=",")
    save_file(flattened_dict, filename)


def load_params(
    filename: typing.Union[str, os.PathLike],
) -> typing.Dict:
    flattened_dict = load_file(filename)
    return unflatten_dict(flattened_dict, sep=",")

def evaluate_rnn(
    rng: chex.PRNGKey,
    env: UnderspecifiedEnv,
    env_params: EnvParams,
    train_state: TrainState,
    init_hstate: chex.ArrayTree,
    init_obs: Observation,
    init_env_state: EnvState,
    max_episode_length: int,
) -> Tuple[chex.Array, chex.Array, chex.Array]:
    """This runs the RNN on the environment, given an initial state and observation, and returns (states, rewards, episode_lengths)

    Args:
        rng (chex.PRNGKey):
        env (UnderspecifiedEnv):
        env_params (EnvParams):
        train_state (TrainState):
        init_hstate (chex.ArrayTree): Shape (num_levels, )
        init_obs (Observation): Shape (num_levels, )
        init_env_state (EnvState): Shape (num_levels, )
        max_episode_length (int):

    Returns:
        Tuple[chex.Array, chex.Array, chex.Array]: (States, rewards, episode lengths) ((NUM_STEPS, NUM_LEVELS), (NUM_STEPS, NUM_LEVELS), (NUM_LEVELS,)
    """
    num_levels = jax.tree_util.tree_flatten(init_obs)[0][0].shape[0]

    def step(carry, _):
        rng, hstate, obs, state, done, mask, episode_length = carry
        rng, rng_action, rng_step = jax.random.split(rng, 3)

        x = jax.tree_map(lambda x: x[None, ...], (obs, done))
        hstate, pi, _ = train_state.apply_fn(train_state.params, x, hstate)
        action = pi.sample(seed=rng_action).squeeze(0)

        obs, next_state, reward, done, _ = jax.vmap(
            env.step, in_axes=(0, 0, 0, None)
        )(jax.random.split(rng_step, num_levels), state, action, env_params)

        next_mask = mask & ~done
        episode_length += mask

        return (rng, hstate, obs, next_state, done, next_mask, episode_length), (state, reward)

    (_, _, _, _, _, _, episode_lengths), (states, rewards) = jax.lax.scan(
        step,
        (
            rng,
            init_hstate,
            init_obs,
            init_env_state,
            jnp.zeros(num_levels, dtype=bool),
            jnp.ones(num_levels, dtype=bool),
            jnp.zeros(num_levels, dtype=jnp.int32),
        ),
        None,
        length=max_episode_length,
    )

    return states, rewards, episode_lengths


class ActorCritic(nn.Module):
    """This is an actor critic class that uses an LSTM
    """
    action_dim: Sequence[int]
    is_recurrent: bool = True

    @nn.compact
    def __call__(self, inputs, hidden):
        obs, dones = inputs

        img_embed = nn.Conv(16, kernel_size=(3, 3), strides=(1, 1), padding="VALID")(obs.image)
        img_embed = img_embed.reshape(*img_embed.shape[:-3], -1)
        img_embed = nn.relu(img_embed)

        dir_embed = jax.nn.one_hot(obs.agent_dir, 4)
        dir_embed = nn.Dense(5, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0), name="scalar_embed")(dir_embed)

        embedding = jnp.append(img_embed, dir_embed, axis=-1)

        hidden, embedding = ResetRNN(nn.OptimizedLSTMCell(features=256))((embedding, dones), initial_carry=hidden)

        actor_mean = nn.Dense(32, kernel_init=orthogonal(2), bias_init=constant(0.0), name="actor0")(embedding)
        actor_mean = nn.relu(actor_mean)
        actor_mean = nn.Dense(self.action_dim, kernel_init=orthogonal(0.01), bias_init=constant(0.0), name="actor1")(actor_mean)
        pi = distrax.Categorical(logits=actor_mean)

        critic = nn.Dense(32, kernel_init=orthogonal(2), bias_init=constant(0.0), name="critic0")(embedding)
        critic = nn.relu(critic)
        critic = nn.Dense(1, kernel_init=orthogonal(1.0), bias_init=constant(0.0), name="critic1")(critic)

        return hidden, pi, jnp.squeeze(critic, axis=-1)

    @staticmethod
    def initialize_carry(batch_dims):
        return nn.OptimizedLSTMCell(features=256).initialize_carry(jax.random.PRNGKey(0), (*batch_dims, 256))


class Transition(NamedTuple):
    global_done: jnp.ndarray
    done: jnp.ndarray
    action: jnp.ndarray
    value: jnp.ndarray
    reward: jnp.ndarray
    log_prob: jnp.ndarray
    obs: jnp.ndarray
    mask: jnp.ndarray
    info: jnp.ndarray

class RolloutBatch(NamedTuple):
    obs: jnp.ndarray
    actions: jnp.ndarray
    rewards: jnp.ndarray
    dones: jnp.ndarray
    log_probs: jnp.ndarray
    values: jnp.ndarray
    targets: jnp.ndarray
    advantages: jnp.ndarray
    # carry: jnp.ndarray
    mask: jnp.ndarray

def batchify(x: dict, agent_list, num_actors):
    x = jnp.stack([x[a] for a in agent_list])
    return x.reshape((num_actors, -1))


def unbatchify(x: jnp.ndarray, agent_list, num_envs, num_actors):
    x = x.reshape((num_actors, num_envs, -1))
    return {a: x[i] for i, a in enumerate(agent_list)}


@hydra.main(version_base=None, config_path="configs", config_name="bands_fixed_capacity")
def main(config):

    config = OmegaConf.to_container(config, resolve=True)
    output = prepare_output(config["SAVE_PATH"])
    config["NUM_ENVS"] = config["learning"]["NUM_ENVS"]
    config["EVAL_NUM_ATTEMPTS"] = config["env"]["EVAL_NUM_ATTEMPTS"]
    config["EVAL_LEVELS"] = config["env"]["EVAL_LEVELS"]
    run = wandb.init(
        group=config["GROUP_NAME"],
        entity=config["ENTITY"],
        project=config["PROJECT"],
        tags=["IPPO", "RNN", "DR", f"ts: "],
        config=config,
        mode=config["WANDB_MODE"],
    )

    rng = jax.random.PRNGKey(config["SEED"])

    assert (config["learning"]["NUM_ENVS_FROM_SAMPLED"] +  config["learning"]["NUM_ENVS_TO_GENERATE"]) == config["learning"]["NUM_ENVS"]

    env = Maze(max_height=13, max_width=13, agent_view_size=config["env"]["AGENT_VIEW_SIZE"], normalize_obs=True)
    sample_random_level = make_level_generator(env.max_height, env.max_width, config["env"]["N_WALLS"])
    eval_env = env
    env = AutoReplayWrapper(env)
    t_config = config["learning"]

    t_config["NUM_ACTORS"] = t_config["NUM_ENVS"]
    t_config["NUM_UPDATES"] = (
        t_config["TOTAL_TIMESTEPS"] // t_config["NUM_STEPS"] // t_config["NUM_ENVS"]
    )
    t_config["MINIBATCH_SIZE"] = (
        t_config["NUM_ACTORS"] * t_config["NUM_STEPS"] // t_config["NUM_MINIBATCHES"]
    )

    network = ActorCritic(env.action_space(env.default_params).n)


    def linear_schedule(count):
        count = count // (t_config["NUM_MINIBATCHES"] * t_config["UPDATE_EPOCHS"])
        frac = (
            1.0 - count / t_config["NUM_UPDATES"]
        )
        return t_config["LR"] * frac

    # INIT NETWORK
    rng, _rng = jax.random.split(rng)
    obs, _ = env.reset_to_level(rng, sample_random_level(rng), env.default_params)
    obs = jax.tree_map(
    lambda x: jnp.repeat(jnp.repeat(x[None, ...], t_config["NUM_ENVS"], axis=0)[None, ...], 256, axis=0),
        obs,
    )
    init_x = (obs, jnp.zeros((256, t_config["NUM_ENVS"])))
    init_hstate = ActorCritic.initialize_carry((t_config["NUM_ENVS"], ))
    network_params = network.init(_rng, init_x, init_hstate)
    if t_config["ANNEAL_LR"]:
        tx = optax.chain(
            optax.clip_by_global_norm(t_config["MAX_GRAD_NORM"]),
            optax.adam(learning_rate=linear_schedule, eps=1e-5),
        )
    else:
        tx = optax.chain(
            optax.clip_by_global_norm(t_config["MAX_GRAD_NORM"]),
            optax.adam(t_config["LR"], eps=1e-5),
        )
    train_state = TrainState.create(
        apply_fn=network.apply,
        params=network_params,
        tx=tx,
    )

    rng, _rng = jax.random.split(rng)



    # INIT ENV
    rng, _rng, _rng2 = jax.random.split(rng, 3)
    rng_reset = jax.random.split(_rng, t_config["NUM_ENVS"])
    rng_levels = jax.random.split(_rng2, config["NUM_ENVS"])
    # obsv, env_state = jax.vmap(sample_random_level, in_axes=(0,))(reset_rng)

    new_levels = jax.vmap(sample_random_level)(rng_levels)
    obsv, env_state = jax.vmap(env.reset_to_level, in_axes=(0, 0, None))(rng_reset, new_levels, env.default_params)


    start_state = env_state
    init_hstate = ActorCritic.initialize_carry((t_config["NUM_ACTORS"],))


    class ReplayState(NamedTuple):
        """Fixed-capacity replay memory carried between curriculum updates."""

        levels: Level
        reference_success: chex.Array
        valid: chex.Array


    @jax.jit
    def get_bands_set(rng, network_params, replay_state):
        def _env_step(runner_state, unused):
            env_state, start_state, last_obs, last_done, hstate, rng = runner_state

            rng, action_rng = jax.random.split(rng)
            obs_batch = last_obs
            ac_in = (jax.tree_map(lambda x: x[jnp.newaxis, :], obs_batch), last_done[jnp.newaxis, :])
            hstate, pi, value = network.apply(network_params, ac_in, hstate)
            action = pi.sample(seed=action_rng).squeeze()
            log_prob = pi.log_prob(action)

            rng, step_rng = jax.random.split(rng)
            num_levels = action.shape[0]
            rng_step = jax.random.split(step_rng, num_levels)
            obsv, env_state, reward, done, info = jax.vmap(env.step, in_axes=(0, 0, 0, None))(
                rng_step, env_state, action, env.default_params
            )
            train_mask = (done * 0).reshape(-1)
            transition = Transition(
                done,
                last_done,
                action.squeeze(),
                value.squeeze(),
                reward,
                log_prob.squeeze(),
                obs_batch,
                train_mask,
                info,
            )
            runner_state = (env_state, start_state, obsv, done, hstate, rng)
            return runner_state, transition

        @partial(jax.vmap, in_axes=(None, 1, 1))
        @partial(jax.jit, static_argnums=(0,))
        def _calc_outcomes_by_agent(max_steps: int, dones, rewards):
            idxs = jnp.arange(max_steps)

            @partial(jax.vmap, in_axes=(0, 0))
            def __ep_outcomes(start_idx, end_idx):
                mask = (idxs > start_idx) & (idxs <= end_idx) & (end_idx != max_steps)
                ep_return = jnp.sum(rewards * mask)
                success = jnp.sum((rewards > 0).astype(jnp.float32) * mask)
                ep_length = end_idx - start_idx
                return ep_return, success, ep_length

            done_idxs = jnp.argwhere(dones, size=10, fill_value=max_steps).squeeze()
            mask_done = jnp.where(done_idxs == max_steps, 0, 1)
            start_idxs = jnp.concatenate([jnp.array([-1]), done_idxs[:-1]])
            ep_return, success, length = __ep_outcomes(start_idxs, done_idxs)
            return {
                "ep_return": ep_return.mean(where=mask_done),
                "num_episodes": mask_done.sum(),
                "success_rate": success.mean(where=mask_done),
                "ep_len": length.mean(where=mask_done),
            }

        def _evaluate_levels(rng, levels):
            rng, reset_rng = jax.random.split(rng)
            num_levels = levels.agent_pos.shape[0]
            rng_reset = jax.random.split(reset_rng, num_levels)
            obsv, env_state = jax.vmap(env.reset_to_level, in_axes=(0, 0, None))(
                rng_reset, levels, env.default_params
            )
            init_hstate = ActorCritic.initialize_carry((num_levels,))
            runner_state = (
                env_state,
                env_state,
                obsv,
                jnp.zeros((num_levels,), dtype=bool),
                init_hstate,
                rng,
            )
            runner_state, traj_batch = jax.lax.scan(_env_step, runner_state, None, config["ROLLOUT_STEPS"])
            outcomes = _calc_outcomes_by_agent(config["ROLLOUT_STEPS"], traj_batch.done, traj_batch.reward)
            return outcomes["success_rate"], outcomes, runner_state[-1]

        def _sample_and_evaluate_batch(unused, batch_rng):
            batch_rng, level_rng = jax.random.split(batch_rng)
            rng_levels = jax.random.split(level_rng, config["BATCH_SIZE"])
            new_levels = jax.vmap(sample_random_level)(rng_levels)
            success_rates, _, _ = _evaluate_levels(batch_rng, new_levels)
            return None, (success_rates, new_levels)

        def _insert_replay_candidates(replay_state, fresh_levels, fresh_success_rates):
            replay_config = config["REPLAY"]
            min_success = replay_config["INSERT_MIN_SUCCESS"]
            max_success = replay_config["INSERT_MAX_SUCCESS"]
            target_success = replay_config["INSERT_TARGET_SUCCESS"]
            max_insert = replay_config["MAX_INSERT_PER_UPDATE"]

            # Only levels on which the solver has demonstrated non-trivial
            # competence enter memory. Their success rate at insertion is the
            # permanent reference used by future forgetting measurements.
            candidate_mask = (fresh_success_rates >= min_success) & (fresh_success_rates <= max_success)
            candidate_distance = jnp.where(candidate_mask, jnp.abs(fresh_success_rates - target_success), jnp.inf)
            candidate_indices = jnp.argsort(candidate_distance)[:max_insert]
            candidate_levels = jax.tree_map(lambda x: x[candidate_indices], fresh_levels)
            candidate_success = fresh_success_rates[candidate_indices]
            candidate_is_valid = candidate_mask[candidate_indices]

            # The memory does not evict levels in this first version. New levels
            # occupy free slots; when capacity is exhausted, insertion stops.
            free_mask = ~replay_state.valid
            free_indices = jnp.nonzero(free_mask, size=max_insert, fill_value=0)[0]
            num_to_insert = jnp.minimum(free_mask.sum(), candidate_is_valid.sum())

            def _insert_one(index, state):
                slot_index = free_indices[index]

                def _perform_insert(current_state):
                    updated_levels = jax.tree_map(
                        lambda buffer_field, candidate_field: buffer_field.at[slot_index].set(candidate_field[index]),
                        current_state.levels,
                        candidate_levels,
                    )
                    updated_reference = current_state.reference_success.at[slot_index].set(candidate_success[index])
                    updated_valid = current_state.valid.at[slot_index].set(True)
                    return ReplayState(updated_levels, updated_reference, updated_valid)

                return jax.lax.cond(index < num_to_insert, _perform_insert, lambda current_state: current_state, state)

            updated_state = jax.lax.fori_loop(0, max_insert, _insert_one, replay_state)
            return updated_state, num_to_insert

        def _select_replay_consolidation(rng, replay_state, fallback_levels, fallback_success_rates, num_consolidation):
            replay_config = config["REPLAY"]
            capacity = replay_config["CAPACITY"]
            sample_size = replay_config["EVALUATION_SAMPLE_SIZE"]
            max_chunks = replay_config["MAX_EVALUATION_CHUNKS"]
            forgetting_threshold = replay_config["FORGETTING_THRESHOLD"]
            total_sample_size = sample_size * max_chunks

            # A single random ordering is divided into chunks. Therefore a replay
            # level cannot be evaluated twice during the same curriculum update.
            rng, order_rng = jax.random.split(rng)
            random_scores = jax.random.uniform(order_rng, shape=(capacity,))
            random_scores = jnp.where(replay_state.valid, random_scores, jnp.inf)
            replay_order = jnp.argsort(random_scores)
            sampled_indices = replay_order[:total_sample_size].reshape((max_chunks, sample_size))

            def _evaluate_chunk(carry, chunk_indices):
                chunk_rng, candidates_found, total_evaluated, chunks_used = carry
                chunk_valid = replay_state.valid[chunk_indices]
                should_evaluate = (candidates_found < num_consolidation) & chunk_valid.any()

                def _evaluate(current_carry):
                    chunk_rng, candidates_found, total_evaluated, chunks_used = current_carry
                    chunk_levels = jax.tree_map(lambda x: x[chunk_indices], replay_state.levels)
                    current_success, _, chunk_rng = _evaluate_levels(chunk_rng, chunk_levels)
                    reference_success = replay_state.reference_success[chunk_indices]
                    forgetting = reference_success - current_success
                    eligible = chunk_valid & (forgetting > forgetting_threshold)
                    selectable_forgetting = jnp.where(eligible, forgetting, -jnp.inf)
                    new_carry = (
                        chunk_rng,
                        candidates_found + eligible.sum(),
                        total_evaluated + chunk_valid.sum(),
                        chunks_used + 1,
                    )
                    return new_carry, (selectable_forgetting, current_success)

                def _skip(current_carry):
                    empty_forgetting = jnp.full((sample_size,), -jnp.inf, dtype=jnp.float32)
                    empty_success = jnp.zeros((sample_size,), dtype=jnp.float32)
                    return current_carry, (empty_forgetting, empty_success)

                return jax.lax.cond(should_evaluate, _evaluate, _skip, carry)

            initial_carry = (
                rng,
                jnp.asarray(0, dtype=jnp.int32),
                jnp.asarray(0, dtype=jnp.int32),
                jnp.asarray(0, dtype=jnp.int32),
            )
            final_carry, (forgetting_scores, current_success_rates) = jax.lax.scan(
                _evaluate_chunk, initial_carry, sampled_indices
            )
            rng, candidates_found, total_evaluated, chunks_used = final_carry

            # All evaluated chunks are ranked together. Entries that were empty,
            # skipped or below threshold carry -inf and are replaced by fallback.
            flat_indices = sampled_indices.flatten()
            flat_forgetting = forgetting_scores.flatten()
            flat_current_success = current_success_rates.flatten()
            selected_positions = jnp.argsort(-flat_forgetting)[:num_consolidation]
            selected_replay_indices = flat_indices[selected_positions]
            selected_forgetting = flat_forgetting[selected_positions]
            selected_replay_success = flat_current_success[selected_positions]
            selected_from_replay = jnp.isfinite(selected_forgetting)
            selected_replay_levels = jax.tree_map(lambda x: x[selected_replay_indices], replay_state.levels)

            # Each missing replay candidate is replaced position-by-position with
            # a fresh p≈0.7 level. The consolidation band always keeps its required
            # static size, including while the replay buffer is still empty.
            def _combine_fields(replay_field, fallback_field):
                mask_shape = (num_consolidation,) + (1,) * (replay_field.ndim - 1)
                return jnp.where(selected_from_replay.reshape(mask_shape), replay_field, fallback_field)

            consolidation_levels = jax.tree_map(_combine_fields, selected_replay_levels, fallback_levels)
            consolidation_success = jnp.where(selected_from_replay, selected_replay_success, fallback_success_rates)
            real_replay_count = selected_from_replay.sum()
            replay_metrics = {
                "replay/candidates_found": candidates_found,
                "replay/total_evaluated": total_evaluated,
                "replay/chunks_used": chunks_used,
                "replay/real_consolidation_count": real_replay_count,
                "replay/fallback_consolidation_count": num_consolidation - real_replay_count,
                "replay/selected_mean_forgetting": jnp.where(
                    real_replay_count > 0,
                    jnp.where(selected_from_replay, selected_forgetting, 0.0).sum() / jnp.maximum(real_replay_count, 1),
                    0.0,
                ),
            }
            return consolidation_levels, consolidation_success, replay_metrics, rng

        def _safe_mean(values):
            if values.shape[0] == 0:
                return jnp.asarray(0.0, dtype=jnp.float32)
            return values.mean()

        replay_config = config["REPLAY"]
        total_replay_sample = replay_config["EVALUATION_SAMPLE_SIZE"] * replay_config["MAX_EVALUATION_CHUNKS"]
        if total_replay_sample > replay_config["CAPACITY"]:
            raise ValueError("EVALUATION_SAMPLE_SIZE * MAX_EVALUATION_CHUNKS must not exceed REPLAY.CAPACITY")

        rng, sampling_rng = jax.random.split(rng)
        rngs = jax.random.split(sampling_rng, config["NUM_BATCHES"])
        _, (success_rates, env_instances) = jax.lax.scan(_sample_and_evaluate_batch, None, rngs)
        flat_env_instances = jax.tree_map(lambda x: x.reshape((-1,) + x.shape[2:]), env_instances)
        success_rates = success_rates.flatten()

        num_training_levels = config["NUM_TO_SAVE"]
        num_limit = int(num_training_levels * config["BANDS"]["LIMIT_FRACTION"])
        num_consolidation = int(num_training_levels * config["BANDS"]["CONSOLIDATION_FRACTION"])
        num_learning = num_training_levels - num_limit - num_consolidation

        # Limit and learning are selected independently, reproducing the first
        # implementation: the same fresh level may belong to both bands.
        limit_target = config["BANDS"]["LIMIT_TARGET_SUCCESS"]
        limit_distance = jnp.abs(success_rates - limit_target)
        limit_indices = jnp.argsort(limit_distance)[:num_limit]
        limit_levels = jax.tree_map(lambda x: x[limit_indices], flat_env_instances)
        limit_success_rates = success_rates[limit_indices]

        # Ablation: reproduce the first implementation's independent band
        # selection. Learning can select levels already selected by limit.
        available_for_learning = jnp.ones(success_rates.shape, dtype=bool)
        learning_target = config["BANDS"]["LEARNING_TARGET_SUCCESS"]
        learning_distance = jnp.where(
            available_for_learning, jnp.abs(success_rates - learning_target), jnp.inf
        )
        learning_indices = jnp.argsort(learning_distance)[:num_learning]
        learning_levels = jax.tree_map(lambda x: x[learning_indices], flat_env_instances)
        learning_success_rates = success_rates[learning_indices]

        # Fresh p≈0.7 levels reserve fallback positions but are used only where no
        # replay level exceeds the forgetting threshold. They exclude both bands.
        available_for_fallback = jnp.ones(success_rates.shape, dtype=bool)
        available_for_fallback = available_for_fallback.at[limit_indices].set(False)
        available_for_fallback = available_for_fallback.at[learning_indices].set(False)
        fallback_target = replay_config["FALLBACK_TARGET_SUCCESS"]
        fallback_distance = jnp.where(
            available_for_fallback, jnp.abs(success_rates - fallback_target), jnp.inf
        )
        fallback_indices = jnp.argsort(fallback_distance)[:num_consolidation]
        fallback_levels = jax.tree_map(lambda x: x[fallback_indices], flat_env_instances)
        fallback_success = success_rates[fallback_indices]

        # Consolidation reads the old buffer. Fresh candidates are inserted only
        # afterwards and can therefore become replay candidates from the next turn.
        consolidation_levels, consolidation_success, replay_metrics, rng = _select_replay_consolidation(
            rng, replay_state, fallback_levels, fallback_success, num_consolidation
        )
        training_levels = jax.tree_map(
            lambda limit_field, learning_field, consolidation_field: jnp.concatenate(
                [limit_field, learning_field, consolidation_field], axis=0
            ),
            limit_levels,
            learning_levels,
            consolidation_levels,
        )
        selected_success_rates = jnp.concatenate(
            [limit_success_rates, learning_success_rates, consolidation_success], axis=0
        )

        updated_replay_state, num_added = _insert_replay_candidates(replay_state, flat_env_instances, success_rates)
        band_metrics = {
            "bands/limit_mean_success": _safe_mean(limit_success_rates),
            "bands/learning_mean_success": _safe_mean(learning_success_rates),
            "bands/consolidation_mean_success": _safe_mean(consolidation_success),
            "replay/buffer_size_before": replay_state.valid.sum(),
            "replay/buffer_size_after": updated_replay_state.valid.sum(),
            "replay/new_candidates_added": num_added,
        }
        band_metrics.update(replay_metrics)
        return selected_success_rates, training_levels, updated_replay_state, band_metrics, rng

    def eval(rng: chex.PRNGKey, train_state: TrainState):
        """
        This evaluates the current policy on the set of evaluation levels specified by config["EVAL_LEVELS"].
        It returns (states, cum_rewards, episode_lengths), with shapes (num_steps, num_eval_levels, ...), (num_eval_levels,), (num_eval_levels,)
        """
        rng, rng_reset = jax.random.split(rng)
        levels = Level.load_prefabs(config["EVAL_LEVELS"])
        num_levels = len(config["EVAL_LEVELS"])
        init_obs, init_env_state = jax.vmap(eval_env.reset_to_level, (0, 0, None))(jax.random.split(rng_reset, num_levels), levels, env.default_params)
        states, rewards, episode_lengths = evaluate_rnn(
            rng,
            eval_env,
            env.default_params,
            train_state,
            ActorCritic.initialize_carry((num_levels,)),
            init_obs,
            init_env_state,
            env.default_params.max_steps_in_episode,
        )
        mask = jnp.arange(env.default_params.max_steps_in_episode)[..., None] < episode_lengths
        cum_rewards = (rewards * mask).sum(axis=0)
        return states, cum_rewards, episode_lengths # (num_steps, num_eval_levels, ...), (num_eval_levels,), (num_eval_levels,)



    # TRAIN LOOP
    def train_step(runner_state_instances, unused):
        # COLLECT TRAJECTORIES
        runner_state, instances = runner_state_instances
        num_env_instances = instances.agent_pos.shape[0]

        def _env_step(runner_state, unused):
            train_state, env_state, start_state, last_obs, last_done, hstate, update_steps, rng = runner_state

            # SELECT ACTION
            rng, _rng = jax.random.split(rng)
            obs_batch = last_obs # batchify(last_obs, env.agents, t_config["NUM_ACTORS"])
            ac_in = (
                jax.tree_map(lambda x: x[np.newaxis, :], obs_batch),
                last_done[np.newaxis, :],
            )
            hstate, pi, value = network.apply(train_state.params, ac_in, hstate)
            action = pi.sample(seed=_rng).squeeze()
            log_prob = pi.log_prob(action)
            env_act = action
            # unbatchify(
            #     action, env.agents, t_config["NUM_ENVS"], env.num_agents
            # )
            # env_act = {k: v.squeeze() for k, v in env_act.items()}

            # STEP ENV
            rng, _rng = jax.random.split(rng)
            rng_step = jax.random.split(_rng, t_config["NUM_ENVS"])
            obsv, env_state, reward, done, info = jax.vmap(
                env.step, in_axes=(0, 0, 0, None)
            )(rng_step, env_state, env_act, env.default_params)
            # reward = batchify(reward, env.agents, t_config["NUM_ACTORS"]).squeeze()
            done_batch = done # batchify(done, env.agents, t_config["NUM_ACTORS"]).squeeze()
            train_mask = (done * 0).reshape(-1)
            # info["terminated"].swapaxes(0, 1).reshape(-1)
            # train_mask = batchify(info["terminated"], env.agents, t_config["NUM_ACTORS"]).squeeze()
            transition = Transition(
                done,#["__all__"],
                last_done,
                action.squeeze(),
                value.squeeze(),
                reward,
                log_prob.squeeze(),
                obs_batch,
                train_mask,
                info,
            )
            runner_state = (train_state, env_state, start_state, obsv, done_batch, hstate, update_steps, rng)
            return runner_state, (transition)

        initial_hstate = runner_state[-3]
        runner_state, traj_batch = jax.lax.scan(
            _env_step, runner_state, None, t_config["NUM_STEPS"]
        )
        # traj_batch, dormancy = traj_batch_dormancy
        # dormancy = jax.tree_map(lambda x: x.mean(), dormancy)

        @partial(jax.vmap, in_axes=(1, 1))
        def _calc_ep_return_by_agent(dones, returns):
            idxs = jnp.arange(t_config["NUM_STEPS"])

            @partial(jax.vmap, in_axes=(None, 0, 0))
            def __ep_returns(rews, start_idx, end_idx):
                mask = (idxs > start_idx) & (idxs <= end_idx) & (end_idx != t_config["NUM_STEPS"])
                r = jnp.sum(rews * mask, axis=0)
                l = end_idx - start_idx
                return r, l

            done_idxs = jnp.argwhere(dones, size=t_config["NUM_STEPS"]//4, fill_value=t_config["NUM_STEPS"]).squeeze()
            mask_done = jnp.where(done_idxs == t_config["NUM_STEPS"], 0, 1)
            r, l = __ep_returns(returns, jnp.concatenate([jnp.array([-1]), done_idxs[:-1]]), done_idxs)
            return {"episodic_return_per_agent": r.mean(where=mask_done), "episodic_length_per_agent": l.mean(where=mask_done)}

        reward_by_env = traj_batch.reward
        episodic_return_length = _calc_ep_return_by_agent(traj_batch.done, reward_by_env)
        episodic_return_length = jax.tree_map(lambda x: x.mean(), episodic_return_length)
        # CALCULATE ADVANTAGE
        train_state, env_state, start_state, last_obs, last_done, hstate, update_steps, rng = runner_state
        last_obs_batch = last_obs # batchify(last_obs, env.agents, t_config["NUM_ACTORS"])
        ac_in = (
            jax.tree_map(lambda x: x[np.newaxis, :], last_obs_batch),
            last_done[np.newaxis, :],
        )
        _, _, last_val = network.apply(train_state.params, ac_in, hstate)
        last_val = last_val.squeeze()
        print('last_val shape', last_val.shape)
        def _calculate_gae(traj_batch, last_val):
            def _get_advantages(gae_and_next_value, transition: Transition):
                gae, next_value = gae_and_next_value
                done, value, reward = (
                    transition.global_done,
                    transition.value,
                    transition.reward,
                )
                delta = reward + t_config["GAMMA"] * next_value * (1 - done) - value
                gae = (
                    delta
                    + t_config["GAMMA"] * t_config["GAE_LAMBDA"] * (1 - done) * gae
                )
                return (gae, value), gae

            _, advantages = jax.lax.scan(
                _get_advantages,
                (jnp.zeros_like(last_val), last_val),
                traj_batch,
                reverse=True,
                unroll=16,
            )
            return advantages, advantages + traj_batch.value

        advantages, targets = _calculate_gae(traj_batch, last_val)

        # UPDATE NETWORK
        def _update_epoch(update_state, unused):
            def _update_minbatch(train_state, batch_info):
                init_hstate, traj_batch, advantages, targets = batch_info

                def _loss_fn_masked(params, init_hstate, traj_batch, gae, targets):

                    # RERUN NETWORK
                    _, pi, value = network.apply(
                        params,
                        (traj_batch.obs, traj_batch.done),
                        jax.tree_map(lambda x: x.transpose(), init_hstate),
                    )
                    log_prob = pi.log_prob(traj_batch.action)

                    # CALCULATE VALUE LOSS
                    value_pred_clipped = traj_batch.value + (
                        value - traj_batch.value
                    ).clip(-t_config["CLIP_EPS"], t_config["CLIP_EPS"])
                    value_losses = jnp.square(value - targets)
                    value_losses_clipped = jnp.square(value_pred_clipped - targets)
                    value_loss = 0.5 * jnp.maximum(
                        value_losses, value_losses_clipped
                    )
                    critic_loss = t_config["VF_COEF"] * value_loss.mean(where=(1 - traj_batch.mask))

                    # CALCULATE ACTOR LOSS
                    logratio = log_prob - traj_batch.log_prob
                    ratio = jnp.exp(logratio)
                    # if env.do_sep_reward: gae = gae.sum(axis=-1)
                    gae = (gae - gae.mean(where=(1-traj_batch.mask))) / (gae.std(where=(1-traj_batch.mask)) + 1e-8)
                    loss_actor1 = ratio * gae
                    loss_actor2 = (
                        jnp.clip(
                            ratio,
                            1.0 - t_config["CLIP_EPS"],
                            1.0 + t_config["CLIP_EPS"],
                        )
                        * gae
                    )
                    loss_actor = -jnp.minimum(loss_actor1, loss_actor2)
                    loss_actor = loss_actor.mean(where=(1 - traj_batch.mask))
                    entropy = pi.entropy().mean(where=(1 - traj_batch.mask))

                    approx_kl = jax.lax.stop_gradient(
                        ((ratio - 1) - logratio).mean()
                    )
                    clipfrac = jax.lax.stop_gradient(
                        (jnp.abs(ratio - 1) > t_config["CLIP_EPS"]).mean()
                    )

                    total_loss = (
                        loss_actor
                        + critic_loss
                        - t_config["ENT_COEF"] * entropy
                    )
                    return total_loss, (value_loss, loss_actor, entropy, ratio, approx_kl, clipfrac)

                grad_fn = jax.value_and_grad(_loss_fn_masked, has_aux=True)
                total_loss, grads = grad_fn(
                    train_state.params, init_hstate, traj_batch, advantages, targets
                )
                train_state = train_state.apply_gradients(grads=grads)
                return train_state, total_loss

            (
                train_state,
                init_hstate,
                traj_batch,
                advantages,
                targets,
                rng,
            ) = update_state
            rng, _rng = jax.random.split(rng)

            init_hstate = jax.tree_map(lambda x: jnp.reshape(
                x, (256, t_config["NUM_ACTORS"])
            ), init_hstate)
            batch = (
                init_hstate,
                traj_batch,
                advantages.squeeze(),
                targets.squeeze(),
            )
            permutation = jax.random.permutation(_rng, t_config["NUM_ACTORS"])

            shuffled_batch = jax.tree_util.tree_map(
                lambda x: jnp.take(x, permutation, axis=1), batch
            )

            minibatches = jax.tree_util.tree_map(
                lambda x: jnp.swapaxes(
                    jnp.reshape(
                        x,
                        [x.shape[0], t_config["NUM_MINIBATCHES"], -1]
                        + list(x.shape[2:]),
                    ),
                    1,
                    0,
                ),
                shuffled_batch,
            )

            train_state, total_loss = jax.lax.scan(
                _update_minbatch, train_state, minibatches
            )
            # total_loss = jax.tree_map(lambda x: x.mean(), total_loss)
            update_state = (
                train_state,
                init_hstate,
                traj_batch,
                advantages,
                targets,
                rng,
            )
            return update_state, total_loss

        # init_hstate = initial_hstate[None, :].squeeze().transpose()
        init_hstate = jax.tree_map(lambda x: x[None, :].squeeze().transpose(), initial_hstate)
        update_state = (
            train_state,
            init_hstate,
            traj_batch,
            advantages,
            targets,
            rng,
        )
        update_state, loss_info = jax.lax.scan(
            _update_epoch, update_state, None, t_config["UPDATE_EPOCHS"]
        )
        train_state = update_state[0]
        metric = traj_batch.info
        metric = jax.tree_map(
            lambda x: x.sum(axis=-1).reshape(
                (t_config["NUM_STEPS"], t_config["NUM_ENVS"])  # , env.num_agents
            ),
            traj_batch.info,
        )
        rng = update_state[-1]

        def callback(metric):
            wandb.log(
                {
                    # "train-term": metric["terminations"],
                    #"reward": metric["returned_episode_returns"],

                    # "eval-collision": metric["test-metrics"]["collision-by-env"].mean(),
                    # "eval-timeout": metric["test-metrics"]["timeout-by-env"].mean(),
                    "env_step": metric["update_steps"]
                        * t_config["NUM_ENVS"]
                        * t_config["NUM_STEPS"],
                    # "dormancy/": metric["dormancy"],
                    # "env-metrics/": metric["env-metrics"],
                    # "mean_ued_score": metric["mean_ued_score"],
                    **metric["episodic_return_length"],
                    **metric["loss_info"],
                    # "mean_lambda_val": metric["mean_lambda_val"],
                }
            )

        dormancy_log = {
            # "actor": dormancy.actor,
            # "embedding": dormancy.embedding,
            # "hidden": dormancy.hidden,
            # "rnnout": dormancy.rnnout,
            # "critic": dormancy.critic,
        }
        ratio0 = jnp.around(loss_info[1][3].at[0,0].get().mean(), decimals=6)
        loss_info = jax.tree_map(lambda x: x.mean(), loss_info)
        metric["loss_info"] = {
            "total_loss": loss_info[0],
            "value_loss": loss_info[1][0],
            "actor_loss": loss_info[1][1],
            "entropy": loss_info[1][2],
            "ratio": loss_info[1][3],
            "ratio_0": ratio0,
            "approx_kl": loss_info[1][4],
            "clipfrac": loss_info[1][5],
            "mask_percentage": jnp.mean(traj_batch.mask),
        }
        metric["episodic_return_length"] = episodic_return_length
        metric["update_steps"] = update_steps
        # metric["terminations"] = {k: traj_batch.info[k] for k in ["NumC", "GoalR", "AgentC", "MapC", "TimeO"]}
        # metric["terminations"] = jax.tree_map(lambda x: x.sum(), metric["terminations"])
        metric["dormancy"] = dormancy_log
        # metric["env-metrics"] = jax.tree_map(lambda x: x.mean(), jax.vmap(env.get_env_metrics)(start_state))
        # metric["mean_lambda_val"] = env_state.rew_lambda.mean()
        jax.experimental.io_callback(callback, None, metric)

        # SAMPLE NEW ENVS
        rng, _rng, _rng2 = jax.random.split(rng, 3)
        rng_reset = jax.random.split(_rng, t_config["NUM_ENVS_TO_GENERATE"])
        rng_levels = jax.random.split(_rng2, t_config["NUM_ENVS_TO_GENERATE"])

        # obsv_gen, env_state_gen = jax.vmap(sample_random_level, in_axes=(0,))(reset_rng)
        new_levels = jax.vmap(sample_random_level)(rng_levels)
        # obsv, env_state = jax.vmap(env.reset_to_level, in_axes=(0, 0, None))(rng_reset, new_levels, env.default_params)
        obsv_gen, env_state_gen = jax.vmap(env.reset_to_level, in_axes=(0, 0, None))(rng_reset, new_levels, env.default_params)


        rng, _rng, _rng2 = jax.random.split(rng, 3)
        sampled_env_instances_idxs = jax.random.randint(_rng, (t_config["NUM_ENVS_FROM_SAMPLED"],), 0, num_env_instances)
        sampled_env_instances = jax.tree_map(lambda x: x.at[sampled_env_instances_idxs].get(), instances)
        myrng = jax.random.split(_rng2, t_config["NUM_ENVS_FROM_SAMPLED"])
        obsv_sampled, env_state_sampled = jax.vmap(env.reset_to_level, in_axes=(0, 0))(myrng, sampled_env_instances)

        obsv = jax.tree_map(lambda x, y: jnp.concatenate([x, y], axis=0), obsv_gen, obsv_sampled)
        env_state = jax.tree_map(lambda x, y: jnp.concatenate([x, y], axis=0), env_state_gen, env_state_sampled)

        start_state = env_state
        hstate = ActorCritic.initialize_carry((t_config["NUM_ACTORS"],))

        update_steps = update_steps + 1
        runner_state = (train_state, env_state, start_state, obsv, jnp.zeros((t_config["NUM_ACTORS"]), dtype=bool), hstate, update_steps, rng)
        return (runner_state, instances), metric


    @jax.jit
    def train_and_eval_step(runner_state, replay_state, eval_rng):

        bands_rng, eval_singleton_rng, eval_sampled_rng, _rng = jax.random.split(eval_rng, 4)
        # TRAIN
        selected_success_rates, instances, replay_state, band_metrics, _ = get_bands_set(
            bands_rng, runner_state[0].params, replay_state
        )
        runner_state_instances = (runner_state, instances)
        runner_state_instances, metrics = jax.lax.scan(train_step, runner_state_instances, None, t_config["EVAL_FREQ"])
        # EVAL

        test_metrics = {
            "bands/selected_success_rates": selected_success_rates,
            "bands/selected_mean_success": selected_success_rates.mean(),
        }
        test_metrics.update(band_metrics)




        states, cum_rewards, episode_lengths = jax.vmap(eval, (0, None))(jax.random.split(eval_singleton_rng, config["EVAL_NUM_ATTEMPTS"]), runner_state[0])
        # Collect Metrics
        eval_solve_rates = jnp.where(cum_rewards > 0, 1., 0.).mean(axis=0) # (num_eval_levels,)
        eval_returns = cum_rewards.mean(axis=0) # (num_eval_levels,)

        log_dict = {}
        log_dict.update({f"solve_rate/{name}": solve_rate for name, solve_rate in zip(config["EVAL_LEVELS"], eval_solve_rates)})
        log_dict.update({"solve_rate/mean": eval_solve_rates.mean()})
        log_dict.update({f"return/{name}": ret for name, ret in zip(config["EVAL_LEVELS"], eval_returns)})
        log_dict.update({"return/mean": eval_returns.mean()})

        test_metrics.update(log_dict)

        runner_state, _ = runner_state_instances
        test_metrics["update_count"] = runner_state[-2]

        return runner_state, replay_state, test_metrics

    replay_capacity = config["REPLAY"]["CAPACITY"]

    rng, replay_template_rng = jax.random.split(rng)

    replay_template_level = sample_random_level(
        replay_template_rng
    )

    empty_replay_levels = jax.tree_map(
        lambda x: jnp.repeat(
            jnp.asarray(x)[jnp.newaxis, ...],
            replay_capacity,
            axis=0,
        ),
        replay_template_level,
    )

    replay_state = ReplayState(
        levels=empty_replay_levels,
        reference_success=jnp.zeros(
            (replay_capacity,),
            dtype=jnp.float32,
        ),
        valid=jnp.zeros(
            (replay_capacity,),
            dtype=bool,
        ),
    )

    rng, _rng = jax.random.split(rng)
    runner_state = (
        train_state,
        env_state,
        start_state,
        obsv,
        jnp.zeros((t_config["NUM_ACTORS"]), dtype=bool),
        init_hstate,
        0,
        _rng,
    )
    checkpoint_steps = max(1, t_config["NUM_UPDATES"] // t_config["EVAL_FREQ"] // max(1, t_config["NUM_CHECKPOINTS"]))
    print('eval freq', t_config["EVAL_FREQ"])
    for eval_step in range(int(t_config["NUM_UPDATES"] // t_config["EVAL_FREQ"])):
        start_time = time.time()
        rng, eval_rng = jax.random.split(rng)
        runner_state, replay_state, metrics = train_and_eval_step(runner_state, replay_state, eval_rng)
        curr_time = time.time()
        metrics['time_delta'] = curr_time - start_time
        metrics["steps_per_section"] = (t_config["EVAL_FREQ"] * t_config["NUM_STEPS"] * t_config["NUM_ENVS"]) / metrics['time_delta']
        append_metrics(output, metrics)
        wandb.log(metrics, step=metrics["update_count"])
        if t_config["NUM_CHECKPOINTS"] > 0 and eval_step > 0 and eval_step % checkpoint_steps == 0:
            save_model(output, runner_state[0].params, f"model_u{int(metrics['update_count']):05d}.safetensors")

    save_model(output, runner_state[0].params, "model.safetensors")


if __name__ == "__main__":
    main()
