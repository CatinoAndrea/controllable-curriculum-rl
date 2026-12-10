# Contains adaptations of Sampling for Learnability (Rutherford et al., 2024).
# Upstream: https://github.com/amacrutherford/sampling-for-learnability (Apache-2.0).
# Modified for this research: curriculum, training/evaluation interfaces and/or logging.
# See the component LICENSE for the upstream license.
"""
Learning Bands with a bounded learning-band editor.
"""

import chex
import jax
import jax.experimental
import jax.numpy as jnp
import flax.linen as nn
import numpy as np
import optax
from flax.linen.initializers import constant, orthogonal
from typing import Sequence, NamedTuple, Any, Dict
from flax.training.train_state import TrainState
import hydra
from model import ActorCritic, evaluate_rnn
from omegaconf import OmegaConf
import os
from functools import partial
import time
import json
from editor import EditorConfig, edit_learning_band
from rollouts import make_complete_evaluator
import wandb

from jaxued.environments import Maze
from jaxued.wrappers import AutoReplayWrapper
from jaxued.environments.maze import Level, make_level_generator

from train_utils import save_params, prepare_output, append_metrics, save_model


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


@hydra.main(version_base=None, config_path="configs", config_name="experiment")
def main(config):

    config = OmegaConf.to_container(config, resolve=True)
    output = prepare_output(config["SAVE_PATH"])
    editor_enabled = bool(config["EDITOR_ENABLED"])
    editor_config = EditorConfig(max_sources=int(config["EDITOR_MAX_SOURCES"]),
                                 batch_size=int(config["EDITOR_BATCH_SIZE"]))
    if editor_config.max_sources < 0 or editor_config.batch_size < 1:
        raise ValueError("Editor max sources must be nonnegative and batch size positive")
    physical_rollout_ledger = {"screening": 0, "confirmation": 0}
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


    if t_config.get("LAMBDA_SCHEDULE", False):
        raise NotImplementedError("Lambda schedule not implemented for finetuning")
    start_state = env_state
    init_hstate = ActorCritic.initialize_carry((t_config["NUM_ACTORS"],))



    def _make_rollout_evaluator():
        def _evaluate_levels(rng, network_params, levels):
            num_levels = levels.agent_pos.shape[0]

            def _env_step(runner_state, unused):
                env_state, start_state, last_obs, last_done, hstate, rng = runner_state

                rng, _rng = jax.random.split(rng)
                ac_in = (
                    jax.tree_map(lambda x: x[np.newaxis, :], last_obs),
                    last_done[np.newaxis, :],
                )
                hstate, pi, value = network.apply(network_params, ac_in, hstate)
                action = pi.sample(seed=_rng).squeeze()
                log_prob = pi.log_prob(action)

                rng, _rng = jax.random.split(rng)
                rng_step = jax.random.split(_rng, num_levels)
                obsv, env_state, reward, done, info = jax.vmap(
                    env.step, in_axes=(0, 0, 0, None)
                )(rng_step, env_state, action, env.default_params)

                transition = Transition(
                    done,
                    last_done,
                    action.squeeze(),
                    value.squeeze(),
                    reward,
                    log_prob.squeeze(),
                    last_obs,
                    (done * 0).reshape(-1),
                    info,
                )
                runner_state = (env_state, start_state, obsv, done, hstate, rng)
                return runner_state, transition

            @partial(jax.vmap, in_axes=(None, 1, 1, 1))
            @partial(jax.jit, static_argnums=(0,))
            def _calc_outcomes_by_agent(max_steps: int, dones, returns, info):
                idxs = jnp.arange(max_steps)

                @partial(jax.vmap, in_axes=(0, 0))
                def __ep_outcomes(start_idx, end_idx):
                    mask = (idxs > start_idx) & (idxs <= end_idx) & (end_idx != max_steps)
                    r = jnp.sum(returns * mask)
                    goal_r = (returns > 0) * 1.0
                    success = jnp.sum(goal_r * mask)
                    collision = 0.0
                    timeo = 0.0
                    l = end_idx - start_idx
                    return r, success, collision, timeo, l

                done_idxs = jnp.argwhere(dones, size=10, fill_value=max_steps).squeeze()
                mask_done = jnp.where(done_idxs == max_steps, 0, 1)
                ep_return, success, collision, timeo, length = __ep_outcomes(
                    jnp.concatenate([jnp.array([-1]), done_idxs[:-1]]),
                    done_idxs,
                )

                return {
                    "ep_return": ep_return.mean(where=mask_done),
                    "num_episodes": mask_done.sum(),
                    "success_rate": success.mean(where=mask_done),
                    "collision_rate": collision.mean(where=mask_done),
                    "timeout_rate": timeo.mean(where=mask_done),
                    "ep_len": length.mean(where=mask_done),
                }

            rng, rng_reset = jax.random.split(rng)
            obsv, env_state = jax.vmap(env.reset_to_level, in_axes=(0, 0, None))(
                jax.random.split(rng_reset, num_levels),
                levels,
                env.default_params,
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
            runner_state, traj_batch = jax.lax.scan(
                _env_step, runner_state, None, config["ROLLOUT_STEPS"]
            )
            info_by_actor = jax.tree_map(
                lambda x: x.swapaxes(2, 1).reshape((-1, num_levels)),
                traj_batch.info,
            )
            o = _calc_outcomes_by_agent(
                config["ROLLOUT_STEPS"],
                traj_batch.done,
                traj_batch.reward,
                info_by_actor,
            )
            success_by_env = o["success_rate"].reshape((1, num_levels)).sum(axis=0)
            learnability_by_env = success_by_env * (1 - success_by_env)
            return success_by_env, learnability_by_env

        return jax.jit(_evaluate_levels)

    evaluate_level_set = _make_rollout_evaluator()

    @jax.jit
    def get_fresh_level_sets(rng, network_params):
        BATCH_ACTORS = config["BATCH_SIZE"]

        def _batch_step(unused, rng):
            rng, _rng_levels = jax.random.split(rng)
            rng_levels = jax.random.split(_rng_levels, config["BATCH_SIZE"])
            new_levels = jax.vmap(sample_random_level)(rng_levels)
            success_by_env, learnability_by_env = evaluate_level_set(rng, network_params, new_levels)
            return None, (success_by_env, learnability_by_env, new_levels)

        rngs = jax.random.split(rng, config["NUM_BATCHES"])
        _, (success_rates, learnability, env_instances) = jax.lax.scan(
            _batch_step, None, rngs, config["NUM_BATCHES"]
        )

        flat_env_instances = jax.tree_map(lambda x: x.reshape((-1,) + x.shape[2:]), env_instances)
        success_rates = success_rates.flatten()
        learnability = learnability.flatten()

        # Replay-Bands selection:
        # 15% fresh levels closest to p=0.3 -> limit testing
        # 70% fresh levels closest to p=0.5 -> learning/frontier
        # 15% consolidation levels are supplied from replay memory outside jit.
        num_to_save = config["NUM_TO_SAVE"]
        n30 = int(num_to_save * 0.15)
        n_replay = int(num_to_save * 0.15)
        n50 = num_to_save - n30 - n_replay

        dist30 = jnp.abs(success_rates - 0.3)
        dist50 = jnp.abs(success_rates - 0.5)
        dist70 = jnp.abs(success_rates - 0.7)

        idx30 = jnp.argsort(dist30)[:n30]
        idx50 = jnp.argsort(dist50)[:n50]
        idx70 = jnp.argsort(dist70)[:n_replay]

        # Candidate replay levels: levels that are currently mostly solved
        # but not trivial. These enter memory with their current success rate.
        replay_candidate_dist = jnp.where(
            (success_rates >= 0.6) & (success_rates <= 0.95),
            jnp.abs(success_rates - 0.8),
            1e6 + jnp.abs(success_rates - 0.8),
        )
        idx_replay_candidates = jnp.argsort(replay_candidate_dist)[:num_to_save]

        limit_instances = jax.tree_map(lambda x: x.at[idx30].get(), flat_env_instances)
        learning_instances = jax.tree_map(lambda x: x.at[idx50].get(), flat_env_instances)
        fallback_consolidation_instances = jax.tree_map(lambda x: x.at[idx70].get(), flat_env_instances)
        replay_candidate_instances = jax.tree_map(lambda x: x.at[idx_replay_candidates].get(), flat_env_instances)

        limit_success_rates = success_rates.at[idx30].get()
        learning_success_rates = success_rates.at[idx50].get()
        fallback_consolidation_success_rates = success_rates.at[idx70].get()
        replay_candidate_success_rates = success_rates.at[idx_replay_candidates].get()

        band_metrics = {
            "bands/p30_mean_success_rate": limit_success_rates.mean(),
            "bands/p50_mean_success_rate": learning_success_rates.mean(),
            "bands/p70_mean_success_rate": fallback_consolidation_success_rates.mean(),
            "bands/p30_mean_abs_error": dist30.at[idx30].get().mean(),
            "bands/p50_mean_abs_error": dist50.at[idx50].get().mean(),
            "bands/p70_mean_abs_error": dist70.at[idx70].get().mean(),
            "bands/fresh_replay_candidate_mean_success_rate": replay_candidate_success_rates.mean(),
            "bands/fresh_replay_candidate_valid_ratio": (
                ((replay_candidate_success_rates >= 0.6) & (replay_candidate_success_rates <= 0.95)).mean()
            ),
        }

        return (
            limit_success_rates,
            limit_instances,
            learning_success_rates,
            learning_instances,
            fallback_consolidation_success_rates,
            fallback_consolidation_instances,
            replay_candidate_success_rates,
            replay_candidate_instances,
            band_metrics,
        )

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

        # SAMPLE TRAINING ENVS FROM A 50/50 MIX:
        # - NUM_ENVS_TO_GENERATE newly generated random levels
        # - NUM_ENVS_FROM_SAMPLED levels from the band-selected set
        # With the standard config this is 128 random + 128 band-selected.
        rng, _rng_generate, _rng_sample, _rng_reset = jax.random.split(rng, 4)

        random_env_instances = jax.vmap(sample_random_level)(
            jax.random.split(_rng_generate, t_config["NUM_ENVS_TO_GENERATE"])
        )

        sampled_env_instances_idxs = jax.random.randint(
            _rng_sample,
            (t_config["NUM_ENVS_FROM_SAMPLED"],),
            0,
            num_env_instances,
        )
        sampled_env_instances = jax.tree_map(
            lambda x: x.at[sampled_env_instances_idxs].get(),
            instances,
        )

        train_env_instances = jax.tree_map(
            lambda generated, sampled: jnp.concatenate([generated, sampled], axis=0),
            random_env_instances,
            sampled_env_instances,
        )

        myrng = jax.random.split(_rng_reset, t_config["NUM_ENVS"])
        obsv, env_state = jax.vmap(env.reset_to_level, in_axes=(0, 0))(myrng, train_env_instances)

        start_state = env_state
        hstate = ActorCritic.initialize_carry((t_config["NUM_ACTORS"],))

        update_steps = update_steps + 1
        runner_state = (train_state, env_state, start_state, obsv, jnp.zeros((t_config["NUM_ACTORS"]), dtype=bool), hstate, update_steps, rng)
        return (runner_state, instances), metric


    @jax.jit
    def train_and_eval_step(runner_state, instances, selected_success_rates, band_metrics, eval_rng):
        # TRAIN
        runner_state_instances = (runner_state, instances)
        runner_state_instances, metrics = jax.lax.scan(
            train_step, runner_state_instances, None, t_config["EVAL_FREQ"]
        )

        # EVAL
        test_metrics = {
            "band_set_success_rates": selected_success_rates,
            "band_set_mean_success_rate": selected_success_rates.mean(),
            **band_metrics,
        }

        states, cum_rewards, episode_lengths = jax.vmap(eval, (0, None))(
            jax.random.split(eval_rng, config["EVAL_NUM_ATTEMPTS"]),
            runner_state_instances[0][0],
        )
        eval_solve_rates = jnp.where(cum_rewards > 0, 1.0, 0.0).mean(axis=0)
        eval_returns = cum_rewards.mean(axis=0)

        log_dict = {}
        log_dict.update({
            f"solve_rate/{name}": solve_rate
            for name, solve_rate in zip(config["EVAL_LEVELS"], eval_solve_rates)
        })
        log_dict.update({"solve_rate/mean": eval_solve_rates.mean()})
        log_dict.update({
            f"return/{name}": ret
            for name, ret in zip(config["EVAL_LEVELS"], eval_returns)
        })
        log_dict.update({"return/mean": eval_returns.mean()})

        test_metrics.update(log_dict)

        runner_state, _ = runner_state_instances
        test_metrics["update_count"] = runner_state[-2]

        return runner_state, test_metrics

    def _tree_len(levels):
        return int(levels.agent_pos.shape[0])

    def _tree_take(levels, idxs):
        return jax.tree_map(lambda x: x[idxs], levels)

    def _tree_concat(*levels_list):
        return jax.tree_map(lambda *xs: jnp.concatenate(xs, axis=0), *levels_list)

    def _tree_filter(levels, mask):
        return jax.tree_map(lambda x: np.asarray(x)[mask], levels)

    def _edit_selected_learning(levels, rates, edit_seed, params):
        if not editor_enabled:
            return levels, rates, {}

        def evaluate_edit_candidates(candidate_levels, phase, episodes, seed):
            # Each candidate gets its own stream; fixed-length scan guarantees
            # completed episodes, while bounded batches cap GPU memory.
            n = int(candidate_levels.agent_pos.shape[0])
            out = []
            complete_eval = make_complete_evaluator(
                env, network, params, int(episodes),
                int(env.default_params.max_steps_in_episode))
            for offset in range(0, n, editor_config.batch_size):
                actual = jax.tree_util.tree_map(
                    lambda x: x[offset:offset + editor_config.batch_size], candidate_levels)
                actual_n = int(actual.agent_pos.shape[0])
                if actual_n < editor_config.batch_size:
                    pad = editor_config.batch_size - actual_n
                    batch = jax.tree_util.tree_map(
                        lambda x, y: jnp.concatenate([x, jnp.repeat(y[:1], pad, axis=0)], axis=0),
                        actual, actual)
                else:
                    batch = actual
                batch_seed = int(seed) + offset * 7919 + (0 if phase == "screening" else 104729)
                eval_rng = jax.random.PRNGKey(batch_seed & 0xFFFFFFFF)
                success, counts = complete_eval(eval_rng, batch)
                host_counts = np.asarray(counts)
                if not np.all(host_counts[:actual_n] == episodes):
                    raise RuntimeError(f"Incomplete {phase} episodes: {host_counts}")
                physical_rollout_ledger[phase] += editor_config.batch_size * int(episodes)
                out.extend(np.asarray(success[:actual_n]).tolist())
            return np.asarray(out, dtype=np.float32)

        edited, new_rates, stats = edit_learning_band(
            levels, np.asarray(rates), seed=int(edit_seed),
            evaluate=evaluate_edit_candidates, config=editor_config)
        if stats:
            for name in ("sources", "proposals", "invalid_or_duplicate", "accepted",
                         "screen_episodes", "confirmation_episodes", "physical_episode_slots"):
                stats[f"editor/{name}"] = jnp.asarray(stats[name], dtype=jnp.float32)
        return edited, jnp.asarray(new_rates), stats

    replay_instances = None
    replay_success_rates = None
    replay_rng = np.random.default_rng(int(config["SEED"]))
    replay_eval_sample_size = 5000
    replay_max_eval_chunks = 3
    replay_forgetting_threshold = 0.05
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
        rng, eval_rng, fresh_rng, replay_eval_rng = jax.random.split(rng, 4)

        (
            limit_success_rates,
            limit_instances,
            learning_success_rates,
            learning_instances,
            fallback_consolidation_success_rates,
            fallback_consolidation_instances,
            replay_candidate_success_rates,
            replay_candidate_instances,
            band_metrics,
        ) = get_fresh_level_sets(fresh_rng, runner_state[0].params)

        n_replay = int(config["NUM_TO_SAVE"] * 0.15)
        replay_used = False
        if replay_instances is not None and _tree_len(replay_instances) > 0:
            replay_size = _tree_len(replay_instances)
            replay_order = replay_rng.permutation(replay_size)

            candidate_replay_instances = []
            candidate_replay_success_rates = []
            candidate_forgetting_scores = []
            evaluated_old_success_rates = []
            evaluated_current_success_rates = []
            evaluated_forgetting_scores = []
            total_evaluated = 0
            eval_chunks_used = 0
            stopped_by_chunk_limit = 0
            for start in range(0, replay_size, replay_eval_sample_size):
                have_replay = sum(len(x) for x in candidate_replay_success_rates) >= n_replay
                if have_replay:
                    break
                if eval_chunks_used >= replay_max_eval_chunks:
                    stopped_by_chunk_limit = 1
                    break
                eval_chunks_used += 1

                chunk_idxs = replay_order[start:start + replay_eval_sample_size]
                if len(chunk_idxs) == 0:
                    continue

                sampled_replay_instances = _tree_take(replay_instances, chunk_idxs)
                sampled_old_success_np = np.asarray(replay_success_rates)[chunk_idxs]

                current_success, _ = evaluate_level_set(
                    replay_eval_rng,
                    runner_state[0].params,
                    sampled_replay_instances,
                )
                current_success_np = np.asarray(current_success)
                forgetting_scores_np = sampled_old_success_np - current_success_np

                evaluated_old_success_rates.append(sampled_old_success_np)
                evaluated_current_success_rates.append(current_success_np)
                evaluated_forgetting_scores.append(forgetting_scores_np)
                total_evaluated += len(chunk_idxs)

                replay_valid_idxs = np.where(forgetting_scores_np > replay_forgetting_threshold)[0]
                if len(replay_valid_idxs) > 0:
                    sorted_replay_idxs = replay_valid_idxs[np.argsort(-forgetting_scores_np[replay_valid_idxs])]
                    candidate_replay_instances.append(_tree_take(sampled_replay_instances, sorted_replay_idxs))
                    candidate_replay_success_rates.append(current_success_np[sorted_replay_idxs])
                    candidate_forgetting_scores.append(forgetting_scores_np[sorted_replay_idxs])

            if len(candidate_replay_instances) > 0:
                all_candidate_replay_instances = _tree_concat(*candidate_replay_instances)
                all_candidate_replay_success = np.concatenate(candidate_replay_success_rates, axis=0)
                all_candidate_forgetting = np.concatenate(candidate_forgetting_scores, axis=0)
                sorted_idxs = np.argsort(-all_candidate_forgetting)
                top_idxs = sorted_idxs[:n_replay]
                replay_consolidation_instances = _tree_take(all_candidate_replay_instances, top_idxs)
                replay_consolidation_success_rates = jnp.asarray(all_candidate_replay_success[top_idxs])
                selected_forgetting = all_candidate_forgetting[top_idxs]
                real_replay_count = len(replay_consolidation_success_rates)
                replay_used = real_replay_count > 0
            else:
                replay_consolidation_instances = None
                replay_consolidation_success_rates = jnp.asarray([], dtype=jnp.float32)
                selected_forgetting = np.asarray([], dtype=np.float32)
                real_replay_count = 0

            replay_fallback_count = max(0, n_replay - real_replay_count)
            if replay_fallback_count > 0:
                fallback_instances = _tree_take(fallback_consolidation_instances, np.arange(replay_fallback_count))
                fallback_success = fallback_consolidation_success_rates.at[:replay_fallback_count].get()
                if replay_consolidation_instances is None:
                    replay_consolidation_instances = fallback_instances
                    replay_consolidation_success_rates = fallback_success
                else:
                    replay_consolidation_instances = _tree_concat(replay_consolidation_instances, fallback_instances)
                    replay_consolidation_success_rates = jnp.concatenate([
                        replay_consolidation_success_rates,
                        fallback_success,
                    ], axis=0)

            if total_evaluated > 0:
                all_old_success = np.concatenate(evaluated_old_success_rates, axis=0)
                all_current_success = np.concatenate(evaluated_current_success_rates, axis=0)
                all_forgetting = np.concatenate(evaluated_forgetting_scores, axis=0)
            else:
                all_old_success = np.asarray([0.0], dtype=np.float32)
                all_current_success = np.asarray([0.0], dtype=np.float32)
                all_forgetting = np.asarray([0.0], dtype=np.float32)

            top_forgetting_score = selected_forgetting.mean() if len(selected_forgetting) > 0 else 0.0
            band_metrics.update({
                "replay/buffer_size": jnp.asarray(replay_size, dtype=jnp.float32),
                "replay/eval_sample_size": jnp.asarray(total_evaluated, dtype=jnp.float32),
                "replay/eval_chunks_used": jnp.asarray(eval_chunks_used, dtype=jnp.float32),
                "replay/max_eval_chunks": jnp.asarray(replay_max_eval_chunks, dtype=jnp.float32),
                "replay/used": jnp.asarray(1.0 if replay_used else 0.0, dtype=jnp.float32),
                "replay/real_used_count": jnp.asarray(real_replay_count, dtype=jnp.float32),
                "replay/fallback_used_count": jnp.asarray(replay_fallback_count, dtype=jnp.float32),
                "replay/mean_old_success_rate": jnp.asarray(all_old_success.mean(), dtype=jnp.float32),
                "replay/mean_current_success_rate": jnp.asarray(all_current_success.mean(), dtype=jnp.float32),
                "replay/mean_forgetting_score": jnp.asarray(all_forgetting.mean(), dtype=jnp.float32),
                "replay/top_forgetting_score": jnp.asarray(top_forgetting_score, dtype=jnp.float32),
            })

        if not replay_used:
            replay_consolidation_instances = fallback_consolidation_instances
            replay_consolidation_success_rates = fallback_consolidation_success_rates
            band_metrics.update({
                "replay/buffer_size": jnp.asarray(0.0, dtype=jnp.float32),
                "replay/eval_sample_size": jnp.asarray(0.0, dtype=jnp.float32),
                "replay/eval_chunks_used": jnp.asarray(0.0, dtype=jnp.float32),
                "replay/max_eval_chunks": jnp.asarray(replay_max_eval_chunks, dtype=jnp.float32),
                "replay/used": jnp.asarray(0.0, dtype=jnp.float32),
                "replay/mean_old_success_rate": jnp.asarray(0.0, dtype=jnp.float32),
                "replay/mean_current_success_rate": jnp.asarray(0.0, dtype=jnp.float32),
                "replay/mean_forgetting_score": jnp.asarray(0.0, dtype=jnp.float32),
                "replay/top_forgetting_score": jnp.asarray(0.0, dtype=jnp.float32),
            })

        physical_before = dict(physical_rollout_ledger)
        edit_rng = jax.random.fold_in(jax.random.PRNGKey(int(config["SEED"]) ^ 0x4C454449), eval_step)
        learning_instances, learning_success_rates, editor_stats = _edit_selected_learning(
            learning_instances, learning_success_rates, int(np.asarray(edit_rng)[0]) ^
            (int(np.asarray(edit_rng)[1]) << 1), runner_state[0].params)
        if editor_stats:
            band_metrics.update({k: v for k, v in editor_stats.items() if k.startswith("editor/")})
            if output is not None:
                payload = {k: v for k, v in editor_stats.items() if not k.startswith("editor/")}
                payload.update(seed=int(config["SEED"]), refresh=eval_step,
                    padded_physical_episode_slots={k: physical_rollout_ledger[k] - physical_before[k]
                                                   for k in physical_rollout_ledger})
                payload["padded_physical_actor_steps"] = {
                    k: n * int(env.default_params.max_steps_in_episode)
                    for k, n in payload["padded_physical_episode_slots"].items()}
                with (output / "editor_metrics.jsonl").open("a") as f:
                    f.write(json.dumps(payload) + "\n")

        selected_success_rates = jnp.concatenate([
            limit_success_rates,
            learning_success_rates,
            replay_consolidation_success_rates,
        ], axis=0)
        instances = _tree_concat(
            limit_instances,
            learning_instances,
            replay_consolidation_instances,
        )

        # Update replay buffer after selecting consolidation levels, so new
        # candidates are available from the next cycle onward.
        candidate_success_np = np.asarray(replay_candidate_success_rates)
        valid_candidate_mask = (candidate_success_np >= 0.6) & (candidate_success_np <= 0.95)
        if valid_candidate_mask.any():
            new_replay_instances = _tree_filter(replay_candidate_instances, valid_candidate_mask)
            new_replay_success_rates = candidate_success_np[valid_candidate_mask]
            if replay_instances is None:
                replay_instances = new_replay_instances
                replay_success_rates = new_replay_success_rates
            else:
                replay_instances = _tree_concat(replay_instances, new_replay_instances)
                replay_success_rates = np.concatenate([replay_success_rates, new_replay_success_rates], axis=0)

        band_metrics.update({
            "replay/new_candidates_added": jnp.asarray(valid_candidate_mask.sum(), dtype=jnp.float32),
        })

        runner_state, metrics = train_and_eval_step(
            runner_state,
            instances,
            selected_success_rates,
            band_metrics,
            eval_rng,
        )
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
