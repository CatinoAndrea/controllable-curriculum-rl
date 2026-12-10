# Modified from Sampling for Learnability: standalone recurrent PPO update,
# external curriculum selection and local configuration (Apache-2.0; see LICENSE).
"""Recurrent PPO Solver for controllable curricula.
Adapted from Sampling for Learnability (Apache-2.0; see LICENSE).
The PPO update uses the selected curriculum without internal resampling.
"""
from pathlib import Path
from typing import NamedTuple
from functools import partial
import jax
import jax.numpy as jnp
import numpy as np
import optax
import yaml
from flax.training.train_state import TrainState
from jaxued.environments import Maze
from jaxued.wrappers import AutoReplayWrapper
from chapter_02_curriculum_curation.learning_bands.training.model import ActorCritic

CONFIG = Path(__file__).with_name("configs") / "ppo.yaml"

def config(max_updates=4577, entropy_coef=.005):
    c = yaml.safe_load(CONFIG.read_text())
    if max_updates < 1 or not 0 <= entropy_coef <= .03:
        raise ValueError("Invalid PPO budget or entropy coefficient")
    if c["NUM_ENVS"] != 256 or c["NUM_STEPS"] != 256:
        raise ValueError("This recurrent PPO implementation uses 256 actors and 256 steps")
    if min(c["NUM_MINIBATCHES"],c["UPDATE_EPOCHS"]) <= 0 or c["NUM_ENVS"] % c["NUM_MINIBATCHES"]:
        raise ValueError("Invalid recurrent minibatch configuration")
    c.update(NUM_ACTORS=c["NUM_ENVS"],NUM_UPDATES=max_updates,ENT_COEF=float(entropy_coef))
    return c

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

def setup(seed, max_updates=4577, entropy_coef=.005):
    c = config(max_updates, entropy_coef)
    env = AutoReplayWrapper(Maze(max_height=13, max_width=13, agent_view_size=5, normalize_obs=True))
    net = ActorCritic(7)

    def schedule(count):
        return c['LR'] * (1 - count // (c['NUM_MINIBATCHES'] * c['UPDATE_EPOCHS']) / c['NUM_UPDATES'])
    tx = optax.chain(optax.clip_by_global_norm(c['MAX_GRAD_NORM']), optax.adam(schedule, eps=1e-05))
    from jaxued.environments.maze import make_level_generator
    key = jax.random.PRNGKey(seed)
    key, initkey = jax.random.split(key)
    level = make_level_generator(13, 13, 60)(key)
    obs, _ = env.reset_to_level(key, level, env.default_params)
    obs = jax.tree_util.tree_map(lambda x: jnp.broadcast_to(x, (256, 256) + x.shape), obs)
    params = net.init(initkey, (obs, jnp.zeros((256, 256))), ActorCritic.initialize_carry((256,)))
    return (env, net, TrainState.create(apply_fn=net.apply, params=params, tx=tx), c)

def reset_runner(state, key, levels, env, update):
    key, resetkey = jax.random.split(key)
    obs, es = jax.vmap(env.reset_to_level, in_axes=(0, 0, None))(jax.random.split(resetkey, 256), levels, env.default_params)
    return (state, es, es, obs, jnp.zeros(256, bool), ActorCritic.initialize_carry((256,)), jnp.asarray(update), key)

def make_step(env, network, t_config):
    def train_step(runner_state_instances, unused):
        runner_state, instances = runner_state_instances
        num_env_instances = instances.agent_pos.shape[0]

        def _env_step(runner_state, unused):
            train_state, env_state, start_state, last_obs, last_done, hstate, update_steps, rng = runner_state
            rng, _rng = jax.random.split(rng)
            obs_batch = last_obs
            ac_in = (jax.tree_map(lambda x: x[np.newaxis, :], obs_batch), last_done[np.newaxis, :])
            hstate, pi, value = network.apply(train_state.params, ac_in, hstate)
            action = pi.sample(seed=_rng).squeeze()
            log_prob = pi.log_prob(action)
            env_act = action
            rng, _rng = jax.random.split(rng)
            rng_step = jax.random.split(_rng, t_config['NUM_ENVS'])
            obsv, env_state, reward, done, info = jax.vmap(env.step, in_axes=(0, 0, 0, None))(rng_step, env_state, env_act, env.default_params)
            done_batch = done
            train_mask = (done * 0).reshape(-1)
            transition = Transition(done, last_done, action.squeeze(), value.squeeze(), reward, log_prob.squeeze(), obs_batch, train_mask, info)
            runner_state = (train_state, env_state, start_state, obsv, done_batch, hstate, update_steps, rng)
            return (runner_state, transition)
        initial_hstate = runner_state[-3]
        runner_state, traj_batch = jax.lax.scan(_env_step, runner_state, None, t_config['NUM_STEPS'])

        @partial(jax.vmap, in_axes=(1, 1))
        def _calc_ep_return_by_agent(dones, returns):
            idxs = jnp.arange(t_config['NUM_STEPS'])

            @partial(jax.vmap, in_axes=(None, 0, 0))
            def __ep_returns(rews, start_idx, end_idx):
                mask = (idxs > start_idx) & (idxs <= end_idx) & (end_idx != t_config['NUM_STEPS'])
                r = jnp.sum(rews * mask, axis=0)
                l = end_idx - start_idx
                return (r, l)
            done_idxs = jnp.argwhere(dones, size=t_config['NUM_STEPS'] // 4, fill_value=t_config['NUM_STEPS']).squeeze()
            mask_done = jnp.where(done_idxs == t_config['NUM_STEPS'], 0, 1)
            r, l = __ep_returns(returns, jnp.concatenate([jnp.array([-1]), done_idxs[:-1]]), done_idxs)
            return {'episodic_return_per_agent': r.mean(where=mask_done), 'episodic_length_per_agent': l.mean(where=mask_done)}
        reward_by_env = traj_batch.reward
        episodic_return_length = _calc_ep_return_by_agent(traj_batch.done, reward_by_env)
        episodic_return_length = jax.tree_map(lambda x: x.mean(), episodic_return_length)
        train_state, env_state, start_state, last_obs, last_done, hstate, update_steps, rng = runner_state
        last_obs_batch = last_obs
        ac_in = (jax.tree_map(lambda x: x[np.newaxis, :], last_obs_batch), last_done[np.newaxis, :])
        _, _, last_val = network.apply(train_state.params, ac_in, hstate)
        last_val = last_val.squeeze()
        print('last_val shape', last_val.shape)

        def _calculate_gae(traj_batch, last_val):

            def _get_advantages(gae_and_next_value, transition: Transition):
                gae, next_value = gae_and_next_value
                done, value, reward = (transition.global_done, transition.value, transition.reward)
                delta = reward + t_config['GAMMA'] * next_value * (1 - done) - value
                gae = delta + t_config['GAMMA'] * t_config['GAE_LAMBDA'] * (1 - done) * gae
                return ((gae, value), gae)
            _, advantages = jax.lax.scan(_get_advantages, (jnp.zeros_like(last_val), last_val), traj_batch, reverse=True, unroll=16)
            return (advantages, advantages + traj_batch.value)
        advantages, targets = _calculate_gae(traj_batch, last_val)

        def _update_epoch(update_state, unused):

            def _update_minbatch(train_state, batch_info):
                init_hstate, traj_batch, advantages, targets = batch_info

                def _loss_fn_masked(params, init_hstate, traj_batch, gae, targets):
                    _, pi, value = network.apply(params, (traj_batch.obs, traj_batch.done), jax.tree_map(lambda x: x.transpose(), init_hstate))
                    log_prob = pi.log_prob(traj_batch.action)
                    value_pred_clipped = traj_batch.value + (value - traj_batch.value).clip(-t_config['CLIP_EPS'], t_config['CLIP_EPS'])
                    value_losses = jnp.square(value - targets)
                    value_losses_clipped = jnp.square(value_pred_clipped - targets)
                    value_loss = 0.5 * jnp.maximum(value_losses, value_losses_clipped)
                    critic_loss = t_config['VF_COEF'] * value_loss.mean(where=1 - traj_batch.mask)
                    logratio = log_prob - traj_batch.log_prob
                    ratio = jnp.exp(logratio)
                    gae = (gae - gae.mean(where=1 - traj_batch.mask)) / (gae.std(where=1 - traj_batch.mask) + 1e-08)
                    loss_actor1 = ratio * gae
                    loss_actor2 = jnp.clip(ratio, 1.0 - t_config['CLIP_EPS'], 1.0 + t_config['CLIP_EPS']) * gae
                    loss_actor = -jnp.minimum(loss_actor1, loss_actor2)
                    loss_actor = loss_actor.mean(where=1 - traj_batch.mask)
                    entropy = pi.entropy().mean(where=1 - traj_batch.mask)
                    approx_kl = jax.lax.stop_gradient((ratio - 1 - logratio).mean())
                    clipfrac = jax.lax.stop_gradient((jnp.abs(ratio - 1) > t_config['CLIP_EPS']).mean())
                    total_loss = loss_actor + critic_loss - t_config['ENT_COEF'] * entropy
                    return (total_loss, (value_loss, loss_actor, entropy, ratio, approx_kl, clipfrac))
                grad_fn = jax.value_and_grad(_loss_fn_masked, has_aux=True)
                total_loss, grads = grad_fn(train_state.params, init_hstate, traj_batch, advantages, targets)
                train_state = train_state.apply_gradients(grads=grads)
                return (train_state, total_loss)
            train_state, init_hstate, traj_batch, advantages, targets, rng = update_state
            rng, _rng = jax.random.split(rng)
            init_hstate = jax.tree_map(lambda x: jnp.reshape(x, (256, t_config['NUM_ACTORS'])), init_hstate)
            batch = (init_hstate, traj_batch, advantages.squeeze(), targets.squeeze())
            permutation = jax.random.permutation(_rng, t_config['NUM_ACTORS'])
            shuffled_batch = jax.tree_util.tree_map(lambda x: jnp.take(x, permutation, axis=1), batch)
            minibatches = jax.tree_util.tree_map(lambda x: jnp.swapaxes(jnp.reshape(x, [x.shape[0], t_config['NUM_MINIBATCHES'], -1] + list(x.shape[2:])), 1, 0), shuffled_batch)
            train_state, total_loss = jax.lax.scan(_update_minbatch, train_state, minibatches)
            update_state = (train_state, init_hstate, traj_batch, advantages, targets, rng)
            return (update_state, total_loss)
        init_hstate = jax.tree_map(lambda x: x[None, :].squeeze().transpose(), initial_hstate)
        update_state = (train_state, init_hstate, traj_batch, advantages, targets, rng)
        update_state, loss_info = jax.lax.scan(_update_epoch, update_state, None, t_config['UPDATE_EPOCHS'])
        train_state = update_state[0]
        metric = traj_batch.info
        metric = jax.tree_map(lambda x: x.sum(axis=-1).reshape((t_config['NUM_STEPS'], t_config['NUM_ENVS'])), traj_batch.info)
        rng = update_state[-1]
        dormancy_log = {}
        ratio0 = jnp.around(loss_info[1][3].at[0, 0].get().mean(), decimals=6)
        loss_info = jax.tree_map(lambda x: x.mean(), loss_info)
        metric['loss_info'] = {'total_loss': loss_info[0], 'value_loss': loss_info[1][0], 'actor_loss': loss_info[1][1], 'entropy': loss_info[1][2], 'ratio': loss_info[1][3], 'ratio_0': ratio0, 'approx_kl': loss_info[1][4], 'clipfrac': loss_info[1][5], 'mask_percentage': jnp.mean(traj_batch.mask)}
        metric['episodic_return_length'] = episodic_return_length
        metric['update_steps'] = update_steps
        metric['dormancy'] = dormancy_log
        return ((train_state, env_state, start_state, last_obs, last_done, hstate, update_steps, rng), metric)
    return jax.jit(train_step)
