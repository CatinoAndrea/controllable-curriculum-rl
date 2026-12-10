"""Complete-episode batched rollout evaluator for editor screening/confirmation."""

from functools import partial

import jax
import jax.numpy as jnp


def make_complete_evaluator(environment, network, parameters, episodes: int, horizon: int):
    """Run one actor per level until exactly ``episodes`` completions are counted.

    The static cap permits episodes that each use the full environment horizon.
    Padding after the requested completion is ignored in the returned rate.
    """
    max_steps = episodes * horizon

    @partial(jax.jit, static_argnums=())
    def evaluate(rng, levels):
        count = levels.agent_pos.shape[0]
        reset_rng, step_rng = jax.random.split(rng)
        observations, states = jax.vmap(environment.reset_to_level, in_axes=(0, 0, None))(
            jax.random.split(reset_rng, count), levels, environment.default_params)
        hidden = network.initialize_carry((count,))
        done_prev = jnp.zeros((count,), dtype=bool)
        completed = jnp.zeros((count,), dtype=jnp.int32)
        successes = jnp.zeros((count,), dtype=jnp.float32)

        def step(carry, _):
            hidden, obs, states, done_prev, completed, successes, rng = carry
            rng, action_rng, env_rng = jax.random.split(rng, 3)
            hidden, policy, _ = network.apply(parameters,
                (jax.tree_util.tree_map(lambda x: x[None, ...], obs), done_prev[None, ...]), hidden)
            logits = policy.logits_parameter().squeeze(axis=0)
            keys = jax.random.split(action_rng, count)
            actions = jax.vmap(lambda l, k: jax.random.categorical(k, l))(logits, keys)
            obs, states, rewards, dones, _ = jax.vmap(environment.step, in_axes=(0, 0, 0, None))(
                jax.random.split(env_rng, count), states, actions, environment.default_params)
            new_episode = dones & (completed < episodes)
            completed = completed + new_episode.astype(jnp.int32)
            successes = successes + (new_episode & (rewards > 0)).astype(jnp.float32)
            return (hidden, obs, states, dones, completed, successes, rng), None

        final, _ = jax.lax.scan(step,
            (hidden, observations, states, done_prev, completed, successes, step_rng),
            None, length=max_steps)
        completed, successes = final[4], final[5]
        return successes / jnp.maximum(completed, 1), completed

    return evaluate
