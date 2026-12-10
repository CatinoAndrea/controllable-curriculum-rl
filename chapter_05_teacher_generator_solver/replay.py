"""Forgetting-aware consolidation with independent TGS replay rollouts."""
from dataclasses import dataclass
from typing import Any, NamedTuple
from types import SimpleNamespace
from pathlib import Path
import jax
import jax.numpy as jnp
import numpy as np
import yaml
from .rollouts import stack
from .teacher import rank

@dataclass(frozen=True)
class ReplayConfig:
    replay_fraction: float
    replay_fallback_target: float
    replay_insertion_target: float
    replay_min_success: float
    replay_max_success: float
    forgetting_threshold: float
    replay_evaluation_chunk_size: int
    max_replay_evaluation_chunks: int

    def __post_init__(self):
        for name in ("replay_fraction","replay_fallback_target","replay_insertion_target",
                     "replay_min_success","replay_max_success","forgetting_threshold"):
            if not 0 <= getattr(self,name) <= 1:
                raise ValueError(name+" must be in [0,1]")
        if self.replay_min_success > self.replay_max_success:
            raise ValueError("Invalid insertion success range")
        if min(self.replay_evaluation_chunk_size,self.max_replay_evaluation_chunks)<1:
            raise ValueError("Replay chunk budgets must be positive")

class ReplayBuffer(NamedTuple):
    levels: Any | None
    insertion_success_rates: np.ndarray | None

def tree_take(tree: Any, indices: Any) -> Any:
    return jax.tree_util.tree_map(lambda value: value[indices], tree)

def tree_concat(*trees: Any) -> Any:
    return jax.tree_util.tree_map(lambda *values: jnp.concatenate(values, axis=0), *trees)

def tree_length(tree: Any) -> int:
    return int(jax.tree_util.tree_leaves(tree)[0].shape[0])

def _nearest_indices(success_rates: jax.Array, target: float, count: int) -> jax.Array:
    return jnp.argsort(jnp.abs(success_rates - target))[:count]

def select_fallback_and_insert(levels, success, num_levels, replay_slots, config):
    idx_fallback = _nearest_indices(success, config.replay_fallback_target, replay_slots)
    replay_distance = jnp.where((success >= config.replay_min_success) &
                                (success <= config.replay_max_success),
                                jnp.abs(success - config.replay_insertion_target),
                                1000000.0 + jnp.abs(success - config.replay_insertion_target))
    idx_buffer = jnp.argsort(replay_distance)[:num_levels]
    return tree_take(levels, idx_fallback), success[idx_fallback], tree_take(levels, idx_buffer), success[idx_buffer]

def select_replay_levels(*, rng: jax.Array, numpy_rng: np.random.Generator, replay_buffer: ReplayBuffer, fallback_levels: Any, fallback_success_rates: jax.Array, required_count: int, environment: Any, environment_parameters: Any, training_state: Any, bands_config: ReplayConfig, evaluate_levels) -> tuple[Any, jax.Array, dict[str, jax.Array]]:
    """Select forgotten levels exactly as in the validated replay variant."""
    if required_count == 0:
        empty = tree_take(fallback_levels, jnp.arange(0))
        return (empty, fallback_success_rates[:0], {'replay/used': jnp.asarray(0.0), 'replay/real_used_count': jnp.asarray(0.0), 'replay/fallback_used_count': jnp.asarray(0.0), 'replay/buffer_size': jnp.asarray(0 if replay_buffer.levels is None else tree_length(replay_buffer.levels), dtype=jnp.float32)})
    if replay_buffer.levels is None or tree_length(replay_buffer.levels) == 0:
        return (fallback_levels, fallback_success_rates, {'replay/used': jnp.asarray(0.0), 'replay/real_used_count': jnp.asarray(0.0), 'replay/fallback_used_count': jnp.asarray(required_count, dtype=jnp.float32), 'replay/buffer_size': jnp.asarray(0.0), 'replay/eval_sample_size': jnp.asarray(0.0), 'replay/mean_forgetting_score': jnp.asarray(0.0), 'replay/top_forgetting_score': jnp.asarray(0.0)})
    buffer_size = tree_length(replay_buffer.levels)
    order = numpy_rng.permutation(buffer_size)
    candidate_levels = []
    candidate_success = []
    candidate_forgetting = []
    all_forgetting = []
    all_old_success = []
    all_current_success = []
    evaluated = 0
    chunks_used = 0
    for start in range(0, buffer_size, bands_config.replay_evaluation_chunk_size):
        if sum((len(values) for values in candidate_success)) >= required_count:
            break
        if bands_config.max_replay_evaluation_chunks is not None and chunks_used >= bands_config.max_replay_evaluation_chunks:
            break
        indices = order[start:start + bands_config.replay_evaluation_chunk_size]
        if len(indices) == 0:
            continue
        chunks_used += 1
        rng, evaluation_rng = jax.random.split(rng)
        levels = tree_take(replay_buffer.levels, indices)
        old_success = replay_buffer.insertion_success_rates[indices]
        evaluation = evaluate_levels(rng=evaluation_rng, environment=environment, environment_parameters=environment_parameters, training_state=training_state, levels=levels, rollout_steps=250, max_episodes_per_level=10)
        current_success = np.asarray(evaluation.success_rate)
        forgetting = old_success - current_success
        all_old_success.append(old_success)
        all_current_success.append(current_success)
        all_forgetting.append(forgetting)
        evaluated += len(indices)
        valid = np.where(forgetting > bands_config.forgetting_threshold)[0]
        if len(valid):
            valid = valid[np.argsort(-forgetting[valid])]
            candidate_levels.append(tree_take(levels, valid))
            candidate_success.append(current_success[valid])
            candidate_forgetting.append(forgetting[valid])
    if candidate_levels:
        levels = tree_concat(*candidate_levels)
        successes = np.concatenate(candidate_success)
        forgetting = np.concatenate(candidate_forgetting)
        ranking = np.argsort(-forgetting)[:required_count]
        selected_levels = tree_take(levels, ranking)
        selected_success = successes[ranking]
        selected_forgetting = forgetting[ranking]
        real_count = len(ranking)
    else:
        selected_levels = None
        selected_success = np.asarray([], dtype=np.float32)
        selected_forgetting = np.asarray([], dtype=np.float32)
        real_count = 0
    fallback_count = required_count - real_count
    if fallback_count:
        extra_levels = tree_take(fallback_levels, np.arange(fallback_count))
        extra_success = np.asarray(fallback_success_rates[:fallback_count])
        selected_levels = extra_levels if selected_levels is None else tree_concat(selected_levels, extra_levels)
        selected_success = np.concatenate([selected_success, extra_success])
    old = np.concatenate(all_old_success) if all_old_success else np.asarray([0.0])
    current = np.concatenate(all_current_success) if all_current_success else np.asarray([0.0])
    scores = np.concatenate(all_forgetting) if all_forgetting else np.asarray([0.0])
    return (selected_levels, jnp.asarray(selected_success), {'replay/used': jnp.asarray(float(real_count > 0)), 'replay/real_used_count': jnp.asarray(real_count, dtype=jnp.float32), 'replay/fallback_used_count': jnp.asarray(fallback_count, dtype=jnp.float32), 'replay/buffer_size': jnp.asarray(buffer_size, dtype=jnp.float32), 'replay/eval_sample_size': jnp.asarray(evaluated, dtype=jnp.float32), 'replay/eval_chunks_used': jnp.asarray(chunks_used, dtype=jnp.float32), 'replay/mean_old_success_rate': jnp.asarray(old.mean()), 'replay/mean_current_success_rate': jnp.asarray(current.mean()), 'replay/mean_forgetting_score': jnp.asarray(scores.mean()), 'replay/top_forgetting_score': jnp.asarray(selected_forgetting.mean() if len(selected_forgetting) else 0.0)})

def append_replay_candidates(replay_buffer: ReplayBuffer, levels: Any, success_rates: jax.Array, config: ReplayConfig) -> tuple[ReplayBuffer, int]:
    """Append valid fresh candidates to the unbounded replay buffer."""
    success = np.asarray(success_rates)
    valid = (success >= config.replay_min_success) & (success <= config.replay_max_success)
    count = int(valid.sum())
    if not count:
        return (replay_buffer, 0)
    new_levels = tree_take(levels, valid)
    new_success = success[valid]
    if replay_buffer.levels is None:
        return (ReplayBuffer(new_levels, new_success), count)
    return (ReplayBuffer(tree_concat(replay_buffer.levels, new_levels), np.concatenate([replay_buffer.insertion_success_rates, new_success])), count)

CONFIG = ReplayConfig(**yaml.safe_load((Path(__file__).with_name("configs")/"replay.yaml").read_text()))
N = 256
N_REPLAY = int(N*CONFIG.replay_fraction)
if not 0 < N_REPLAY < N:
    raise ValueError("TGS consolidation reserves replay slots and no limit-testing slots")

def host(tree):
    return jax.tree_util.tree_map(lambda x: np.asarray(x), tree)

def make_adapter(screener):

    def evaluate(*, rng, environment, environment_parameters, training_state, levels, rollout_steps, max_episodes_per_level):
        assert rollout_steps == 250 and max_episodes_per_level == 10
        n = tree_length(levels)
        ps = []
        for start in range(0, n, 16):
            size = min(16, n - start)
            idx = np.minimum(np.arange(start, start + 16), n - 1)
            rng, sk = jax.random.split(rng)
            keys = jax.random.split(sk, 16)
            wins, counts = map(np.asarray, screener(training_state.params, tree_take(levels, idx), keys))
            assert wins.shape == counts.shape == (16, 10) and np.all(counts == 1)
            ps.extend(wins[:size].mean(axis=1))
        return SimpleNamespace(success_rate=jnp.asarray(ps, dtype=jnp.float32))
    return evaluate

def select(s, pool, screening, ts, env, screener):
    levels = stack(pool)
    ps = jnp.asarray(screening, dtype=jnp.float32) / 10
    ranks = rank(screening, 10, N - N_REPLAY)
    fallback, fp, insert, ip = select_fallback_and_insert(levels, ps, N, N_REPLAY, CONFIG)
    key, evalkey = jax.random.split(jnp.asarray(s['replay_key']))
    s['replay_key'] = np.asarray(key)
    old = s['replay_buffer']
    prior = 0 if old.levels is None else tree_length(old.levels)
    replay, success, metrics = select_replay_levels(rng=evalkey, numpy_rng=s['replay_rng'], replay_buffer=old, fallback_levels=fallback, fallback_success_rates=fp, required_count=N_REPLAY, environment=env, environment_parameters=env.default_params, training_state=ts, bands_config=CONFIG, evaluate_levels=make_adapter(screener))
    updated, added = append_replay_candidates(old, insert, ip, CONFIG)
    updated = ReplayBuffer(host(updated.levels) if updated.levels is not None else None, updated.insertion_success_rates)
    s['replay_buffer'] = updated
    selected = tree_concat(tree_take(levels, np.asarray(ranks)), replay)
    assert tree_length(selected) == N
    m = {k: float(v) for k, v in metrics.items()}
    real = int(m['replay/real_used_count'])
    fallback_count = int(m['replay/fallback_used_count'])
    assert real + fallback_count == N_REPLAY and 0 <= added <= N
    assert (0 if updated.levels is None else tree_length(updated.levels)) == prior + added
    if prior:
        assert np.array_equal(old.insertion_success_rates, updated.insertion_success_rates[:prior])
    evaluated = int(m.get('replay/eval_sample_size', 0))
    m.update(buffer_before=prior, buffer_after=prior + added, new_candidates_added=added, nominal_replay_slots=N_REPLAY, fresh_slots=N - N_REPLAY, replay_episodes=evaluated * 10)
    physical = sum(((min(CONFIG.replay_evaluation_chunk_size, max(0, evaluated - i)) + 15) // 16 * 16 * 10 * 250 for i in range(0, evaluated, CONFIG.replay_evaluation_chunk_size)))
    m['replay_actor_steps'] = physical
    return (host(selected), ranks, m)
