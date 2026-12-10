"""Bounded best-of-eight wall edits for the 15-70-15 Bands experiment."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np
from jaxued.environments.maze import Level


@dataclass(frozen=True)
class EditorConfig:
    max_sources: int = 64
    source_low: float = 0.65
    source_high: float = 0.95
    candidates: int = 8
    edits: int = 3
    screening_episodes: int = 30
    confirmation_episodes: int = 50
    min_confirmed_delta_e: float = 0.03
    proposal_attempts: int = 64
    batch_size: int = 16


def reachable(wall_map: np.ndarray, start: tuple[int, int], goal: tuple[int, int]) -> bool:
    """Four-neighbour player reachability on the complete Level geometry."""
    h, w = wall_map.shape
    todo = [start]
    seen = {start}
    while todo:
        x, y = todo.pop()
        if (x, y) == goal:
            return True
        for nxt in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)):
            nx, ny = nxt
            if 0 <= nx < w and 0 <= ny < h and not wall_map[ny, nx] and nxt not in seen:
                seen.add(nxt)
                todo.append(nxt)
    return False


def propose_descendants(level: Level, seed: int, *, count: int = 8, edits: int = 3,
                        attempts_per_candidate: int = 64) -> tuple[list[Level], list[list[tuple[int, int]]]]:
    """Create unique descendants with exactly ``edits`` distinct interior toggles."""
    rng = np.random.default_rng(seed)
    original = np.asarray(level.wall_map, dtype=bool)
    x0, y0 = map(int, np.asarray(level.agent_pos))
    xg, yg = map(int, np.asarray(level.goal_pos))
    h, w = original.shape
    editable = [(x, y) for y in range(1, h - 1) for x in range(1, w - 1)
                if (x, y) not in ((x0, y0), (xg, yg))]
    descendants, traces, seen = [], [], {original.tobytes()}
    for _ in range(count):
        for _attempt in range(attempts_per_candidate):
            chosen_idx = rng.choice(len(editable), size=edits, replace=False)
            cells = [editable[int(i)] for i in chosen_idx]
            child = original.copy()
            for x, y in cells:
                child[y, x] = ~child[y, x]
            digest = child.tobytes()
            if digest in seen or not reachable(child, (x0, y0), (xg, yg)):
                continue
            seen.add(digest)
            descendants.append(level.replace(wall_map=jnp.asarray(child)))
            traces.append(cells)
            break
    return descendants, traces


def eligible_sources(success_rates: np.ndarray, config: EditorConfig) -> np.ndarray:
    p = np.asarray(success_rates, dtype=np.float64)
    eligible = np.flatnonzero((p >= config.source_low) & (p <= config.source_high) &
                              ~((p >= 0.4) & (p <= 0.6)))
    return eligible[np.argsort(np.abs(p[eligible] - 0.5), kind="stable")[:config.max_sources]]


def edit_learning_band(levels: Level, success_rates: np.ndarray, *, seed: int,
                       evaluate: Callable[[Level, str, int, int], np.ndarray],
                       config: EditorConfig = EditorConfig()) -> tuple[Level, np.ndarray, dict]:
    """Return the same-size learning band; all rollout work is delegated to evaluate.

    ``evaluate(levels, phase, episodes, key_seed)`` must return one p estimate per
    input level and count only completed episodes. The phase domains are disjoint.
    """
    p = np.asarray(success_rates, dtype=np.float32).copy()
    output = jax.tree_util.tree_map(lambda x: jnp.array(x), levels)
    stats = {"sources": 0, "proposals": 0, "invalid_or_duplicate": 0,
             "accepted": 0, "screen_episodes": 0, "confirmation_episodes": 0,
             "physical_episode_slots": 0, "source_p": [], "child_p": [],
             "delta_e": [], "accepted_mask": [], "screen_seeds": [],
             "confirmation_seeds": []}
    selected = eligible_sources(p, config)
    stats["sources"] = int(len(selected))
    root = np.random.SeedSequence(seed)
    source_seeds = root.spawn(len(selected))
    for idx, seq in zip(selected, source_seeds):
        child_seq, screen_seq, confirm_seq = seq.spawn(3)
        child_seed = int(child_seq.generate_state(1, dtype=np.uint32)[0])
        descendants, _ = propose_descendants(
            jax.tree_util.tree_map(lambda x: x[idx], levels), child_seed,
            count=config.candidates, edits=config.edits,
            attempts_per_candidate=config.proposal_attempts)
        stats["proposals"] += len(descendants)
        stats["invalid_or_duplicate"] += config.candidates - len(descendants)
        if not descendants:
            stats["source_p"].append(float(p[idx])); stats["child_p"].append(float(p[idx]))
            stats["delta_e"].append(0.0); stats["accepted_mask"].append(False)
            continue
        candidate_batch = Level.stack(descendants)
        screen_seed = int(screen_seq.generate_state(1, dtype=np.uint32)[0])
        stats["screen_seeds"].append(screen_seed)
        screen_p = np.asarray(evaluate(candidate_batch, "screening", config.screening_episodes, screen_seed))
        stats["screen_episodes"] += len(descendants) * config.screening_episodes
        best = int(np.argmax(screen_p * (1.0 - screen_p)))
        winner = descendants[best]
        confirm_seed = int(confirm_seq.generate_state(1, dtype=np.uint32)[0])
        stats["confirmation_seeds"].append(confirm_seed)
        pair = Level.stack([jax.tree_util.tree_map(lambda x: x[idx], levels), winner])
        confirm_p = np.asarray(evaluate(pair, "confirmation", config.confirmation_episodes, confirm_seed))
        stats["confirmation_episodes"] += 2 * config.confirmation_episodes
        delta_e = abs(float(confirm_p[0]) - 0.5) - abs(float(confirm_p[1]) - 0.5)
        accept = delta_e >= config.min_confirmed_delta_e
        if accept:
            output = output.replace(wall_map=output.wall_map.at[idx].set(winner.wall_map))
            p[idx] = confirm_p[1]
            stats["accepted"] += 1
        stats["source_p"].append(float(confirm_p[0])); stats["child_p"].append(float(confirm_p[1]))
        stats["delta_e"].append(float(delta_e)); stats["accepted_mask"].append(bool(accept))
    stats["physical_episode_slots"] = stats["screen_episodes"] + stats["confirmation_episodes"]
    return output, p, stats
