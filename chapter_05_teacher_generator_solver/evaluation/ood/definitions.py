# Includes adapted DCD corridor geometry (Copyright 2021 The Google Research Authors).
# See LICENSE_DCD_APACHE.txt and LICENSE_DCD_UPSTREAM.txt for source and repository terms.
"""OOD benchmark families, local geometry definitions and level identity."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


MASTER_SEED = 94094
REPO = Path(__file__).resolve().parents[3]

# DCD corridor layouts adapted from MazeEnv.SmallCorridorEnv and LargeCorridorEnv.
# Copyright 2021 The Google Research Authors. Source file Apache-2.0 notice.
# See LICENSE_DCD_APACHE.txt and LICENSE_DCD_UPSTREAM.txt for redistribution terms.
def corridor_walls(size):
    if size not in (13,19):
        raise ValueError("Corridor width must be 13 or 19")
    return [[int(0<y<size-1 and 0<x<size-1 and (y==size//2 or x%2==1))
             for x in range(size)] for y in range(size)]

DCD_CORRIDOR_SIZES = {"SmallCorridor": 13, "LargeCorridor": 19}
DCD_SOURCE_SHA256 = "2cd8db14da1a49ec4fa09756317d761b119104185f246ccd436121f583582acd"
REFERENCES = {
    "minimax_ood": (REPO/"vendor/minimax/envs/maze/maze_ood.py", "a3b42f821412b551ab86642b43887f115b82e96d71f297973920c41f4cc69105"),
    "jaxued_level": (REPO/"vendor/jaxued/environments/maze/level.py", "ce0326e8dadbef8a9be3570e6700fcc0dfedd6cabd8ab83131748af54e594401"),
}

PREFABS = ("SixteenRooms", "SixteenRooms2", "Labyrinth", "LabyrinthFlipped", "Labyrinth2", "StandardMaze", "StandardMaze2", "StandardMaze3")

FAMILIES = {
    "SmallCorridor": {"suite": "DCD-extra-static", "height": 13, "width": 13, "n_levels": 10, "rollouts_per_level": 10, "horizon": 450, "source": "DCD MazeEnv.SmallCorridorEnv"},
    "LargeCorridor": {"suite": "DCD-new", "height": 19, "width": 19, "n_levels": 16, "rollouts_per_level": 10, "horizon": 882, "source": "DCD MazeEnv.LargeCorridorEnv"},
    "PerfectMazeMedium": {"suite": "DCD-new", "height": 19, "width": 19, "n_levels": 100, "rollouts_per_level": 1, "horizon": 882, "source": "DCD MSTMazeEnv size=21; JaxUED interior"},
    "PerfectMazeLarge": {"suite": "DCD-new", "height": 49, "width": 49, "n_levels": 100, "rollouts_per_level": 1, "horizon": 5202, "source": "DCD MSTMazeEnv size=51; JaxUED interior"},
    "PerfectMazeXL": {"suite": "DCD-new", "height": 99, "width": 99, "n_levels": 100, "rollouts_per_level": 1, "horizon": 20402, "source": "DCD MSTMazeEnv size=101; JaxUED interior"},
    "FourRooms": {"suite": "Minimax-extra-OOD", "height": 17, "width": 17, "n_levels": 100, "rollouts_per_level": 1, "horizon": 250, "source": "Minimax FourRooms default"},
    "Crossing": {"suite": "Minimax-extra-OOD", "height": 9, "width": 9, "n_levels": 100, "rollouts_per_level": 1, "horizon": 484, "source": "Minimax Crossing default n_crossings=5"},
    "PerfectMaze": {"suite": "Minimax-extra-OOD", "height": 13, "width": 13, "n_levels": 100, "rollouts_per_level": 1, "horizon": 450, "source": "Minimax PerfectMaze default"},
    "PerfectMazeMediumMinimax": {"suite": "Minimax-extra-OOD", "height": 19, "width": 19, "n_levels": 100, "rollouts_per_level": 1, "horizon": 882, "source": "Minimax PerfectMazeMedium default"},
}


def verify_references() -> dict[str, str]:
    """Require all pinned reference files and return verified SHA256 values."""
    verified = {}
    for name, (path, expected) in REFERENCES.items():
        if not path.is_file():
            raise FileNotFoundError(f"Pinned {name} reference is missing: {path}")
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != expected:
            raise RuntimeError(f"Pinned {name} SHA256 mismatch: expected {expected}; got {actual}")
        verified[name] = actual
    verified["dcd_source_sha256"]=DCD_SOURCE_SHA256
    verified["local_definitions_sha256"]=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    verified["generation_sha256"]=hashlib.sha256(Path(__file__).with_name("generate.py").read_bytes()).hexdigest()
    for package in ("jaxued","minimax"):
        for p in sorted((REPO/"vendor"/package).rglob("*.py")):
            verified[str(p.relative_to(REPO))]=hashlib.sha256(p.read_bytes()).hexdigest()
    return verified


def _host_array(value: Any) -> np.ndarray:
    import numpy as np
    return np.asarray(value)


def level_payload(level: Any) -> dict[str, Any]:
    import numpy as np
    wall = _host_array(level.wall_map).astype(bool)
    agent = [int(v) for v in _host_array(level.agent_pos).tolist()]
    goal = [int(v) for v in _host_array(level.goal_pos).tolist()]
    return {
        "wall_map": wall.astype(np.uint8).tolist(), "agent_pos": agent,
        "goal_pos": goal, "agent_dir": int(_host_array(level.agent_dir)),
        "width": int(_host_array(level.width)), "height": int(_host_array(level.height)),
    }


def canonical_json(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")


def identity_hashes(level: Any) -> tuple[str, str]:
    import numpy as np
    payload = level_payload(level)
    full = hashlib.sha256(canonical_json(payload)).hexdigest()
    topology = hashlib.sha256(canonical_json({"wall_map": payload["wall_map"], "width": payload["width"], "height": payload["height"]})).hexdigest()
    return full, topology


def level_to_record(level: Any, *, family: str, index: int, generation_seed: int, suite: str | None = None) -> dict[str, Any]:
    payload = level_payload(level)
    full_hash, topology_hash = identity_hashes(level)
    meta = FAMILIES[family]
    return {
        "schema_version": 1, "family": family, "suite": suite or meta["suite"],
        "index": index, "generation_seed": int(generation_seed),
        "width": payload["width"], "height": payload["height"],
        "wall_map": payload["wall_map"], "agent_pos": payload["agent_pos"],
        "goal_pos": payload["goal_pos"], "agent_dir": payload["agent_dir"],
        "level_sha256": full_hash, "topology_sha256": topology_hash,
    }


def record_to_level(record: dict[str, Any]):
    """Construct a JaxUED Level, importing the project dependency lazily."""
    import jax.numpy as jnp
    from jaxued.environments.maze import Level
    return Level(
        wall_map=jnp.asarray(record["wall_map"], dtype=jnp.bool_),
        agent_pos=jnp.asarray(record["agent_pos"], dtype=jnp.uint32),
        goal_pos=jnp.asarray(record["goal_pos"], dtype=jnp.uint32),
        agent_dir=jnp.asarray(record["agent_dir"], dtype=jnp.uint8),
        width=jnp.asarray(record["width"], dtype=jnp.uint32),
        height=jnp.asarray(record["height"], dtype=jnp.uint32),
    )

