"""G12 protocol validation and source identity."""
import hashlib
import json
from pathlib import Path
from protocol import sha

ROOT = Path(__file__).resolve().parent

def code_signature():
    repo = ROOT.parents[1]
    paths = [p for p in ROOT.rglob("*") if p.is_file() and p.suffix in (".py", ".yaml")]
    paths += [repo / "Dockerfile", repo / "requirements.txt"]
    paths += list((repo / "vendor/jaxued").rglob("*.py"))
    return {str(p.relative_to(repo)): sha(p) for p in sorted(paths)}

def signature_digest(signature):
    return hashlib.sha256(json.dumps(signature, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

def validate_experiment(config):
    c = config["experiment"]
    learning = config["learning"]
    if c["arm"] not in ("CONTROL", "MUTATION"):
        raise ValueError("arm must be CONTROL or MUTATION")
    if not 0 <= c["seed"] < 2**32:
        raise ValueError("Seed must be an unsigned 32-bit integer")
    if c["seed"] != config["SEED"]:
        raise ValueError("experiment.seed must equal SEED")
    if min(c["total_seconds"], c["episode_chunk"], c["updates"]) <= 0:
        raise ValueError("Time, batch and continuation budgets must be positive")
    if learning["EVAL_FREQ"] <= 0 or c["updates"] % learning["EVAL_FREQ"]:
        raise ValueError("updates must be a multiple of EVAL_FREQ")
    nominal = int(learning["TOTAL_TIMESTEPS"] // learning["NUM_STEPS"] // learning["NUM_ENVS"])
    if c["global_start"] < 0 or c["global_start"] + c["updates"] > nominal:
        raise ValueError("Continuation outside the original PPO schedule")
    if config["BATCH_SIZE"] * config["NUM_BATCHES"] != 25000 or config["NUM_TO_SAVE"] != 1000:
        raise ValueError("G12 requires 25,000 candidates and 1,000 selected levels")
    if config["ROLLOUT_STEPS"] <= 0 or config["BATCH_SIZE"] <= 0 or config["NUM_BATCHES"] <= 0:
        raise ValueError("Pool and rollout budgets must be positive")
    if learning["NUM_ENVS"] != 256 or learning["NUM_STEPS"] != 256:
        raise ValueError("This frozen PPO implementation requires 256 actors and 256 rollout steps")
    if learning["NUM_ENVS_FROM_SAMPLED"] + learning["NUM_ENVS_TO_GENERATE"] != learning["NUM_ENVS"]:
        raise ValueError("Actor allocation does not sum to NUM_ENVS")
    if not c["checkpoint"] or not c["test_set"]:
        raise ValueError("Supply the initial SFL checkpoint and held-out dataset")
    return c
