# Contains adaptations of Sampling for Learnability (Rutherford et al., 2024).
# Upstream: https://github.com/amacrutherford/sampling-for-learnability (Apache-2.0).
# Modified for this research: curriculum, training/evaluation interfaces and/or logging.
# See the component LICENSE for the upstream license.
"""Local checkpoint and training-metric I/O."""
import os
import typing
import json
import math
from pathlib import Path
import numpy as np
from flax.traverse_util import flatten_dict, unflatten_dict
from safetensors.flax import save_file, load_file


def save_params(params: typing.Dict, filename: typing.Union[str, os.PathLike]) -> None:
    flattened_dict = flatten_dict(params, sep=',')
    save_file(flattened_dict, filename)

def load_params(filename: typing.Union[str, os.PathLike]) -> typing.Dict:
    flattened_dict = load_file(filename)
    return unflatten_dict(flattened_dict, sep=',')

def prepare_output(path):
    if path is None:
        return None
    directory = Path(path).expanduser().resolve()
    directory.mkdir(parents=True, exist_ok=True)
    if any((directory / name).exists() for name in ("evaluations.jsonl", "checkpoints", "selection.jsonl", "identity.json", "editor_metrics.jsonl")):
        raise FileExistsError(f"Run outputs already exist in {directory}; choose another SAVE_PATH")
    return directory

def append_metrics(directory, metrics):
    if directory is None:
        return
    row = {}
    for key, value in metrics.items():
        try:
            a = np.asarray(value)
            if a.ndim != 0 or a.dtype.kind not in "biuf":
                continue
            v = a.item()
            row[key] = v if math.isfinite(v) else None
        except (TypeError, ValueError):
            continue
    with (directory / "evaluations.jsonl").open("a") as f:
        f.write(json.dumps(row, allow_nan=False) + "\n")

def save_model(directory, params, filename):
    if directory is None:
        return
    path = directory / "checkpoints" / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    save_params(params, str(path))
    print(f"Saved checkpoint: {path}", flush=True)
