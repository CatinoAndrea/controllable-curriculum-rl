# Contains adaptations of Sampling for Learnability (Rutherford et al., 2024).
# Upstream: https://github.com/amacrutherford/sampling-for-learnability (Apache-2.0).
# Modified for this research: curriculum, training/evaluation interfaces and/or logging.
# See the component LICENSE for the upstream license.
"""Local checkpoint and training-metric I/O."""
import os
import typing
from flax.traverse_util import flatten_dict, unflatten_dict
from safetensors.flax import save_file, load_file


def save_params(params: typing.Dict, filename: typing.Union[str, os.PathLike]) -> None:
    flattened_dict = flatten_dict(params, sep=',')
    save_file(flattened_dict, filename)

def load_params(filename: typing.Union[str, os.PathLike]) -> typing.Dict:
    flattened_dict = load_file(filename)
    return unflatten_dict(flattened_dict, sep=',')
