"""
Minimal Comet.ml logging wrapper.

Usage:
    from lib.comet import logger as comet_logger
    comet_logger.init_logger(comet_args={'workspace': ..., 'project_name': ..., 'api_key': ...})
    comet_logger.log_hyperparams(cfg)
"""

import os
import logging
import torch.distributed as dist

from typing import Any, Dict, Union, MutableMapping
from argparse import Namespace
from dataclasses import is_dataclass, asdict
from comet_ml import Experiment

# Module-level state
experiment = None
_is_initialized = False

log = logging.getLogger(__name__)


def init_logger(comet_args: dict, is_debugging: bool = False, change_cwd: bool = False):
    """Initialize the Comet.ml experiment logger."""
    global experiment, _is_initialized
    
    # Guard: only rank 0 initializes
    try:
        rank_env = os.environ.get("RANK") or os.environ.get("GLOBAL_RANK") or os.environ.get("LOCAL_RANK")
        if rank_env is not None and str(rank_env) != "0":
            return
    except Exception:
        pass

    if dist.is_initialized() and dist.get_rank() != 0:
        return

    if is_debugging:
        log.info("Comet logger in debug mode (no experiment created)")
        _is_initialized = True
        return

    experiment = Experiment(**comet_args)
    experiment.set_epoch(0)
    _is_initialized = True
    log.info("Comet.ml experiment initialized")


def log_hyperparams(params: Union[Dict[str, Any], Namespace]) -> None:
    """Log hyperparameters to Comet.ml."""
    if experiment is None:
        return

    params = _convert_params(params)
    params = _flatten_dict(params)
    params['working_dir'] = os.getcwd()
    experiment.log_parameters(params)


def _convert_params(params: Union[Dict[str, Any], Namespace]) -> Dict[str, Any]:
    """Convert params from namespace object or dataclass."""
    if is_dataclass(params):
        params = asdict(params)
    elif isinstance(params, Namespace):
        params = vars(params)
    return params if params is not None else {}


def _flatten_dict(params: Dict[Any, Any], delimiter: str = "/") -> Dict[str, Any]:
    """Flatten hierarchical dict, e.g. {'a': {'b': 'c'}} -> {'a/b': 'c'}."""

    def _dict_generator(input_dict, prefixes=None):
        prefixes = prefixes[:] if prefixes else []
        if isinstance(input_dict, MutableMapping):
            for key, value in input_dict.items():
                key = str(key)
                if isinstance(value, (MutableMapping, Namespace)):
                    value = vars(value) if isinstance(value, Namespace) else value
                    yield from _dict_generator(value, prefixes + [key])
                else:
                    yield prefixes + [key, value if value is not None else str(None)]
        else:
            yield prefixes + [input_dict if input_dict is None else str(input_dict)]

    return {delimiter.join(keys): val for *keys, val in _dict_generator(params)}
