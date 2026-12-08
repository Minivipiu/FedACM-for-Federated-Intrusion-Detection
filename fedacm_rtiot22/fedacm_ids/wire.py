"""Named arrays shared by the Flower ClientApp and ServerApp."""
from collections.abc import Sequence
from math import prod

import numpy as np
import torch
from flwr.app import Array, ArrayRecord, Context

EVIDENCE_KEYS = ("class_ids", "prototypes", "support", "dispersion", "uncertainty")
PROTOTYPE_KEYS = EVIDENCE_KEYS[:3]
MEMORY_KEYS = (*EVIDENCE_KEYS, "reliability", "age")


def pack_arrays(keys: Sequence[str], arrays: Sequence[np.ndarray]) -> ArrayRecord:
    return ArrayRecord({key: Array(array) for key, array in zip(keys, arrays, strict=True)})


def unpack_arrays(record: ArrayRecord, keys: Sequence[str]) -> list[np.ndarray]:
    return [record[key].numpy() for key in keys]


def record_nbytes(record: ArrayRecord) -> int:
    """Count logical tensor bytes using the definition in the reference code."""
    return sum(prod(array.shape) * np.dtype(array.dtype).itemsize for array in record.values())


def configure_threads(context: Context) -> None:
    threads = int(context.run_config.get("torch-threads", 0))
    if threads < 0:
        raise ValueError("torch-threads must be zero or a positive integer")
    if threads and torch.get_num_threads() != threads:
        torch.set_num_threads(threads)
