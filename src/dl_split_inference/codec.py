from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import torch

MAX_MESSAGE_SIZE = 64 << 20  # akhoia mohannad
_FLOAT32_BYTES = 4


def tensor_byte_len(shape: Sequence[int]) -> int:
    if not shape:
        raise ValueError("shape is empty")
    elements = 1
    for dim in shape:
        if dim <= 0:
            raise ValueError(f"invalid dimension in shape: {dim}")
        elements *= int(dim)
    return elements * _FLOAT32_BYTES


def decode_tensor(
    payload: bytes,
    shape: Sequence[int],
    dtype: int,
    *,
    expected_dtype: int,
) -> torch.Tensor:
    if dtype != expected_dtype:
        raise ValueError(f"unsupported dtype: {dtype}")
    expected = tensor_byte_len(shape)
    if len(payload) != expected:
        raise ValueError(
            f"payload length {len(payload)} does not match expected {expected}"
        )
    arr = np.frombuffer(payload, dtype="<f4").reshape(tuple(shape))
    # Copy isolates tensor lifetime from gRPC buffer and satisfies writable requirement.
    return torch.from_numpy(arr.copy())


def encode_tensor(tensor: torch.Tensor) -> tuple[list[int], bytes]:
    arr = tensor.detach().cpu().contiguous().numpy().astype("<f4", copy=False)
    return list(tensor.shape), arr.tobytes()


def confidence_to_uint32(prob: float) -> int:
    if not math.isfinite(prob):
        raise ValueError(f"non-finite confidence: {prob}")
    return max(1, min(100, round(prob * 100.0)))
