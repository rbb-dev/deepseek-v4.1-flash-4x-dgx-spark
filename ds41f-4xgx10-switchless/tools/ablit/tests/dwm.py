"""DWM projection math for residual-writing matrices."""

from __future__ import annotations

import numpy as np


class DWMError(RuntimeError):
    pass


def normalize_direction(direction: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    direction = np.asarray(direction, dtype=np.float32)
    if direction.ndim != 1 or not np.isfinite(direction).all():
        raise DWMError("direction must be one finite vector")
    norm = float(np.linalg.norm(direction.astype(np.float64)))
    if norm <= eps:
        raise DWMError("direction norm is zero or too small")
    return direction / np.float32(norm)


def project_residual_write(
    weight: np.ndarray,
    direction: np.ndarray,
    alpha: float,
    *,
    passes: int = 1,
    norm_restore: bool = True,
    norm_restore_mode: str = "global",
    row_chunk: int = 128,
) -> np.ndarray:
    """Apply DWM in FP32 while bounding the rank-one update temporary.

    The matrix is expected in executed orientation `[residual_out, input]`.
    It remains FP32 across all passes and is serialized or quantized only by a
    caller after the final pass.
    """
    source = np.asarray(weight)
    if source.ndim != 2 or not np.isfinite(source).all():
        raise DWMError("weight must be one finite rank-2 matrix")
    if isinstance(passes, bool) or not isinstance(passes, int) or passes < 0:
        raise DWMError("passes must be a nonnegative integer")
    if row_chunk < 1:
        raise DWMError("row_chunk must be positive")
    if not np.isfinite(alpha):
        raise DWMError("alpha must be finite")
    if norm_restore_mode not in {"global", "row"}:
        raise DWMError("norm_restore_mode must be 'global' or 'row'")

    def global_norm(value: np.ndarray) -> float:
        total = 0.0
        for chunk_start in range(0, value.shape[0], row_chunk):
            chunk = value[chunk_start:chunk_start + row_chunk].astype(np.float64)
            total += float(np.sum(chunk * chunk))
        return float(np.sqrt(total))

    def row_norms(value: np.ndarray) -> np.ndarray:
        result = np.empty(value.shape[0], dtype=np.float64)
        for chunk_start in range(0, value.shape[0], row_chunk):
            chunk_stop = min(chunk_start + row_chunk, value.shape[0])
            chunk = value[chunk_start:chunk_stop].astype(np.float64)
            result[chunk_start:chunk_stop] = np.sqrt(np.sum(chunk * chunk, axis=1))
        return result

    d = normalize_direction(direction)
    if d.shape[0] != source.shape[0]:
        raise DWMError(
            f"direction width {d.shape[0]} does not match residual output {source.shape[0]}"
        )
    edited = np.array(source, dtype=np.float32, copy=True, order="C")
    for _ in range(passes):
        if norm_restore and norm_restore_mode == "row":
            original_norm = row_norms(edited)
        elif norm_restore:
            original_norm = global_norm(edited)
        else:
            original_norm = None
        component = d @ edited
        for start in range(0, edited.shape[0], row_chunk):
            stop = min(start + row_chunk, edited.shape[0])
            edited[start:stop] -= np.float32(alpha) * d[start:stop, None] * component[None, :]
        if norm_restore and norm_restore_mode == "row":
            edited_norm = row_norms(edited)
            if np.any(edited_norm == 0.0):
                raise DWMError("row norm restoration encountered an all-zero edited row")
            edited *= (original_norm / edited_norm).astype(np.float32)[:, None]
        elif norm_restore:
            edited_norm = global_norm(edited)
            if edited_norm == 0.0:
                raise DWMError("norm restoration encountered an all-zero edited matrix")
            edited *= np.float32(original_norm / edited_norm)
    return edited


def direction_component(weight: np.ndarray, direction: np.ndarray) -> np.ndarray:
    weight = np.asarray(weight, dtype=np.float32)
    d = normalize_direction(direction)
    if weight.ndim != 2 or weight.shape[0] != d.shape[0]:
        raise DWMError("direction and residual output dimensions do not match")
    return d @ weight
