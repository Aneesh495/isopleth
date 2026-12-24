"""Measure loss at the storage boundary, before narrower representation."""
import numpy as np

def storage_dtype(precision: str) -> np.dtype:
    if precision not in ("float32", "float64"):
        raise ValueError("storage_precision must be float32 or float64")
    return np.dtype(precision)

def encode_trajectory(values: np.ndarray, precision: str):
    """Return encoded values and loss against supplied pre-storage trajectory.

    The first dimension is time. This cannot recover precision already lost
    by the solver or source adapter.
    """
    reference = np.asarray(values, dtype=np.float64)
    if reference.ndim < 1 or reference.size == 0 or not np.isfinite(reference).all():
        raise ValueError("trajectory must contain finite values")
    with np.errstate(over="ignore", invalid="ignore"):
        encoded = reference.astype(storage_dtype(precision))
    if not np.isfinite(encoded).all():
        raise ValueError("trajectory overflows requested storage precision")
    reconstructed = encoded.astype(np.float64)
    original_diff = np.diff(reference, axis=0)
    stored_diff = np.diff(reconstructed, axis=0)
    if not np.isfinite(original_diff).all() or not np.isfinite(stored_diff).all():
        raise ValueError("nonfinite temporal displacement")
    changed = original_diff != 0
    report = {
        "max_abs_quantization_error": float(np.max(np.abs(reconstructed-reference))),
        "nonzero_temporal_deltas": int(np.count_nonzero(changed)),
        "lost_nonzero_temporal_deltas": int(np.count_nonzero(changed & (stored_diff == 0))),
    }
    return encoded, report
