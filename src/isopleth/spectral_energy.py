"""One-sided real FFT power, preserving spatial mean-square by Parseval."""
import numpy as np

def real_fft_power(values: np.ndarray) -> np.ndarray:
    """Return mean-square contribution per frequency along the last axis.

    DC and the Nyquist frequency (only for even lengths) are unique;
    other positive frequencies stand for both conjugate modes.
    """
    values = np.asarray(values)
    n = values.shape[-1]
    if n == 0:
        raise ValueError("cannot transform an empty axis")
    power = np.abs(np.fft.rfft(values, axis=-1, norm="forward")) ** 2
    power[..., 1:] *= 2
    if n % 2 == 0:
        power[..., -1] *= 0.5
    return power
