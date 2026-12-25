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


def radial_kinetic_energy(u: np.ndarray, domain_length: float,
                          v: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, float]:
    """Return full-support shell energy and exact spectral gradient energy.

    Grids cover a square periodic physical domain; rectangular sample counts
    are supported. Shell j includes mode radii in [j-1/2,j+1/2) in lattice
    units, so the sum of shell masses includes DC and corner modes.
    The gradient moment uses exact mode frequencies, not shell centers.
    """
    length = float(domain_length)
    if not np.isfinite(length) or length <= 0:
        raise ValueError("domain length must be finite and positive")
    u = np.asarray(u, dtype=np.float64)
    if u.ndim == 2:
        u = u[None, ...]
    if u.ndim != 3 or not all(u.shape) or not np.all(np.isfinite(u)):
        raise ValueError("expected finite nonempty 2D fields (optional batch)")
    _, ny, nx = u.shape
    energy = .5 * np.mean(np.abs(np.fft.fft2(u, norm="forward"))**2, axis=0)
    if v is not None:
        v = np.asarray(v, dtype=np.float64)
        if v.ndim == 2:
            v = v[None, ...]
        if v.shape != u.shape or not np.all(np.isfinite(v)):
            raise ValueError("velocity components must have matching finite shapes")
        energy += .5 * np.mean(np.abs(np.fft.fft2(v, norm="forward"))**2, axis=0)
    # Integer lattice modes are independent of sampling aspect ratio.
    kx = np.fft.fftfreq(nx) * nx
    ky = np.fft.fftfreq(ny) * ny
    radius = np.hypot(kx[None, :], ky[:, None])
    shell = np.floor(radius + .5).astype(np.intp)
    masses = np.bincount(shell.ravel(), weights=energy.ravel())
    centers = np.arange(len(masses), dtype=np.float64) / length
    gradient_energy = float(np.sum((2*np.pi*radius/length)**2 * energy))
    return centers, masses, gradient_energy
