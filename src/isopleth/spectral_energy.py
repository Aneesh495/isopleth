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


def spectral_error_components(reference: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    """Split aligned real 1D/2D field MSE into Fourier amplitude and phase terms.

    Full complex FFT with forward normalization includes DC and every signed
    frequency. For coefficients A and B, |A-B|² equals
    (|A|-|B|)² + |A||B| |A/|A| - B/|B||²; when either is zero the
    second term is zero. No spatial registration is performed, and this
    diagnostic does not assume the prediction should be shifted to match.
    """
    a, b = np.asarray(reference), np.asarray(prediction)
    if (a.shape != b.shape or a.ndim not in (1, 2) or not all(a.shape)
            or a.dtype.kind not in "fiu" or b.dtype.kind not in "fiu"
            or not np.isfinite(a).all() or not np.isfinite(b).all()):
        raise ValueError("expected equal nonempty finite real 1D or 2D fields")
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        a_hat, b_hat = np.fft.fftn(a, norm="forward"), np.fft.fftn(b, norm="forward")
        aa, bb = np.abs(a_hat), np.abs(b_hat)
        direction_a = np.divide(a_hat, aa, out=np.zeros_like(a_hat), where=aa > 0)
        direction_b = np.divide(b_hat, bb, out=np.zeros_like(b_hat), where=bb > 0)
        amplitude = float(np.sum((aa - bb)**2))
        phase = float(np.sum((np.sqrt(aa) * np.sqrt(bb) * np.abs(direction_a - direction_b))**2))
        mse = float(np.sum(np.abs(a_hat - b_hat)**2))
    if not np.isfinite([amplitude, phase, mse]).all():
        raise ValueError("field error is not representable as finite float64")
    return {"amplitude_mse": amplitude, "phase_mse": phase, "mse": mse}


def finite_domain_error(reference: np.ndarray, prediction: np.ndarray, *,
                        shift: tuple[int, ...]) -> dict[str, float | int | None]:
    """Audit a specified nonperiodic offset using pair and boundary energies.

    Apply `shift` to the prediction's coordinates, never wrap. The overlap
    MSE excludes unsupported points; zero-extended MSE instead uses the
    union of the two supports, explicitly assuming zero outside each
    field. Report both unpaired energies separately so users need not
    adopt that boundary assumption. No optimization of shift is implied.
    """
    a,b=np.asarray(reference),np.asarray(prediction)
    if (a.shape!=b.shape or a.ndim not in (1,2) or not all(a.shape)
            or a.dtype.kind not in "fiu" or b.dtype.kind not in "fiu"
            or not np.isfinite(a).all() or not np.isfinite(b).all()):
        raise ValueError("expected equal nonempty finite real 1D or 2D fields")
    if (not isinstance(shift,(tuple,list)) or len(shift)!=a.ndim
            or any(isinstance(s,(bool,np.bool_)) or not isinstance(s,(int,np.integer)) for s in shift)):
        raise ValueError("shift requires one integer per axis")
    shift=tuple(map(int,shift))
    a,b=a.astype(np.float64),b.astype(np.float64)
    overlap=int(np.prod([max(0,n-abs(s)) for n,s in zip(a.shape,shift)]))
    amask,bmask=np.ones(a.shape,dtype=bool),np.ones(b.shape,dtype=bool)
    with np.errstate(over="ignore",invalid="ignore"):
        if overlap:
            sa=tuple(slice(max(s,0),min(n,n+s)) for n,s in zip(a.shape,shift))
            sb=tuple(slice(max(-s,0),min(n,n-s)) for n,s in zip(a.shape,shift))
            pair=float(np.square(a[sa]-b[sb]).sum())
            amask[sa]=False;bmask[sb]=False
        else:
            pair=0.
        outside_a=float(np.square(a[amask]).sum())
        outside_b=float(np.square(b[bmask]).sum())
        total=pair+outside_a+outside_b
    if not np.isfinite(total):
        raise ValueError("field error is not representable as finite float64")
    union=2*a.size-overlap
    return {"overlap_count":overlap,"union_count":union,
            "overlap_fraction":overlap/a.size,
            "paired_mse":pair/overlap if overlap else None,
            "paired_squared_error":pair,
            "reference_only_squared_error":outside_a,
            "prediction_only_squared_error":outside_b,
            "zero_extended_mse":total/union}


def spatial_fluctuation_error(reference, prediction, *, spatial_ndim):
    """Separate spatially uniform bias from fluctuation error per field.

    Spatial axes are the final one or two axes; leading axes are independent
    fields/times. Relative fluctuation error uses centered reference energy,
    not total energy dominated by background. Zero reference fluctuation
    energy yields null. This is a descriptive error decomposition, not a
    conserved quantity or verification of a physical evolution law.
    """
    a, b = np.asarray(reference), np.asarray(prediction)
    if (a.shape != b.shape or a.size == 0 or isinstance(spatial_ndim, bool)
            or not isinstance(spatial_ndim, (int, np.integer))
            or spatial_ndim not in (1, 2) or a.ndim < spatial_ndim
            or a.dtype.kind not in "fiu" or b.dtype.kind not in "fiu"
            or not np.isfinite(a).all() or not np.isfinite(b).all()):
        raise ValueError("expected aligned finite real fields and one or two spatial axes")
    a, b = a.astype(np.float64), b.astype(np.float64)
    scale = max(float(np.max(np.abs(a))), float(np.max(np.abs(b)))) or 1.0
    if not np.isfinite(scale):
        raise ValueError("field magnitude is not representable")
    a, b = a / scale, b / scale
    axes = tuple(range(a.ndim-spatial_ndim, a.ndim))
    difference = b - a
    bias = difference.mean(axis=axes, keepdims=True)
    fluctuation = difference - bias
    centered = a - a.mean(axis=axes, keepdims=True)
    # Constant slices can have roundoff in their computed mean.
    constant = np.max(a, axis=axes, keepdims=True) == np.min(a, axis=axes, keepdims=True)
    centered = np.where(constant, 0.0, centered)
    total = float(np.mean(difference**2))
    fluct = float(np.mean(fluctuation**2))
    target_total = float(np.mean(a**2))
    target_fluct = float(np.mean(centered**2))
    def physical_mse(x):
        result = float(x) * scale * scale
        if not np.isfinite(result):
            raise ValueError("physical mean square is not representable")
        return result
    def relative(numerator, denominator):
        if not denominator:
            return None
        value = float(np.sqrt(numerator) / np.sqrt(denominator))
        if not np.isfinite(value):
            raise ValueError("relative error is not representable")
        return value
    return {"mse": physical_mse(total), "mean_bias_mse": physical_mse(np.mean(bias**2)),
            "fluctuation_mse": physical_mse(fluct),
            "relative_l2": relative(total, target_total),
            "fluctuation_relative_l2": relative(fluct, target_fluct)}
