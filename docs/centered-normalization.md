# Precision of streamed field normalization

A variance computed as E[x²] - E[x]² has severe cancellation when a
physical field has a large common component relative to fluctuations. This
also occurs inside ordinary physical bounds: a binary-exact float32 depth
field alternating 50 ± 1/1024 has population variance 1/1048576, while
float32 raw moments can return zero.

Fit each field in float64 using a fixed reference origin, then merge chunk
means and centered second moments with the parallel-variance identity.
The count weighting retains the population-variance convention across
unequal batches, and the existing standard-deviation floor is applied
only to the final variance. This improves the fitted normalization without
reinterpreting the input dtype or recovering values already rounded away.

The independent exact-rational tests sweep integer observations translated
by 0, 10^8, 10^12 and 10^15 (representable float64 inputs). They check three
batch partition/order controls, plus an ordinary float32 depth field.
The real trajectory integration checks that transformed depth fluctuations
have unit second moment and the inverse transformation recovers the input.
Run the two test files with the documented project dependencies.

### Spatial phase versus amplitude diagnostics

`from isopleth.spectral_energy import spectral_error_components` compares
two aligned real periodic fields. The returned amplitude and phase
mean-square contributions sum to the full complex Fourier error, which
equals spatial mean-square error by Parseval. A translated field can
have unchanged energy at every frequency while exhibiting substantial
pointwise error. A uniform amplitude change at fixed phase has zero
phase contribution. These are diagnostic components, not a substitute
for the physical conservation or rollout metrics; no shift is fitted.

### Finite-domain boundary accounting

`finite_domain_error(reference, prediction, shift=(dy, dx))` evaluates a
specified shift without wraparound. It reports overlap count, paired
mean-square error, and the unpaired squared energy of both fields.
Their sum divided by the support union size is the error under explicit
zero extension outside each field. That boundary condition is a
diagnostic assumption, not a property of arbitrary PDEs. In a synthetic
12×12 shifted control, paired MSE was zero at 62.5% overlap despite
large boundary energy. An absent overlap yields null paired MSE rather
than a perfect fit. No offset is fitted.

### Per-field spatial fluctuation error

`spatial_fluctuation_error` treats the final one or two axes as spatial
coordinates. The uniform per-field bias mean square plus centered error
mean square equals total error mean square. Report fluctuation-relative L2
against centered reference energy, independently of raw relative L2.
A zero reference energy gives an undefined (null) normalized result.
This complements rather than replaces spectral or conservation metrics.
A 400-case synthetic inversion control with large positive backgrounds
showed raw relative L2 median 0.03284 versus centered 1.94448; 391 cases
had raw L2 below 0.1 yet centered above one. No trained-model claim follows.
