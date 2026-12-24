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
