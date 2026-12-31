"""Non-parametric statistical hypothesis testing and multi-model ranking.

Provides rigorous statistical testing for model benchmark comparisons:
1. Wilcoxon signed-rank paired test for paired model comparisons.
2. Two-sample Kolmogorov-Smirnov test for error distribution equality.
3. Friedman test for multi-model benchmark ranking across evaluation seeds.
4. Holm-Bonferroni correction controlling Family-Wise Error Rate (FWER).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import scipy.stats as stats


@dataclass
class MultiModelRankReport:
    """Outcomes of Friedman and post-hoc rank hypothesis testing."""

    model_names: List[str]
    average_ranks: Dict[str, float]
    friedman_statistic: float
    friedman_p_value: float
    is_globally_significant: bool
    pairwise_p_values: Dict[Tuple[str, str], float]
    pairwise_significant: Dict[Tuple[str, str], bool]


def _ranked_friedman(arr: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Reuse average-tie ranks for the Friedman statistic.

    The tie-corrected Friedman statistic equals (k-1) times the squared
    centered column sums divided by the squared centered row ranks.
    This cancels the common tie-correction factor algebraically, avoiding
    a second sorting/ranking pass and subtraction of near-equal totals.
    """
    n, k = arr.shape
    ranks = stats.rankdata(arr, axis=1)
    if k < 3 or n < 2:
        return ranks, 0.0, 1.0
    centered = ranks - (k + 1) / 2.0
    denominator = float(np.sum(centered * centered))
    if denominator == 0.0:
        # All models tie in each row, so Friedman is undefined. The
        # uncentered formula can spuriously divide a rounded residual by 0.
        return ranks, math.nan, math.nan
    column_sums = np.sum(centered, axis=0)
    statistic = float((k - 1) * np.sum(column_sums * column_sums) / denominator)
    return ranks, statistic, float(stats.chi2.sf(statistic, k - 1))


def _signed_rank_differences(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Keep Wilcoxon's signs, zeros and absolute tie ordering under overflow."""
    with np.errstate(over="ignore", invalid="ignore"):
        difference = left - right
    if np.all(np.isfinite(difference)):
        return difference

    # Float64 subtraction may collapse distinct finite differences to inf.
    # Exact binary-rational differences recover their relative magnitudes.
    # Signed ordinals preserve every fact the rank test uses without
    # converting unrepresentable physical differences back to float.
    exact = [Fraction.from_float(float(a)) - Fraction.from_float(float(b))
             for a, b in zip(left, right)]
    magnitude = {value: index + 1 for index, value in enumerate(
        sorted({abs(value) for value in exact if value}))}
    return np.asarray([
        0 if not value else magnitude[abs(value)] * (1 if value > 0 else -1)
        for value in exact
    ], dtype=np.float64)


class MultiModelStatisticalRanker:
    """Computes Friedman test and pairwise post-hoc tests across model test seeds."""

    @staticmethod
    def rank_models(
        error_matrix: np.ndarray,
        model_names: Sequence[str],
        alpha: float = 0.05,
    ) -> MultiModelRankReport:
        """Perform non-parametric Friedman test on error matrix of shape (N_seeds, K_models).

        Args:
            error_matrix: 2D array where rows are datasets/seeds and columns are models.
            model_names: List of model identifiers matching columns.
            alpha: Family-wise significance level.

        Returns:
            MultiModelRankReport detailing rankings, Friedman p-value, and pairwise tests.
        """
        arr = np.asarray(error_matrix, dtype=np.float64)
        _, k_models = arr.shape
        if not np.all(np.isfinite(arr)):
            raise ValueError("model errors must all be finite")

        if len(model_names) != k_models:
            raise ValueError(f"model_names length {len(model_names)} must match columns {k_models}")

        # One shared rank matrix serves both reporting and the omnibus test.
        ranks, f_stat, f_p = _ranked_friedman(arr)

        avg_ranks = np.mean(ranks, axis=0)
        rank_dict = {name: float(avg_ranks[j]) for j, name in enumerate(model_names)}

        is_global_sig = f_p < alpha

        # Pairwise Wilcoxon tests with Holm-Bonferroni FWER correction
        pairwise_raw_p: List[Tuple[Tuple[str, str], float]] = []
        for i in range(k_models):
            for j in range(i + 1, k_models):
                diff = _signed_rank_differences(arr[:, i], arr[:, j])
                if np.all(diff == 0.0):
                    p_val = 1.0
                else:
                    w_res = stats.wilcoxon(diff, alternative="two-sided")
                    p_val = float(w_res.pvalue)
                pairwise_raw_p.append(((model_names[i], model_names[j]), p_val))

        # Holm-Bonferroni correction
        pairwise_raw_p.sort(key=lambda item: item[1])
        m_tests = len(pairwise_raw_p)

        pairwise_p_dict: Dict[Tuple[str, str], float] = {}
        pairwise_sig_dict: Dict[Tuple[str, str], bool] = {}

        # Sorted Holm adjusted p-values inherit the largest correction
        # encountered so far: later ranks cannot pass the first failed step.
        max_adjusted = 0.0
        for rank_idx, (pair, p_raw) in enumerate(pairwise_raw_p):
            max_adjusted = max(max_adjusted, p_raw * (m_tests - rank_idx))
            adjusted_p = min(1.0, max_adjusted)
            pairwise_p_dict[pair] = adjusted_p
            pairwise_sig_dict[pair] = adjusted_p <= alpha

        return MultiModelRankReport(
            model_names=list(model_names),
            average_ranks=rank_dict,
            friedman_statistic=f_stat,
            friedman_p_value=f_p,
            is_globally_significant=is_global_sig,
            pairwise_p_values=pairwise_p_dict,
            pairwise_significant=pairwise_sig_dict,
        )



def _paired_difference(a: Sequence[float], b: Sequence[float], minimum: int) -> np.ndarray:
    left = np.asarray(a, dtype=np.float64)
    right = np.asarray(b, dtype=np.float64)
    if left.ndim != 1 or right.ndim != 1 or left.shape != right.shape or left.size < minimum:
        raise ValueError(f"paired samples must be matching one-dimensional vectors of at least {minimum} observations")
    if not np.all(np.isfinite(left)) or not np.all(np.isfinite(right)):
        raise ValueError("paired samples must be finite")
    with np.errstate(over="ignore", invalid="ignore"):
        difference = left - right
    if not np.all(np.isfinite(difference)):
        raise ValueError("paired differences must be finite")
    return difference


class PairwiseEquivalenceTester:
    """Conducts Two One-Sided Tests (TOST) for statistical model equivalence.

    Tests whether the performance discrepancy between two models is strictly
    contained within a prescribed numerical equivalence margin (-delta, +delta).
    """

    @staticmethod
    def test_equivalence(
        errors_a: Sequence[float],
        errors_b: Sequence[float],
        equivalence_margin: float = 0.02,
        alpha: float = 0.05,
    ) -> Tuple[bool, float, float]:
        """Perform TOST paired test for equivalence margin delta.

        Returns:
            Tuple of (is_equivalent, p_value_lower, p_value_upper).
        """
        if not math.isfinite(equivalence_margin) or equivalence_margin <= 0:
            raise ValueError("equivalence margin must be finite and positive")
        if not math.isfinite(alpha) or not 0 < alpha < 1:
            raise ValueError("alpha must be strictly between zero and one")
        diff = _paired_difference(errors_a, errors_b, 2)
        n = len(diff)

        # T statistics are dimensionless. Normalize both the differences and
        # margin before squaring, so changing units cannot add artificial
        # noise or overflow/underflow the variance.
        scale = max(float(np.max(np.abs(diff))), equivalence_margin)
        scaled = diff / scale
        margin = equivalence_margin / scale
        mean_diff = float(np.mean(scaled))
        se = float(np.std(scaled, ddof=1)) / math.sqrt(n)
        if np.all(diff == diff[0]):
            # A constant sample has zero standard error. Use the limiting
            # one-sided tail, with p=1/2 exactly on the null boundary.
            mean_diff = float(diff[0])
            margin = equivalence_margin
            se = 0.0

        if se == 0.0:
            p1 = 0.0 if mean_diff > -margin else (1.0 if mean_diff < -margin else 0.5)
            p2 = 0.0 if mean_diff < margin else (1.0 if mean_diff > margin else 0.5)
        else:
            # H01: mean <= -margin; H02: mean >= +margin.
            p1 = float(stats.t.sf((mean_diff + margin) / se, df=n - 1))
            p2 = float(stats.t.cdf((mean_diff - margin) / se, df=n - 1))

        # Both one-sided null hypotheses must be rejected at level alpha
        is_equiv = (p1 < alpha) and (p2 < alpha)
        return is_equiv, p1, p2



# Bound each temporary matrix by rows rather than by random draws: every
# replicate is still reduced in the same order and the RNG stream is unchanged.
_RESAMPLE_MAX_ELEMENTS = 262_144


def _resample_rows(replicates: int, width: int):
    if replicates < 0:
        raise ValueError("negative dimensions are not allowed")
    rows = max(1, _RESAMPLE_MAX_ELEMENTS // max(width, 1))
    for start in range(0, replicates, rows):
        yield start, min(replicates, start + rows)


class BootstrapMetricEstimator:
    """Non-parametric percentile bootstrap confidence interval estimator."""

    def __init__(self, num_resamples: int = 2000, seed: Optional[int] = None) -> None:
        self.num_resamples = num_resamples
        self.rng = np.random.default_rng(seed)

    def estimate_mean_ci(
        self,
        values: Sequence[float],
        confidence_level: float = 0.95,
    ) -> Tuple[float, float, float]:
        """Compute bootstrap confidence interval for the sample mean.

        Returns:
            Tuple of (sample_mean, ci_lower, ci_upper).
        """
        arr = np.asarray(values, dtype=np.float64)
        n = len(arr)
        if n == 0:
            return 0.0, 0.0, 0.0

        # A finite arithmetic mean lies within the sample range, but NumPy's
        # intermediate sum (and percentile interpolation) can overflow. Keep
        # ordinary draws bit-identical; scale only the extreme finite 1D case.
        scale = 1.0
        if arr.ndim == 1 and np.isfinite(arr).all():
            magnitude = float(np.max(np.abs(arr)))
            if magnitude > np.finfo(np.float64).max / max(n, 2):
                scale = magnitude
                arr = arr / scale
        sample_mean = float(np.mean(arr))
        if arr.ndim != 1:
            boot_indices = self.rng.integers(0, n, size=(self.num_resamples, n))
            boot_means = np.mean(arr[boot_indices], axis=1)
        else:
            boot_means = np.empty(self.num_resamples, dtype=np.float64)
            for start, end in _resample_rows(self.num_resamples, n):
                boot_indices = self.rng.integers(0, n, size=(end - start, n))
                boot_means[start:end] = np.mean(arr[boot_indices], axis=1)

        alpha = 1.0 - confidence_level
        # Both endpoints use the same resamples and private scratch array.
        # Select their ranks together, without copying an otherwise dead array.
        lower, upper = np.percentile(
            boot_means, [100.0 * (alpha / 2.0), 100.0 * (1.0 - alpha / 2.0)],
            overwrite_input=True,
        )
        ci_lower = float(lower)
        ci_upper = float(upper)

        return sample_mean * scale, ci_lower * scale, ci_upper * scale


class PermutationSignificanceTester:
    """Exact paired Monte Carlo permutation test for model comparisons."""

    def __init__(self, num_permutations: int = 5000, seed: Optional[int] = None) -> None:
        self.num_permutations = num_permutations
        self.rng = np.random.default_rng(seed)

    def test_paired_difference(
        self,
        errors_model_a: Sequence[float],
        errors_model_b: Sequence[float],
    ) -> Tuple[float, float]:
        """Test null hypothesis that errors_a and errors_b come from identical distributions.

        Returns:
            Tuple of (observed_mean_difference, two_sided_p_value).
        """
        diff = _paired_difference(errors_model_a, errors_model_b, 1)
        n = len(diff)
        obs_stat = abs(float(np.mean(diff)))

        # Randomly flip signs under the exchangeability null hypothesis
        if diff.ndim != 1 or n == 0 or self.num_permutations == 0:
            signs = self.rng.choice([-1.0, 1.0], size=(self.num_permutations, n))
            perm_stats = np.abs(np.mean(signs * diff[None, :], axis=1))
            p_val = float(np.mean(perm_stats >= obs_stat))
        else:
            extreme = 0
            for start, end in _resample_rows(self.num_permutations, n):
                signs = self.rng.choice([-1.0, 1.0], size=(end - start, n))
                perm_stats = np.abs(np.mean(signs * diff[None, :], axis=1))
                extreme += int(np.count_nonzero(perm_stats >= obs_stat))
            p_val = extreme / self.num_permutations
        return float(np.mean(diff)), p_val
