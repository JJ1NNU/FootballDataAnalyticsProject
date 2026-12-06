"""Plan 4-5 per-frame metrics: ties, censoring, contiguity of d_hi / d_lo."""

import numpy as np
import pytest

from gk_sweeper.run_counterfactual import curve_metrics

D = np.arange(1, 22, 2, dtype=float)  # 1..21


def test_u_shape_interior():
    O = 0.01 + 1e-4 * (D - 9) ** 2
    m = curve_metrics(D, O)
    assert m["d_star"] == 9 and m["shape"] == "interior"
    # allowance = max(0.1 * 0.01, 1e-4) = 1e-3 -> (d-9)^2 <= 10 -> d in {7, 9, 11}...
    assert m["d_hi"] == 11 and m["d_lo"] == 7
    assert not m["censored_right"] and not m["censored_left"]
    assert m["delta_O"] == pytest.approx(1e-4 * 144)
    assert m["R"] == pytest.approx(1e-4 * 144 / 0.01)


def test_tie_picks_smallest_depth():
    # D-039: relative tie, O(d) - min O < 1e-5 * min O (here 1e-5 * 0.02 = 2e-7).
    O = np.full(D.size, 0.02)
    O[4] = 0.02 - 1.5e-7  # within the relative tolerance -> ties
    m = curve_metrics(D, O)
    assert m["d_star"] == 1
    O[4] = 0.02 - 3e-7  # beyond it -> unique minimum
    assert curve_metrics(D, O)["d_star"] == 9


def test_tie_is_relative_on_small_curves():
    # A curve of size ~1e-6: an absolute 1e-6 tolerance (old D-021) would tie every
    # depth and pick d = 1; the relative rule picks the actual minimum.
    O = 1e-6 + 1e-8 * np.abs(D - 13)
    m = curve_metrics(D, O)
    assert m["d_star"] == 13 and m["O_star"] == m["O_min"] == pytest.approx(1e-6)
    O2 = O.copy()
    O2[0] = 1e-6 * (1 + 0.5e-5)  # relative gap 5e-6 < 1e-5 -> ties with d = 13
    assert curve_metrics(D, O2)["d_star"] == 1
    O2[0] = 1e-6 * (1 + 2e-5)  # relative gap 2e-5 -> no tie
    assert curve_metrics(D, O2)["d_star"] == 13


def test_tie_zero_minimum():
    O = np.full(D.size, 0.01)
    O[6] = 0.0
    assert curve_metrics(D, O)["d_star"] == 13


def test_censoring_flags():
    flat = np.full(D.size, 0.01)
    m = curve_metrics(D, flat)
    assert m["d_star"] == 1 and m["d_hi"] == 21 and m["d_lo"] == 1
    assert m["censored_right"] and m["censored_left"] and m["shape"] == "min_at_lowest"
    inc = 0.01 + 0.01 * (D - 1)
    m = curve_metrics(D, inc)
    assert m["d_hi"] == 1 and not m["censored_right"] and m["censored_left"]
    dec = inc[::-1]
    m = curve_metrics(D, dec)
    assert m["d_star"] == 21 and m["shape"] == "min_at_highest" and m["censored_right"]


def test_d_hi_requires_contiguity():
    O = np.full(D.size, 0.010)
    O[3] = 0.013  # d = 7 breaks the allowance (0.001)
    m = curve_metrics(D, O)
    assert m["d_star"] == 1 and m["d_hi"] == 5  # later depths back within tolerance do not count


def test_epsilon_floor():
    O = np.full(D.size, 1e-6)
    O[2] = 1e-6 + 9e-5  # below eps = 1e-4 even though > 10 %
    O[5] = 1e-6 + 2e-4
    m = curve_metrics(D, O)
    assert m["d_hi"] == 9
    assert m["R"] == pytest.approx(2e-4 / 1e-4)  # denominator floor 1e-4


def test_rq3_terms():
    O = 0.01 + 1e-4 * (D - 9) ** 2
    m = curve_metrics(D, O, d_obs=4.2, O_obs=0.0105)
    assert m["delta_d"] == pytest.approx(4.2 - 9)
    assert m["E"] == pytest.approx(0.0005)
    assert curve_metrics(D, O, O_obs=0.005)["E"] == 0.0  # clipped at 0


def test_invalid_inputs():
    with pytest.raises(ValueError):
        curve_metrics([], [])
    with pytest.raises(ValueError):
        curve_metrics([3, 1], [0.1, 0.2])
