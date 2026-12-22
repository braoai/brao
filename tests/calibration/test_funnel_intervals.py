import math
from fractions import Fraction

import pytest

from brao.calibration.funnel_intervals import binary_interval_pct


def test_bernoulli_mixture_boundaries_and_rank_zeros():
    assert binary_interval_pct(0, 0) is None
    assert binary_interval_pct(1, 1) == pytest.approx((5, 100))
    assert binary_interval_pct(0, 1) == pytest.approx((0, 95))
    assert binary_interval_pct(1, 1, 0.05) == pytest.approx((2.5, 100))
    lo, hi = binary_interval_pct(7, 10, 0.05)
    # The mixture likelihood for this ordered sequence can also be computed exactly.
    mix = Fraction(math.comb(14, 7) * math.comb(6, 3), 4**10 * math.comb(10, 7))
    for endpoint in (lo, hi):
        p = endpoint / 100
        assert float(mix) / (p**7 * (1 - p) ** 3) == pytest.approx(20)
    assert 0 < lo < 70 < hi < 100
    with pytest.raises(ValueError, match="hits"):
        binary_interval_pct(3, 2)
