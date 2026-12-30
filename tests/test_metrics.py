"""SDR 테스트."""
import numpy as np
import pytest

from bandlora.metrics import sdr


def test_known_value():
    reference = np.random.default_rng(0).standard_normal((2, 1000))
    assert sdr(reference, 0.9 * reference) == pytest.approx(20.0, abs=1e-6)   # 오차 에너지 1%


def test_matches_msst(msst):
    from utils.metrics import sdr as msst_sdr
    rng = np.random.default_rng(1)
    reference, estimate = rng.standard_normal((2, 2, 5000))
    assert sdr(reference, estimate) == pytest.approx(msst_sdr(reference[None], estimate[None])[0])


def test_extra_samples_are_cut():
    reference = np.ones((2, 100))
    assert sdr(reference, np.concatenate([0.9 * reference, np.ones((2, 7))], axis=1)) == pytest.approx(20.0)
