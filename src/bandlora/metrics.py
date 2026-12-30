"""평가 지표."""
from __future__ import annotations

import numpy as np


def sdr(reference: np.ndarray, estimate: np.ndarray, eps: float = 1e-8) -> float:
    """곡 전체로 계산한 SDR(dB). MSST의 --metrics sdr 과 같은 정의다.

    SDR = 10 * log10( sum(ref^2) / sum((ref - est)^2) ), 채널과 시간을 모두 합친다.
    """
    n = min(reference.shape[-1], estimate.shape[-1])
    reference, estimate = reference[..., :n], estimate[..., :n]
    signal = np.sum(np.square(reference)) + eps
    error = np.sum(np.square(reference - estimate)) + eps
    return float(10 * np.log10(signal / error))
