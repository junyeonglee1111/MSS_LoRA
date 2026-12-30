"""BS-RoFormer의 주파수 대역 정의.

STFT 주파수 칸을 앞에서부터 freqs_per_bands 개수만큼 잘라 대역을 만든다.
Mel-Band RoFormer와 달리 대역이 서로 겹치지 않는다.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class Band:
    index: int
    start: int      # 첫 주파수 칸
    stop: int       # 마지막 주파수 칸 + 1
    low_hz: float
    high_hz: float

    @property
    def bins(self) -> int:
        return self.stop - self.start


def split_bands(freqs_per_bands: Sequence[int], sample_rate: int = 44100,
                n_fft: int = 2048) -> list[Band]:
    total = n_fft // 2 + 1
    if sum(freqs_per_bands) != total:
        raise ValueError(f"대역 폭의 합({sum(freqs_per_bands)})이 "
                         f"주파수 칸 수({total})와 다릅니다.")

    hz = sample_rate / n_fft
    bands, start = [], 0
    for index, width in enumerate(freqs_per_bands):
        stop = start + width
        # 마지막 칸(나이퀴스트 주파수)이 sample_rate / 2를 넘지 않게 자른다
        bands.append(Band(index, start, stop, start * hz, min(stop * hz, sample_rate / 2)))
        start = stop
    return bands
