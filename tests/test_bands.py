"""대역 정의 테스트."""
import pytest

from bandlora.bands import split_bands
from bandlora.msst import CONFIG


def config_widths():
    yaml = pytest.importorskip("yaml")
    return yaml.load(CONFIG.read_text(encoding="utf-8"), Loader=yaml.FullLoader)["model"]["freqs_per_bands"]


def test_bands_cover_all_bins_without_overlap():
    bands = split_bands(config_widths())
    assert len(bands) == 62
    assert bands[0].start == 0 and bands[-1].stop == 1025
    assert all(a.stop == b.start for a, b in zip(bands, bands[1:]))


def test_band_edges_in_hz():
    bands = split_bands(config_widths())
    assert bands[0].low_hz == 0
    assert bands[0].high_hz == pytest.approx(2 * 44100 / 2048)
    assert bands[-1].high_hz == 22050


def test_wrong_total_is_rejected():
    with pytest.raises(ValueError):
        split_bands([2, 2, 2])
