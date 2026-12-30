"""평가 입력 테스트."""
import numpy as np
import pytest
import soundfile as sf

from evaluate import find_tracks, read_track


def write(path, value, sample_rate=44100, samples=100):
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, np.full((samples, 2), value, dtype="float32"), sample_rate, subtype="FLOAT")


def test_mixture_file_is_used_when_present(tmp_path):
    write(tmp_path / "song" / "vocals.wav", 0.1)
    write(tmp_path / "song" / "mixture.wav", 0.5)
    mixture, vocals = read_track(find_tracks(tmp_path)[0], 44100)
    assert mixture.shape == vocals.shape == (2, 100)
    assert mixture[0, 0] == pytest.approx(0.5) and vocals[0, 0] == pytest.approx(0.1)


def test_mixture_is_rebuilt_from_vocals_and_other(tmp_path):
    write(tmp_path / "song" / "vocals.wav", 0.1)
    write(tmp_path / "song" / "other.wav", 0.2, samples=90)
    mixture, vocals = read_track(find_tracks(tmp_path)[0], 44100)
    assert mixture.shape == vocals.shape == (2, 90)
    assert mixture[0, 0] == pytest.approx(0.3)


def test_incomplete_folders_are_skipped(tmp_path):
    write(tmp_path / "no_backing" / "vocals.wav", 0.1)
    with pytest.raises(SystemExit):
        find_tracks(tmp_path)


def test_other_sample_rates_are_rejected(tmp_path):
    write(tmp_path / "song" / "vocals.wav", 0.1, sample_rate=48000)
    write(tmp_path / "song" / "other.wav", 0.1, sample_rate=48000)
    with pytest.raises(SystemExit):
        read_track(tmp_path / "song", 44100)
