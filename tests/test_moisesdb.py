"""MoisesDB 메타데이터 집계 테스트."""
import json
import zipfile
from collections import Counter

import pytest

from bandlora.moisesdb import read_songs, split_by_artist

TRACKS = {
    "a1": {"song": "One", "artist": "A", "genre": "Singer/Songwriter",
           "stems": [{"stemName": "vocals", "tracks": []}, {"stemName": "bass", "tracks": []}]},
    "b1": {"song": "Two", "artist": "B", "genre": "rock", "stems": [{"stemName": "drums", "tracks": []}]},
}


def test_folder_and_zip_give_the_same_songs(tmp_path):
    folder = tmp_path / "moisesdb" / "provider"
    for track_id, meta in TRACKS.items():
        (folder / track_id).mkdir(parents=True)
        (folder / track_id / "data.json").write_text(json.dumps(meta), encoding="utf-8")
    archive = tmp_path / "moisesdb.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        for path in folder.rglob("data.json"):
            zf.write(path, path.relative_to(tmp_path))

    songs = read_songs(tmp_path / "moisesdb")
    assert songs == read_songs(archive)
    assert [(s.id, s.genre, s.has_vocals) for s in songs] == [
        ("a1", "singer/songwriter", True), ("b1", "rock", False)]


def test_empty_source_is_rejected(tmp_path):
    with pytest.raises(SystemExit):
        read_songs(tmp_path)


def test_split_never_shares_an_artist_and_hits_the_target():
    counts = Counter({"A": 12, "B": 9, "C": 6, "D": 5, "E": 4, "F": 4, "G": 3, "H": 2})
    parts = split_by_artist(counts, (18, 7, 20))
    assert sorted(a for part in parts for a in part) == sorted(counts)
    assert [sum(counts[a] for a in part) for part in parts] == [18, 7, 20]


def test_split_prefers_more_artists_in_the_test_set():
    counts = Counter({"A": 4, "B": 2, "C": 2, "D": 1, "E": 1})
    train, valid, test = split_by_artist(counts, (4, 2, 4))
    assert train == ["A"] and len(test) == 3   # B 또는 C(2곡) + D, E
