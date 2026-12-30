"""MoisesDB 메타데이터 읽기와 아티스트가 겹치지 않는 분할 계산."""
from __future__ import annotations

import json
import zipfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Song:
    id: str
    title: str
    artist: str
    genre: str
    has_vocals: bool


def _parse(track_id: str, meta: dict) -> Song:
    stems = {stem.get("stemName") for stem in meta.get("stems", [])}
    return Song(track_id, meta.get("song") or "", meta.get("artist") or "(아티스트 없음)",
                (meta.get("genre") or "(장르 없음)").lower(), "vocals" in stems)


def read_songs(source: Path) -> list[Song]:
    """압축을 푼 폴더나 zip에서 곡마다 있는 data.json만 읽는다."""
    if source.is_dir():
        songs = [_parse(p.parent.name, json.loads(p.read_text(encoding="utf-8")))
                 for p in source.rglob("data.json")]
    elif source.is_file():
        with zipfile.ZipFile(source) as zf:
            songs = [_parse(name.split("/")[-2], json.loads(zf.read(name)))
                     for name in zf.namelist() if name.endswith("/data.json")]
    else:
        raise SystemExit(f"파일이나 폴더가 없습니다: {source}")
    if not songs:
        raise SystemExit(f"data.json을 찾지 못했습니다: {source}")
    return sorted(songs, key=lambda s: s.id)


def split_by_artist(counts: Counter[str], targets: tuple[int, int, int]
                    ) -> tuple[list[str], list[str], list[str]]:
    """아티스트를 통째로 학습/검증/시험에 나눠 곡 수를 targets에 가장 가깝게 맞춘다.

    곡 수가 똑같이 가까운 방법이 여럿이면 시험에 아티스트가 많은 쪽을 고른다.
    시험 곡이 한두 팀에 몰리면 결과가 그 팀의 특징에 좌우되기 때문이다.
    """
    # (학습 곡 수, 검증 곡 수) -> (시험 아티스트 수, 아티스트별 배정)
    states: dict[tuple[int, int], tuple[int, tuple[int, ...]]] = {(0, 0): (0, ())}
    artists = sorted(counts, key=lambda a: (-counts[a], a))
    for artist in artists:
        n, following = counts[artist], {}
        for (train, valid), (test_artists, assigned) in states.items():
            for part, key in enumerate([(train + n, valid), (train, valid + n), (train, valid)]):
                candidate = (test_artists + (part == 2), (*assigned, part))
                if key not in following or candidate[0] > following[key][0]:
                    following[key] = candidate
        states = following

    total = counts.total()

    def rank(item):
        (train, valid), (test_artists, _) = item
        sizes = (train, valid, total - train - valid)
        return sum(abs(a - b) for a, b in zip(sizes, targets)), -test_artists

    _, (_, assigned) = min(states.items(), key=rank)
    return tuple([a for a, part in zip(artists, assigned) if part == p] for p in range(3))
