"""MoisesDB의 장르별 곡 수와 아티스트 수를 세고, 목표 장르를 나눌 수 있는지 확인한다.

곡마다 있는 data.json만 읽으므로 80GB zip의 압축을 풀지 않아도 된다.

사용 예
    python scripts/count_moisesdb.py --src /data/moisesdb.zip
    python scripts/count_moisesdb.py --src /data/moisesdb --genre singer --split 18 7 20
결과: results/moisesdb_genres.csv
"""
from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

from bandlora.moisesdb import read_songs, split_by_artist
from bandlora.msst import ROOT


def main() -> None:
    parser = argparse.ArgumentParser(description="MoisesDB 장르·아티스트 집계")
    parser.add_argument("--src", type=Path, required=True, help="MoisesDB zip 또는 압축을 푼 폴더")
    parser.add_argument("--genre", default="singer", help="목표 장르 이름의 일부 (기본: singer)")
    parser.add_argument("--split", type=int, nargs=3, default=(18, 7, 20),
                        metavar=("학습", "검증", "시험"))
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "moisesdb_genres.csv")
    args = parser.parse_args()

    songs = read_songs(args.src)
    by_genre = defaultdict(list)
    for song in songs:
        by_genre[song.genre].append(song)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    print(f"전체 {len(songs)}곡, 아티스트 {len({s.artist for s in songs})}팀")
    with args.out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["genre", "songs", "songs_with_vocals", "artists", "largest_artist_songs"])
        for genre, group in sorted(by_genre.items(), key=lambda kv: -len(kv[1])):
            vocal = [s for s in group if s.has_vocals]
            artists = Counter(s.artist for s in vocal)
            largest = max(artists.values(), default=0)
            writer.writerow([genre, len(group), len(vocal), len(artists), largest])
            print(f"  {genre}: {len(group)}곡 (보컬 있는 곡 {len(vocal)}곡), "
                  f"{len(artists)}팀, 한 팀 최대 {largest}곡")
    print(f"저장: {args.out}")

    target = [s for s in songs if args.genre.lower() in s.genre and s.has_vocals]
    if not target:
        raise SystemExit(f"'{args.genre}'에 해당하는 곡이 없습니다. 위 장르 이름을 확인하세요.")
    counts = Counter(s.artist for s in target)
    print(f"\n목표 장르 '{args.genre}': 보컬 있는 곡 {len(target)}곡, {len(counts)}팀")
    for artist, n in counts.most_common():
        print(f"  {artist}: {n}곡")

    print(f"아티스트가 겹치지 않게 {'/'.join(map(str, args.split))}곡에 가장 가까운 분할")
    for name, artists in zip(("학습", "검증", "시험"), split_by_artist(counts, tuple(args.split))):
        sizes = [counts[a] for a in artists]
        print(f"  {name}: {sum(sizes)}곡, {len(artists)}팀, 한 팀 최대 {max(sizes, default=0)}곡")


if __name__ == "__main__":
    main()
