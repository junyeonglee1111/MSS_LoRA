"""곡마다 보컬 SDR을 계산해 CSV로 저장한다.

추론과 SDR 정의는 MSST의 valid.py와 같다. valid.py는 평균만 남기지만 여기서는 곡별 점수를
저장해 두 설정을 곡 단위로 비교할 수 있게 한다. LoRA는 기본 모델에 합쳐서 평가한다
(valid.py는 --lora_checkpoint_loralib로 준 파일을 오류 없이 무시한다).

데이터 폴더: <곡>/vocals.wav 와 <곡>/mixture.wav (mixture.wav가 없으면 vocals + other)

사용 예
    # 기본 모델의 MUSDB18-HQ 점수 재현
    python scripts/evaluate.py --data data/musdb18hq/test \
        --out outputs/eval/S0_musdb.csv --expected 11.08

    # 학습한 LoRA 평가
    python scripts/evaluate.py --data data/musdb18hq/test \
        --lora outputs/train/S2-r8-s0/model.ckpt --out outputs/eval/S2-r8-s0_musdb.csv
"""
from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from bandlora.metrics import sdr
from bandlora.msst import CHECKPOINT, CONFIG, MODEL_TYPE, load_model


def find_tracks(data: Path) -> list[Path]:
    tracks = sorted(p.parent for p in data.glob("*/vocals.wav")
                    if (p.parent / "mixture.wav").exists() or (p.parent / "other.wav").exists())
    if not tracks:
        raise SystemExit(f"평가할 곡이 없습니다: {data}")
    return tracks


def read_audio(path: Path, sample_rate: int) -> np.ndarray:
    audio, sr = sf.read(path, dtype="float32", always_2d=True)
    if sr != sample_rate:
        raise SystemExit(f"샘플레이트가 {sample_rate}이 아닙니다: {path} ({sr})")
    return audio.T   # [채널, 샘플]


def read_track(track: Path, sample_rate: int) -> tuple[np.ndarray, np.ndarray]:
    """(혼합, 보컬 정답)"""
    vocals = read_audio(track / "vocals.wav", sample_rate)
    if (track / "mixture.wav").exists():
        return read_audio(track / "mixture.wav", sample_rate), vocals
    other = read_audio(track / "other.wav", sample_rate)
    n = min(vocals.shape[-1], other.shape[-1])
    return vocals[:, :n] + other[:, :n], vocals[:, :n]


def main() -> None:
    parser = argparse.ArgumentParser(description="곡별 보컬 SDR")
    parser.add_argument("--data", type=Path, required=True, help="곡 폴더들이 있는 폴더")
    parser.add_argument("--out", type=Path, required=True, help="결과 CSV 경로")
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--lora", type=Path, default=None, help="MSST로 학습한 LoRA 체크포인트")
    parser.add_argument("--model-type", default=MODEL_TYPE)
    parser.add_argument("--batch-size", type=int, default=None,
                        help="한 번에 추론할 청크 수. 메모리가 모자라면 1로 낮춘다")
    parser.add_argument("--limit", type=int, default=None, help="앞에서부터 이 곡 수만 평가")
    parser.add_argument("--expected", type=float, default=None, help="비교할 공개 점수(dB)")
    args = parser.parse_args()

    tracks = find_tracks(args.data)[:args.limit]
    model, config = load_model(args.config, args.checkpoint, args.lora, args.model_type)
    from utils.model_utils import demix   # load_model이 MSST를 경로에 넣은 뒤에 불러온다

    if args.batch_size:
        config.inference.batch_size = args.batch_size
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    print(f"{len(tracks)}곡 평가 시작 ({device})")

    scores = []
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["track", "duration_s", "sdr_vocals", "elapsed_s"])
        for i, track in enumerate(tracks, 1):
            started = time.time()
            mixture, vocals = read_track(track, config.audio.sample_rate)
            estimate = demix(config, model, mixture, device, args.model_type)["vocals"]
            score, elapsed = sdr(vocals, estimate), time.time() - started
            scores.append(score)
            writer.writerow([track.name, f"{vocals.shape[-1] / config.audio.sample_rate:.1f}",
                             f"{score:.4f}", f"{elapsed:.1f}"])
            f.flush()   # 중간에 멈춰도 끝난 곡의 점수는 남긴다
            print(f"[{i}/{len(tracks)}] {track.name}: {score:.2f} dB ({elapsed:.1f}초)")

    print(f"\n보컬 SDR 평균 {np.mean(scores):.2f} dB, 중앙값 {np.median(scores):.2f} dB, "
          f"곡별 표준편차 {np.std(scores, ddof=1) if len(scores) > 1 else 0:.2f} dB ({len(scores)}곡)")
    if args.expected is not None:
        print(f"공개 점수 {args.expected:.2f} dB와의 차이 {np.mean(scores) - args.expected:+.2f} dB")
    print(f"저장: {args.out}")


if __name__ == "__main__":
    main()
