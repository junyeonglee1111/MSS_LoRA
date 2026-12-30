"""기본 모델의 파라미터가 어느 구성 요소와 어느 대역에 있는지 센다.

사용: python scripts/analyze_params.py   (체크포인트 없이도 실행된다)
결과: results/params_by_band.csv
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from bandlora.bands import split_bands
from bandlora.msst import CONFIG, ROOT, load_model
from bandlora.params import band_modules, by_component, count, linear_layers, lora_size


def main() -> None:
    parser = argparse.ArgumentParser(description="구성 요소·대역별 파라미터 수")
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "params_by_band.csv")
    args = parser.parse_args()

    model, config = load_model(args.config, checkpoint=None)
    total = count(model)
    print(f"전체 {total:,}개, 선형층 {len(linear_layers(model))}개")
    for name, n in by_component(model).items():
        print(f"  {name}: {n:,}개 ({n / total:.1%})")

    print("모든 선형층에 붙인 균일 LoRA")
    for rank in (4, 8, 16):
        n = lora_size(model, rank)
        print(f"  랭크 {rank}: {n:,}개 ({n / total:.1%})")

    bands = split_bands(config.model.freqs_per_bands, config.audio.sample_rate,
                        config.model.stft_n_fft)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["band", "low_hz", "high_hz", "bins",
                         "split_params", "mask_params", "mask_lora_params_per_rank"])
        for band in bands:
            split, masks = band_modules(model, band.index)
            writer.writerow([band.index, f"{band.low_hz:.1f}", f"{band.high_hz:.1f}", band.bins,
                             count(split), count(masks), lora_size(masks, 1)])
    print(f"대역별 표 저장: {args.out} ({len(bands)}개 대역)")


if __name__ == "__main__":
    main()
