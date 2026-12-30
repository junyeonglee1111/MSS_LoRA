"""4스템 BS-RoFormer 체크포인트에서 보컬만 떼어 저장한다.

보컬 출력에 쓰이는 가중치는 그대로 옮기므로 분리 결과가 달라지지 않는다.
저장한 뒤에는 무작위 오디오를 두 모델에 넣어 보컬 출력이 같은지 확인한다.
setup_msst.sh가 자동으로 실행한다.

사용: python scripts/extract_vocals.py --src checkpoints/model_bs_roformer_ep_17_sdr_9.6568.ckpt
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from bandlora.checkpoint import extract_stem
from bandlora.msst import CHECKPOINT, CONFIG, load_model, load_state

INSTRUMENTS = ["drums", "bass", "other", "vocals"]   # 원본 설정 파일의 스템 순서


def max_difference(src: Path, dst: Path) -> float:
    """같은 입력에서 4스템 모델과 보컬 모델의 보컬 출력이 가장 크게 다른 값."""
    vocals_model, config = load_model(CONFIG, dst)
    four_stem_model = type(vocals_model)(**{**config.model, "num_stems": len(INSTRUMENTS)})
    four_stem_model.load_state_dict(load_state(src))
    four_stem_model.eval()

    torch.manual_seed(0)
    audio = 0.1 * torch.randn(1, 2, config.audio.sample_rate)
    with torch.inference_mode():
        expected = four_stem_model(audio)[:, INSTRUMENTS.index("vocals")]
        actual = vocals_model(audio)[:, 0]
    return (expected - actual).abs().max().item()


def main() -> None:
    parser = argparse.ArgumentParser(description="4스템 체크포인트에서 보컬만 추출")
    parser.add_argument("--src", type=Path, required=True, help="4스템 체크포인트")
    parser.add_argument("--dst", type=Path, default=CHECKPOINT, help="저장할 경로")
    args = parser.parse_args()

    vocals = extract_stem(load_state(args.src), INSTRUMENTS.index("vocals"))
    args.dst.parent.mkdir(parents=True, exist_ok=True)
    part = args.dst.with_name(args.dst.name + ".part")   # 확인이 끝난 뒤에 제 이름으로 바꾼다
    torch.save(vocals, part)

    difference = max_difference(args.src, part)
    if difference > 1e-5:
        part.unlink()
        raise SystemExit(f"보컬 출력이 원본과 다릅니다 (최대 차이 {difference:.2e}). 저장을 취소했습니다.")
    part.replace(args.dst)
    print(f"저장: {args.dst} ({args.dst.stat().st_size / 1e6:.0f}MB), "
          f"원본과 보컬 출력의 최대 차이 {difference:.1e}")


if __name__ == "__main__":
    main()
