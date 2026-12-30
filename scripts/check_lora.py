"""MSST 기본 LoRA(loralib)가 사전학습 모델 위에서 제대로 동작하는지 확인한다.

학습하기 전에는 LoRA를 붙인 모델의 출력이 원래 모델과 같아야 한다. 고치지 않은 MSST는
층을 바꾸면서 사전학습 가중치를 옮기지 않아 여기서 실패한다 (scripts/patch_msst.py로 해결).

사용: python scripts/check_lora.py
하나라도 실패하면 종료 코드 1로 끝난다.
"""
from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

from bandlora.checkpoint import merge_lora
from bandlora.msst import CHECKPOINT, CONFIG, load_model
from bandlora.params import linear_layers, lora_size

TOLERANCE = 1e-5


def main() -> None:
    parser = argparse.ArgumentParser(description="MSST 기본 LoRA 동작 확인")
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    args = parser.parse_args()

    base, config = load_model(args.config, args.checkpoint)
    from utils.model_utils import get_lora   # load_model이 MSST를 경로에 넣은 뒤에 불러온다
    import loralib

    torch.manual_seed(0)
    audio = 0.1 * torch.randn(1, 2, config.audio.sample_rate)

    @torch.inference_mode()
    def difference(a, b) -> float:
        return (a(audio) - b(audio)).abs().max().item()

    model = get_lora(SimpleNamespace(train_lora_loralib=True, train_lora_peft=False),
                     config, copy.deepcopy(base)).eval()
    replaced = sum(isinstance(m, loralib.Linear) for m in model.modules())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    expected = lora_size(base, config.lora.r)
    before = difference(model, base)

    # 학습한 상태를 흉내 내어 LoRA 값을 바꾸고, 저장되는 가중치를 기본 모델에 합쳐 본다
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, loralib.Linear):
                module.lora_B.normal_(std=1e-3)
    merged = copy.deepcopy(base)
    merged.load_state_dict(merge_lora(base.state_dict(), loralib.lora_state_dict(model),
                                      config.lora.lora_alpha / config.lora.r))
    changed = difference(model, base)
    after = difference(model, merged)

    checks = [
        ("모든 선형층에 LoRA가 붙었다", replaced == len(linear_layers(base)),
         f"{replaced} / {len(linear_layers(base))}개"),
        ("LoRA만 학습한다", trainable == expected, f"{trainable:,} / 계산값 {expected:,}개"),
        ("학습 전 출력이 원래 모델과 같다", before < TOLERANCE, f"최대 차이 {before:.1e}"),
        ("학습한 LoRA를 합친 모델이 같은 출력을 낸다", after < TOLERANCE < changed,
         f"최대 차이 {after:.1e} (합치지 않으면 {changed:.1e})"),
    ]
    for name, passed, detail in checks:
        print(f"[{'통과' if passed else '실패'}] {name}: {detail}")
    if not all(passed for _, passed, _ in checks):
        sys.exit(1)


if __name__ == "__main__":
    main()
