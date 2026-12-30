"""체크포인트 가중치(state dict)를 다루는 함수."""
from __future__ import annotations

import torch

State = dict[str, torch.Tensor]


def unwrap(checkpoint: dict) -> State:
    """MSST가 저장 방식마다 다르게 감싸는 가중치를 꺼낸다."""
    for key in ("state", "state_dict", "model_state_dict"):
        if key in checkpoint:
            checkpoint = checkpoint[key]
    return checkpoint


def extract_stem(state: State, stem: int) -> State:
    """멀티 스템 가중치에서 스템 하나만 남긴다.

    트랜스포머와 대역 분할 층은 모든 스템이 함께 쓰고 마스크 추정기만 스템마다
    따로 있다. 그래서 고른 스템의 마스크 추정기만 0번으로 옮기면 된다.
    """
    prefix = "mask_estimators."
    picked = f"{prefix}{stem}."
    if not any(key.startswith(picked) for key in state):
        raise ValueError(f"{stem}번 스템의 마스크 추정기가 없습니다.")

    out = {}
    for key, value in state.items():
        if key.startswith(picked):
            out[f"{prefix}0.{key[len(picked):]}"] = value
        elif not key.startswith(prefix):
            out[key] = value
    return out


def merge_lora(state: State, lora_state: State, scaling: float) -> State:
    """LoRA를 원래 가중치에 합친다: W + (B @ A) * scaling.

    MSST의 valid.py와 inference.py는 --lora_checkpoint_loralib로 준 파일을 오류 없이
    무시하고 기본 모델을 평가한다. 그래서 여기서 직접 합친 다음 평가한다.
    """
    merged = dict(state)
    used = 0
    for key, a in lora_state.items():
        if not key.endswith(".lora_A"):
            continue
        layer = key[: -len(".lora_A")]
        b = lora_state[f"{layer}.lora_B"]
        weight = f"{layer}.weight"
        if weight not in state:
            raise ValueError(f"LoRA를 합칠 층이 기본 모델에 없습니다: {weight}")
        merged[weight] = state[weight] + (b @ a).to(state[weight].dtype) * scaling
        used += 1
    if used == 0:
        raise ValueError("파일에 LoRA 가중치가 없습니다.")
    return merged
