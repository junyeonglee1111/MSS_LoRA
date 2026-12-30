"""모델 구성 요소와 대역별 파라미터 수, LoRA 파라미터 수 계산."""
from __future__ import annotations

from torch import nn


def count(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


def linear_layers(module: nn.Module) -> list[nn.Linear]:
    return [m for m in module.modules() if isinstance(m, nn.Linear)]


def by_component(model: nn.Module) -> dict[str, int]:
    """BS-RoFormer 계열 모델의 구성 요소별 파라미터 수."""
    return {
        "트랜스포머": count(model.layers) + count(model.final_norm),
        "대역 분할": count(model.band_split),
        "마스크 추정기": count(model.mask_estimators),
    }


def band_modules(model: nn.Module, band: int) -> tuple[nn.Module, nn.ModuleList]:
    """(대역 분할 층, 마스크 추정기 층). 마스크 추정기는 스템마다 하나씩 있다."""
    split = model.band_split.to_features[band]
    masks = nn.ModuleList(stem.to_freqs[band] for stem in model.mask_estimators)
    return split, masks


def lora_size(module: nn.Module, rank: int) -> int:
    """module 안의 모든 선형층에 같은 랭크의 LoRA를 붙일 때 학습하는 파라미터 수."""
    return sum(rank * (m.in_features + m.out_features) for m in linear_layers(module))
