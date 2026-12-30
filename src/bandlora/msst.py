"""MSST 체크아웃에서 모델과 설정을 불러오는 공통 함수.

MSST는 패키지로 배포되지 않아서 third_party/ 폴더를 sys.path에 넣고 쓴다.
다른 위치의 체크아웃을 쓰려면 환경변수 MSST_DIR에 경로를 넣는다.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import torch

from bandlora.checkpoint import merge_lora, unwrap

ROOT = Path(__file__).resolve().parents[2]
MODEL_TYPE = "bs_roformer"
CONFIG = ROOT / "configs" / "bs_roformer_vocals.yaml"
CHECKPOINT = ROOT / "checkpoints" / "bs_roformer_musdb18hq_vocals.ckpt"


def msst_dir() -> Path:
    default = ROOT / "third_party" / "Music-Source-Separation-Training"
    return Path(os.environ.get("MSST_DIR", default))


def add_msst_to_path() -> None:
    path = msst_dir()
    if not (path / "models").is_dir():
        raise SystemExit(f"MSST가 없습니다: {path}\n"
                         "먼저 bash scripts/setup_msst.sh 를 실행하세요.")
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))


def load_state(path: str | Path) -> dict[str, torch.Tensor]:
    """체크포인트 파일에서 가중치만 꺼낸다."""
    if not Path(path).exists():
        raise SystemExit(f"체크포인트가 없습니다: {path}\n"
                         "먼저 bash scripts/setup_msst.sh 를 실행하세요.")
    return unwrap(torch.load(path, map_location="cpu", weights_only=False))


def load_model(config_path: str | Path = CONFIG,
               checkpoint: str | Path | None = CHECKPOINT,
               lora_checkpoint: str | Path | None = None,
               model_type: str = MODEL_TYPE):
    """(모델, 설정)을 돌려준다. checkpoint가 None이면 가중치를 불러오지 않는다.

    lora_checkpoint를 주면 LoRA를 원래 가중치에 합쳐서 불러온다. 배율(alpha / r)은
    설정 파일의 lora 섹션을 따르므로 학습할 때 쓴 설정 파일을 그대로 넘겨야 한다.
    """
    add_msst_to_path()
    from utils.settings import get_model_from_config

    model, config = get_model_from_config(model_type, str(config_path))
    if checkpoint is not None:
        state = load_state(checkpoint)
        if lora_checkpoint is not None:
            scaling = config.lora.lora_alpha / config.lora.r
            state = merge_lora(state, load_state(lora_checkpoint), scaling)
        model.load_state_dict(state)
    return model.eval(), config
