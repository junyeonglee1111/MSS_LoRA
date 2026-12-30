"""고정한 MSST 커밋의 버그 두 개를 고친다.

1. mel_band_roformer.py의 단일 스템 학습 버그 (하계 프로젝트에서 발견)
   멀티 스템 학습(active_stem_ids) 기능이 들어오면서 num_stems=1 내부 손실 경로가
   깨져 있다:
     - recon_audio가 [b, s, t] 3차원으로 squeeze된 뒤 'b n s t' 4차원 패턴으로
       rearrange → EinopsError ("expected 4 dims. Received 3-dim tensor")
     - target[:, stem_ids]가 3차원 타깃에서 스템이 아니라 채널 0을 선택
       (조용히 브로드캐스트되어 잘못된 l1 손실)
   upstream(lucidrains) 원본과 같은 의미로 고친다. 기본 모델인 bs_roformer.py는
   스템 차원을 유지하므로 이 문제가 없다.

2. model_utils.py의 LoRA 가중치 유실 버그
   train.py는 체크포인트를 불러온 뒤 bind_lora_to_model로 nn.Linear를 lora.Linear로
   바꾸는데, 이때 사전학습 가중치를 새 층으로 옮기지 않는다. LoRA가 무작위 가중치
   위에서 학습되므로 균일 LoRA의 점수가 실제보다 낮게 나온다.
   고친 뒤에는 scripts/check_lora.py로 확인한다.

여러 번 실행해도 안전하며, setup_msst.sh에서도 호출된다.

사용: python scripts/patch_msst.py
"""
from __future__ import annotations

import os
import py_compile
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MSST_DIR = Path(os.environ.get(
    "MSST_DIR", ROOT / "third_party" / "Music-Source-Separation-Training"))


@dataclass(frozen=True)
class Patch:
    name: str
    path: str       # MSST 폴더 기준 경로
    marker: str     # 패치한 코드에만 있는 문구. 있으면 건너뛴다
    replacements: list[tuple[str, str]]


PATCHES = [
    Patch(
        name="단일 스템 학습",
        path="models/bs_roformer/mel_band_roformer.py",
        marker="single-target patch",
        replacements=[
            # 단일 스템이면 타깃 전체를 그대로 사용 (채널 오선택 방지)
            (
                "        target_sel = target[:, stem_ids]",
                "        if recon_audio.ndim == 3:  # num_stems == 1 (single-target patch)\n"
                "            target_sel = target if target.ndim == 3 else target[:, 0]\n"
                "        else:\n"
                "            target_sel = target[:, stem_ids]",
            ),
            # 3/4차원 모두 동작하는 upstream 패턴으로 복원
            (
                "rearrange(recon_audio, 'b n s t -> (b n s) t')",
                "rearrange(recon_audio, '... s t -> (... s) t')",
            ),
            (
                "rearrange(target_sel, 'b n s t -> (b n s) t')",
                "rearrange(target_sel, '... s t -> (... s) t')",
            ),
        ],
    ),
    Patch(
        name="LoRA 사전학습 가중치 유지",
        path="utils/model_utils.py",
        marker="pretrained-weight patch",
        replacements=[
            (
                "                replaced_layers += 1  # Increment the counter",
                "                # pretrained-weight patch: 원래 층의 가중치를 LoRA 층으로 옮긴다\n"
                "                getattr(parent_module, layer_name).load_state_dict(\n"
                "                    module.state_dict(), strict=False)\n"
                "                replaced_layers += 1  # Increment the counter",
            ),
        ],
    ),
]


def apply(patch: Patch, msst_dir: Path) -> str:
    """패치 하나를 적용하고 결과를 문장으로 돌려준다."""
    target = msst_dir / patch.path
    if not target.exists():
        raise SystemExit(f"파일이 없습니다: {target}\n"
                         "먼저 bash scripts/setup_msst.sh 로 MSST를 설치하세요.")

    src = original = target.read_text(encoding="utf-8")
    if patch.marker in src:
        return f"[{patch.name}] 이미 패치되어 있습니다"

    for old, new in patch.replacements:
        if src.count(old) != 1:
            raise SystemExit(
                f"[{patch.name}] 고칠 코드를 찾지 못했습니다: {old.strip()[:60]}...\n"
                "MSST 커밋이 setup_msst.sh에 고정한 것과 같은지 확인하세요.")
        src = src.replace(old, new)

    backup = target.with_suffix(".py.orig")
    if not backup.exists():
        backup.write_text(original, encoding="utf-8")
    target.write_text(src, encoding="utf-8")
    try:
        py_compile.compile(str(target), doraise=True)
    except py_compile.PyCompileError as exc:
        target.write_text(original, encoding="utf-8")
        raise SystemExit(f"[{patch.name}] 문법 오류가 나서 원래대로 되돌렸습니다:\n{exc}")
    return f"[{patch.name}] 패치 완료: {patch.path}"


def main() -> None:
    for patch in PATCHES:
        print(apply(patch, MSST_DIR))


if __name__ == "__main__":
    main()
