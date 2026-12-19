#!/usr/bin/env bash
# MSST 프레임워크 설치(커밋 고정) + Kim Mel-Band RoFormer 체크포인트 다운로드
# 사용: bash scripts/setup_msst.sh   (PyTorch를 먼저 설치한 뒤 실행)
# 하계 MSS_pipeline의 setup_msst.sh를 바탕으로, 재현성을 위해 MSST 커밋을 고정했다.
set -euo pipefail

cd "$(dirname "$0")/.."

MSST_DIR="third_party/Music-Source-Separation-Training"
MSST_REPO="https://github.com/ZFTurbo/Music-Source-Separation-Training.git"
# 하계 프로젝트에서 학습·추론과 patch_msst.py를 검증한 커밋 (2026-07-28).
# 바꾸면 patch_msst.py가 맞지 않을 수 있으니, 바꾼 이유를 docs/EXPERIMENT_DESIGN.md 변경 기록에 남길 것.
MSST_COMMIT="e247dfe4abc1f17c69dff719207fe045dc04413a"

CKPT="checkpoints/MelBandRoformer.ckpt"
CKPT_URL="https://huggingface.co/KimberleyJSN/melbandroformer/resolve/main/MelBandRoformer.ckpt"
CKPT_MIN_BYTES=900000000   # 정상 크기는 913,106,900 바이트

# 사전 점검 1: MSST 의존성 중 pesq/diffq는 C 확장이라 gcc가 필요하다.
if ! command -v gcc >/dev/null 2>&1; then
  echo "오류: gcc가 없습니다. 일부 패키지(pesq, diffq) 빌드가 실패합니다." >&2
  echo "먼저 실행하세요:  sudo apt update && sudo apt install -y build-essential" >&2
  exit 1
fi

# 사전 점검 2: torch가 없으면 MSST 의존성이 PyPI 기본 빌드의 torch를 끌어온다.
if ! python -c "import torch" >/dev/null 2>&1; then
  echo "오류: PyTorch가 없습니다. README의 환경 설정 2단계를 먼저 실행하세요." >&2
  exit 1
fi

mkdir -p third_party checkpoints

if [ ! -d "$MSST_DIR/.git" ]; then
  echo "[1/4] MSST 클론 (커밋 ${MSST_COMMIT:0:7}, MIT)..."
  git init -q "$MSST_DIR"
  git -C "$MSST_DIR" remote add origin "$MSST_REPO"
  git -C "$MSST_DIR" fetch -q --depth 1 origin "$MSST_COMMIT"
  git -C "$MSST_DIR" checkout -q FETCH_HEAD
else
  CURRENT=$(git -C "$MSST_DIR" rev-parse HEAD)
  if [ "$CURRENT" = "$MSST_COMMIT" ]; then
    echo "[1/4] MSST 이미 존재, 고정 커밋과 일치 (건너뜀)"
  else
    echo "[1/4] 경고: $MSST_DIR 의 커밋(${CURRENT:0:7})이 고정 커밋(${MSST_COMMIT:0:7})과 다릅니다." >&2
    echo "      실험 재현성을 위해 폴더를 지우고 다시 실행하는 것을 권장합니다." >&2
  fi
fi

# 부분 다운로드 파일을 정상으로 오인하지 않도록 .part로 받고(-c 이어받기)
# 크기를 확인한 뒤 옮긴다.
if [ -f "$CKPT" ] && [ "$(stat -c%s "$CKPT")" -ge "$CKPT_MIN_BYTES" ]; then
  echo "[2/4] 체크포인트 이미 존재 (건너뜀): $CKPT"
else
  echo "[2/4] Kim Mel-Band RoFormer 체크포인트 다운로드 (MIT, 약 913MB)..."
  rm -f "$CKPT"
  wget -c -O "$CKPT.part" "$CKPT_URL"
  ACTUAL=$(stat -c%s "$CKPT.part")
  if [ "$ACTUAL" -lt "$CKPT_MIN_BYTES" ]; then
    echo "오류: 다운로드가 불완전합니다 (${ACTUAL} bytes). 다시 실행하면 이어받습니다." >&2
    exit 1
  fi
  mv "$CKPT.part" "$CKPT"
fi

echo "[3/4] MSST 의존성 설치 (torch 계열, GUI 패키지 제외)..."
# - torch/torchaudio/torchvision: 그대로 설치하면 환경의 CUDA 빌드가 덮어써진다
# - wxpython/pyaudio: MSST GUI 전용. 휠이 없어 빌드가 자주 실패하고,
#   실패하면 pip이 전체 설치를 롤백하므로 학습·추론에 필요 없는 이 둘은 뺀다
FILTERED=$(mktemp)
trap 'rm -f "$FILTERED"' EXIT
grep -viE '^\s*(torch|torchaudio|torchvision|wxpython|pyaudio)([=<>!~ ]|$)' \
  "$MSST_DIR/requirements.txt" > "$FILTERED"
pip install -r "$FILTERED"
# MSST 의존성 중 일부가 setuptools 81+에서 제거된 pkg_resources를 임포트한다
pip install "setuptools<81"

echo "[4/4] MSST 단일 스템 학습 버그 패치..."
python scripts/patch_msst.py

echo "완료. 설치 확인:"
echo "  python -c \"import sys; sys.path.insert(0, '$MSST_DIR'); from models.bs_roformer import MelBandRoformer\""
