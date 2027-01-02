#!/usr/bin/env bash
# MSST 프레임워크 설치(커밋 고정) + 기본 모델 체크포인트 준비
#   기본 모델: MUSDB18-HQ 학습 100곡으로만 학습한 BS-RoFormer (MSST v1.0.12 배포)
#   Kim Mel-Band RoFormer는 MUSDB18과 MoisesDB를 모두 학습해 장르 변화를 잴 수 없어 바꿨다.
# 사용: bash scripts/setup_msst.sh   (PyTorch를 먼저 설치한 뒤 실행)
# 하계 MSS_pipeline의 setup_msst.sh를 바탕으로, 재현성을 위해 MSST 커밋을 고정했다.
set -euo pipefail

cd "$(dirname "$0")/.."

MSST_DIR="third_party/Music-Source-Separation-Training"
MSST_REPO="https://github.com/ZFTurbo/Music-Source-Separation-Training.git"
# 하계 프로젝트에서 학습·추론과 patch_msst.py를 검증한 커밋 (2026-07-28).
# 바꾸면 patch_msst.py가 맞지 않을 수 있으니, 바꾼 이유를 docs/EXPERIMENT_DESIGN.md 변경 기록에 남길 것.
MSST_COMMIT="e247dfe4abc1f17c69dff719207fe045dc04413a"

CKPT="checkpoints/model_bs_roformer_ep_17_sdr_9.6568.ckpt"
CKPT_URL="https://github.com/ZFTurbo/Music-Source-Separation-Training/releases/download/v1.0.12/model_bs_roformer_ep_17_sdr_9.6568.ckpt"
CKPT_SHA256="3e9daecd70aaed5b5a0d1f861cc4d77eaa45afb3fc6301b1cf32c1be0f5868fb"
VOCALS_CKPT="checkpoints/bs_roformer_musdb18hq_vocals.ckpt"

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

# .git만 있고 HEAD가 없으면 내려받다 끊긴 것이므로 이어서 받는다
if [ ! -d "$MSST_DIR/.git" ] || ! git -C "$MSST_DIR" rev-parse -q --verify HEAD >/dev/null; then
  echo "[1/5] MSST 클론 (커밋 ${MSST_COMMIT:0:7}, MIT)..."
  git init -q "$MSST_DIR"
  git -C "$MSST_DIR" fetch -q --depth 1 "$MSST_REPO" "$MSST_COMMIT"
  git -C "$MSST_DIR" checkout -q -f FETCH_HEAD
else
  CURRENT=$(git -C "$MSST_DIR" rev-parse HEAD)
  if [ "$CURRENT" = "$MSST_COMMIT" ]; then
    echo "[1/5] MSST 이미 존재, 고정 커밋과 일치 (건너뜀)"
  else
    echo "[1/5] 경고: $MSST_DIR 의 커밋(${CURRENT:0:7})이 고정 커밋(${MSST_COMMIT:0:7})과 다릅니다." >&2
    echo "      실험 재현성을 위해 폴더를 지우고 다시 실행하는 것을 권장합니다." >&2
  fi
fi

# 부분 다운로드 파일을 정상으로 오인하지 않도록 .part로 받고(-c 이어받기)
# 체크섬을 확인한 뒤 옮긴다.
checksum_ok() { echo "$CKPT_SHA256  $1" | sha256sum --check --status; }
if [ -f "$CKPT" ] && checksum_ok "$CKPT"; then
  echo "[2/5] 4스템 체크포인트 이미 존재 (건너뜀): $CKPT"
else
  echo "[2/5] BS-RoFormer 4스템 체크포인트 다운로드 (MIT, 약 527MB)..."
  # 터미널이 아니면(노트북, 로그 파일) 진행 표시가 1만 줄을 넘으므로 간단히 표시한다
  PROGRESS="dot:giga"
  [ -t 2 ] && PROGRESS="bar"
  wget -c --progress="$PROGRESS" -O "$CKPT.part" "$CKPT_URL"
  if ! checksum_ok "$CKPT.part"; then
    echo "오류: 내려받은 파일의 체크섬이 다릅니다. $CKPT.part 를 지우고 다시 실행하세요." >&2
    exit 1
  fi
  mv "$CKPT.part" "$CKPT"
fi

echo "[3/5] MSST 의존성 설치 (torch 계열, GUI 패키지 제외)..."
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

echo "[4/5] MSST 버그 패치 (단일 스템 학습, LoRA 가중치 유실)..."
python scripts/patch_msst.py

if [ -f "$VOCALS_CKPT" ]; then
  echo "[5/5] 보컬 체크포인트 이미 존재 (건너뜀): $VOCALS_CKPT"
else
  echo "[5/5] 4스템 체크포인트에서 보컬만 추출..."
  PYTHONPATH=src python scripts/extract_vocals.py --src "$CKPT" --dst "$VOCALS_CKPT"
fi

echo "완료. 설치 확인:"
echo "  python -m pytest            # 단위 테스트"
echo "  python scripts/check_lora.py  # MSST 기본 LoRA 동작 확인"
