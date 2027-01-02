#!/usr/bin/env bash
# 코랩에서 Python 3.11 환경을 만들고 2회차 측정을 실행한다.
#   코랩 기본 파이썬(3.13)에서는 MSST가 요구하는 pedalboard 0.8의 설치 파일이 없어 환경을 따로 만든다.
#
# 사용 (코랩 셀 또는 코랩 MCP의 execute_code)
#   !git clone -q -b leejy https://github.com/junyeonglee1111/MSS_LoRA.git /content/MSS_LoRA
#   !bash /content/MSS_LoRA/scripts/colab.sh setup            # 설치와 확인. 끊기면 다시 실행해 이어 간다
#   !bash /content/MSS_LoRA/scripts/colab.sh measure          # 학습 메모리와 스텝 시간. 뒤에 옵션을 붙일 수 있다
#   !bash /content/MSS_LoRA/scripts/colab.sh heartbeat 15     # 15분 동안 시각을 남겨 실행이 끊기는지 본다
# 런타임이 지워지면 outputs/도 사라지므로 measure는 결과 CSV를 화면에도 출력한다.
set -euo pipefail

cd "$(dirname "$0")/.."

VENV=".venv"
TORCH_VERSION="2.11.0"   # 런타임을 새로 만들 때마다 다시 설치하므로 버전을 고정한다
TORCH_INDEX="https://download.pytorch.org/whl/cu128"

# 노트북 커널의 환경변수가 그대로 넘어오면 새 환경이 코랩 기본 환경의 설정을 따라간다.
# MPLBACKEND는 새 환경에 없는 노트북 전용 모듈을 가리켜 matplotlib을 불러올 때 오류가 난다.
unset PYTHONPATH PYTHONHOME UV_SYSTEM_PYTHON UV_CONSTRAINT UV_BUILD_CONSTRAINT UV_PRERELEASE PIP_CONSTRAINT
export MPLBACKEND=Agg PYTHONUNBUFFERED=1
# 코랩 MCP는 출력이 길면 자르므로 pip 로그를 줄인다
export PIP_QUIET=1 PIP_DISABLE_PIP_VERSION_CHECK=1

activate() {
  if [ ! -x "$VENV/bin/python" ]; then
    echo "오류: 환경이 없습니다. 먼저 bash scripts/colab.sh setup 을 실행하세요." >&2
    exit 1
  fi
  # shellcheck disable=SC1091
  source "$VENV/bin/activate"
}

gpu_name() { nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1 || true; }

setup() {
  echo "== 1/4 Python 3.11 환경"
  command -v uv >/dev/null 2>&1 || python3 -m pip install -q uv
  if ! "$VENV/bin/python" -m pip --version >/dev/null 2>&1; then
    uv venv -q --clear --seed --python 3.11 "$VENV"
  fi
  activate
  python --version

  echo "== 2/4 PyTorch $TORCH_VERSION (CUDA 12.8)"
  if ! python -c "import torch, torchaudio; assert torch.__version__.startswith('$TORCH_VERSION')" 2>/dev/null; then
    uv pip install -q --python "$VENV/bin/python" --index-url "$TORCH_INDEX" \
      "torch==$TORCH_VERSION" "torchaudio==$TORCH_VERSION"
  fi

  echo "== 3/4 프로젝트와 MSST 의존성, 체크포인트"
  uv pip install -q --python "$VENV/bin/python" -r requirements.txt
  bash scripts/setup_msst.sh
  uv pip install -q --python "$VENV/bin/python" --no-deps -e .

  echo "== 4/4 확인"
  check
  echo "설치 완료"
}

check() {
  activate
  local gpu
  gpu=$(gpu_name)
  echo "GPU: ${gpu:-없음}"
  python -c "import torch; print('torch', torch.__version__, '/ CUDA 사용 가능:', torch.cuda.is_available())"
  python -m pytest -q --disable-warnings
  python scripts/check_lora.py
}

measure() {
  activate
  local gpu out
  gpu=$(gpu_name)
  if [ -z "$gpu" ] && [ $# -eq 0 ]; then
    echo "오류: GPU가 없는 런타임입니다. 동작만 보려면 옵션을 붙이세요:" >&2
    echo "  bash scripts/colab.sh measure --chunk-seconds 0.3 --steps 1" >&2
    exit 1
  fi
  gpu=${gpu:-CPU}
  out="outputs/measure_${gpu// /_}_$(date +%m%d_%H%M%S).csv"
  python scripts/measure_training.py --out "$out" "$@"
  echo "--- $out"
  cat "$out"
}

heartbeat() {
  local total=$(( ${1:-15} * 2 )) i
  mkdir -p outputs
  : > outputs/heartbeat.log
  for (( i = 1; i <= total; i++ )); do
    sleep 30
    echo "$(date '+%F %T') $i/$total" | tee -a outputs/heartbeat.log
  done
}

command="${1:-}"
shift || true
case "$command" in
  setup|check|measure|heartbeat) "$command" "$@" ;;
  *) echo "사용: bash scripts/colab.sh {setup|check|measure|heartbeat} [옵션]" >&2; exit 2 ;;
esac
