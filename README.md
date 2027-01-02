# 대역 선택 LoRA (Band-selective LoRA)

음원 분리 모델의 주파수 대역별 선택적 파인튜닝 연구입니다.
2026 동계 세종창의학기제(집중이수제, 탐구형) 프로젝트입니다.

- 팀: 이준영(팀장), 안준석 (인공지능학과) / 지도교수: 신승협
- 기간: 2026.12.22 ~ 2027.02.05 (8회차)
- 이전 프로젝트: [MSS_pipeline](https://github.com/junyeonglee1111/MSS_pipeline) (2026 하계, 보컬 제거 파이프라인과 재학습 환경)

## 연구 질문

BS-RoFormer는 주파수를 62개 대역으로 나누고, 대역마다 마스크 추정기를 따로 둡니다.
이 대역별 모듈이 전체 파라미터(약 5,779만 개)의 43%를 차지합니다.
그런데 MSST의 기본 LoRA는 모든 Linear 층에 같은 rank의 어댑터를 붙이기 때문에,
마스크 추정기에 쓰는 학습 예산이 62개 대역에 거의 고르게 나뉩니다.

> 장르가 바뀔 때 분리 성능이 특정 대역에서 주로 나빠진다면,
> 그 대역에만 LoRA를 붙이는 편이 같은 예산으로 더 좋은 결과를 내지 않을까?

| 가설 | 내용 | 확인 방법 (회차) |
|---|---|---|
| H1 | 장르가 바뀔 때 성능 저하는 일부 대역에 몰려 있다 | 고른 12개 대역과 나머지 대역의 평균 저하 비교, 62개 대역별 SDR 차이 곡선 (4회차) |
| H2 | 학습 파라미터 수가 같다면, 저하가 큰 대역에만 LoRA를 붙일 때 균일 LoRA보다 목표 장르 성능이 높고 기존 성능 하락(망각)은 허용 범위 안이다 | 핵심 설정 5개 × 시드 3개 비교와 통계 검정 (6~7회차) |

제안 방법이 더 낫든 그렇지 않든 통계 검정 결과를 그대로 보고합니다.

## 실험 설계 요약

| 항목 | 내용 |
|---|---|
| 기본 모델 | MUSDB18-HQ 학습 100곡으로만 학습한 [BS-RoFormer](https://github.com/ZFTurbo/Music-Source-Separation-Training/releases/tag/v1.0.12)에서 보컬만 추출 (MIT), [MSST](https://github.com/ZFTurbo/Music-Source-Separation-Training) 프레임워크로 학습 |
| 기존 도메인 | MUSDB18-HQ (시험 50곡 전부로 망각 측정) |
| 목표 도메인 | MoisesDB 싱어송라이터 (아티스트가 겹치지 않게 학습 18 / 검증 7 / 시험 20곡) |
| 비교 설정 | 제안(진단 기반 대역 선택 LoRA), 균일 LoRA, 무작위 대역 LoRA, 마스크 추정기 LoRA, 전체 파인튜닝 |
| 공정성 조건 | LoRA 계열은 학습 파라미터 수를 똑같이 맞춤 (약 214만 개) |
| 반복 | 설정마다 시드 3개 |
| 지표 | 목표 장르 SDR, 62개 대역별 SDR, MUSDB18-HQ SDR 하락폭(망각) |

여름에 쓴 Kim Mel-Band RoFormer는 MUSDB18과 MoisesDB를 모두 학습한 모델이라 기본 모델로 쓰지 않습니다.
이미 배운 곡으로는 새 장르에서의 성능 저하를 잴 수 없기 때문입니다.
판정 기준과 바뀐 이유는 [docs/EXPERIMENT_DESIGN.md](docs/EXPERIMENT_DESIGN.md)에 있습니다.

## 환경 설정

```bash
# 1) conda 환경 (Python 3.11 + ffmpeg)
conda env create -f environment.yml
conda activate bandlora

# 2) PyTorch: GPU에 맞는 빌드를 먼저 설치 (RTX 50 시리즈는 CUDA 12.8 빌드 필수)
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128

# 3) 프로젝트 의존성 + MSST(하계와 같은 커밋) + 기본 모델 체크포인트(약 527MB)
pip install -r requirements.txt
bash scripts/setup_msst.sh

# 4) src/bandlora 패키지를 편집 모드로 설치
pip install -e .

# 5) 설치 확인 (GPU 없이도 실행됨)
python -m pytest
python scripts/check_lora.py
```

### 코랩에서 실행

코랩 기본 파이썬은 3.13이라 MSST 의존성 일부가 설치되지 않습니다.
`scripts/colab.sh`가 저장소 안에 Python 3.11 환경을 따로 만듭니다. 셀에서 아래 명령을 차례로 실행합니다.

```bash
!git clone -q -b leejy https://github.com/junyeonglee1111/MSS_LoRA.git /content/MSS_LoRA
!bash /content/MSS_LoRA/scripts/colab.sh setup     # 설치와 확인. 도중에 끊기면 다시 실행
!bash /content/MSS_LoRA/scripts/colab.sh measure   # 학습 메모리와 스텝 시간 (GPU 런타임)
```

런타임이 지워지면 `outputs/`도 사라지므로 화면에 나온 결과 CSV를 따로 저장합니다.

2회차 측정 명령(점수 재현, 학습 메모리와 시간, MoisesDB 곡 수)은 [docs/weekly/02_1228.md](docs/weekly/02_1228.md)에 있습니다.

데이터셋은 저장소에 올리지 않습니다. 각자 받아서 `data/` 아래에 두거나 경로를 설정 파일에 적습니다.

| 데이터셋 | 받는 곳 | 라이선스 |
|---|---|---|
| MUSDB18-HQ | [Zenodo](https://zenodo.org/records/3338373) | 연구/교육용 |
| MoisesDB | [music.ai/research](https://music.ai/research/) (`pip install git+https://github.com/moises-ai/moises-db.git`) | CC BY-NC-SA 4.0 |

MoisesDB를 보컬/반주 2-stem으로 바꾸는 코드는 하계 프로젝트의 `src/data/moisesdb_ingest.py`를 다시 쓸 수 있습니다.

## 폴더 구조

```
├── papers/            # 논문 읽기 목록과 논문별 정리 노트  ← 1회차
├── docs/              # 실험 설계, 실험 기록, 회차별 기록
│   └── weekly/
├── configs/           # 실험 설정 파일 (설정·시드별 yaml)
├── src/bandlora/      # 대역 정의, 대역별 SDR 진단, 대역 선택 LoRA 모듈
├── scripts/           # 설치, 파라미터 분석, 평가, 학습 자원 측정 스크립트
├── tests/             # 단위 테스트 (고치지 않은 대역의 출력이 그대로인지 등)
├── results/           # 논문에 넣을 최종 표·그림 (작은 파일만)
├── paper/             # 논문 초고
│
│   (아래는 git에서 제외)
├── data/              # MUSDB18-HQ, MoisesDB
├── checkpoints/       # 사전학습 가중치
├── outputs/           # 학습 결과, 분리 음원, 평가 원본 기록
└── third_party/       # MSST 체크아웃 (setup_msst.sh로 설치)
```

## 진행 일정

| 회차 | 일시 | 내용 | 현황 |
|:---:|:---:|---|:---:|
| 1 | 12/22 | 관련 연구 리뷰 ([papers/](papers/README.md)), 비교 설정·평가 지표·판정 기준 확정 | 완료 |
| 2 | 12/28 | MSST 환경 구축, 대역별 파라미터 구성 분석, MUSDB18-HQ 베이스라인 SDR 재현, 기본 LoRA 동작 확인 ([기록](docs/weekly/02_1228.md)) | 진행 중 |
| 3 | 1/4 | MoisesDB 싱어송라이터의 아티스트 분리 분할(시험 20곡), 대역별 SDR 계산 스크립트 | 예정 |
| 4 | 1/11 | 62개 대역 성능 차이 곡선과 부트스트랩 신뢰구간, H1 판정, 파인튜닝할 대역 선정 | 예정 |
| 5 | 1/18 | 대역 선택 LoRA 모듈 구현, 학습 파라미터 수 맞추기, 단위 테스트, 학습률 파일럿 | 예정 |
| 6 | 1/25 | 핵심 설정 5개 × 시드 3개 학습, 대역 수와 학습 파라미터 예산을 바꾼 추가 실험 | 예정 |
| 7 | 2/1 | 목표 장르 SDR과 망각 평가, 설정 간 유의성 검정, 진단 결과와 개선 폭의 관계 분석 | 예정 |
| 8 | 2/5 | 표·그림 정리, 논문 초고, 코드 공개와 README 정리, 최종 결과 보고서 | 예정 |

## 역할 분담

- **이준영**: 모델 구조와 MSST 코드 분석, 대역별 진단 방법 설계, 대역 선택 LoRA 모듈과 파라미터 예산 로직 구현, GPU 비교 실험 운영, 논문 초고 작성
- **안준석**: MoisesDB 목표 장르 선별과 데이터 분할, 대역별 SDR·망각 평가 스크립트, 통계 검정과 결과 그래프, 최종 결과 보고서

## 문서 안내

| 하려는 일 | 문서 |
|---|---|
| 논문 읽기 목록, 정리 방법, 관련 연구 비교표 | [papers/README.md](papers/README.md) |
| 비교 설정, 지표, 판정 기준, 변경 기록 | [docs/EXPERIMENT_DESIGN.md](docs/EXPERIMENT_DESIGN.md) |
| 모든 학습·평가 실행 기록 (설정, 시드, 결과) | [docs/EXPERIMENT_LOG.md](docs/EXPERIMENT_LOG.md) |
| 회차별 목표, 완료 기준, 결과 (주간학습보고서 초안) | [docs/weekly/](docs/weekly/TEMPLATE.md) |
