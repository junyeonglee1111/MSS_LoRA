# 논문 읽기와 정리

연구에 필요한 논문을 읽고 정리하는 페이지입니다.
읽을 목록과 진행 현황은 이 페이지에서 관리하고, 논문별 정리는 `notes/`에 하나씩 씁니다.

## 정리 방법

1. 아래 목록에서 읽을 논문을 고르고, 상태를 📖로 바꿉니다.
2. 템플릿을 복사해서 노트를 만듭니다. 파일 이름은 `ID_짧은-이름.md`로 짓습니다.
   ```bash
   cp papers/TEMPLATE.md papers/notes/A1_mel-band-roformer.md
   ```
3. 다 읽으면 노트의 **우리 연구와의 연결** 칸을 꼭 채웁니다. 목록의 상태는 ✅로 바꾸고 노트 링크를 답니다.
4. 논문 초고 2장(관련 연구)에 쓸 내용은 맨 아래 [관련 연구 비교표](#관련-연구-비교표)에 한 줄씩 모읍니다.

- 상태: ⬜ 안 읽음 · 📖 읽는 중 · ✅ 정리 완료
- 담당은 역할 분담에 맞춰 미리 나눠 둔 것입니다. 바꿔도 됩니다.
- PDF는 `papers/pdf/`에 두면 됩니다. 저작권 문제가 있어서 PDF는 git에 올라가지 않게 막아 두었습니다.

## 읽을 목록

### A. 1회차 필독 (12/22, 실험 설계를 확정하기 전)

| ID | 논문 | 학회/연도 | 무엇을 얻으려고 읽나 | 담당 | 상태 | 노트 |
|:---:|---|---|---|:---:|:---:|---|
| A1 | [Mel-Band RoFormer for Music Source Separation](https://arxiv.org/abs/2310.01809) (Wang, Lu, Won) | arXiv 2023 | 60개 멜 대역 분할, 대역 간 주파수 겹침, 대역별 마스크 추정기 구조. 대역별 SDR의 정의와 LoRA를 붙일 위치의 근거 | 공통 | ⬜ | |
| A2 | [Music Source Separation with Band-Split RoPE Transformer](https://arxiv.org/abs/2309.02612) (Lu et al.) | ICASSP 2024 | Mel-Band RoFormer의 바탕인 BS-RoFormer 구조. 겹치지 않는 대역 분할과의 차이 | 공통 | ⬜ | |
| A3 | [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685) (Hu et al.) | ICLR 2022 | 저랭크 어댑터의 원리, rank와 학습 파라미터 수의 관계. 설정별 파라미터 예산을 맞추는 계산 | 공통 | ⬜ | |
| A4 | [Surgical Fine-Tuning Improves Adaptation to Distribution Shifts](https://arxiv.org/abs/2210.11466) (Lee et al.) | ICLR 2023 | 분포 변화의 종류에 따라 학습할 층을 골라야 한다는 근거. 이 아이디어를 층에서 주파수 축으로 옮기는 것이 본 연구의 출발점 | 공통 | ⬜ | |
| A5 | [AdaLoRA: Adaptive Budget Allocation for Parameter-Efficient Fine-Tuning](https://arxiv.org/abs/2303.10512) (Zhang et al.) | ICLR 2023 | 층별 LoRA 예산을 학습 중에 재분배하는 방법. 가장 가까운 관련 연구라서 "학습 전 진단으로 위치를 정한다"는 점과의 차이를 설명할 수 있어야 함 | 공통 | ⬜ | |
| A6 | [Benchmarks and Leaderboards for Sound Demixing Tasks](https://arxiv.org/abs/2305.07489) (Solovyev et al.) | arXiv 2023 | MSST 프레임워크를 만든 저자들의 논문. 학습·평가 방식과 2회차 베이스라인 재현의 기준 | 이준영 | ⬜ | |

### B. 모델과 분야 배경

| ID | 논문 | 학회/연도 | 무엇을 얻으려고 읽나 | 담당 | 상태 | 노트 |
|:---:|---|---|---|:---:|:---:|---|
| B1 | [Music Source Separation with Band-Split RNN](https://arxiv.org/abs/2209.15174) (Luo, Yu) | IEEE/ACM TASLP 2023 | 대역 분할 구조의 원조. 대역 폭을 정한 근거와 대역별 모듈 설계 | 이준영 | ⬜ | |
| B2 | [RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864) (Su et al.) | Neurocomputing 2024 | 회전 위치 임베딩. 모델 구조를 이해하는 데 필요한 부분만 | 이준영 | ⬜ | |
| B3 | [Hybrid Transformers for Music Source Separation](https://arxiv.org/abs/2211.08553) (Rouard et al.) | ICASSP 2023 | HTDemucs. 음원 분리 분야의 파인튜닝 관행과 비교 모델 | 이준영 | ⬜ | |

### C. 데이터셋과 평가 지표

| ID | 논문 | 학회/연도 | 무엇을 얻으려고 읽나 | 담당 | 상태 | 노트 |
|:---:|---|---|---|:---:|:---:|---|
| C1 | [Moisesdb: A Dataset for Source Separation Beyond 4-Stems](https://arxiv.org/abs/2307.15913) (Pereira et al.) | ISMIR 2023 | 장르 메타데이터와 스템 구성. 목표 장르 선정과 아티스트가 겹치지 않는 분할 (3회차) | 안준석 | ⬜ | |
| C2 | [MUSDB18-HQ](https://zenodo.org/records/3338373) (Rafii et al.) | Zenodo 2019 | 기존 도메인. 학습/테스트 구성, 망각을 잴 테스트셋 | 안준석 | ⬜ | |
| C3 | [SDR – Half-baked or Well Done?](https://arxiv.org/abs/1811.02508) (Le Roux et al.) | ICASSP 2019 | SDR 계열 지표(BSS Eval SDR, SI-SDR 등)의 차이. 대역별 SDR을 어떤 정의로 계산할지 | 안준석 | ⬜ | |
| C4 | [The 2018 Signal Separation Evaluation Campaign](https://arxiv.org/abs/1804.06267) (Stöter et al.) | LVA/ICA 2018 | museval 방식 SDR(구간별 SDR의 중앙값)과 MUSDB18 평가 관행 | 안준석 | ⬜ | |
| C5 | [Music Demixing Challenge 2021](https://arxiv.org/abs/2108.13559) (Mitsufuji et al.) | Frontiers in Signal Processing 2022 | 곡 전체로 계산하는 SDR 정의. C4 방식과 무엇을 보고할지 정하기 | 안준석 | ⬜ | |

### D. 파라미터 효율 학습과 망각 (설계와 해석)

| ID | 논문 | 학회/연도 | 무엇을 얻으려고 읽나 | 담당 | 상태 | 노트 |
|:---:|---|---|---|:---:|:---:|---|
| D1 | [Parameter-Efficient Transfer Learning for NLP](https://arxiv.org/abs/1902.00751) (Houlsby et al.) | ICML 2019 | 어댑터 방식의 출발점 (배경) | 이준영 | ⬜ | |
| D2 | [Towards a Unified View of Parameter-Efficient Transfer Learning](https://arxiv.org/abs/2110.04366) (He et al.) | ICLR 2022 | 어댑터를 어디에, 어떤 형태로 붙이느냐에 따른 성능 차이. 부착 위치 논의의 근거 | 이준영 | ⬜ | |
| D3 | [Training Neural Networks with Fixed Sparse Masks](https://arxiv.org/abs/2111.09839) (Sung et al.) | NeurIPS 2021 | 학습 전에 Fisher 정보로 학습할 파라미터를 고르는 방법. "학습 전 진단으로 위치를 고른다"는 점에서 가까운 연구 | 이준영 | ⬜ | |
| D4 | [LoRA Learns Less and Forgets Less](https://arxiv.org/abs/2405.09673) (Biderman et al.) | TMLR 2024 | LoRA와 전체 파인튜닝 사이의 목표 성능과 망각의 trade-off. 망각 평가 설계와 결과 해석 | 공통 | ⬜ | |

### E. 통계 검정

| ID | 논문 | 학회/연도 | 무엇을 얻으려고 읽나 | 담당 | 상태 | 노트 |
|:---:|---|---|---|:---:|:---:|---|
| E1 | [Deep Reinforcement Learning at the Edge of the Statistical Precipice](https://arxiv.org/abs/2108.13264) (Agarwal et al.) | NeurIPS 2021 | 시드가 적을 때 결과를 보고하는 방법, 부트스트랩 신뢰구간. 시드 3개 결과를 어떻게 보고할지 | 안준석 | ⬜ | |
| E2 | [Statistical Comparisons of Classifiers over Multiple Data Sets](https://jmlr.org/papers/v7/demsar06a.html) (Demšar) | JMLR 2006 | 여러 설정을 비교할 때의 검정(Wilcoxon, Friedman)과 다중 비교 보정. 곡 단위 쌍체 비교 설계 | 안준석 | ⬜ | |

### F. 설계서에서 인용한 논문 (제목과 링크를 직접 채우기)

설계서 1, 3장에서 근거로 든 연구들입니다. 출처를 확인해서 채워 두면 논문 초고에서 바로 인용할 수 있습니다.

| ID | 논문 | 학회/연도 | 설계서에서 쓴 근거 | 담당 | 상태 | 노트 |
|:---:|---|---|---|:---:|:---:|---|
| F1 | | | 보컬 분리 성능이 장르에 따라 크게 달라진다 | | ⬜ | |
| F2 | | | 고역 정보가 빠지면 보컬 분리 성능이 가장 크게 떨어진다 | | ⬜ | |
| F3 | | | 음성 향상 모델을 노래 분리에 적용했지만 전체 학습과 균일 LoRA 비교에 그쳤다 | | ⬜ | |

### 새로 찾은 논문

읽다가 더 볼 논문이 생기면 여기에 추가하고, 정리가 끝나면 알맞은 분류로 옮깁니다.

| ID | 논문 | 학회/연도 | 무엇을 얻으려고 읽나 | 담당 | 상태 | 노트 |
|:---:|---|---|---|:---:|:---:|---|
| X1 | | | | | ⬜ | |

## 관련 연구 비교표

논문 초고 2장(관련 연구)의 뼈대입니다. 읽기 전에 예상한 내용으로 채운 초안이니, 읽고 나서 맞는지 확인하고 고쳐 주세요.

| 연구 | 무엇을 학습하나 | 위치를 정하는 기준 | 정하는 시점 | 분야 | 본 연구와의 차이 |
|---|---|---|---|---|---|
| LoRA (A3) | 지정한 층 전부에 같은 rank의 저랭크 어댑터 | 사람이 지정 | 학습 전 | NLP | 예산을 고르게 나눔 |
| MSST LoRA (A6) | 모든 Linear 층에 같은 rank | 없음 | - | 음원 분리 | 위치 선택이 없음 |
| Surgical Fine-tuning (A4) | 일부 층(블록)만 | 분포 변화의 종류, 검증 성능 | 학습 전 | 비전 | 층 축에서 고름 (본 연구는 주파수 축) |
| AdaLoRA (A5) | 층별 rank를 재분배 | 학습 중 중요도 점수 | 학습 중 | NLP | 학습하면서 정함 (본 연구는 학습 전 진단) |
| Fixed Sparse Masks (D3) | 일부 파라미터만 | Fisher 정보 | 학습 전 | NLP | 파라미터 단위 (본 연구는 대역 단위, 성능 저하 근거) |
| **본 연구** | 선택한 대역의 마스크 추정기에 LoRA | 대역별 SDR 저하 진단 | 학습 전 | 음원 분리 | - |
