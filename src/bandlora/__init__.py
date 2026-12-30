"""Band-selective LoRA for RoFormer-based music source separation.

구현한 모듈 (2회차):
- msst:       MSST 체크아웃에서 모델과 설정 불러오기
- checkpoint: 4스템 가중치에서 보컬만 추출, 학습한 LoRA를 기본 모델에 합치기
- bands:      모델과 같은 62개 주파수 대역 정의
- params:     구성 요소·대역별 파라미터 수, LoRA 파라미터 수
- metrics:    곡 전체 SDR
- moisesdb:   MoisesDB 메타데이터, 아티스트가 겹치지 않는 분할

예정 모듈 (구현 회차):
- diagnostics: 대역별 SDR 계산, 두 데이터셋 사이의 대역별 성능 차이 (3~4회차)
- lora:        선택한 대역의 마스크 추정기에만 LoRA 부착, 학습 파라미터 예산 맞추기 (5회차)
"""

__version__ = "0.1.0"
