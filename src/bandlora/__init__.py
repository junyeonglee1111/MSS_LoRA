"""Band-selective LoRA for Mel-Band RoFormer.

예정 모듈 (구현 회차):
- bands:       모델과 같은 STFT·멜 대역 정의, 대역 간 주파수 겹침 처리 (3회차)
- diagnostics: 대역별 SDR 계산, 두 데이터셋 사이의 대역별 성능 차이 (3~4회차)
- lora:        선택한 대역의 마스크 추정기에만 LoRA 부착, 학습 파라미터 예산 맞추기 (5회차)
"""

__version__ = "0.1.0"
