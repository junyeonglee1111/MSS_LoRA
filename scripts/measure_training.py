"""학습 설정별 GPU 메모리와 스텝 시간을 잰다. 데이터셋 없이 무작위 오디오로 돌린다.

MSST의 학습 스텝(자동 혼합 정밀도, 모델 내부 손실, 설정 파일의 옵티마이저)을 그대로 따른다.
  full          전체 파인튜닝
  uniform_lora  모든 선형층에 LoRA
  mask_lora     마스크 추정기에만 LoRA. 제안 방법, 무작위 대역, 마스크 추정기 LoRA의 비용

사용 예
    python scripts/measure_training.py
    python scripts/measure_training.py --chunk-seconds 6 8 --torch-checkpoint
    python scripts/measure_training.py --units-per-hour 1.94   # 코랩: GPU끼리 비용 비교
"""
from __future__ import annotations

import argparse
import csv
import gc
import time
from pathlib import Path

import torch

from bandlora.msst import CHECKPOINT, CONFIG, ROOT, load_model

# 계획한 학습 횟수: 본 실험 5개 설정 x 시드 3개 + 대역 수 추가 실험 4회
#   full 3회 / uniform_lora 3회 + 랭크 4, 16 / mask_lora 3개 설정 x 3회 + 대역 6, 24개
PLANNED_RUNS = {"full": 3, "uniform_lora": 5, "mask_lora": 11}
GPU_SECONDS = 0.7 * 7 * 24 * 3600   # GPU 한 대를 일주일의 70%만 돌린다고 본다 (1회차 보고서)
WARMUP = 2


def build(setting: str, args) -> tuple[torch.nn.Module, object]:
    model, config = load_model(args.config, args.checkpoint)
    model.use_torch_checkpoint = args.torch_checkpoint
    if setting == "full":
        return model, config

    import loralib
    from utils.model_utils import bind_lora_to_model
    bind_lora_to_model(config, model if setting == "uniform_lora" else model.mask_estimators)
    loralib.mark_only_lora_as_trainable(model)
    return model, config


def measure(setting: str, seconds: float, args) -> tuple[int, float, float]:
    """(학습 파라미터 수, 스텝 시간[초], 최대 GPU 메모리[GB])"""
    model, config = build(setting, args)
    from utils.model_utils import get_optimizer

    device = torch.device(args.device)
    cuda = device.type == "cuda"
    model.to(device).train()
    optimizer = get_optimizer(config, model)
    scaler = torch.amp.GradScaler(device.type, enabled=cuda)

    hop = config.model.stft_hop_length
    samples = int(seconds * config.audio.sample_rate) // hop * hop
    mixture = 0.1 * torch.randn(args.batch_size, 2, samples, device=device)
    target = 0.1 * torch.randn(args.batch_size, 1, 2, samples, device=device)

    if cuda:
        torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(WARMUP + args.steps):
        started = time.perf_counter()
        with torch.autocast(device.type, enabled=cuda and config.training.use_amp):
            loss = model(mixture, target)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        if cuda:
            torch.cuda.synchronize()
        times.append(time.perf_counter() - started)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    peak = torch.cuda.max_memory_reserved() / 1024**3 if cuda else float("nan")
    return trainable, sum(times[WARMUP:]) / args.steps, peak


def main() -> None:
    parser = argparse.ArgumentParser(description="학습 메모리와 스텝 시간 측정")
    parser.add_argument("--chunk-seconds", type=float, nargs="+", default=[3, 6, 11])
    parser.add_argument("--settings", nargs="+", default=list(PLANNED_RUNS), choices=PLANNED_RUNS)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--steps", type=int, default=10, help="시간을 재는 스텝 수")
    parser.add_argument("--torch-checkpoint", action="store_true",
                        help="중간값을 저장하지 않고 다시 계산해 메모리를 줄인다")
    parser.add_argument("--units-per-hour", type=float,
                        help="코랩의 시간당 유닛 소모량. 주면 1,000스텝에 드는 유닛도 계산한다")
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "measure_training.csv")
    args = parser.parse_args()

    if args.device.startswith("cuda"):
        # WSL에서는 GPU 메모리가 모자라면 느린 시스템 메모리로 넘어갈 수 있어 한도를 정해 둔다
        torch.cuda.set_per_process_memory_fraction(0.95)
        gpu = torch.cuda.get_device_properties(0)
        device_name = gpu.name
        print(f"{gpu.name}, {gpu.total_memory / 1024**3:.1f}GB")
    else:
        device_name = "CPU"
        print("GPU가 없어 CPU로 실행합니다. 동작 확인용이며 시간과 메모리는 의미가 없습니다.")

    rows, step_time = [], {}
    for seconds in args.chunk_seconds:
        for setting in args.settings:
            try:
                trainable, per_step, peak = measure(setting, seconds, args)
                step_time[seconds, setting] = per_step
                units = per_step * 1000 / 3600 * args.units_per_hour if args.units_per_hour else None
                result = [trainable, f"{per_step:.3f}", f"{peak:.2f}", f"{units:.3f}" if units else ""]
                memory = f"최대 메모리 {peak:.1f}GB" if args.device.startswith("cuda") else "메모리 측정 안 함"
                print(f"{seconds:g}초 {setting}: 학습 파라미터 {trainable:,}개, "
                      f"스텝당 {per_step:.3f}초, {memory}"
                      + (f", 1,000스텝에 {units:.2f}유닛" if units else ""))
            except torch.OutOfMemoryError:
                result = ["", "", "OOM", ""]
                print(f"{seconds:g}초 {setting}: 메모리 부족")
            rows.append([device_name, setting, f"{seconds:g}", args.batch_size, args.torch_checkpoint, *result])
            gc.collect()
            if args.device.startswith("cuda"):
                torch.cuda.empty_cache()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["gpu", "setting", "chunk_s", "batch_size", "torch_checkpoint",
                         "trainable_params", "s_per_step", "peak_gb", "units_per_1k_steps"])
        writer.writerows(rows)
    print(f"저장: {args.out}")

    total_runs = sum(PLANNED_RUNS.values())
    for seconds in args.chunk_seconds:
        if all((seconds, s) in step_time for s in PLANNED_RUNS):
            per_step_all = sum(n * step_time[seconds, s] for s, n in PLANNED_RUNS.items())
            print(f"{seconds:g}초 청크로 {total_runs}회를 일주일(GPU 가동률 70%)에 끝내려면 1회에 최대 "
                  f"{int(GPU_SECONDS / per_step_all):,}스텝 (데이터 읽기와 검증 시간 제외)")


if __name__ == "__main__":
    main()
