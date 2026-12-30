"""체크포인트 변환 테스트."""
import pytest
import torch
from torch import nn

from bandlora.checkpoint import extract_stem, merge_lora, unwrap


def test_unwrap_handles_every_msst_format():
    state = {"weight": torch.ones(1)}
    assert unwrap(state) is state
    assert unwrap({"state_dict": state}) is state
    assert unwrap({"epoch": 3, "model_state_dict": state}) is state


def test_extract_stem_keeps_shared_layers_and_renumbers_the_stem():
    state = {"layers.0.weight": torch.zeros(1)}
    state |= {f"mask_estimators.{i}.to_freqs.0.weight": torch.tensor([float(i)]) for i in range(4)}
    out = extract_stem(state, 3)
    assert set(out) == {"layers.0.weight", "mask_estimators.0.to_freqs.0.weight"}
    assert out["mask_estimators.0.to_freqs.0.weight"].item() == 3


def test_extract_stem_rejects_a_missing_stem():
    with pytest.raises(ValueError):
        extract_stem({"mask_estimators.0.weight": torch.zeros(1)}, 3)


def test_merged_lora_gives_the_same_output():
    base = nn.Linear(6, 5)
    a, b, scaling = torch.randn(2, 6), torch.randn(5, 2), 2.0
    x = torch.randn(4, 6)
    expected = base(x) + x @ a.T @ b.T * scaling

    state = {f"layer.{k}": v for k, v in base.state_dict().items()}
    merged = merge_lora(state, {"layer.lora_A": a, "layer.lora_B": b}, scaling)
    actual = nn.functional.linear(x, merged["layer.weight"], merged["layer.bias"])
    assert torch.allclose(actual, expected, atol=1e-6)
    assert torch.equal(state["layer.weight"], base.weight)   # 원본은 그대로


def test_merge_lora_rejects_files_that_would_be_ignored():
    state = {"layer.weight": torch.zeros(5, 6)}
    with pytest.raises(ValueError):
        merge_lora(state, {"epoch": torch.zeros(1)}, 2.0)
    with pytest.raises(ValueError):
        merge_lora(state, {"other.lora_A": torch.zeros(2, 6), "other.lora_B": torch.zeros(5, 2)}, 2.0)
