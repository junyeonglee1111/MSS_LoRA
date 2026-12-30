"""MSST 패치 테스트."""
import pytest

from patch_msst import PATCHES, apply

LORA = next(p for p in PATCHES if p.path.endswith("model_utils.py"))


def fake_msst(tmp_path, code):
    target = tmp_path / LORA.path
    target.parent.mkdir(parents=True)
    target.write_text(code, encoding="utf-8")
    return target


def test_patch_is_applied_once(tmp_path):
    code = "if True:\n    for _ in range(1):\n        for _ in range(1):\n            if True:\n"
    target = fake_msst(tmp_path, code + LORA.replacements[0][0] + "\n")
    assert "패치 완료" in apply(LORA, tmp_path)
    patched = target.read_text(encoding="utf-8")
    assert LORA.marker in patched
    assert "이미" in apply(LORA, tmp_path)
    assert target.read_text(encoding="utf-8") == patched


def test_unknown_code_is_rejected(tmp_path):
    target = fake_msst(tmp_path, "x = 1\n")
    with pytest.raises(SystemExit):
        apply(LORA, tmp_path)
    assert target.read_text(encoding="utf-8") == "x = 1\n"


def test_lora_starts_from_the_pretrained_output(msst):
    """실제 MSST로 확인: 패치하지 않았으면 여기서 실패한다."""
    import torch
    from ml_collections import ConfigDict
    from models.bs_roformer import BSRoformer
    from utils.model_utils import bind_lora_to_model

    torch.manual_seed(0)
    model = BSRoformer(dim=16, depth=1, stereo=True, dim_head=8, heads=2, mask_estimator_depth=2,
                       time_transformer_depth=1, freq_transformer_depth=1).eval()
    audio = torch.randn(1, 2, 8192)
    with torch.inference_mode():
        expected = model(audio)
        bind_lora_to_model(ConfigDict({"lora": {"r": 4, "lora_alpha": 8, "merge_weights": False}}), model)
        actual = model.eval()(audio)
    assert any("lora_A" in name for name, _ in model.named_parameters())
    assert torch.allclose(actual, expected, atol=1e-6)
