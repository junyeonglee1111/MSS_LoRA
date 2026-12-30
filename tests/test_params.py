"""파라미터 수 계산 테스트."""
import pytest
from torch import nn

from bandlora.params import by_component, count, lora_size


def test_lora_size():
    module = nn.Sequential(nn.Linear(10, 4), nn.ReLU(), nn.Linear(4, 6, bias=False))
    assert lora_size(module, 1) == 14 + 10
    assert lora_size(module, 8) == 8 * lora_size(module, 1)


@pytest.fixture(scope="module")
def base_model(msst):
    from bandlora.msst import load_model
    return load_model(checkpoint=None)[0]


def test_components_add_up_to_the_released_model(base_model):
    parts = by_component(base_model)
    assert sum(parts.values()) == count(base_model)
    # 4스템이면 float32로 배포 파일 크기(527,385,512바이트)와 거의 같아야 한다
    four_stems = count(base_model) + 3 * parts["마스크 추정기"]
    assert four_stems * 4 == pytest.approx(527_385_512, rel=0.002)


def test_uniform_lora_budget_scales_with_rank(base_model):
    assert lora_size(base_model, 8) == 2_143_328
    assert lora_size(base_model, 16) == 2 * lora_size(base_model, 8)
