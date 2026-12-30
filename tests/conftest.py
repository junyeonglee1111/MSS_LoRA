import pytest

from bandlora.msst import add_msst_to_path, msst_dir


@pytest.fixture(scope="session")
def msst():
    """MSST 코드가 필요한 테스트용. setup_msst.sh를 실행하지 않았으면 건너뛴다."""
    if not (msst_dir() / "models").is_dir():
        pytest.skip("MSST가 설치되지 않음 (scripts/setup_msst.sh)")
    add_msst_to_path()
