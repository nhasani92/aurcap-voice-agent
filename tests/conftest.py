import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aurcap_voice import tools  # noqa: E402


@pytest.fixture(autouse=True)
def clean_state():
    tools.WORK_ORDERS.clear()
    tools.AUDIT_LOG.clear()
    yield
