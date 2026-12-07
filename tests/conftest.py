import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from blockv_rl import java_env  # noqa: E402


@pytest.fixture(scope="session")
def java_server():
    """The v0.9 jar on its fixed port. Reuses a server that is already up."""
    if java_env.port_open():
        yield None
        return
    proc = java_env.start_server()
    yield proc
    proc.kill()
    proc.wait()
