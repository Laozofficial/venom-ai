import pytest

from venom_ai import Ai


@pytest.fixture(autouse=True)
def cleanAi():
    """Every test starts with no fake, no listeners, memory in the process, and no waiting."""
    Ai.restore()
    Ai.forgetListeners()
    Ai.configure({"default": "anthropic", "providers": {"anthropic": {"driver": "anthropic"}, "openai": {"driver": "openai", "model": "test-model"}},
                  "memory": {"store": "memory"}, "max_steps": 10, "retries": 2})
    Ai.preventStrayRequests()
    waits = []
    Ai.sleep = waits.append
    Ai.waits = waits
    yield
    Ai.restore()
    Ai.forgetListeners()
