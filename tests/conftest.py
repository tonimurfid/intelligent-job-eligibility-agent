from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from eligibility_agent.config import Settings
from eligibility_agent.main import create_app


@pytest.fixture
def test_settings() -> Settings:
    return Settings(
        db_path=":memory:",
        auth_pepper="test-pepper-secret",
        seed_demo_users=True,
        demo_alice_key="test_alice_key",
        demo_bob_key="test_bob_key",
        llm_provider="none",
    )


@pytest.fixture
def client(test_settings: Settings):
    app = create_app(test_settings)
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def alice_headers(test_settings: Settings) -> dict[str, str]:
    return {"Authorization": f"Bearer {test_settings.demo_alice_key}"}


@pytest.fixture
def bob_headers(test_settings: Settings) -> dict[str, str]:
    return {"Authorization": f"Bearer {test_settings.demo_bob_key}"}
