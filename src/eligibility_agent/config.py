from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    db_path: str = "data/eligibility.db"
    auth_pepper: str = "dev-local-pepper-change-in-production"
    seed_demo_users: bool = True
    demo_alice_key: str = "cp_demo_alice_key_2026"
    demo_bob_key: str = "cp_demo_bob_key_2026"
    llm_provider: str = "none"
    llm_base_url: str = "http://localhost:11434"
    llm_model: str = "llama3.2:3b"
    llm_timeout_sec: float = 5.0
    log_level: str = "INFO"

    @classmethod
    def from_env(cls) -> Settings:
        return cls(
            db_path=os.getenv("APP_DB_PATH", cls.db_path),
            auth_pepper=os.getenv("AUTH_PEPPER", cls.auth_pepper),
            seed_demo_users=os.getenv("SEED_DEMO_USERS", "true").lower() in ("1", "true", "yes"),
            demo_alice_key=os.getenv("DEMO_ALICE_KEY", cls.demo_alice_key),
            demo_bob_key=os.getenv("DEMO_BOB_KEY", cls.demo_bob_key),
            llm_provider=os.getenv("LLM_PROVIDER", cls.llm_provider).lower(),
            llm_base_url=os.getenv("LLM_BASE_URL", cls.llm_base_url),
            llm_model=os.getenv("LLM_MODEL", cls.llm_model),
            llm_timeout_sec=float(os.getenv("LLM_TIMEOUT_SEC", str(cls.llm_timeout_sec))),
            log_level=os.getenv("LOG_LEVEL", cls.log_level).upper(),
        )
