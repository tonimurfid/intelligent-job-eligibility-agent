from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from eligibility_agent import __version__
from eligibility_agent.api.error_handlers import register_exception_handlers
from eligibility_agent.api.routes import router
from eligibility_agent.config import Settings
from eligibility_agent.llm.enricher import build_enricher
from eligibility_agent.security.safe_logging import configure_safe_logging
from eligibility_agent.storage.database import create_connection, init_database
from eligibility_agent.workflow.orchestrator import JobEligibilityOrchestrator


def create_app(settings: Settings | None = None) -> FastAPI:
    cfg = settings or Settings.from_env()
    configure_safe_logging(cfg.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        conn = create_connection(cfg.db_path)
        init_database(conn, cfg)
        app.state.settings = cfg
        app.state.db_conn = conn
        app.state.orchestrator = JobEligibilityOrchestrator(enricher=build_enricher(cfg))
        try:
            yield
        finally:
            conn.close()

    app = FastAPI(
        title="Intelligent Job Eligibility Agent",
        description=(
            "Zero-cost, deterministic 5-stage agentic workflow for explainable job eligibility "
            "evaluation with hard-gate verification, prompt-injection defense, PII redaction, "
            "and tenant-scoped SQLite WAL persistence."
        ),
        version=__version__,
        debug=False,
        lifespan=lifespan,
    )
    register_exception_handlers(app)
    app.include_router(router)
    return app


app = create_app()
