from __future__ import annotations

import logging
import uuid

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from eligibility_agent.security.pii_redactor import redact_text

logger = logging.getLogger("eligibility.errors")


def register_exception_handlers(app: FastAPI) -> None:
    """
    Production-safe FastAPI exception handlers:
    1. Strips Pydantic v2 'input' echo on 422 and redacts error messages.
    2. Registers on StarletteHTTPException so both FastAPI and Starlette errors are covered.
    3. Catch-all 500 emits only an opaque correlation_id (no stack traces, SQL, or paths).
    """

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        correlation_id = str(uuid.uuid4())
        safe_details = []
        for err in exc.errors():
            msg, _ = redact_text(str(err.get("msg", "Invalid value")))
            safe_loc = [
                redact_text(item)[0] if isinstance(item, str) else item
                for item in err.get("loc", [])
            ]
            safe_details.append(
                {
                    "loc": safe_loc,
                    "msg": msg,
                    "type": err.get("type", "validation_error"),
                }
            )
        logger.warning(
            "Validation failed [%s] path=%s error_count=%d",
            correlation_id,
            request.url.path,
            len(safe_details),
        )
        return JSONResponse(
            status_code=422,
            content={
                "error": "validation_error",
                "message": "Request payload failed validation.",
                "details": safe_details,
                "correlation_id": correlation_id,
            },
        )

    @app.exception_handler(StarletteHTTPException)
    async def http_exception_handler(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        correlation_id = str(uuid.uuid4())
        raw_detail = exc.detail if isinstance(exc.detail, str) else "Request error"
        safe_detail, _ = redact_text(raw_detail)
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "error": "http_error",
                "message": safe_detail,
                "correlation_id": correlation_id,
            },
            headers=getattr(exc, "headers", None),
        )

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        correlation_id = str(uuid.uuid4())
        logger.error(
            "Unhandled server error [%s] path=%s",
            correlation_id,
            request.url.path,
            exc_info=True,
        )
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={
                "error": "internal_server_error",
                "message": "An unexpected error occurred. Reference the correlation_id for support.",
                "correlation_id": correlation_id,
            },
        )
