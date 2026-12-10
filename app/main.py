"""FastAPI application. Run: uvicorn app.main:app"""
from __future__ import annotations

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.api.routes.prediction import STATUS_BY_EXCEPTION, router
from app.core.exceptions import ArtifactError, SunMapError
from app.core.logging import get_logger, setup_logging
from app.models.model_loader import get_bundle

setup_logging()
log = get_logger(__name__)


def _error(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": {"code": code, "message": message}})


def create_app() -> FastAPI:
    app = FastAPI(title="SunMap Syria API", version="1.0.0")
    app.include_router(router)

    @app.on_event("startup")
    def _warm() -> None:   # load artifacts once; never train
        try:
            get_bundle()
        except ArtifactError as exc:
            log.error("Model artifacts unavailable at startup: %s", exc)

    @app.exception_handler(SunMapError)
    async def _domain(_: Request, exc: SunMapError):
        status = next((s for t, s in STATUS_BY_EXCEPTION.items() if type(exc) is t), 400)
        return _error(status, exc.code, str(exc))

    @app.exception_handler(RequestValidationError)
    async def _validation(_: Request, exc: RequestValidationError):
        msg = "; ".join(f"{'.'.join(str(x) for x in e['loc'][1:])}: {e['msg']}" for e in exc.errors())
        return _error(422, "invalid_input", msg)

    @app.exception_handler(Exception)
    async def _unexpected(_: Request, exc: Exception):
        log.exception("Unhandled error")
        return _error(500, "internal_error", "Internal server error.")

    return app


app = create_app()