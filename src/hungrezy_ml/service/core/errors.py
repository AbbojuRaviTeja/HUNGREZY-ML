"""Error types and the JSON error shape. Internal details (stack traces, file paths, model
internals) never reach the client: unexpected errors become a generic 500 with the request
id, and the full trace goes to the log."""

from __future__ import annotations

import logging

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

log = logging.getLogger("hungrezy.service")


class ServiceError(Exception):
    status_code = 500
    code = "internal_error"

    def __init__(self, message: str = "internal error") -> None:
        super().__init__(message)
        self.message = message


class ModelUnavailableError(ServiceError):
    status_code = 503
    code = "model_unavailable"


class UnknownRestaurantError(ServiceError, KeyError):
    status_code = 404
    code = "unknown_restaurant"

    def __init__(self, business_id: str = "") -> None:
        ServiceError.__init__(self, "unknown restaurant")
        self.business_id = business_id

    def __str__(self) -> str:  # KeyError would quote the args
        return self.message


class UnknownCuisineError(ServiceError, KeyError):
    status_code = 404
    code = "unknown_cuisine"

    def __str__(self) -> str:
        return self.message


class RepositoryUnavailableError(ServiceError):
    """A backing store the request needs is down (and there is no safe fallback)."""

    status_code = 503
    code = "dependency_unavailable"


def _body(request: Request, code: str, message: str, details=None) -> dict:
    out = {"error": {"code": code, "message": message}}
    rid = getattr(request.state, "request_id", None)
    if rid:
        out["error"]["request_id"] = rid
    if details is not None:
        out["error"]["details"] = details
    # `detail` too, so clients written against FastAPI's default shape keep working
    out["detail"] = details if details is not None else message
    return out


def install(app: FastAPI) -> None:
    @app.exception_handler(ServiceError)
    async def _service_error(request: Request, exc: ServiceError):
        return JSONResponse(_body(request, exc.code, exc.message), status_code=exc.status_code)

    @app.exception_handler(HTTPException)
    async def _http_error(request: Request, exc: HTTPException):
        code = {
            401: "unauthorized",
            404: "not_found",
            422: "invalid_request",
            429: "rate_limited",
            503: "unavailable",
        }.get(exc.status_code, "http_error")
        return JSONResponse(
            _body(request, code, str(exc.detail)),
            status_code=exc.status_code,
            headers=getattr(exc, "headers", None),
        )

    @app.exception_handler(RequestValidationError)
    async def _validation_error(request: Request, exc: RequestValidationError):
        # Field locations and messages only: input values are not echoed back.
        details = [
            {"loc": list(e.get("loc", ())), "msg": e.get("msg", ""), "type": e.get("type", "")}
            for e in exc.errors()
        ]
        return JSONResponse(
            _body(request, "invalid_request", "request validation failed", details),
            status_code=422,
        )

    @app.exception_handler(Exception)
    async def _unexpected(request: Request, exc: Exception):
        log.exception(
            "unhandled error", extra={"request_id": getattr(request.state, "request_id", None)}
        )
        # Starlette runs this handler outside the request middleware, so set the id here.
        rid = getattr(request.state, "request_id", None)
        return JSONResponse(
            _body(request, "internal_error", "internal error"),
            status_code=500,
            headers={"X-Request-ID": rid} if rid else None,
        )
