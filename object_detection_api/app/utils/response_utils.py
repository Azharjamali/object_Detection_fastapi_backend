"""Standardized API response helpers."""

from __future__ import annotations

from typing import Any

from fastapi.responses import JSONResponse


def success_response(
    data: Any,
    message: str = "Success",
    status_code: int = 200,
) -> JSONResponse:
    """Return a standardized success JSON response."""
    return JSONResponse(
        status_code=status_code,
        content={"success": True, "message": message, "data": data},
    )


def error_response(
    message: str,
    status_code: int = 400,
    errors: list[dict[str, Any]] | None = None,
) -> JSONResponse:
    """Return a standardized error JSON response."""
    content: dict[str, Any] = {
        "success": False,
        "message": message,
        "errors": errors or [],
    }
    return JSONResponse(status_code=status_code, content=content)
