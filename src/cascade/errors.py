"""领域错误 → HTTP 语义映射。

业务代码只抛这些异常，API 层统一翻译，避免错误码散落在各模块。
"""

from __future__ import annotations

from typing import Any


class CascadeError(Exception):
    status = 400
    code = "bad_request"

    def __init__(self, message: str, *, code: str | None = None, status: int | None = None,
                 detail: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.message = message
        if code:
            self.code = code
        if status:
            self.status = status
        self.detail = detail or {}

    def to_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"error": {"code": self.code, "message": self.message}}
        if self.detail:
            payload["error"]["detail"] = self.detail
        return payload


class ValidationFailed(CascadeError):
    status = 422
    code = "validation_failed"


class NotFound(CascadeError):
    status = 404
    code = "not_found"


class Unauthorized(CascadeError):
    status = 401
    code = "unauthorized"


class Forbidden(CascadeError):
    status = 403
    code = "forbidden"


class Conflict(CascadeError):
    status = 409
    code = "conflict"


class TooManyRequests(CascadeError):
    status = 429
    code = "rate_limited"


class Unavailable(CascadeError):
    status = 503
    code = "unavailable"


class ModelUnavailable(Unavailable):
    code = "model_unavailable"
