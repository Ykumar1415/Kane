"""HTTP client for a Kane server or another TypeSafe-compatible system-one server."""

from __future__ import annotations

from typing import Any, Literal, Mapping, NotRequired, TypedDict

try:
    import httpx
except ImportError:  # pragma: no cover - httpx is in core deps
    httpx = None  # type: ignore[assignment]


class NoulAnswer(TypedDict):
    type: Literal["noul"]
    noul: float


class ChoiceAnswer(TypedDict):
    type: Literal["choice"]
    choice: str
    probabilities: dict[str, float]
    confidence: float


class ScoreAnswer(TypedDict):
    type: Literal["score"]
    score: float
    legend: list[Any]
    probabilities: dict[str, float]
    confidence: float


Answer = NoulAnswer | ChoiceAnswer | ScoreAnswer


class Routing(TypedDict):
    checkpoint: str
    reason: Literal["explicit", "images", "text"]
    design_id: NotRequired[str]
    alias: NotRequired[str]
    alias_unresolved: NotRequired[bool]
    requested: NotRequired[str]
    note: NotRequired[str]


class Usage(TypedDict):
    input_tokens: int
    output_tokens: int


class SystemOneResult(TypedDict):
    model: str
    answers: dict[str, Answer]
    routing: Routing
    usage: Usage


class ModelCard(TypedDict):
    name: str
    description: str
    release_date: str
    aliases: NotRequired[list[str]]
    status: NotRequired[str]


class KaneClient:
    """Minimal Python client for ``systemone`` and ``models``.

    Parameters
    ----------
    server_url:
        Server root, e.g. ``http://127.0.0.1:8000``.
        ``KaneClient(server_url)`` is enough; no API key is required.
    token:
        Optional Bearer token. When ``None`` (default), no ``Authorization``
        header is sent. The current Kane server ignores the header either way.
    timeout:
        Request timeout in seconds.
    transport:
        Optional ``httpx`` transport (used in tests with ``ASGITransport`` /
        ``MockTransport``).
    """

    def __init__(
        self,
        server_url: str,
        token: str | None = None,
        *,
        timeout: float = 30.0,
        transport: Any | None = None,
    ) -> None:
        if httpx is None:
            raise ImportError(
                "httpx is required for kane.client.Client; "
                "install the kane package (core dependency)"
            )
        self.server_url = server_url.rstrip("/") + "/"
        self.token = token
        request_headers: dict[str, str] = {"Content-Type": "application/json"}
        if token:  # omit Authorization when the token is None or empty
            request_headers["Authorization"] = f"Bearer {token}"
        self._client = httpx.Client(
            base_url=self.server_url,
            headers=request_headers,
            timeout=timeout,
            transport=transport,
        )

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> KaneClient:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def decide(
        self,
        *,
        request_state: Any,
        question_map: Mapping[str, Any],
        requested_model: str | None = None,
    ) -> SystemOneResult:
        """Send a POST to /v1/systemone."""
        payload: dict[str, Any] = {"state": request_state, "questions": dict(question_map)}
        if requested_model is not None:
            payload["model"] = requested_model
        reply = self._client.post("/v1/systemone", json=payload)
        reply.raise_for_status()
        return reply.json()  # type: ignore[return-value]

    def list_models(self) -> list[ModelCard]:
        """Send a GET to /v1/models.

        The server returns ``{"models": [...]}``. This method returns the
        inner list for convenience, not the wrapping object.
        """
        reply = self._client.get("/v1/models")
        reply.raise_for_status()
        payload_data = reply.json()
        if isinstance(payload_data, dict) and "models" in payload_data:
            list_models = payload_data["models"]
            if not isinstance(list_models, list):
                raise TypeError("GET /v1/models: 'models' must be a JSON list")
            return list_models  # type: ignore[return-value]
        if isinstance(payload_data, list):
            # Support legacy servers that return a bare list
            return payload_data  # type: ignore[return-value]
        raise TypeError("GET /v1/models expected {\"models\": [...]} or a JSON list")
