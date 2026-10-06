"""In-process FastAPI coverage for the Python client, with no network access."""

from __future__ import annotations

import httpx
import pytest
from fastapi.testclient import TestClient

from kane.client import KaneClient
from kane.presets import safety_guard_questions, content_moderation_questions, support_triage_questions
from kane.serve.app import build_app
from kane.serve.router import LOCAL_TEXT_ID


def build_asgi_client(token: str | None = None) -> KaneClient:
    """Connect KaneClient to a synchronous FastAPI TestClient through MockTransport, keeping all traffic local."""
    asgi_app = build_app()
    starlette_client = TestClient(asgi_app)

    def handler(request: httpx.Request) -> httpx.Response:
        response = starlette_client.request(
            request.method,
            request.url.path,
            content=request.content,
            headers={
                k: v
                for k, v in request.headers.items()
                if k.lower() != "host"
            },
        )
        return httpx.Response(
            status_code=response.status_code,
            headers=response.headers,
            content=response.content,
            request=request,
        )

    return KaneClient("http://test", token, transport=httpx.MockTransport(handler))


@pytest.fixture()
def client() -> KaneClient:
    return build_asgi_client(None)


def test_check_client_systemone(client: KaneClient) -> None:
    result = client.decide(
        request_state="refund ticket",
        question_map={
            "billing": {
                "type": "choice",
                "instructions": "dept",
                "criteria": {"billing": None, "tech": None},
            }
        },
    )
    assert result["routing"]["checkpoint"] == LOCAL_TEXT_ID
    assert result["model"] == LOCAL_TEXT_ID
    assert result["answers"]["billing"]["type"] == "choice"
    assert "confidence" in result["answers"]["billing"]
    assert "usage" in result
    client.close()


def test_check_client_models_returns_list(client: KaneClient) -> None:
    model_list = client.list_models()
    assert isinstance(model_list, list)
    model_names = {model_card["name"] for model_card in model_list}
    assert LOCAL_TEXT_ID in model_names
    assert "kane-text" in model_names
    assert "kane-vision" in model_names
    for model_card in model_list:
        assert "release_date" in model_card
    client.close()


def test_check_client_base_url_only_no_auth_header() -> None:
    """A KaneClient created with only a base URL sends no Authorization header when token is None."""
    seen_headers: dict[str, str | None] = {"authorization": None}

    def handler(request: httpx.Request) -> httpx.Response:
        seen_headers["authorization"] = request.headers.get("authorization")
        return httpx.Response(
            200,
            json={"models": [{"name": "kane-text", "description": "", "release_date": ""}]},
            request=request,
        )

    with KaneClient("http://example.test", transport=httpx.MockTransport(handler)) as client:
        client.list_models()
    assert seen_headers["authorization"] is None


def test_check_client_optional_api_key_sends_bearer() -> None:
    seen_headers: dict[str, str | None] = {"authorization": None}

    def handler(request: httpx.Request) -> httpx.Response:
        seen_headers["authorization"] = request.headers.get("authorization")
        return httpx.Response(
            200,
            json={"models": []},
            request=request,
        )

    with KaneClient(
        "http://example.test",
        token="secret",
        transport=httpx.MockTransport(handler),
    ) as client:
        client.list_models()
    assert seen_headers["authorization"] == "Bearer secret"


def test_check_client_with_asgi_and_ignored_key() -> None:
    client = build_asgi_client("ignored-key")
    result = client.decide(
        request_state="ok",
        question_map={"n": {"type": "noul", "instructions": "?"}},
    )
    assert result["answers"]["n"]["type"] == "noul"
    client.close()


def test_check_presets_editable_maps() -> None:
    for factory in (support_triage_questions, safety_guard_questions, content_moderation_questions):
        question_map = factory()
        assert isinstance(question_map, dict)
        assert len(question_map) >= 1
        types = {q["type"] for q in question_map.values()}
        assert types <= {"noul", "choice", "score"}
        # Mutation must stay local to this call and not affect the next one.
        first_key = next(iter(question_map))
        question_map[first_key]["instructions"] = "mutated"
        fresh_map = factory()
        assert fresh_map[first_key]["instructions"] != "mutated"


def test_check_client_export() -> None:
    import kane

    assert kane.__version__ == "0.1.0"
    assert kane.Client is KaneClient


def test_check_serve_main_exported() -> None:
    from kane.serve import serve_main

    assert callable(serve_main)
