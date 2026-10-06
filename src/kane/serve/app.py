"""FastAPI app exposing POST /v1/systemone and GET /v1/models.

There is no API key. If an ``Authorization`` header is sent, it is ignored.

With no weights loaded, the server still answers with a valid schema under the
checkpoint ids ``kane-untrained-local-text`` / ``kane-untrained-local-vision``.

Run::

    kane-serve --host 127.0.0.1 --port 8000
    # alternatively: python -m kane.serve
"""

from __future__ import annotations

import argparse
import os
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

from kane.serve.inference import produce_answers
from kane.serve.router import (
    TEXT_ALIAS,
    VISION_ALIAS,
    TEXT_RELEASE,
    VISION_RELEASE,
    LOCAL_TEXT_ID,
    LOCAL_VISION_ID,
    UnrecognizedModelError,
    choose_route,
)
from kane.serve.schemas import MAX_CONTEXT_TOKENS, approximate_token_count, check_question_map


def build_app() -> FastAPI:
    """Construct a new FastAPI app (handy for tests)."""
    api = FastAPI(title="Kane", version="0.1.0")

    @api.get("/healthz")
    async def health_check() -> dict[str, str]:
        return {"status": "ok"}

    @api.get("/v1/models")
    async def model_catalog() -> dict[str, list[dict[str, Any]]]:
        return {
            "models": [
                {
                    "name": TEXT_ALIAS,
                    "description": (
                        "Alias for the multilingual text checkpoint. "
                        "Resolves to a versioned id at request time "
                        "(untrained local until weights exist)."
                    ),
                    "release_date": "",
                },
                {
                    "name": VISION_ALIAS,
                    "description": (
                        "Alias for the text+image checkpoint. "
                        "Resolves to a versioned id at request time "
                        "(untrained local until weights exist)."
                    ),
                    "release_date": "",
                },
                {
                    "name": TEXT_RELEASE,
                    "description": (
                        "Design-target multilingual text checkpoint (~1B). "
                        "Unreleased; served as untrained local until weights exist."
                    ),
                    "release_date": "",
                },
                {
                    "name": VISION_RELEASE,
                    "description": (
                        "Design-target text+image checkpoint (shared text tower). "
                        "Unreleased; served as untrained local until weights exist."
                    ),
                    "release_date": "",
                },
                {
                    "name": LOCAL_TEXT_ID,
                    "description": (
                        "Local untrained stub/smoke path for text requests. "
                        "Returns valid noul/choice/score schema without weights."
                    ),
                    "release_date": "",
                },
                {
                    "name": LOCAL_VISION_ID,
                    "description": (
                        "Local untrained stub/smoke path for image requests. "
                        "Returns valid noul/choice/score schema without weights."
                    ),
                    "release_date": "",
                },
            ]
        }

    @api.post("/v1/systemone")
    async def decide(request: Request) -> JSONResponse:
        # No API key is required, so the Authorization header is deliberately ignored.
        try:
            request_body = await request.json()
        except Exception as exc:
            raise HTTPException(status_code=400, detail="invalid JSON body") from exc

        if not isinstance(request_body, dict):
            raise HTTPException(status_code=400, detail="body must be a JSON object")

        if "state" not in request_body:
            raise HTTPException(status_code=400, detail="state is required")
        if "questions" not in request_body:
            raise HTTPException(status_code=400, detail="questions is required")

        request_state = request_body["state"]
        requested_model = request_body.get("model")

        try:
            question_map = check_question_map(request_body["questions"])
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        token_count = approximate_token_count(request_state)
        if token_count > MAX_CONTEXT_TOKENS:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"context length {token_count} exceeds limit {MAX_CONTEXT_TOKENS}; "
                    "refused (not cropped)"
                ),
            )

        try:
            route_info = choose_route(requested_model=requested_model, request_state=request_state, weight_flags={})
        except UnrecognizedModelError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        checkpoint_id = route_info["checkpoint"]
        answer_map = produce_answers(request_state, question_map, checkpoint_id)

        response_body = {
            "model": checkpoint_id,
            "answers": answer_map,
            "routing": route_info,
            "usage": {
                "input_tokens": token_count,
                "output_tokens": len(answer_map),
            },
        }
        return JSONResponse(response_body)

    return api


# Module-level instance for ``uvicorn kane.serve.app:app``
app = build_app()


def serve_main(argv: list[str] | None = None) -> None:
    """Console entry point for ``kane-serve`` and ``python -m kane.serve``."""
    arg_parser = argparse.ArgumentParser(prog="kane-serve", description="Run the Kane HTTP server")
    arg_parser.add_argument(
        "--host",
        default=os.environ.get("KANE_HOST", "127.0.0.1"),
        help="Bind host (default 127.0.0.1; env KANE_HOST)",
    )
    arg_parser.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("KANE_PORT", "8000")),
        help="Bind port (default 8000; env KANE_PORT)",
    )
    parsed_args = arg_parser.parse_args(argv)

    try:
        import uvicorn
    except ImportError as exc:  # pragma: no cover
        raise SystemExit(
            "uvicorn is required to run kane-serve; pip install 'kane[serve]'"
        ) from exc

    uvicorn.run(app, host=parsed_args.host, port=parsed_args.port)


if __name__ == "__main__":
    serve_main()
