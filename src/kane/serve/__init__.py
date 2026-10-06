"""Local HTTP serving surface for Kane (TypeSafe-compatible /v1/systemone)."""

from __future__ import annotations

from kane.serve.app import app, build_app, serve_main

__all__ = ["app", "build_app", "serve_main"]
