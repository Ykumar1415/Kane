"""Field-check router: explicit model, then images, then text. No pixel inspection."""

from __future__ import annotations

from typing import Any, Literal, Mapping

RouteReason = Literal["explicit", "images", "text"]

TEXT_RELEASE = "kane-1.0.0-text"
VISION_RELEASE = "kane-1.0.0-vision"
TEXT_ALIAS = "kane-text"
VISION_ALIAS = "kane-vision"

# Placeholder checkpoints served until real weights load; clearly marked untrained/local.
LOCAL_TEXT_ID = "kane-untrained-local-text"
LOCAL_VISION_ID = "kane-untrained-local-vision"

MODEL_ALIASES = {
    TEXT_ALIAS: TEXT_RELEASE,
    VISION_ALIAS: VISION_RELEASE,
}

RELEASE_IDS = frozenset({TEXT_RELEASE, VISION_RELEASE})
LOCAL_IDS = frozenset({LOCAL_TEXT_ID, LOCAL_VISION_ID})

# An explicit ``model`` must be in this set; anything else gives HTTP 400.
KNOWN_MODEL_IDS = frozenset(
    {
        TEXT_ALIAS,
        VISION_ALIAS,
        TEXT_RELEASE,
        VISION_RELEASE,
        LOCAL_TEXT_ID,
        LOCAL_VISION_ID,
    }
)


class UnrecognizedModelError(ValueError):
    """Raised when the caller passes an explicit model id outside :data:`KNOWN_MODEL_IDS`."""


def has_image_payload(request_state: Any) -> bool:
    """Return True iff ``state`` has a non-empty ``images`` field (field check only)."""
    if isinstance(request_state, Mapping):
        images = request_state.get("images")
        if images is None:
            return False
        if isinstance(images, (list, tuple)):
            return len(images) > 0
        return True
    return False


def choose_route(
    *,
    requested_model: str | None,
    request_state: Any,
    weight_flags: Mapping[str, bool] | None = None,
) -> dict[str, Any]:
    """Choose the checkpoint id and routing reason.

    Until weights exist, aliases and design ids resolve to the matching
    untrained local id. ``reason`` stays ``explicit`` when the caller sets
    ``model``; unresolved aliases are recorded on the routing object.

    Raises
    ------
    UnrecognizedModelError
        If ``model`` is non-empty and not in :data:`KNOWN_MODEL_IDS`.
    """
    weight_flags = weight_flags or {}

    def has_weights_for(release_id: str) -> bool:
        return bool(weight_flags.get(release_id))

    def served_checkpoint_for(release_id: str) -> str:
        if has_weights_for(release_id):
            return release_id
        return LOCAL_VISION_ID if "vision" in release_id else LOCAL_TEXT_ID

    route_info: dict[str, Any] = {}

    if requested_model is not None and str(requested_model).strip() != "":
        requested_id = str(requested_model).strip()
        route_reason: RouteReason = "explicit"
        route_info["reason"] = route_reason
        route_info["requested"] = requested_id

        if requested_id not in KNOWN_MODEL_IDS:
            raise UnrecognizedModelError(
                f"unknown model id {requested_id!r}; "
                f"allowed: {', '.join(sorted(KNOWN_MODEL_IDS))}"
            )

        if requested_id in MODEL_ALIASES:
            design_id = MODEL_ALIASES[requested_id]
            route_info["alias"] = requested_id
            if not has_weights_for(design_id):
                route_info["alias_unresolved"] = True
                route_info["note"] = (
                    f"alias {requested_id!r} unresolved until weights exist; "
                    f"serving untrained local"
                )
            checkpoint = served_checkpoint_for(design_id)
            route_info["checkpoint"] = checkpoint
            route_info["design_id"] = design_id
            return route_info

        if requested_id in RELEASE_IDS:
            if not has_weights_for(requested_id):
                route_info["note"] = (
                    f"design id {requested_id!r} has no weights; serving untrained local"
                )
            route_info["checkpoint"] = served_checkpoint_for(requested_id)
            route_info["design_id"] = requested_id
            return route_info

        # Local untrained ids pass through as-is
        route_info["checkpoint"] = requested_id
        return route_info

    if has_image_payload(request_state):
        route_info["reason"] = "images"
        design_id = VISION_RELEASE
        route_info["design_id"] = design_id
        route_info["checkpoint"] = served_checkpoint_for(design_id)
        if not has_weights_for(design_id):
            route_info["note"] = "no vision weights; serving untrained local"
        return route_info

    route_info["reason"] = "text"
    design_id = TEXT_RELEASE
    route_info["design_id"] = design_id
    route_info["checkpoint"] = served_checkpoint_for(design_id)
    if not has_weights_for(design_id):
        route_info["note"] = "no text weights; serving untrained local"
    return route_info
