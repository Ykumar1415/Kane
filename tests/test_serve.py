"""Tests for HTTP schemas, routing, and validation without a GPU or API key."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from kane.serve.app import build_app
from kane.serve.confidence import certainty
from kane.serve.router import LOCAL_TEXT_ID, LOCAL_VISION_ID


@pytest.fixture()
def http_client() -> TestClient:
    return TestClient(build_app())


def test_check_empty_questions_400(http_client: TestClient) -> None:
    response = http_client.post(
        "/v1/systemone",
        json={"state": "hello", "questions": {}},
    )
    assert response.status_code == 400


def test_check_choice_one_option_400(http_client: TestClient) -> None:
    response = http_client.post(
        "/v1/systemone",
        json={
            "state": "hello",
            "questions": {
                "dept": {
                    "type": "choice",
                    "instructions": "Which?",
                    "criteria": {"only": "one"},
                }
            },
        },
    )
    assert response.status_code == 400


def test_check_noul_affirmative_vs_opposite_state(http_client: TestClient) -> None:
    question_map = {"ok": {"type": "noul", "instructions": "Is the outcome positive?"}}
    positive_response = http_client.post(
        "/v1/systemone",
        json={
            "state": {
                "text": "Payment succeeded. Customer confirmed delivery and thanked support."
            },
            "questions": question_map,
        },
    )
    negative_response = http_client.post(
        "/v1/systemone",
        json={
            "state": {
                "text": "Payment failed. Customer reports missing package and is furious."
            },
            "questions": question_map,
        },
    )
    assert positive_response.status_code == 200, positive_response.text
    assert negative_response.status_code == 200, negative_response.text
    positive_noul = positive_response.json()["answers"]["ok"]["noul"]
    negative_noul = negative_response.json()["answers"]["ok"]["noul"]
    assert positive_response.json()["answers"]["ok"]["type"] == "noul"
    assert 0.0 <= positive_noul <= 1.0
    assert 0.0 <= negative_noul <= 1.0
    assert positive_noul != negative_noul


def test_check_images_field_routes_vision_else_text(http_client: TestClient) -> None:
    question_map = {"signed": {"type": "noul", "instructions": "signed?"}}
    image_response = http_client.post(
        "/v1/systemone",
        json={
            "state": {"text": "invoice", "images": ["fake-bytes"]},
            "questions": question_map,
        },
    )
    text_response = http_client.post(
        "/v1/systemone",
        json={
            "state": {"text": "invoice"},
            "questions": question_map,
        },
    )
    assert image_response.status_code == 200
    assert text_response.status_code == 200
    assert image_response.json()["routing"]["reason"] == "images"
    assert image_response.json()["routing"]["checkpoint"] == LOCAL_VISION_ID
    assert image_response.json()["model"] == LOCAL_VISION_ID
    assert text_response.json()["routing"]["reason"] == "text"
    assert text_response.json()["routing"]["checkpoint"] == LOCAL_TEXT_ID
    assert text_response.json()["model"] == LOCAL_TEXT_ID


def test_check_unknown_model_jev_latest_400(http_client: TestClient) -> None:
    response = http_client.post(
        "/v1/systemone",
        json={
            "state": "plain",
            "model": "jev-latest",
            "questions": {"y": {"type": "noul", "instructions": "?"}},
        },
    )
    assert response.status_code == 400


def test_check_unknown_model_jev_version_400(http_client: TestClient) -> None:
    response = http_client.post(
        "/v1/systemone",
        json={
            "state": "plain",
            "model": "jev-1.13.0",
            "questions": {"y": {"type": "noul", "instructions": "?"}},
        },
    )
    assert response.status_code == 400


def test_check_models_object_shape(http_client: TestClient) -> None:
    response = http_client.get("/v1/models")
    assert response.status_code == 200
    request_body = response.json()
    assert isinstance(request_body, dict)
    assert "models" in request_body
    list_models = request_body["models"]
    assert isinstance(list_models, list)
    model_names = {model_card["name"] for model_card in list_models}
    assert "kane-text" in model_names
    assert "kane-vision" in model_names
    assert LOCAL_TEXT_ID in model_names
    for model_card in list_models:
        assert "name" in model_card
        assert "description" in model_card
        assert "release_date" in model_card


def test_check_authorization_bearer_still_200(http_client: TestClient) -> None:
    response = http_client.post(
        "/v1/systemone",
        headers={"Authorization": "Bearer anything"},
        json={
            "state": "hello",
            "questions": {"u": {"type": "noul", "instructions": "urgent?"}},
        },
    )
    assert response.status_code == 200


def test_check_no_authorization_still_200(http_client: TestClient) -> None:
    response = http_client.post(
        "/v1/systemone",
        json={
            "state": "hello",
            "questions": {"u": {"type": "noul", "instructions": "urgent?"}},
        },
    )
    assert response.status_code == 200
    response_body = response.json()
    assert "answers" in response_body
    assert "usage" in response_body
    assert "input_tokens" in response_body["usage"]
    assert "output_tokens" in response_body["usage"]
    assert response_body["model"] == LOCAL_TEXT_ID


def test_check_confidence_formula_known_values() -> None:
    # A uniform simplex gives 0; a point mass gives 1; k=4 with max=0.96 gives 0.947.
    assert certainty([0.25, 0.25, 0.25, 0.25]) == pytest.approx(0.0)
    assert certainty([1.0, 0.0, 0.0, 0.0]) == pytest.approx(1.0)
    assert certainty([0.96, 0.02, 0.01, 0.01]) == pytest.approx((4 * 0.96 - 1) / 3)


def test_check_systemone_noul_choice_score_schema(http_client: TestClient) -> None:
    request_body = {
        "state": "My refund failed for three days.",
        "questions": {
            "urgent": {"type": "noul", "instructions": "Is this urgent?"},
            "dept": {
                "type": "choice",
                "instructions": "Which team?",
                "criteria": {
                    "billing": "payments",
                    "technical": "bugs",
                    "sales": "pricing",
                },
            },
            "frustration": {
                "type": "score",
                "instructions": "Frustration",
                "criteria": ["Calm", "Frustrated", "Very angry"],
            },
        },
    }
    response = http_client.post("/v1/systemone", json=request_body)
    assert response.status_code == 200, response.text
    response_body = response.json()
    assert "answers" in response_body
    assert "routing" in response_body
    assert response_body["routing"]["reason"] == "text"
    assert response_body["routing"]["checkpoint"] == LOCAL_TEXT_ID
    assert response_body["model"] == LOCAL_TEXT_ID

    noul_answer = response_body["answers"]["urgent"]
    assert noul_answer["type"] == "noul"
    assert 0.0 <= noul_answer["noul"] <= 1.0
    assert "confidence" not in noul_answer

    choice_answer = response_body["answers"]["dept"]
    assert choice_answer["type"] == "choice"
    assert choice_answer["choice"] in choice_answer["probabilities"]
    probability_values = list(choice_answer["probabilities"].values())
    assert abs(sum(probability_values) - 1.0) < 1e-6
    assert "confidence" in choice_answer
    assert abs(choice_answer["confidence"] - certainty(probability_values)) < 1e-9

    score_answer = response_body["answers"]["frustration"]
    assert score_answer["type"] == "score"
    assert "legend" in score_answer and "probabilities" in score_answer
    assert isinstance(score_answer["legend"], list)
    assert score_answer["legend"] == ["Calm", "Frustrated", "Very angry"]
    assert "confidence" in score_answer
    score_probabilities = [score_answer["probabilities"][k] for k in sorted(score_answer["probabilities"], key=int)]
    assert abs(score_answer["confidence"] - certainty(score_probabilities)) < 1e-9


def test_check_router_explicit_alias_returns_versioned_model(http_client: TestClient) -> None:
    response = http_client.post(
        "/v1/systemone",
        json={
            "state": "plain text",
            "model": "kane-vision",
            "questions": {"y": {"type": "noul", "instructions": "yes?"}},
        },
    )
    assert response.status_code == 200
    response_body = response.json()
    routing = response_body["routing"]
    assert routing["reason"] == "explicit"
    assert routing["checkpoint"] == LOCAL_VISION_ID
    assert routing.get("alias_unresolved") is True
    assert response_body["model"] == LOCAL_VISION_ID


def test_check_context_refuse_not_crop(http_client: TestClient) -> None:
    # About 40k characters of padding pushes the char/4 estimate past 32768.
    oversized_state = "x" * 140_000
    response = http_client.post(
        "/v1/systemone",
        json={
            "state": oversized_state,
            "questions": {"a": {"type": "noul", "instructions": "?"}},
        },
    )
    assert response.status_code == 400
    assert "refused" in response.json()["detail"].lower()


def test_check_score_not_list_400(http_client: TestClient) -> None:
    response = http_client.post(
        "/v1/systemone",
        json={
            "state": "x",
            "questions": {
                "s": {
                    "type": "score",
                    "instructions": "lvl",
                    "criteria": {"a": "b"},
                }
            },
        },
    )
    assert response.status_code == 400


def test_check_models_get_with_auth_header_200(http_client: TestClient) -> None:
    response = http_client.get("/v1/models", headers={"Authorization": "Bearer ignored"})
    assert response.status_code == 200
    assert "models" in response.json()
