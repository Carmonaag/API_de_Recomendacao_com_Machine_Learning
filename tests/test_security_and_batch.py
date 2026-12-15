from unittest.mock import patch

from fastapi.testclient import TestClient

from app.api.v1.endpoints.recommendations import build_cache_key
from app.main import app, init_db
from app.schemas.recommendation import RecommendationFilters, RecommendationRequest

init_db()
client = TestClient(app)


def test_health_reports_healthy_db():
    resp = client.get("/health")
    assert resp.status_code == 200
    payload = resp.json()
    assert payload["db_status"] == "healthy"
    assert payload["status"] == "healthy"
    assert payload["model_loaded"] is True
    assert isinstance(payload["cache_connected"], bool)


def test_model_evaluate_rejects_path_traversal():
    resp = client.get("/api/v1/models/bad..id/evaluate")
    assert resp.status_code == 400


def test_model_evaluate_missing_valid_id_returns_404():
    resp = client.get("/api/v1/models/nonexistent_model_v1/evaluate")
    assert resp.status_code == 404


def test_cache_key_includes_filters():
    req_plain = RecommendationRequest(n_items=5, strategy="hybrid")
    req_filtered = RecommendationRequest(
        n_items=5,
        strategy="hybrid",
        filters=RecommendationFilters(category="electronics"),
    )
    assert build_cache_key("user1", req_plain) != build_cache_key("user1", req_filtered)


@patch("app.api.v1.endpoints.recommendations.get_from_cache", return_value=None)
@patch("app.api.v1.endpoints.recommendations.set_to_cache")
def test_batch_recommendations_endpoint(mock_set, mock_get):
    resp = client.post(
        "/api/v1/recommendations/batch",
        json={"user_ids": ["user1", "user2"], "n_items": 3, "strategy": "hybrid"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["total_users"] == 2
    assert set(data["results"].keys()) == {"user1", "user2"}
    assert len(data["results"]["user1"]["recommendations"]) <= 3
