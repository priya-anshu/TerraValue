"""Integration tests for the TerraValue FastAPI application."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

import app.main as app_main


class DummyPredictor:
    """Minimal predictor stub used to isolate API behavior in tests."""

    version = "v-test"
    model_name = "DummyGradientBoostingRegressor"

    def predict(self, raw_input: dict[str, object]) -> dict[str, object]:
        """Return a deterministic prediction payload."""

        allowed_locations = {"City Center", "Rural", "Suburb"}
        allowed_property_types = {"Apartment", "House", "Villa"}

        if raw_input["location"] not in allowed_locations:
            raise ValueError("location must be one of: City Center, Rural, Suburb.")
        if raw_input["property_type"] not in allowed_property_types:
            raise ValueError("property_type must be one of: Apartment, House, Villa.")

        assert raw_input["area"] == 2400.0
        assert raw_input["bedrooms"] == 3
        assert raw_input["bathrooms"] == 2
        assert raw_input["age"] == 8
        assert raw_input["location"] == "Suburb"
        assert raw_input["property_type"] == "House"
        return {
            "predicted_price": 24500000.0,
            "confidence_interval": {
                "lower_bound": 22050000.0,
                "upper_bound": 26950000.0,
                "confidence_margin": 0.10,
            },
            "model_version": self.version,
            "model_name": self.model_name,
        }


@pytest.fixture()
def client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    """Create a test client with a stubbed global predictor."""

    monkeypatch.setattr(app_main, "PREDICTOR", DummyPredictor())
    monkeypatch.setattr(app_main, "PREDICTOR_STARTUP_ERROR", None)
    monkeypatch.setattr(
        app_main,
        "LOCATION_OPTIONS",
        ["City Center", "Rural", "Suburb"],
    )
    monkeypatch.setattr(
        app_main,
        "PROPERTY_TYPE_OPTIONS",
        ["Apartment", "House", "Villa"],
    )
    monkeypatch.setattr(
        app_main,
        "INPUT_CONSTRAINTS",
        {
            "area": {"min": 520.0, "max": 4999.0},
            "bedrooms": {"min": 1, "max": 5},
            "bathrooms": {"min": 1, "max": 3},
            "age": {"min": 0, "max": 49},
        },
    )

    with TestClient(app_main.app) as test_client:
        yield test_client


def test_root_endpoint_renders_html_template(client: TestClient) -> None:
    """The root page should render the TerraValue web interface successfully."""

    response = client.get("/")

    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "TerraValue: Property Valuation Engine" in response.text
    assert "Enter Property Details" in response.text


def test_predict_endpoint_returns_prediction_for_valid_payload(
    client: TestClient,
) -> None:
    """A valid request should return a prediction and confidence interval."""

    payload = {
        "area": 2400,
        "bedrooms": 3,
        "bathrooms": 2,
        "age": 8,
        "location": "Suburb",
        "property_type": "House",
    }

    response = client.post("/predict", json=payload)
    response_body = response.json()

    assert response.status_code == 200
    assert response_body["predicted_price"] == pytest.approx(24500000.0)
    assert response_body["model_version"] == "v-test"
    assert response_body["model_name"] == "DummyGradientBoostingRegressor"
    assert response_body["confidence_interval"]["confidence_margin"] == pytest.approx(0.10)
    assert (
        response_body["confidence_interval"]["lower_bound"]
        < response_body["predicted_price"]
        < response_body["confidence_interval"]["upper_bound"]
    )


@pytest.mark.parametrize(
    ("payload", "expected_field"),
    [
        (
            {
                "bedrooms": 3,
                "bathrooms": 2,
                "age": 8,
                "location": "Suburb",
                "property_type": "House",
            },
            "area",
        ),
        (
            {
                "area": "large",
                "bedrooms": 3,
                "bathrooms": 2,
                "age": 8,
                "location": "Suburb",
                "property_type": "House",
            },
            "area",
        ),
        (
            {
                "area": 2400,
                "bedrooms": 0,
                "bathrooms": 2,
                "age": 8,
                "location": "Suburb",
                "property_type": "House",
            },
            "bedrooms",
        ),
        (
            {
                "area": 100000,
                "bedrooms": 3,
                "bathrooms": 2,
                "age": 8,
                "location": "Suburb",
                "property_type": "House",
            },
            "area",
        ),
    ],
)
def test_predict_endpoint_rejects_invalid_payloads(
    client: TestClient,
    payload: dict[str, object],
    expected_field: str,
) -> None:
    """Invalid input payloads should trigger FastAPI validation errors."""

    response = client.post("/predict", json=payload)
    response_body = response.json()

    assert response.status_code == 422
    assert isinstance(response_body["detail"], list)
    assert any(
        expected_field in " ".join(str(part).lower() for part in error.get("loc", []))
        for error in response_body["detail"]
    )


def test_predict_endpoint_rejects_unknown_category_values(
    client: TestClient,
) -> None:
    """Unknown categorical values should be rejected by the predictor layer."""

    payload = {
        "area": 2400,
        "bedrooms": 3,
        "bathrooms": 2,
        "age": 8,
        "location": "Beachfront",
        "property_type": "House",
    }

    response = client.post("/predict", json=payload)
    response_body = response.json()

    assert response.status_code == 422
    assert response_body["detail"] == "location must be one of: City Center, Rural, Suburb."
