"""FastAPI application for serving house price predictions."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException, Request, status
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

try:
    from pydantic import ConfigDict, field_validator

    PYDANTIC_V2 = True
except ImportError:  # pragma: no cover - depends on installed pydantic version.
    from pydantic import validator

    ConfigDict = None
    PYDANTIC_V2 = False

from src.data_preprocessing import HouseDataPreprocessor
from src.model_inference import HousePricePredictor

LOGGER = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
TEMPLATES = Jinja2Templates(directory=str(PROJECT_ROOT / "app" / "templates"))
DEFAULT_LOCATION_OPTIONS = ["City Center", "Rural", "Suburb"]
DEFAULT_PROPERTY_TYPE_OPTIONS = ["Apartment", "House", "Villa"]
DEFAULT_INPUT_CONSTRAINTS = {
    "area": {"min": 1.0, "max": 10000.0},
    "bedrooms": {"min": 1, "max": 10},
    "bathrooms": {"min": 1, "max": 10},
    "age": {"min": 0, "max": 100},
}


def _build_unavailable_error_message() -> str:
    """Create a user-safe startup error message for API responses."""

    return (
        "Prediction service is unavailable because the model artifacts could not be loaded. "
        "Verify that the Phase 1 training artifacts exist in the models directory."
    )


def _load_predictor() -> tuple[HousePricePredictor | None, Exception | None]:
    """Instantiate the global predictor during application startup."""

    try:
        predictor = HousePricePredictor(model_dir=PROJECT_ROOT / "models")
        LOGGER.info(
            "Loaded prediction artifacts successfully. Model=%s Version=%s",
            predictor.model_name,
            predictor.version,
        )
        return predictor, None
    except Exception as exc:  # pragma: no cover - depends on runtime filesystem state.
        LOGGER.exception("Failed to load prediction artifacts during app startup.")
        return None, exc


def _extract_feature_options_from_predictor(
    predictor: HousePricePredictor,
) -> tuple[list[str], list[str]]:
    """Read categorical feature values from the fitted encoder."""

    categorical_transformer = predictor.preprocessor.named_transformers_["categorical"]
    encoder = categorical_transformer.named_steps["encoder"]
    categories = encoder.categories_

    if len(categories) < 2:
        raise RuntimeError("Categorical encoder did not expose both feature categories.")

    location_options = sorted(str(value) for value in categories[0])
    property_type_options = sorted(str(value) for value in categories[1])
    return location_options, property_type_options


def _load_feature_options_from_dataset() -> tuple[list[str], list[str]]:
    """Load dropdown options from the underlying training dataset."""

    preprocessor = HouseDataPreprocessor()
    candidate_paths = [
        PROJECT_ROOT / "data" / "house_prices.csv",
        PROJECT_ROOT / "data" / "house_prediction.csv",
        PROJECT_ROOT / "dataset" / "house_prices.csv",
        PROJECT_ROOT / "dataset" / "house_prediction.csv",
    ]

    for candidate_path in candidate_paths:
        if not candidate_path.exists():
            continue

        dataset = pd.read_csv(candidate_path)
        standardized = preprocessor.standardize_dataframe(dataset, require_target=True)
        location_options = sorted(
            str(value)
            for value in standardized["location"].dropna().astype(str).unique().tolist()
        )
        property_type_options = sorted(
            str(value)
            for value in standardized["property_type"].dropna().astype(str).unique().tolist()
        )
        if location_options and property_type_options:
            return location_options, property_type_options

    return DEFAULT_LOCATION_OPTIONS, DEFAULT_PROPERTY_TYPE_OPTIONS


def _load_feature_options(
    predictor: HousePricePredictor | None,
) -> tuple[list[str], list[str]]:
    """Resolve frontend dropdown options from saved artifacts or the dataset."""

    if predictor is not None:
        try:
            return _extract_feature_options_from_predictor(predictor)
        except Exception:  # pragma: no cover - depends on serialized artifact structure.
            LOGGER.exception("Failed to extract feature options from the saved preprocessor.")

    return _load_feature_options_from_dataset()


def _load_input_constraints_from_dataset() -> dict[str, dict[str, float | int]]:
    """Load supported numeric feature ranges from the training dataset."""

    preprocessor = HouseDataPreprocessor()
    candidate_paths = [
        PROJECT_ROOT / "data" / "house_prices.csv",
        PROJECT_ROOT / "data" / "house_prediction.csv",
        PROJECT_ROOT / "dataset" / "house_prices.csv",
        PROJECT_ROOT / "dataset" / "house_prediction.csv",
    ]

    for candidate_path in candidate_paths:
        if not candidate_path.exists():
            continue

        dataset = pd.read_csv(candidate_path)
        standardized = preprocessor.standardize_dataframe(dataset, require_target=True)
        return {
            "area": {
                "min": float(standardized["area"].min()),
                "max": float(standardized["area"].max()),
            },
            "bedrooms": {
                "min": int(standardized["bedrooms"].min()),
                "max": int(standardized["bedrooms"].max()),
            },
            "bathrooms": {
                "min": int(standardized["bathrooms"].min()),
                "max": int(standardized["bathrooms"].max()),
            },
            "age": {
                "min": int(standardized["age"].min()),
                "max": int(standardized["age"].max()),
            },
        }

    return DEFAULT_INPUT_CONSTRAINTS


def _load_input_constraints(
    predictor: HousePricePredictor | None,
) -> dict[str, dict[str, float | int]]:
    """Resolve supported numeric feature limits for the API and frontend."""

    if predictor is not None:
        predictor_constraints = getattr(predictor, "input_constraints", None)
        if isinstance(predictor_constraints, dict):
            numeric_constraints = {
                key: value
                for key, value in predictor_constraints.items()
                if key in {"area", "bedrooms", "bathrooms", "age"}
            }
            if len(numeric_constraints) == 4:
                return numeric_constraints

    return _load_input_constraints_from_dataset()


PREDICTOR, PREDICTOR_STARTUP_ERROR = _load_predictor()
LOCATION_OPTIONS, PROPERTY_TYPE_OPTIONS = _load_feature_options(PREDICTOR)
INPUT_CONSTRAINTS = _load_input_constraints(PREDICTOR)
AREA_MIN = float(INPUT_CONSTRAINTS["area"]["min"])
AREA_MAX = float(INPUT_CONSTRAINTS["area"]["max"])
BEDROOMS_MIN = int(INPUT_CONSTRAINTS["bedrooms"]["min"])
BEDROOMS_MAX = int(INPUT_CONSTRAINTS["bedrooms"]["max"])
BATHROOMS_MIN = int(INPUT_CONSTRAINTS["bathrooms"]["min"])
BATHROOMS_MAX = int(INPUT_CONSTRAINTS["bathrooms"]["max"])
AGE_MIN = int(INPUT_CONSTRAINTS["age"]["min"])
AGE_MAX = int(INPUT_CONSTRAINTS["age"]["max"])


if PYDANTIC_V2:

    class HouseFeatures(BaseModel):
        """Strict request model for house feature inputs."""

        model_config = ConfigDict(
            extra="forbid",
            populate_by_name=True,
            str_strip_whitespace=True,
        )

        area: float = Field(..., alias="Area", ge=AREA_MIN, le=AREA_MAX)
        bedrooms: int = Field(
            ...,
            alias="Bedrooms",
            ge=BEDROOMS_MIN,
            le=BEDROOMS_MAX,
        )
        bathrooms: int = Field(
            ...,
            alias="Bathrooms",
            ge=BATHROOMS_MIN,
            le=BATHROOMS_MAX,
        )
        age: int = Field(..., alias="Age", ge=AGE_MIN, le=AGE_MAX)
        location: str = Field(..., alias="Location", min_length=1)
        property_type: str = Field(..., alias="Property Type", min_length=1)

        @field_validator("location", "property_type")
        @classmethod
        def _validate_non_empty_text(cls, value: str) -> str:
            cleaned_value = value.strip()
            if not cleaned_value:
                raise ValueError("String fields cannot be blank.")
            return cleaned_value

        def to_predictor_payload(self) -> dict[str, Any]:
            """Convert the validated request model into predictor input format."""

            return self.model_dump(by_alias=False)


else:

    class HouseFeatures(BaseModel):
        """Strict request model for house feature inputs."""

        area: float = Field(..., alias="Area", ge=AREA_MIN, le=AREA_MAX)
        bedrooms: int = Field(
            ...,
            alias="Bedrooms",
            ge=BEDROOMS_MIN,
            le=BEDROOMS_MAX,
        )
        bathrooms: int = Field(
            ...,
            alias="Bathrooms",
            ge=BATHROOMS_MIN,
            le=BATHROOMS_MAX,
        )
        age: int = Field(..., alias="Age", ge=AGE_MIN, le=AGE_MAX)
        location: str = Field(..., alias="Location", min_length=1)
        property_type: str = Field(..., alias="Property Type", min_length=1)

        class Config:
            """Pydantic v1 compatibility configuration."""

            extra = "forbid"
            allow_population_by_field_name = True
            anystr_strip_whitespace = True

        @validator("location", "property_type")
        def _validate_non_empty_text(cls, value: str) -> str:
            cleaned_value = value.strip()
            if not cleaned_value:
                raise ValueError("String fields cannot be blank.")
            return cleaned_value

        def to_predictor_payload(self) -> dict[str, Any]:
            """Convert the validated request model into predictor input format."""

            return self.dict(by_alias=False)


app = FastAPI(
    title="TerraValue: Property Valuation Engine",
    version="1.0.0",
    description="API and web interface for house price prediction.",
)


@app.get("/", response_class=HTMLResponse)
async def render_index(request: Request) -> HTMLResponse:
    """Render the TerraValue prediction web interface."""

    context = {
        "request": request,
        "title": "TerraValue: Property Valuation Engine",
        "location_options": LOCATION_OPTIONS,
        "property_type_options": PROPERTY_TYPE_OPTIONS,
        "input_constraints": INPUT_CONSTRAINTS,
        "model_ready": PREDICTOR is not None,
        "model_version": getattr(PREDICTOR, "version", None),
        "model_name": getattr(PREDICTOR, "model_name", None),
        "startup_error": (
            _build_unavailable_error_message()
            if PREDICTOR is None and PREDICTOR_STARTUP_ERROR is not None
            else None
        ),
    }
    return TEMPLATES.TemplateResponse(request, "index.html", context)


@app.post("/predict")
async def predict_house_price(features: HouseFeatures) -> dict[str, Any]:
    """Predict the price of a house from validated request data."""

    if PREDICTOR is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=_build_unavailable_error_message(),
        )

    try:
        payload = features.to_predictor_payload()
        return PREDICTOR.predict(payload)
    except (TypeError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc
    except Exception as exc:  # pragma: no cover - depends on runtime inference failures.
        LOGGER.exception("Unexpected prediction failure.")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Prediction failed due to an unexpected server error.",
        ) from exc
