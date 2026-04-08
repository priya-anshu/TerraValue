"""Inference utilities for the house price prediction model."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import joblib
import pandas as pd

try:
    from .data_preprocessing import (
        HouseDataPreprocessor,
        normalize_column_name,
        validate_feature_columns,
    )
except ImportError:  # pragma: no cover - allows direct script execution.
    from data_preprocessing import (
        HouseDataPreprocessor,
        normalize_column_name,
        validate_feature_columns,
    )

MODEL_ARTIFACT_PREFIX = "house_price_model"
PREPROCESSOR_ARTIFACT_PREFIX = "house_price_preprocessor"
METADATA_ARTIFACT_PREFIX = "house_price_metadata"


@dataclass(slots=True, frozen=True)
class PredictionResult:
    """Structured response for a single house price prediction."""

    predicted_price: float
    lower_bound: float
    upper_bound: float
    confidence_margin: float
    model_version: str
    model_name: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize the prediction result as a JSON-friendly dictionary."""

        return {
            "predicted_price": self.predicted_price,
            "confidence_interval": {
                "lower_bound": self.lower_bound,
                "upper_bound": self.upper_bound,
                "confidence_margin": self.confidence_margin,
            },
            "model_version": self.model_version,
            "model_name": self.model_name,
        }


class HousePricePredictor:
    """Load persisted artifacts and generate validated house price predictions."""

    def __init__(
        self,
        *,
        model_dir: str | Path | None = None,
        version: str | None = None,
        confidence_margin: float = 0.10,
    ) -> None:
        if not 0.0 < confidence_margin < 1.0:
            raise ValueError("confidence_margin must be between 0 and 1.")

        project_root = Path(__file__).resolve().parents[1]
        self.model_dir = (
            Path(model_dir).expanduser().resolve()
            if model_dir is not None
            else (project_root / "models").resolve()
        )
        self.confidence_margin = confidence_margin
        self.preprocessor_factory = HouseDataPreprocessor()

        artifact_bundle = self._resolve_artifact_bundle(version=version)
        self.version = artifact_bundle["version"]
        self.metadata = artifact_bundle["metadata"]
        self.model_name = str(self.metadata.get("model_name", "unknown"))
        validate_feature_columns(
            self.metadata.get("feature_columns", []),
            self.preprocessor_factory.feature_columns,
        )
        self.preprocessor = HouseDataPreprocessor.load_preprocessor(
            artifact_bundle["preprocessor_path"]
        )
        self.model = self._load_joblib(artifact_bundle["model_path"])
        self.input_constraints = self._load_input_constraints()

    def predict(self, raw_input: Mapping[str, Any]) -> dict[str, Any]:
        """Validate raw inputs, transform them, and return a house price estimate.

        Parameters
        ----------
        raw_input:
            Raw feature dictionary containing the canonical business features.

        Returns
        -------
        dict[str, Any]
            Predicted price with a simple symmetric confidence interval.
        """

        feature_frame = self._validate_and_prepare_input(raw_input)
        transformed = self.preprocessor.transform(feature_frame)
        prediction = self.model.predict(transformed)

        predicted_price = float(prediction[0])
        lower_bound = predicted_price * (1.0 - self.confidence_margin)
        upper_bound = predicted_price * (1.0 + self.confidence_margin)

        result = PredictionResult(
            predicted_price=predicted_price,
            lower_bound=float(lower_bound),
            upper_bound=float(upper_bound),
            confidence_margin=self.confidence_margin,
            model_version=self.version,
            model_name=self.model_name,
        )
        return result.to_dict()

    def _validate_and_prepare_input(self, raw_input: Mapping[str, Any]) -> pd.DataFrame:
        """Strictly validate a single inference payload."""

        if not isinstance(raw_input, Mapping):
            raise TypeError("Prediction input must be provided as a mapping.")

        canonical_payload = {
            normalize_column_name(str(key)): value for key, value in raw_input.items()
        }
        allowed_columns = set(self.preprocessor_factory.feature_columns) | {"property_id"}
        unsupported_columns = sorted(
            column for column in canonical_payload if column not in allowed_columns
        )
        if unsupported_columns:
            unsupported_list = ", ".join(unsupported_columns)
            raise ValueError(f"Unsupported input fields: {unsupported_list}.")

        validated_payload: dict[str, Any] = {
            "area": self._validate_numeric_input(
                "area",
                canonical_payload.get("area"),
                integer_required=False,
                minimum_allowed=1,
            ),
            "bedrooms": self._validate_numeric_input(
                "bedrooms",
                canonical_payload.get("bedrooms"),
                integer_required=True,
                minimum_allowed=1,
            ),
            "bathrooms": self._validate_numeric_input(
                "bathrooms",
                canonical_payload.get("bathrooms"),
                integer_required=True,
                minimum_allowed=1,
            ),
            "age": self._validate_numeric_input(
                "age",
                canonical_payload.get("age"),
                integer_required=True,
                minimum_allowed=0,
            ),
            "location": self._coerce_allowed_category(
                "location",
                canonical_payload.get("location"),
            ),
            "property_type": self._coerce_allowed_category(
                "property_type",
                canonical_payload.get("property_type"),
            ),
        }

        return self.preprocessor_factory.frame_from_mapping(validated_payload)

    def _validate_numeric_input(
        self,
        field_name: str,
        value: Any,
        *,
        integer_required: bool,
        minimum_allowed: int | float,
    ) -> int | float:
        """Convert a raw numeric input and enforce the supported training range."""

        numeric_value = self._coerce_number(
            field_name,
            value,
            integer_required=integer_required,
            minimum_allowed=minimum_allowed,
        )
        return self._enforce_supported_numeric_range(field_name, numeric_value)

    @staticmethod
    def _coerce_number(
        field_name: str,
        value: Any,
        *,
        integer_required: bool,
        minimum_allowed: int | float,
    ) -> int | float:
        """Convert a raw input value to a validated numeric type."""

        if value is None:
            raise ValueError(f"Missing required field: {field_name}.")
        if isinstance(value, bool):
            raise TypeError(f"{field_name} must be numeric, not boolean.")

        try:
            numeric_value = float(value)
        except (TypeError, ValueError) as exc:
            message = (
                f"{field_name} must be a whole number."
                if integer_required
                else f"{field_name} must be a numeric value."
            )
            raise TypeError(message) from exc

        if integer_required and not numeric_value.is_integer():
            raise ValueError(f"{field_name} must be an integer value.")

        if numeric_value < minimum_allowed:
            if minimum_allowed == 1:
                raise ValueError(f"{field_name} must be at least 1.")
            raise ValueError(f"{field_name} must be {minimum_allowed} or greater.")

        return int(numeric_value) if integer_required else numeric_value

    def _enforce_supported_numeric_range(
        self,
        field_name: str,
        numeric_value: int | float,
    ) -> int | float:
        """Reject numeric inputs outside the supported training-data range."""

        field_constraints = self.input_constraints.get(field_name, {})
        minimum = field_constraints.get("min")
        maximum = field_constraints.get("max")

        if minimum is None or maximum is None:
            return numeric_value

        if numeric_value < minimum or numeric_value > maximum:
            raise ValueError(
                f"{field_name} is outside the supported range "
                f"{self._format_numeric_value(minimum)} to {self._format_numeric_value(maximum)} "
                "based on the training data."
            )

        return numeric_value

    def _coerce_allowed_category(self, field_name: str, value: Any) -> str:
        """Validate that a categorical value is present and known to the model."""

        cleaned_value = self._coerce_non_empty_string(field_name, value)
        field_constraints = self.input_constraints.get(field_name, {})
        allowed_values = field_constraints.get("allowed_values", [])

        if allowed_values and cleaned_value not in allowed_values:
            allowed_values_list = ", ".join(str(option) for option in allowed_values)
            raise ValueError(
                f"{field_name} must be one of: {allowed_values_list}."
            )

        return cleaned_value

    @staticmethod
    def _coerce_non_empty_string(field_name: str, value: Any) -> str:
        """Validate that an input value is a non-empty string."""

        if value is None:
            raise ValueError(f"Missing required field: {field_name}.")
        if not isinstance(value, str):
            raise TypeError(f"{field_name} must be a string.")

        cleaned_value = value.strip()
        if not cleaned_value:
            raise ValueError(f"{field_name} cannot be blank.")

        return cleaned_value

    def _load_input_constraints(self) -> dict[str, Any]:
        """Load supported feature ranges and allowed categorical values."""

        metadata_constraints = self.metadata.get("input_constraints")
        if self._has_complete_input_constraints(metadata_constraints):
            return self._normalize_input_constraints(metadata_constraints)

        derived_constraints = self._derive_input_constraints_from_dataset()
        if derived_constraints:
            return derived_constraints

        return self._extract_categorical_constraints_only()

    @staticmethod
    def _has_complete_input_constraints(constraints: Any) -> bool:
        """Check whether metadata already contains all required input constraints."""

        if not isinstance(constraints, Mapping):
            return False

        numeric_fields = ("area", "bedrooms", "bathrooms", "age")
        categorical_fields = ("location", "property_type")

        for field_name in numeric_fields:
            field_constraints = constraints.get(field_name)
            if not isinstance(field_constraints, Mapping):
                return False
            if "min" not in field_constraints or "max" not in field_constraints:
                return False

        for field_name in categorical_fields:
            field_constraints = constraints.get(field_name)
            if not isinstance(field_constraints, Mapping):
                return False
            allowed_values = field_constraints.get("allowed_values")
            if not isinstance(allowed_values, list) or not allowed_values:
                return False

        return True

    def _normalize_input_constraints(
        self,
        constraints: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Normalize deserialized metadata constraints into a consistent structure."""

        normalized_constraints: dict[str, Any] = {}
        for field_name in ("area", "bedrooms", "bathrooms", "age"):
            field_constraints = dict(constraints[field_name])
            normalized_constraints[field_name] = {
                "min": float(field_constraints["min"]),
                "max": float(field_constraints["max"]),
            }

        for field_name in ("location", "property_type"):
            field_constraints = dict(constraints[field_name])
            normalized_constraints[field_name] = {
                "allowed_values": sorted(
                    str(option) for option in field_constraints["allowed_values"]
                )
            }

        return normalized_constraints

    def _derive_input_constraints_from_dataset(self) -> dict[str, Any]:
        """Derive numeric ranges from the training dataset and categories from the preprocessor."""

        dataset_path = self._resolve_dataset_path_for_constraints()
        if dataset_path is None:
            return {}

        dataset = pd.read_csv(dataset_path)
        standardized = self.preprocessor_factory.standardize_dataframe(
            dataset,
            require_target=True,
        )

        return {
            "area": {
                "min": float(standardized["area"].min()),
                "max": float(standardized["area"].max()),
            },
            "bedrooms": {
                "min": float(standardized["bedrooms"].min()),
                "max": float(standardized["bedrooms"].max()),
            },
            "bathrooms": {
                "min": float(standardized["bathrooms"].min()),
                "max": float(standardized["bathrooms"].max()),
            },
            "age": {
                "min": float(standardized["age"].min()),
                "max": float(standardized["age"].max()),
            },
            **self._extract_categorical_constraints_only(),
        }

    def _extract_categorical_constraints_only(self) -> dict[str, Any]:
        """Extract categorical choices learned by the fitted encoder."""

        categories = self._extract_categories_from_preprocessor()
        return {
            "location": {"allowed_values": categories["location"]},
            "property_type": {"allowed_values": categories["property_type"]},
        }

    def _extract_categories_from_preprocessor(self) -> dict[str, list[str]]:
        """Extract trained categorical levels from the fitted preprocessor."""

        categorical_transformer = self.preprocessor.named_transformers_["categorical"]
        encoder = categorical_transformer.named_steps["encoder"]
        categories = encoder.categories_
        if len(categories) < 2:
            raise RuntimeError(
                "Categorical encoder did not expose both feature category lists."
            )

        return {
            "location": sorted(str(value) for value in categories[0]),
            "property_type": sorted(str(value) for value in categories[1]),
        }

    def _resolve_dataset_path_for_constraints(self) -> Path | None:
        """Resolve the dataset path used to derive supported training ranges."""

        metadata_data_path = self.metadata.get("data_path")
        if isinstance(metadata_data_path, str):
            candidate = Path(metadata_data_path).expanduser()
            if candidate.exists():
                return candidate.resolve()

        project_root = Path(__file__).resolve().parents[1]
        candidate_paths = (
            project_root / "data" / "house_prices.csv",
            project_root / "data" / "house_prediction.csv",
            project_root / "dataset" / "house_prices.csv",
            project_root / "dataset" / "house_prediction.csv",
        )
        for candidate in candidate_paths:
            if candidate.exists():
                return candidate.resolve()

        return None

    @staticmethod
    def _format_numeric_value(value: float | int) -> str:
        """Format numeric range boundaries for error messages."""

        if float(value).is_integer():
            return str(int(value))
        return f"{float(value):.2f}"

    def _resolve_artifact_bundle(self, *, version: str | None) -> dict[str, Any]:
        """Resolve a matching model, preprocessor, and metadata bundle."""

        if not self.model_dir.exists():
            raise FileNotFoundError(f"Model directory not found: {self.model_dir}")

        if version is not None and not re.fullmatch(r"v\d+", version):
            raise ValueError("version must follow the format 'v<number>', for example 'v1'.")

        available_versions = self._discover_versions()
        if not available_versions:
            raise FileNotFoundError(
                f"No saved model artifacts were found in {self.model_dir}."
            )

        selected_version = version or available_versions[-1]
        if selected_version not in available_versions:
            raise FileNotFoundError(
                f"Requested model version '{selected_version}' was not found in {self.model_dir}."
            )

        model_path = self.model_dir / f"{MODEL_ARTIFACT_PREFIX}_{selected_version}.joblib"
        preprocessor_path = (
            self.model_dir / f"{PREPROCESSOR_ARTIFACT_PREFIX}_{selected_version}.joblib"
        )
        metadata_path = self.model_dir / f"{METADATA_ARTIFACT_PREFIX}_{selected_version}.json"

        missing_artifacts = [
            str(path)
            for path in (model_path, preprocessor_path, metadata_path)
            if not path.exists()
        ]
        if missing_artifacts:
            missing_list = ", ".join(missing_artifacts)
            raise FileNotFoundError(
                f"Artifact bundle for version '{selected_version}' is incomplete: {missing_list}."
            )

        with metadata_path.open("r", encoding="utf-8") as file_pointer:
            metadata = json.load(file_pointer)

        return {
            "version": selected_version,
            "model_path": model_path.resolve(),
            "preprocessor_path": preprocessor_path.resolve(),
            "metadata": metadata,
        }

    def _discover_versions(self) -> list[str]:
        """Discover saved model versions that contain all required artifacts."""

        version_pattern = re.compile(rf"^{METADATA_ARTIFACT_PREFIX}_v(\d+)\.json$")
        versions: list[int] = []

        for metadata_path in self.model_dir.glob(f"{METADATA_ARTIFACT_PREFIX}_v*.json"):
            match = version_pattern.match(metadata_path.name)
            if not match:
                continue

            version_number = int(match.group(1))
            version = f"v{version_number}"
            model_path = self.model_dir / f"{MODEL_ARTIFACT_PREFIX}_{version}.joblib"
            preprocessor_path = (
                self.model_dir / f"{PREPROCESSOR_ARTIFACT_PREFIX}_{version}.joblib"
            )
            if model_path.exists() and preprocessor_path.exists():
                versions.append(version_number)

        return [f"v{number}" for number in sorted(versions)]

    @staticmethod
    def _load_joblib(artifact_path: Path) -> Any:
        """Load a serialized model artifact from disk."""

        if not artifact_path.exists():
            raise FileNotFoundError(f"Artifact not found: {artifact_path}")
        return joblib.load(artifact_path)
