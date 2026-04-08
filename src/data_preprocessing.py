"""Utilities for validating and preprocessing house price data."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERICAL_FEATURES: tuple[str, ...] = ("area", "bedrooms", "bathrooms", "age")
CATEGORICAL_FEATURES: tuple[str, ...] = ("location", "property_type")
OPTIONAL_COLUMNS: tuple[str, ...] = ("property_id",)
TARGET_COLUMN: str = "price"

_COLUMN_ALIASES: dict[str, str] = {
    "area": "area",
    "bedrooms": "bedrooms",
    "bathrooms": "bathrooms",
    "age": "age",
    "location": "location",
    "property_type": "property_type",
    "propertytype": "property_type",
    "property_id": "property_id",
    "propertyid": "property_id",
    "price": "price",
}


def normalize_column_name(column_name: str) -> str:
    """Normalize raw column names to a canonical snake_case representation.

    Parameters
    ----------
    column_name:
        Raw column name supplied by a CSV file or inference payload.

    Returns
    -------
    str
        Canonicalized column name.

    Raises
    ------
    TypeError
        If the provided column name is not a string.
    ValueError
        If the provided column name is blank after normalization.
    """

    if not isinstance(column_name, str):
        raise TypeError("Column names must be strings.")

    normalized = re.sub(r"[^0-9a-zA-Z]+", "_", column_name.strip()).strip("_").lower()
    if not normalized:
        raise ValueError("Column names cannot be blank.")

    return _COLUMN_ALIASES.get(normalized, normalized)


def _build_one_hot_encoder() -> OneHotEncoder:
    """Create a version-compatible one-hot encoder instance."""

    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


@dataclass(slots=True)
class HouseDataPreprocessor:
    """Prepare house price data for training and inference.

    The class centralizes schema normalization so training and inference use the
    same feature ordering, data types, and preprocessing pipeline definition.
    """

    numerical_features: tuple[str, ...] = NUMERICAL_FEATURES
    categorical_features: tuple[str, ...] = CATEGORICAL_FEATURES
    target_column: str = TARGET_COLUMN
    optional_columns: tuple[str, ...] = OPTIONAL_COLUMNS

    @property
    def feature_columns(self) -> tuple[str, ...]:
        """Return all model feature columns in their required order."""

        return self.numerical_features + self.categorical_features

    def build_preprocessor(self) -> ColumnTransformer:
        """Construct the reusable scikit-learn preprocessing transformer.

        Returns
        -------
        ColumnTransformer
            Transformer that imputes and scales numerical features and imputes
            and one-hot encodes categorical features.
        """

        numeric_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )

        categorical_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", _build_one_hot_encoder()),
            ]
        )

        return ColumnTransformer(
            transformers=[
                ("numerical", numeric_pipeline, list(self.numerical_features)),
                ("categorical", categorical_pipeline, list(self.categorical_features)),
            ],
            remainder="drop",
            verbose_feature_names_out=False,
        )

    def standardize_dataframe(
        self,
        data_frame: pd.DataFrame,
        *,
        require_target: bool = True,
    ) -> pd.DataFrame:
        """Normalize a raw dataframe to the canonical training schema.

        Parameters
        ----------
        data_frame:
            Raw dataframe loaded from disk or created from inference payloads.
        require_target:
            Whether the target column must be present and numeric.

        Returns
        -------
        pd.DataFrame
            Canonicalized dataframe with normalized column names and cleaned
            feature types.

        Raises
        ------
        TypeError
            If the input is not a pandas DataFrame.
        ValueError
            If the dataframe is empty, required columns are missing, duplicate
            columns appear after normalization, or the target is invalid.
        """

        if not isinstance(data_frame, pd.DataFrame):
            raise TypeError("Input data must be provided as a pandas DataFrame.")

        if data_frame.empty:
            raise ValueError("Input dataframe is empty.")

        standardized = data_frame.copy(deep=True)
        standardized.columns = [normalize_column_name(name) for name in standardized.columns]

        duplicated_columns = standardized.columns[standardized.columns.duplicated()].tolist()
        if duplicated_columns:
            duplicate_list = ", ".join(sorted(set(duplicated_columns)))
            raise ValueError(
                f"Duplicate columns detected after normalization: {duplicate_list}."
            )

        required_columns = list(self.feature_columns)
        if require_target:
            required_columns.append(self.target_column)

        missing_columns = [column for column in required_columns if column not in standardized.columns]
        if missing_columns:
            missing_list = ", ".join(missing_columns)
            raise ValueError(f"Missing required columns: {missing_list}.")

        columns_to_keep = list(dict.fromkeys(required_columns + list(self.optional_columns)))
        available_columns = [column for column in columns_to_keep if column in standardized.columns]
        standardized = standardized.loc[:, available_columns]

        for column in self.numerical_features:
            standardized[column] = pd.to_numeric(standardized[column], errors="coerce")

        for column in self.categorical_features:
            standardized[column] = standardized[column].astype("object")
            standardized[column] = standardized[column].replace(r"^\s*$", np.nan, regex=True)

        if require_target:
            standardized[self.target_column] = pd.to_numeric(
                standardized[self.target_column],
                errors="coerce",
            )
            invalid_target_mask = standardized[self.target_column].isna()
            if invalid_target_mask.any():
                invalid_rows = standardized.index[invalid_target_mask].tolist()[:10]
                raise ValueError(
                    "Target column 'price' contains missing or non-numeric values "
                    f"at row indices: {invalid_rows}."
                )

        return standardized

    def split_features_target(self, data_frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
        """Split a canonicalized dataframe into model features and target.

        Parameters
        ----------
        data_frame:
            Raw training dataframe containing the model features and target.

        Returns
        -------
        tuple[pd.DataFrame, pd.Series]
            Features dataframe and numeric target series.
        """

        standardized = self.standardize_dataframe(data_frame, require_target=True)
        features = standardized.loc[:, list(self.feature_columns)].copy()
        target = standardized[self.target_column].copy()
        return features, target

    def frame_from_mapping(self, raw_values: Mapping[str, Any]) -> pd.DataFrame:
        """Create a canonical single-row dataframe from a raw inference payload.

        Parameters
        ----------
        raw_values:
            Mapping of raw feature values. Keys are normalized to canonical
            column names before dataframe creation.

        Returns
        -------
        pd.DataFrame
            One-row dataframe containing the feature columns in the expected order.

        Raises
        ------
        TypeError
            If the raw values are not supplied as a mapping.
        """

        if not isinstance(raw_values, Mapping):
            raise TypeError("Raw input values must be provided as a mapping.")

        canonical_values = {
            normalize_column_name(str(key)): value for key, value in raw_values.items()
        }
        frame = pd.DataFrame([canonical_values])
        standardized = self.standardize_dataframe(frame, require_target=False)
        return standardized.loc[:, list(self.feature_columns)].copy()

    @staticmethod
    def save_preprocessor(preprocessor: ColumnTransformer, output_path: str | Path) -> Path:
        """Persist a fitted preprocessor to disk.

        Parameters
        ----------
        preprocessor:
            Fitted preprocessing transformer.
        output_path:
            Destination path for the serialized artifact.

        Returns
        -------
        Path
            Resolved path to the saved artifact.
        """

        destination = Path(output_path).expanduser().resolve()
        destination.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(preprocessor, destination)
        return destination

    @staticmethod
    def load_preprocessor(input_path: str | Path) -> ColumnTransformer:
        """Load a serialized preprocessor artifact from disk.

        Parameters
        ----------
        input_path:
            Path to a previously serialized preprocessor artifact.

        Returns
        -------
        ColumnTransformer
            Deserialized preprocessing transformer.

        Raises
        ------
        FileNotFoundError
            If the requested artifact does not exist.
        """

        source = Path(input_path).expanduser().resolve()
        if not source.exists():
            raise FileNotFoundError(f"Preprocessor artifact not found: {source}")
        return joblib.load(source)


def validate_feature_columns(
    columns: Iterable[str],
    expected_columns: Iterable[str],
) -> None:
    """Validate that a set of feature columns matches the expected schema.

    Parameters
    ----------
    columns:
        Column names to validate.
    expected_columns:
        Canonical feature columns expected by the model.

    Raises
    ------
    ValueError
        If the provided columns do not match the expected schema.
    """

    actual = tuple(columns)
    expected = tuple(expected_columns)
    if actual != expected:
        raise ValueError(
            f"Feature column mismatch. Expected {expected}, received {actual}."
        )
