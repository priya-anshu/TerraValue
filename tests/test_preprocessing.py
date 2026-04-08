"""Unit tests for the TerraValue preprocessing pipeline."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.data_preprocessing import HouseDataPreprocessor


def _mock_house_dataframe() -> pd.DataFrame:
    """Create a compact mock dataset for preprocessing tests."""

    return pd.DataFrame(
        {
            "Property_ID": ["PROP-001", "PROP-002", "PROP-003"],
            "Area": [1200, 1850, np.nan],
            "Bedrooms": [2, 3, 4],
            "Bathrooms": [1, 2, np.nan],
            "Age": [12, 6, 25],
            "Location": ["Suburb", "City Center", "Rural"],
            "Property_Type": ["House", "Apartment", "Villa"],
            "Price": [15000000, 28500000, 19800000],
        }
    )


def test_standardize_dataframe_normalizes_columns_and_types() -> None:
    """The preprocessor should canonicalize raw dataset columns."""

    preprocessor = HouseDataPreprocessor()
    standardized = preprocessor.standardize_dataframe(
        _mock_house_dataframe(),
        require_target=True,
    )

    assert list(standardized.columns) == [
        "area",
        "bedrooms",
        "bathrooms",
        "age",
        "location",
        "property_type",
        "price",
        "property_id",
    ]
    assert standardized["area"].dtype.kind in {"f", "i"}
    assert standardized["price"].dtype.kind in {"f", "i"}
    assert standardized["property_id"].tolist() == ["PROP-001", "PROP-002", "PROP-003"]


def test_preprocessing_pipeline_scales_and_encodes_without_errors() -> None:
    """The fitted pipeline should scale numeric features and one-hot encode categories."""

    preprocessor_factory = HouseDataPreprocessor()
    features, _ = preprocessor_factory.split_features_target(_mock_house_dataframe())
    transformer = preprocessor_factory.build_preprocessor()

    transformed = transformer.fit_transform(features)
    numeric_feature_count = len(preprocessor_factory.numerical_features)
    categorical_feature_count = 3 + 3
    expected_total_features = numeric_feature_count + categorical_feature_count

    assert transformed.shape == (len(features), expected_total_features)

    numeric_block = transformed[:, :numeric_feature_count]
    categorical_block = transformed[:, numeric_feature_count:]

    np.testing.assert_allclose(
        numeric_block.mean(axis=0),
        np.zeros(numeric_feature_count),
        atol=1e-7,
    )
    assert set(np.unique(categorical_block)).issubset({0.0, 1.0})
    assert list(transformer.get_feature_names_out()) == [
        "area",
        "bedrooms",
        "bathrooms",
        "age",
        "location_City Center",
        "location_Rural",
        "location_Suburb",
        "property_type_Apartment",
        "property_type_House",
        "property_type_Villa",
    ]
