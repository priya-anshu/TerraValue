"""Training workflow for the house price prediction model."""

from __future__ import annotations

import json
import logging
import re
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import RegressorMixin, clone
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, r2_score
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline

try:
    from .data_preprocessing import HouseDataPreprocessor
except ImportError:  # pragma: no cover - allows direct script execution.
    from data_preprocessing import HouseDataPreprocessor

LOGGER = logging.getLogger(__name__)

DEFAULT_TEST_SIZE = 0.2
DEFAULT_RANDOM_STATE = 42
DEFAULT_CV_FOLDS = 5
MODEL_ARTIFACT_PREFIX = "house_price_model"
PREPROCESSOR_ARTIFACT_PREFIX = "house_price_preprocessor"
METADATA_ARTIFACT_PREFIX = "house_price_metadata"


@dataclass(slots=True, frozen=True)
class TrainingConfig:
    """Configuration for the training workflow."""

    data_path: Path
    model_dir: Path
    test_size: float = DEFAULT_TEST_SIZE
    random_state: int = DEFAULT_RANDOM_STATE
    cv_folds: int = DEFAULT_CV_FOLDS


@dataclass(slots=True)
class ModelPerformance:
    """Aggregated evaluation metrics for a trained model."""

    model_name: str
    cv_mae_mean: float
    cv_mae_std: float
    cv_r2_mean: float
    cv_r2_std: float
    cv_mape_mean: float
    cv_mape_std: float
    test_mae: float
    test_r2: float
    test_mape: float


@dataclass(slots=True)
class TrainingArtifacts:
    """References to the saved artifacts produced by training."""

    model_name: str
    version: str
    model_path: Path
    preprocessor_path: Path
    metadata_path: Path
    metrics: ModelPerformance
    feature_importance: list[dict[str, float]]


class HousePriceModelTrainer:
    """Train, evaluate, and persist a house price regression model."""

    def __init__(self, config: TrainingConfig | None = None) -> None:
        project_root = Path(__file__).resolve().parents[1]
        resolved_config = config or TrainingConfig(
            data_path=self.resolve_dataset_path(project_root=project_root),
            model_dir=project_root / "models",
        )
        self.config = self._validate_config(resolved_config)
        self.preprocessor_factory = HouseDataPreprocessor()

    @staticmethod
    def resolve_dataset_path(
        data_path: str | Path | None = None,
        *,
        project_root: Path | None = None,
    ) -> Path:
        """Resolve the training dataset location."""

        if data_path is not None:
            explicit_path = Path(data_path).expanduser()
            if not explicit_path.is_absolute():
                explicit_path = (project_root or Path.cwd()) / explicit_path
            explicit_path = explicit_path.resolve()
            if not explicit_path.exists():
                raise FileNotFoundError(f"Dataset file not found: {explicit_path}")
            return explicit_path

        root = (project_root or Path(__file__).resolve().parents[1]).resolve()
        candidate_paths = (
            root / "data" / "house_prices.csv",
            root / "data" / "house_prediction.csv",
            root / "dataset" / "house_prices.csv",
            root / "dataset" / "house_prediction.csv",
        )
        for candidate in candidate_paths:
            if candidate.exists():
                return candidate.resolve()

        searched = ", ".join(str(path) for path in candidate_paths)
        raise FileNotFoundError(f"Could not locate a dataset file. Searched: {searched}")

    @staticmethod
    def _validate_config(config: TrainingConfig) -> TrainingConfig:
        """Validate immutable training configuration."""

        if not 0.0 < config.test_size < 1.0:
            raise ValueError("test_size must be between 0 and 1.")
        if config.cv_folds < 3:
            raise ValueError("cv_folds must be at least 3 for reliable model comparison.")
        if config.random_state < 0:
            raise ValueError("random_state must be non-negative.")
        if not config.data_path.exists():
            raise FileNotFoundError(f"Dataset file not found: {config.data_path}")
        return config

    @staticmethod
    def _candidate_models(random_state: int) -> dict[str, RegressorMixin]:
        """Return the model registry evaluated during training."""

        return {
            "LinearRegression": LinearRegression(),
            "RandomForestRegressor": RandomForestRegressor(
                n_estimators=300,
                random_state=random_state,
                min_samples_leaf=2,
                n_jobs=-1,
            ),
            "GradientBoostingRegressor": GradientBoostingRegressor(
                random_state=random_state,
            ),
        }

    def load_dataset(self) -> pd.DataFrame:
        """Load the training dataset from disk."""

        try:
            dataset = pd.read_csv(self.config.data_path)
        except FileNotFoundError:
            raise
        except Exception as exc:  # pragma: no cover - depends on filesystem/runtime state.
            raise RuntimeError(
                f"Failed to load dataset from {self.config.data_path}: {exc}"
            ) from exc

        if dataset.empty:
            raise ValueError(f"Dataset is empty: {self.config.data_path}")

        return dataset

    def train(self) -> TrainingArtifacts:
        """Train the available candidate models and persist the best artifacts."""

        raw_dataset = self.load_dataset()
        standardized_dataset = self.preprocessor_factory.standardize_dataframe(
            raw_dataset,
            require_target=True,
        )
        features = standardized_dataset.loc[
            :,
            list(self.preprocessor_factory.feature_columns),
        ].copy()
        target = standardized_dataset[self.preprocessor_factory.target_column].copy()
        input_constraints = self._build_input_constraints(standardized_dataset)

        if len(features) < self.config.cv_folds:
            raise ValueError(
                f"Dataset must contain at least {self.config.cv_folds} rows. "
                f"Received {len(features)} rows."
            )

        x_train, x_test, y_train, y_test = train_test_split(
            features,
            target,
            test_size=self.config.test_size,
            random_state=self.config.random_state,
        )

        if x_train.empty or x_test.empty:
            raise ValueError("Train/test split produced an empty partition.")

        cv_strategy = KFold(
            n_splits=self.config.cv_folds,
            shuffle=True,
            random_state=self.config.random_state,
        )
        scoring = {
            "mae": "neg_mean_absolute_error",
            "r2": "r2",
            "mape": "neg_mean_absolute_percentage_error",
        }

        evaluation_results: list[ModelPerformance] = []
        fitted_pipelines: dict[str, Pipeline] = {}
        base_preprocessor = self.preprocessor_factory.build_preprocessor()

        for model_name, estimator in self._candidate_models(self.config.random_state).items():
            LOGGER.info("Training candidate model: %s", model_name)
            pipeline = Pipeline(
                steps=[
                    ("preprocessor", clone(base_preprocessor)),
                    ("model", estimator),
                ]
            )

            cv_scores = cross_validate(
                pipeline,
                x_train,
                y_train,
                cv=cv_strategy,
                scoring=scoring,
                error_score="raise",
                n_jobs=None,
            )

            pipeline.fit(x_train, y_train)
            predictions = pipeline.predict(x_test)

            performance = ModelPerformance(
                model_name=model_name,
                cv_mae_mean=float(-np.mean(cv_scores["test_mae"])),
                cv_mae_std=float(np.std(-cv_scores["test_mae"])),
                cv_r2_mean=float(np.mean(cv_scores["test_r2"])),
                cv_r2_std=float(np.std(cv_scores["test_r2"])),
                cv_mape_mean=float(-np.mean(cv_scores["test_mape"])),
                cv_mape_std=float(np.std(-cv_scores["test_mape"])),
                test_mae=float(mean_absolute_error(y_test, predictions)),
                test_r2=float(r2_score(y_test, predictions)),
                test_mape=float(mean_absolute_percentage_error(y_test, predictions)),
            )

            evaluation_results.append(performance)
            fitted_pipelines[model_name] = pipeline
            self._log_model_summary(performance)

        best_performance = self._select_best_model(evaluation_results)
        best_pipeline = fitted_pipelines[best_performance.model_name]

        feature_importance = self.extract_feature_importance(best_pipeline)
        self._log_feature_importance(feature_importance)

        version = self._next_version(self.config.model_dir)
        model_path = self.config.model_dir / f"{MODEL_ARTIFACT_PREFIX}_{version}.joblib"
        preprocessor_path = (
            self.config.model_dir / f"{PREPROCESSOR_ARTIFACT_PREFIX}_{version}.joblib"
        )
        metadata_path = self.config.model_dir / f"{METADATA_ARTIFACT_PREFIX}_{version}.json"

        self.config.model_dir.mkdir(parents=True, exist_ok=True)
        self._save_joblib(best_pipeline.named_steps["model"], model_path)
        self.preprocessor_factory.save_preprocessor(
            best_pipeline.named_steps["preprocessor"],
            preprocessor_path,
        )
        metadata = self._build_metadata(
            version=version,
            model_path=model_path,
            preprocessor_path=preprocessor_path,
            performance=best_performance,
            feature_importance=feature_importance,
            input_constraints=input_constraints,
        )
        self._save_json(metadata, metadata_path)

        LOGGER.info(
            "Saved best model '%s' to %s",
            best_performance.model_name,
            model_path.resolve(),
        )

        return TrainingArtifacts(
            model_name=best_performance.model_name,
            version=version,
            model_path=model_path.resolve(),
            preprocessor_path=preprocessor_path.resolve(),
            metadata_path=metadata_path.resolve(),
            metrics=best_performance,
            feature_importance=feature_importance,
        )

    @staticmethod
    def _select_best_model(results: list[ModelPerformance]) -> ModelPerformance:
        """Select the best model using cross-validated R2 with error tie-breakers."""

        if not results:
            raise ValueError("No model evaluation results were produced.")

        return sorted(
            results,
            key=lambda item: (-item.cv_r2_mean, item.cv_mae_mean, item.cv_mape_mean),
        )[0]

    @staticmethod
    def extract_feature_importance(pipeline: Pipeline) -> list[dict[str, float]]:
        """Extract ranked feature importance from a fitted pipeline."""

        if not isinstance(pipeline, Pipeline):
            raise TypeError("pipeline must be a fitted sklearn Pipeline instance.")

        preprocessor = pipeline.named_steps["preprocessor"]
        model = pipeline.named_steps["model"]
        feature_names = preprocessor.get_feature_names_out()

        if hasattr(model, "feature_importances_"):
            importance_values = np.asarray(model.feature_importances_, dtype=float)
        elif hasattr(model, "coef_"):
            coefficients = np.asarray(model.coef_, dtype=float)
            importance_values = (
                np.abs(coefficients)
                if coefficients.ndim == 1
                else np.mean(np.abs(coefficients), axis=0)
            )
        else:
            return []

        if importance_values.shape[0] != len(feature_names):
            raise RuntimeError(
                "Feature importance vector length does not match transformed feature names."
            )

        ranking = pd.DataFrame(
            {"feature": feature_names, "importance": importance_values}
        ).sort_values(by="importance", ascending=False, ignore_index=True)

        return [
            {
                "feature": str(row.feature),
                "importance": float(row.importance),
            }
            for row in ranking.itertuples(index=False)
        ]

    @staticmethod
    def _log_model_summary(performance: ModelPerformance) -> None:
        """Log a compact summary of model evaluation metrics."""

        LOGGER.info(
            (
                "%s | CV R2: %.4f +/- %.4f | CV MAE: %.2f +/- %.2f | "
                "CV MAPE: %.4f +/- %.4f | Test R2: %.4f | Test MAE: %.2f | Test MAPE: %.4f"
            ),
            performance.model_name,
            performance.cv_r2_mean,
            performance.cv_r2_std,
            performance.cv_mae_mean,
            performance.cv_mae_std,
            performance.cv_mape_mean,
            performance.cv_mape_std,
            performance.test_r2,
            performance.test_mae,
            performance.test_mape,
        )

    @staticmethod
    def _log_feature_importance(feature_importance: list[dict[str, float]]) -> None:
        """Log the top ranked transformed features."""

        if not feature_importance:
            LOGGER.info("Feature importance is unavailable for the selected model.")
            return

        LOGGER.info("Top transformed features by importance:")
        for item in feature_importance[:10]:
            LOGGER.info("  %s: %.6f", item["feature"], item["importance"])

    @staticmethod
    def _next_version(model_dir: Path) -> str:
        """Determine the next artifact version based on saved models."""

        version_pattern = re.compile(rf"^{MODEL_ARTIFACT_PREFIX}_v(\d+)\.joblib$")
        existing_versions: list[int] = []

        if model_dir.exists():
            for path in model_dir.glob(f"{MODEL_ARTIFACT_PREFIX}_v*.joblib"):
                match = version_pattern.match(path.name)
                if match:
                    existing_versions.append(int(match.group(1)))

        next_version = max(existing_versions, default=0) + 1
        return f"v{next_version}"

    def _build_metadata(
        self,
        *,
        version: str,
        model_path: Path,
        preprocessor_path: Path,
        performance: ModelPerformance,
        feature_importance: list[dict[str, float]],
        input_constraints: dict[str, Any],
    ) -> dict[str, Any]:
        """Create serializable metadata for the saved artifact bundle."""

        return {
            "version": version,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "data_path": str(self.config.data_path.resolve()),
            "model_name": performance.model_name,
            "target_column": self.preprocessor_factory.target_column,
            "feature_columns": list(self.preprocessor_factory.feature_columns),
            "metrics": asdict(performance),
            "feature_importance": feature_importance,
            "input_constraints": input_constraints,
            "artifacts": {
                "model_path": str(model_path.resolve()),
                "preprocessor_path": str(preprocessor_path.resolve()),
            },
        }

    @staticmethod
    def _build_input_constraints(
        standardized_dataset: pd.DataFrame,
    ) -> dict[str, Any]:
        """Build supported feature ranges and category values from the training data."""

        return {
            "area": {
                "min": float(standardized_dataset["area"].min()),
                "max": float(standardized_dataset["area"].max()),
            },
            "bedrooms": {
                "min": float(standardized_dataset["bedrooms"].min()),
                "max": float(standardized_dataset["bedrooms"].max()),
            },
            "bathrooms": {
                "min": float(standardized_dataset["bathrooms"].min()),
                "max": float(standardized_dataset["bathrooms"].max()),
            },
            "age": {
                "min": float(standardized_dataset["age"].min()),
                "max": float(standardized_dataset["age"].max()),
            },
            "location": {
                "allowed_values": sorted(
                    str(value)
                    for value in standardized_dataset["location"]
                    .dropna()
                    .astype(str)
                    .unique()
                    .tolist()
                )
            },
            "property_type": {
                "allowed_values": sorted(
                    str(value)
                    for value in standardized_dataset["property_type"]
                    .dropna()
                    .astype(str)
                    .unique()
                    .tolist()
                )
            },
        }

    @staticmethod
    def _save_joblib(artifact: Any, destination: Path) -> None:
        """Persist an artifact to disk using a temporary file for safer writes."""

        destination.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(
            mode="wb",
            suffix=destination.suffix,
            prefix=f"{destination.stem}_",
            dir=destination.parent,
            delete=False,
        ) as temp_file:
            temp_path = Path(temp_file.name)
        try:
            joblib.dump(artifact, temp_path)
            temp_path.replace(destination)
        finally:
            if temp_path.exists():
                temp_path.unlink(missing_ok=True)

    @staticmethod
    def _save_json(payload: dict[str, Any], destination: Path) -> None:
        """Persist metadata to disk using an atomic-style replace."""

        destination.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            suffix=destination.suffix,
            prefix=f"{destination.stem}_",
            dir=destination.parent,
            delete=False,
        ) as temp_file:
            temp_path = Path(temp_file.name)
            json.dump(payload, temp_file, indent=2)
            temp_file.write("\n")
        try:
            temp_path.replace(destination)
        finally:
            if temp_path.exists():
                temp_path.unlink(missing_ok=True)


def train_and_save_model(
    data_path: str | Path | None = None,
    *,
    model_dir: str | Path | None = None,
    test_size: float = DEFAULT_TEST_SIZE,
    random_state: int = DEFAULT_RANDOM_STATE,
    cv_folds: int = DEFAULT_CV_FOLDS,
) -> TrainingArtifacts:
    """Convenience function to train and persist the best house price model."""

    project_root = Path(__file__).resolve().parents[1]
    resolved_data_path = HousePriceModelTrainer.resolve_dataset_path(
        data_path=data_path,
        project_root=project_root,
    )
    resolved_model_dir = (
        Path(model_dir).expanduser().resolve()
        if model_dir is not None
        else (project_root / "models").resolve()
    )
    config = TrainingConfig(
        data_path=resolved_data_path,
        model_dir=resolved_model_dir,
        test_size=test_size,
        random_state=random_state,
        cv_folds=cv_folds,
    )
    trainer = HousePriceModelTrainer(config=config)
    return trainer.train()


def _configure_logging() -> None:
    """Configure a simple console logger for script execution."""

    if logging.getLogger().handlers:
        return
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def main() -> None:
    """Train and persist the best model using the default project configuration."""

    _configure_logging()
    artifacts = train_and_save_model()
    LOGGER.info(
        "Training complete. Best model: %s (%s).",
        artifacts.model_name,
        artifacts.version,
    )


if __name__ == "__main__":
    main()
