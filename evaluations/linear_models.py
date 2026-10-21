from collections.abc import Callable

import numpy as np
from sklearn.base import clone, is_classifier
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, QuantileTransformer

INVERSE_REGULARIZATIONS = (1e-3, 1e-2, 1e-1, 1.0, 10.0)


def raw_feature_preprocessor(categorical: np.ndarray) -> ColumnTransformer:
    """Map numerical features to a normal distribution. One-hot encode categorical features.

    Many numerical features have a heavy tail. Linear models fail on them as they are.
    """
    return ColumnTransformer(
        [
            (
                "numerical",
                QuantileTransformer(output_distribution="normal", random_state=0),
                np.flatnonzero(~categorical),
            ),
            ("categorical", OneHotEncoder(handle_unknown="ignore"), np.flatnonzero(categorical)),
        ]
    )


def linear_model(regression: bool, inverse_regularization: float):
    if regression:
        return Ridge(alpha=1 / inverse_regularization)
    return LogisticRegression(C=inverse_regularization, max_iter=1000)


def predict(model, X: np.ndarray) -> np.ndarray:
    return model.predict_proba(X) if is_classifier(model) else model.predict(X)


def fit_linear(
    preprocessor,
    regression: bool,
    train: tuple[np.ndarray, np.ndarray],
    val: tuple[np.ndarray, np.ndarray],
    score: Callable[[Pipeline, np.ndarray, np.ndarray], float],
) -> Pipeline:
    """Fit one linear model for each regularization strength. Keep the best on val.

    `score(model, y, prediction)` must be higher for better predictions.
    """
    models = [
        make_pipeline(clone(preprocessor), linear_model(regression, C)).fit(*train)
        for C in INVERSE_REGULARIZATIONS
    ]
    X_val, y_val = val
    return max(models, key=lambda model: score(model, y_val, predict(model, X_val)))
