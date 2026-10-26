"""Linear baselines fit on the GPU.

Ridge regression has a closed form. Logistic regression is multinomial with an L2 penalty
and is fit with L-BFGS on the full batch. The objectives are the scikit-learn ones:
0.5 * ||w||² + C * sum of losses, with C the inverse regularization strength.
"""

from collections.abc import Callable

import numpy as np
import torch
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, QuantileTransformer
from torch.nn.functional import cross_entropy

INVERSE_REGULARIZATIONS = (1e-3, 1e-2, 1e-1, 1.0, 10.0)
PREDICT_ROWS = 65536


def raw_feature_preprocessor(categorical: np.ndarray) -> ColumnTransformer:
    """Map numerical features to a normal distribution. One-hot encode categorical features.

    Many numerical features have a heavy tail. Linear models fail on them as they are. A
    missing numerical value gets the median and a missing indicator; a missing category is
    its own category.
    """
    return ColumnTransformer(
        [
            (
                "numerical",
                make_pipeline(
                    SimpleImputer(strategy="median", add_indicator=True),
                    QuantileTransformer(output_distribution="normal", random_state=0),
                ),
                np.flatnonzero(~categorical),
            ),
            ("categorical", OneHotEncoder(handle_unknown="ignore"), np.flatnonzero(categorical)),
        ],
        sparse_threshold=0,
    )


class LinearModel:
    """Ridge regression or multinomial logistic regression after a scikit-learn preprocessor.

    `predict` returns values for regression and class probabilities for classification.
    """

    def __init__(self, preprocessor, regression: bool, inverse_regularization: float, device: str):
        self.preprocessor = preprocessor
        self.regression = regression
        self.inverse_regularization = inverse_regularization
        self.device = torch.device(device)

    def features(self, X: np.ndarray) -> torch.Tensor:
        features = self.preprocessor.transform(X).astype(np.float32)
        return torch.from_numpy(features).to(self.device)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LinearModel":
        self.preprocessor.fit(X)
        features = self.features(X)
        if self.regression:
            self.fit_ridge(features, torch.as_tensor(y, dtype=torch.float32, device=self.device))
        else:
            self.classes_, codes = np.unique(y, return_inverse=True)
            self.fit_logistic(features, torch.as_tensor(codes, device=self.device))
        return self

    def fit_ridge(self, X: torch.Tensor, y: torch.Tensor) -> None:
        x_mean, y_mean = X.mean(dim=0), y.mean()
        X = X - x_mean
        penalty = torch.eye(X.shape[1], device=self.device) / self.inverse_regularization
        self.weight = torch.linalg.solve(X.T @ X + penalty, X.T @ (y - y_mean))
        self.bias = y_mean - x_mean @ self.weight

    def fit_logistic(self, X: torch.Tensor, y: torch.Tensor) -> None:
        n_rows, n_features = X.shape
        weight = torch.zeros(n_features, len(self.classes_), device=self.device, requires_grad=True)
        bias = torch.zeros(len(self.classes_), device=self.device, requires_grad=True)
        optimizer = torch.optim.LBFGS(
            [weight, bias], max_iter=1000, tolerance_grad=1e-6, line_search_fn="strong_wolfe"
        )
        penalty = 0.5 / (self.inverse_regularization * n_rows)

        def closure() -> torch.Tensor:
            optimizer.zero_grad()
            loss = cross_entropy(X @ weight + bias, y) + penalty * weight.square().sum()
            loss.backward()
            return loss

        optimizer.step(closure)
        self.weight, self.bias = weight.detach(), bias.detach()

    @torch.no_grad()
    def predict(self, X: np.ndarray) -> np.ndarray:
        outputs = []
        for start in range(0, len(X), PREDICT_ROWS):
            logits = self.features(X[start : start + PREDICT_ROWS]) @ self.weight + self.bias
            outputs.append(logits if self.regression else torch.softmax(logits, dim=1))
        return torch.cat(outputs).cpu().numpy()


def predict(model, X: np.ndarray) -> np.ndarray:
    """Class probabilities for a classifier, values for a regressor."""
    return model.predict_proba(X) if hasattr(model, "predict_proba") else model.predict(X)


def fit_linear(
    preprocessor,
    regression: bool,
    train: tuple[np.ndarray, np.ndarray],
    val: tuple[np.ndarray, np.ndarray],
    score: Callable[[LinearModel, np.ndarray, np.ndarray], float],
    device: str = "cuda",
) -> LinearModel:
    """Fit one linear model for each regularization strength. Keep the best on val.

    `score(model, y, prediction)` must be higher for better predictions.
    """
    models = [
        LinearModel(clone(preprocessor), regression, C, device).fit(*train)
        for C in INVERSE_REGULARIZATIONS
    ]
    X_val, y_val = val
    return max(models, key=lambda model: score(model, y_val, predict(model, X_val)))
