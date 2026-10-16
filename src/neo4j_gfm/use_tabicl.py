import torch
from sklearn.compose import ColumnTransformer
from sklearn.datasets import fetch_openml
from sklearn.datasets import fetch_covtype
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from tabicl import TabICLClassifier
import numpy as np


def penultimate_embeddings(clf: TabICLClassifier, X) -> torch.Tensor:
    hidden = []

    def capture(_module, inputs, _output):
        hidden.append(inputs[0][:, clf.n_samples_in_ :].detach().float().cpu())

    handle = clf.model_.icl_predictor.decoder.register_forward_hook(capture)
    try:
        clf.predict_proba(X)
    finally:
        handle.remove()
    return torch.cat(hidden, dim=0)


def embedding_features(embeddings: torch.Tensor):
    #(n_estimators, n_samples, dim) -> (n_samples, n_estimators * dim)
    return embeddings.movedim(0, 1).flatten(1).numpy()


def run_tabicl_benchmark():
    # 50k rows, 14 columsn, binary classification
    X, y = fetch_openml("adult", version=2, return_X_y=True, as_frame=True, parser="auto")
    # 581k rows, 54 columns, multi-class - OOM ON MAC
    # X, y = fetch_covtype(return_X_y=True)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.5, random_state=42)
    # make y_train all zeros, except the last entry a 1
    y_train_icl = np.zeros(len(y_train))
    y_train_icl[-1] = 1
    #map y_test to 0,1 binary as well
    y_test_icl = np.where(y_test == " <=50K", 0, 1)

    # have to FIT first like tabpfn.
    clf = TabICLClassifier(n_estimators=1, random_state=42).fit(X_train, y_train_icl)
    train_embeddings = penultimate_embeddings(clf, X_train)
    test_embeddings = penultimate_embeddings(clf, X_test)

    print(train_embeddings.shape)
    print(test_embeddings.shape)
    print(type(train_embeddings))
    print(type(test_embeddings))

    print("TabICL own ICL classification: ", accuracy_score(y_test_icl, clf.predict(X_test)))
    linear = LogisticRegression(max_iter=1000).fit(embedding_features(train_embeddings), y_train)
    print("LR on TabICL embeddings: ", accuracy_score(y_test, linear.predict(embedding_features(test_embeddings))))

    # Scale the numeric columns. One-hot the categorical columns; missing stays its own level.
    numeric = [0, 2, 4, 10, 11, 12]
    categorical = [1, 3, 5, 6, 7, 8, 9, 13]
    baseline = make_pipeline(
        ColumnTransformer([
            ("num", StandardScaler(), numeric),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
        ]),
        LogisticRegression(max_iter=1000),
    )
    baseline.fit(X_train, y_train)
    print("LR on numeric and categorical features: ", accuracy_score(y_test, baseline.predict(X_test)))


if __name__ == "__main__":
    run_tabicl_benchmark()
