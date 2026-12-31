"""Try a few model settings, keep the best on validation data, and package it."""

import argparse
import json
import os
import platform
import sys

import numpy as np
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import fbeta_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

LIB = next(
    p
    for p in (
        "/opt/ml/processing/input/lib",
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "lib"),
    )
    if os.path.isdir(p)
)
sys.path.insert(0, LIB)
import common

CANDIDATES = [
    {"n_estimators": 150, "learning_rate": 0.08, "max_depth": 4},
    {"n_estimators": 100, "learning_rate": 0.10, "max_depth": 3},
    {"n_estimators": 200, "learning_rate": 0.05, "max_depth": 3},
    {"n_estimators": 300, "learning_rate": 0.05, "max_depth": 2},
]


def build(params):
    return Pipeline([
        (
            "prepare",
            ColumnTransformer([
                ("num", SimpleImputer(strategy="median"), list(common.NUMERIC)),
                ("cat", OneHotEncoder(handle_unknown="ignore"), list(common.CATEGORICAL)),
            ]),
        ),
        ("model", GradientBoostingClassifier(random_state=42, **params)),
    ])


def best_cutoff(y, prob, beta):
    grid = np.round(np.arange(0.10, 0.91, 0.01), 2)
    return float(max(grid, key=lambda c: fbeta_score(y, prob >= c, beta=beta, zero_division=0)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train-dir", default="/opt/ml/processing/input/train")
    p.add_argument("--validation-dir", default="/opt/ml/processing/input/validation")
    p.add_argument("--model-dir", default="/opt/ml/processing/output/model")
    p.add_argument(
        "--cutoff-beta",
        type=float,
        default=1.0,
        help="above 1 finds more leavers; below 1 gives fewer false alarms",
    )
    p.add_argument("--code-version", default="unknown")
    args = p.parse_args()

    train = common.load_prepared(os.path.join(args.train_dir, "train.csv"))
    val = common.load_prepared(os.path.join(args.validation_dir, "validation.csv"))

    X, y = common.to_features(train), train[common.TARGET]
    X_val, y_val = common.to_features(val), val[common.TARGET]

    trials, best = [], None
    for params in CANDIDATES:
        model = build(params).fit(X, y)
        prob = model.predict_proba(X_val)[:, 1]
        auc = float(roc_auc_score(y_val, prob))
        trials.append(dict(params, validation_auc=round(auc, 4)))
        print(trials[-1])
        if best is None or auc > best[0]:
            best = (auc, params, model, prob)

    _, params, model, prob = best

    with open(os.path.join(args.train_dir, "manifest.json")) as f:
        manifest = json.load(f)

    meta = {
        "cutoff": best_cutoff(y_val, prob, args.cutoff_beta),
        "params": params,
        "trials": trials,
        "reference": common.build_reference(X),
        "typical": {
            **{c: float(X[c].median()) for c in common.NUMERIC},
            **{c: str(X[c].mode()[0]) for c in common.CATEGORICAL},
        },
        "training_files": manifest,
        "code_version": args.code_version,
        "versions": {"python": platform.python_version(), "scikit-learn": sklearn.__version__},
    }

    os.makedirs(args.model_dir, exist_ok=True)
    common.save_bundle(os.path.join(args.model_dir, "model.tar.gz"), model, meta, LIB)
    print("Chosen settings: {} | cutoff: {}".format(params, meta["cutoff"]))


if __name__ == "__main__":
    main()
