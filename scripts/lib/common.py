"""Shared data validation, drift calculation, scoring, model bundling, and AWS helpers."""

import hashlib
import io
import json
import os
import tarfile
import tempfile

import numpy as np
import pandas as pd

ID = "customerID"
TARGET = "Churn"

NUMERIC = {
    "tenure": (0, 240),
    "MonthlyCharges": (0, 1000),
    "TotalCharges": (0, 240000),
}

_YES_NO = ["Yes", "No"]
_INTERNET = ["Yes", "No", "No internet service"]

CATEGORICAL = {
    "gender": ["Male", "Female"],
    "SeniorCitizen": ["0", "1"],
    "Partner": _YES_NO,
    "Dependents": _YES_NO,
    "PhoneService": _YES_NO,
    "MultipleLines": ["Yes", "No", "No phone service"],
    "InternetService": ["DSL", "Fiber optic", "No"],
    "OnlineSecurity": _INTERNET,
    "OnlineBackup": _INTERNET,
    "DeviceProtection": _INTERNET,
    "TechSupport": _INTERNET,
    "StreamingTV": _INTERNET,
    "StreamingMovies": _INTERNET,
    "Contract": ["Month-to-month", "One year", "Two year"],
    "PaperlessBilling": _YES_NO,
    "PaymentMethod": [
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ],
}

FEATURES = list(NUMERIC) + list(CATEGORICAL)

MAX_MISSING = 0.05  # largest share of empty values allowed in a column
MAX_INVALID = 0.01  # largest share of out-of-range or unknown values allowed


class DataError(ValueError):
    """The input data is not safe to use."""


def read_csv(source):
    """Read every column as text, so IDs and codes keep their exact form."""
    if isinstance(source, bytes):
        source = io.BytesIO(source)
    try:
        return pd.read_csv(source, dtype=str)
    except (ValueError, UnicodeDecodeError) as err:  # empty, malformed or not text
        raise DataError("Not a readable CSV file: {}".format(err))


def _senior(value):
    return {"0.0": "0", "1.0": "1", "No": "0", "Yes": "1"}.get(value, value)


def _check(problems, col, empty, bad):
    if empty.mean() > MAX_MISSING:
        problems.append("{}: {:.1%} empty".format(col, empty.mean()))
    if bad.mean() > MAX_INVALID:
        problems.append("{}: {:.1%} invalid values".format(col, bad.mean()))


def validate(raw, need_target=False):
    """Return a clean table, or raise DataError listing every problem found."""
    needed = [ID] + FEATURES + ([TARGET] if need_target else [])
    missing = [c for c in needed if c not in raw.columns]
    if missing:
        raise DataError("Missing columns: {}".format(missing))
    if raw.empty:
        raise DataError("The file has no rows")

    df = raw[needed].apply(lambda s: s.astype(object).where(s.notna(), None))
    for col in df.columns:
        df[col] = df[col].map(lambda v: (str(v).strip() or None) if v is not None else None)

    problems = []
    if df[ID].isna().any():
        problems.append("{} rows have no {}".format(int(df[ID].isna().sum()), ID))
    if df[ID].dropna().duplicated().any():
        problems.append("{} repeated {} values".format(int(df[ID].dropna().duplicated().sum()), ID))

    for col, (low, high) in NUMERIC.items():
        empty = df[col].isna()
        number = pd.to_numeric(df[col], errors="coerce")
        bad = ~empty & ~number.between(low, high)
        _check(problems, col, empty, bad)
        df[col] = number.mask(bad)

    for col, allowed in CATEGORICAL.items():
        if col == "SeniorCitizen":
            df[col] = df[col].map(_senior, na_action="ignore")
        empty = df[col].isna()
        _check(problems, col, empty, ~empty & ~df[col].isin(allowed))

    if need_target:
        target = df[TARGET].map({"Yes": 1, "No": 0, "1": 1, "0": 0})
        if target.isna().any():
            problems.append("{} rows have no valid {}".format(int(target.isna().sum()), TARGET))
        else:
            df[TARGET] = target.astype(int)

    if problems:
        raise DataError("; ".join(problems))
    return df.reset_index(drop=True)


def load_prepared(path):
    """Read a file written by one of our own jobs."""
    df = pd.read_csv(
        path,
        dtype={c: str for c in [ID] + list(CATEGORICAL)},
        keep_default_na=True,
    )
    return df


def to_features(df):
    """Model input: numbers as floats, categories as text, empty categories as 'missing'."""
    out = pd.DataFrame(index=df.index)
    for col in NUMERIC:
        out[col] = pd.to_numeric(df[col], errors="coerce").astype(float)
    for col in CATEGORICAL:
        out[col] = df[col].astype(object).where(df[col].notna(), "missing").astype(str)
    return out[FEATURES]


def split_of(customer_id):
    """Put a customer in train, validation or test.

    The answer never changes for a given ID, so no model is ever trained on a customer used to test it.
    """
    slot = int(hashlib.sha256(str(customer_id).encode("utf-8")).hexdigest(), 16) % 100
    return "test" if slot < 20 else "validation" if slot < 32 else "train"


# --- Drift ---


def _numeric_shares(col, edges):
    slots = np.searchsorted(edges, col.fillna(0).values, side="right")
    slots = np.where(col.isna(), len(edges) + 1, slots)  # empty values get a slot of their own
    return (np.bincount(slots, minlength=len(edges) + 2) / float(len(col))).tolist()


def _category_shares(col):
    return {str(k): float(v) for k, v in col.value_counts(normalize=True).items()}


def _psi(expected, actual):
    e = np.clip(np.asarray(expected, dtype=float), 1e-4, None)
    a = np.clip(np.asarray(actual, dtype=float), 1e-4, None)
    return float(np.sum((a - e) * np.log(a / e)))


def build_reference(X, bins=10):
    """Summarise training data so that later files can be compared with it."""
    ref = {}
    for col in NUMERIC:
        values = X[col].dropna()
        edges = np.unique(np.percentile(values, np.linspace(0, 100, bins + 1)[1:-1])).tolist()
        ref[col] = {"edges": edges, "shares": _numeric_shares(X[col], edges)}
    for col in CATEGORICAL:
        ref[col] = {"shares": _category_shares(X[col])}
    return ref


def drift_scores(ref, X):
    """PSI for each column. 0 means no change; 0.2 or more is usually treated as drift."""
    scores = {}
    for col, spec in ref.items():
        if "edges" in spec:
            scores[col] = _psi(spec["shares"], _numeric_shares(X[col], spec["edges"]))
        else:
            now = _category_shares(X[col])
            keys = sorted(set(spec["shares"]) | set(now))
            scores[col] = _psi([spec["shares"].get(k, 0) for k in keys], [now.get(k, 0) for k in keys])
    return {k: round(v, 4) for k, v in scores.items()}


# --- Scoring ---


def quality(y, prob, cutoff):
    from sklearn import metrics

    y, pred = np.asarray(y), (np.asarray(prob) >= cutoff).astype(int)
    return {
        "rows": int(len(y)),
        "f1": round(float(metrics.f1_score(y, pred, zero_division=0)), 4),
        "recall": round(float(metrics.recall_score(y, pred, zero_division=0)), 4),
        "precision": round(float(metrics.precision_score(y, pred, zero_division=0)), 4),
        "accuracy": round(float(metrics.accuracy_score(y, pred)), 4),
        "roc_auc": round(float(metrics.roc_auc_score(y, prob)), 4) if len(set(y)) == 2 else None,
    }


def predict_table(bundle, df):
    """One row per customer: probability, decision and the three main reasons."""
    model, meta = bundle["model"], bundle["meta"]
    X = to_features(df)
    prob = model.predict_proba(X)[:, 1]

    # A reason is a column whose value raises the risk compared with a typical customer.
    effect = np.empty((len(X), len(FEATURES)))
    for i, col in enumerate(FEATURES):
        typical = X.copy()
        typical[col] = meta["typical"][col]
        effect[:, i] = prob - model.predict_proba(typical)[:, 1]
    order = np.argsort(-effect, axis=1)[:, :3]

    out = pd.DataFrame({
        ID: df[ID].values if ID in df else np.arange(len(X)).astype(str),
        "probability": np.round(prob, 4),
        "prediction": (prob >= meta["cutoff"]).astype(int),
    })
    for n in range(3):
        out["reason_{}".format(n + 1)] = [
            "{}={}".format(FEATURES[c], X.iat[r, c]) if effect[r, c] > 0.005 else ""
            for r, c in enumerate(order[:, n])
        ]
    return out


# --- Model Bundle ---


def save_bundle(path, model, meta, code_dir):
    """Write model.tar.gz with the model, its settings and its serving code."""
    import joblib

    with tempfile.TemporaryDirectory() as tmp:
        joblib.dump(model, os.path.join(tmp, "model.joblib"))
        with open(os.path.join(tmp, "metadata.json"), "w") as f:
            json.dump(meta, f, indent=2)
        with tarfile.open(path, "w:gz") as tar:
            for name in ("model.joblib", "metadata.json"):
                tar.add(os.path.join(tmp, name), arcname=name)
            for name in ("inference.py", "common.py"):
                tar.add(os.path.join(code_dir, name), arcname="code/" + name)


def load_bundle_dir(folder):
    import joblib

    with open(os.path.join(folder, "metadata.json")) as f:
        meta = json.load(f)
    return {"model": joblib.load(os.path.join(folder, "model.joblib")), "meta": meta}


def load_bundle(source):
    """Load model.tar.gz from a path or bytes.

    Only open files from our own bucket: a joblib file can run code when it is loaded.
    """
    with tempfile.TemporaryDirectory() as tmp:
        kwargs = {"fileobj": io.BytesIO(source)} if isinstance(source, bytes) else {"name": source}
        with tarfile.open(mode="r:gz", **kwargs) as tar:
            for name in ("model.joblib", "metadata.json"):
                with open(os.path.join(tmp, name), "wb") as f:
                    f.write(tar.extractfile(name).read())
        return load_bundle_dir(tmp)


# --- AWS Helpers ---


def split_uri(uri):
    bucket, key = uri.replace("s3://", "", 1).split("/", 1)
    return bucket, key


def list_versions(sm, group, status=None):
    """Every model version, newest first, across all result pages."""
    args = {"ModelPackageGroupName": group, "SortBy": "CreationTime", "SortOrder": "Descending"}
    if status:
        args["ModelApprovalStatus"] = status
    found = []
    while True:
        page = sm.list_model_packages(**args)
        found += page["ModelPackageSummaryList"]
        if not page.get("NextToken"):
            return sorted(found, key=lambda p: -p["ModelPackageVersion"])
        args["NextToken"] = page["NextToken"]


def get_champion(sm, group):
    """The approved model in use, or None if none was ever approved.

    AWS errors are not caught: treating a failed lookup as "no current model"
    would let any new model through the release check.
    """
    approved = list_versions(sm, group, status="Approved")
    if not approved:
        return None
    desc = sm.describe_model_package(ModelPackageName=approved[0]["ModelPackageArn"])
    return {
        "version": approved[0]["ModelPackageVersion"],
        "uri": desc["InferenceSpecification"]["Containers"][0]["ModelDataUrl"],
    }


def download(s3, uri):
    bucket, key = split_uri(uri)
    return s3.get_object(Bucket=bucket, Key=key)["Body"].read()


def list_csv(s3, bucket, prefix):
    keys, args = [], {"Bucket": bucket, "Prefix": prefix}
    while True:
        page = s3.list_objects_v2(**args)
        keys += [o["Key"] for o in page.get("Contents", []) if o["Key"].endswith(".csv")]
        if not page.get("IsTruncated"):
            return sorted(keys)
        args["ContinuationToken"] = page["NextContinuationToken"]


def move(s3, bucket, source, target):
    s3.copy_object(Bucket=bucket, CopySource={"Bucket": bucket, "Key": source}, Key=target)
    s3.delete_object(Bucket=bucket, Key=source)


def put_json(s3, bucket, key, value):
    s3.put_object(Bucket=bucket, Key=key, Body=json.dumps(value, indent=2).encode("utf-8"))


def put_metrics(cw, namespace, values):
    data = [{"MetricName": k, "Value": float(v), "Unit": "None"} for k, v in values.items() if v is not None]
    if data:
        cw.put_metric_data(Namespace=namespace, MetricData=data)
