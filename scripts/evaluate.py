"""Compare the new model with the current one on customers neither was trained on."""

import argparse
import json
import os
import sys

import numpy as np

sys.path[:0] = [
    "/opt/ml/processing/input/lib",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "lib"),
]
import common


def f1_gain(y, new, old, rounds=1000):
    """F1 gain, and how often it stays above zero when the test customers are resampled."""
    def f1(truth, pred):
        found = (truth & pred).sum(axis=-1)
        return 2.0 * found / np.maximum(truth.sum(axis=-1) + pred.sum(axis=-1), 1)

    y, new, old = (np.asarray(a).astype(bool) for a in (y, new, old))
    pick = np.random.RandomState(42).randint(0, len(y), (rounds, len(y)))
    gains = f1(y[pick], new[pick]) - f1(y[pick], old[pick])
    return float(f1(y, new) - f1(y, old)), float((gains > 0).mean())


MIN_LEAVERS = 30  # recall in a smaller group is mostly noise


def by_group(df, y, pred):
    out = {}
    for col in ("gender", "SeniorCitizen"):
        out[col] = {}
        for value in sorted(df[col].dropna().unique()):
            m = (df[col] == value).values
            left = m & (y == 1)
            out[col][value] = {
                "rows": int(m.sum()),
                "leavers": int(left.sum()),
                "flagged": round(float(pred[m].mean()), 4),
                "actually_left": round(float(y[m].mean()), 4),
                "recall": round(float(pred[left].mean()), 4) if left.any() else None,
            }
    return out


def decide(new, gain, confidence, champion, args):
    """Return (promote, reason)."""
    if new["roc_auc"] is None or new["roc_auc"] < args.min_auc:
        return False, "AUC {} is below the minimum {}".format(new["roc_auc"], args.min_auc)
    if champion is None:
        return True, "First model, and it meets the minimum AUC"
    if gain < args.min_f1_gain:
        return False, "F1 gain {:+.4f} is below the required {:+.4f}".format(gain, args.min_f1_gain)
    if confidence < args.min_confidence:
        return False, "F1 gain {:+.4f} could be chance ({:.0%} confidence)".format(gain, confidence)
    return True, "F1 gain {:+.4f} with {:.0%} confidence".format(gain, confidence)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--region", required=True)
    p.add_argument("--model-group", required=True)
    p.add_argument("--model-dir", default="/opt/ml/processing/model")
    p.add_argument("--test-dir", default="/opt/ml/processing/test")
    p.add_argument("--output-dir", default="/opt/ml/processing/evaluation")
    p.add_argument("--min-auc", type=float, default=0.80)
    p.add_argument("--min-f1-gain", type=float, default=0.005)
    p.add_argument("--min-confidence", type=float, default=0.90)
    p.add_argument("--min-recent-rows", type=int, default=300)
    p.add_argument("--max-group-recall-gap", type=float, default=0.15)
    args = p.parse_args()

    import boto3

    sm = boto3.client("sagemaker", region_name=args.region)
    s3 = boto3.client("s3", region_name=args.region)

    bundle = common.load_bundle(os.path.join(args.model_dir, "model.tar.gz"))
    full = common.load_prepared(os.path.join(args.test_dir, "test.csv"))
    recent = full[full["recent"] == 1]

    # Judge on recent customers once there are enough of them, so the test keeps up to date.
    use_recent = len(recent) >= args.min_recent_rows and recent[common.TARGET].nunique() == 2
    test = (recent if use_recent else full).reset_index(drop=True)

    X, y = common.to_features(test), test[common.TARGET].values
    cutoff = bundle["meta"]["cutoff"]
    prob = bundle["model"].predict_proba(X)[:, 1]
    new = common.quality(y, prob, cutoff)

    champion = common.get_champion(sm, args.model_group)
    old, gain, confidence = None, None, None
    if champion:
        current = common.load_bundle(common.download(s3, champion["uri"]))
        old_prob = current["model"].predict_proba(X)[:, 1]
        old = common.quality(y, old_prob, current["meta"]["cutoff"])
        gain, confidence = f1_gain(y, prob >= cutoff, old_prob >= current["meta"]["cutoff"])

    promote, reason = decide(new, gain, confidence, champion, args)

    groups = by_group(test, y, (prob >= cutoff).astype(int))
    gaps = [0.0]
    for values in groups.values():
        recalls = [v["recall"] for v in values.values() if v["leavers"] >= MIN_LEAVERS and v["recall"] is not None]
        gaps.append(max(recalls) - min(recalls) if recalls else 0.0)

    report = {
        "decision": {"promote": int(promote), "reason": reason},
        "test_set": "recent customers" if use_recent else "all test customers",
        "cutoff": cutoff,
        "new_model": new,
        "current_model": old,
        "current_version": champion["version"] if champion else None,
        "gain_confidence": round(confidence, 4) if confidence is not None else None,
        "groups": groups,
        "fairness_review_needed": bool(max(gaps) > args.max_group_recall_gap),
        "params": bundle["meta"]["params"],
        "trials": bundle["meta"]["trials"],
        "training_files": bundle["meta"]["training_files"],
        "code_version": bundle["meta"]["code_version"],
    }

    os.makedirs(args.output_dir, exist_ok=True)
    with open(os.path.join(args.output_dir, "evaluation.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
