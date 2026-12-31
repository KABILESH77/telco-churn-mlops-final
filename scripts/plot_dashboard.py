"""Draw drift, model quality and model versions as one picture.

Usage:
  python scripts/plot_dashboard.py normal   (the name of a scored file)
"""

import importlib
import json
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts" / "lib")]
import common
import config


def draw(drift, quality, versions, out):
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(16, 5.5))
    limit = config.SETTINGS["drift"]["psi_threshold"]

    psi = sorted(drift["psi"].items(), key=lambda kv: kv[1])
    a.barh(
        [k for k, _ in psi],
        [v for _, v in psi],
        color=["#b91c1c" if v >= limit else "#64748b" for _, v in psi],
    )
    a.axvline(limit, color="#b91c1c", linestyle="--")
    a.set_title(f"Drift by column: {len(drift['drifted_columns'])} of {len(psi)} above {limit}")
    a.set_xlabel("PSI")

    if quality:
        names = ["roc_auc", "f1", "accuracy", "recall", "precision"]
        bars = b.bar(
            ["AUC", "F1", "Accuracy", "Recall", "Precision"],
            [quality[n] or 0 for n in names],
        )
        b.bar_label(bars, fmt="%.2f")
        b.set_title(f"Real quality, model version {drift['model_version']}")
    else:
        b.text(0.5, 0.5, "Waiting for outcomes", ha="center")
    b.set_ylim(0, 1)

    for key, label, color in (("roc_auc", "AUC", "#0f766e"), ("f1", "F1", "#64748b")):
        c.plot(
            [f"v{n}" for n, _ in versions],
            [r["new_model"][key] for _, r in versions],
            marker="o",
            label=label,
            color=color,
        )
    c.set_title("Test results by model version")
    c.set_ylim(0, 1)
    c.legend()

    fig.tight_layout()
    fig.savefig(out, dpi=150)


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)

    models = importlib.import_module("05_models")
    s3, sm = config.client("s3"), config.client("sagemaker")
    base = f"s3://{config.bucket()}/predictions/{sys.argv[1]}/"
    drift = json.loads(common.download(s3, base + "drift_report.json"))
    try:
        quality = json.loads(common.download(s3, base + "quality_report.json"))
    except s3.exceptions.NoSuchKey:
        quality = None
    versions = [
        (v["ModelPackageVersion"], models.evaluation(sm, s3, v))
        for v in reversed(common.list_versions(sm, config.MODEL_GROUP))
    ]
    draw(drift, quality, versions, out="model_and_drift_dashboard.png")
    print("Saved model_and_drift_dashboard.png")


if __name__ == "__main__":
    main()
