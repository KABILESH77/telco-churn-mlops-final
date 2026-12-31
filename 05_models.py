"""Inspect, approve, reject or roll back models in the SageMaker Model Registry.

Usage:
  python 05_models.py list               list versions and evaluation metrics
  python 05_models.py approve <ver>      approve a model version for scoring
  python 05_models.py reject <ver>       reject a model version
  python 05_models.py rollback <ver>     roll back to an earlier version
  python 05_models.py train              start the training pipeline
"""

import argparse
import json
import sys

import config

sys.path.insert(0, str(config.ROOT / "scripts" / "lib"))
import common


def evaluation(sm, s3, version):
    """Return the evaluation.json dictionary for a ModelPackageSummary entry."""
    desc = sm.describe_model_package(ModelPackageName=version["ModelPackageArn"])
    metrics = desc.get("ModelMetrics", {})
    uri = (
        metrics.get("ModelQuality", {}).get("Statistics", {}).get("S3Uri")
        or metrics.get("ModelStatistics", {}).get("S3Uri")
    )
    if not uri:
        return {}
    return json.loads(common.download(s3, uri))


def _find(versions, number):
    for v in versions:
        if v["ModelPackageVersion"] == number:
            return v
    sys.exit(f"Model version {number} not found in {config.MODEL_GROUP}")


def cmd_list(sm, s3):
    versions = common.list_versions(sm, config.MODEL_GROUP)
    if not versions:
        print(f"No models registered in {config.MODEL_GROUP}")
        return
    print(f"{'Ver':<5} {'Status':<23} {'AUC':<8} {'F1':<8} {'Acc':<8} {'Fairness':<10} {'Reason'}")
    print("-" * 92)
    for v in versions:
        rep = evaluation(sm, s3, v)
        m = rep.get("new_model", {})
        fair = "REVIEW" if rep.get("fairness_review_needed") else "ok"
        reason = rep.get("decision", {}).get("reason", "")
        print(
            f"{v['ModelPackageVersion']:<5} {v['ModelApprovalStatus']:<23} "
            f"{str(m.get('roc_auc', '-')):<8} {str(m.get('f1', '-')):<8} "
            f"{str(m.get('accuracy', '-')):<8} {fair:<10} {reason}"
        )


def cmd_set_status(sm, number, status, reason=""):
    versions = common.list_versions(sm, config.MODEL_GROUP)
    target = _find(versions, number)
    sm.update_model_package(
        ModelPackageArn=target["ModelPackageArn"],
        ModelApprovalStatus=status,
        ApprovalDescription=reason or f"Set to {status} via 05_models.py",
    )
    print(f"Version {number} -> {status}")


def cmd_rollback(sm, number):
    """Ensure `number` is Approved and reject newer Approved versions so get_champion() picks `number`."""
    versions = common.list_versions(sm, config.MODEL_GROUP)
    target = _find(versions, number)
    for v in versions:
        if v["ModelPackageVersion"] > number and v["ModelApprovalStatus"] == "Approved":
            sm.update_model_package(
                ModelPackageArn=v["ModelPackageArn"],
                ModelApprovalStatus="Rejected",
                ApprovalDescription=f"Rolled back to version {number}",
            )
            print(f"Version {v['ModelPackageVersion']} -> Rejected")
    sm.update_model_package(
        ModelPackageArn=target["ModelPackageArn"],
        ModelApprovalStatus="Approved",
        ApprovalDescription=f"Active champion via rollback to version {number}",
    )
    print(f"Active champion is now version {number}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["list", "approve", "reject", "rollback", "train"])
    p.add_argument("version", nargs="?", type=int, help="model version number")
    args = p.parse_args()

    sm = config.client("sagemaker")
    if args.command == "list":
        cmd_list(sm, config.client("s3"))
    elif args.command == "train":
        config.start(sm, config.TRAINING_PIPELINE)
    elif args.version is None:
        sys.exit(f"Provide a version number: python 05_models.py {args.command} <version>")
    elif args.command == "approve":
        cmd_set_status(sm, args.version, "Approved")
    elif args.command == "reject":
        cmd_set_status(sm, args.version, "Rejected")
    elif args.command == "rollback":
        cmd_rollback(sm, args.version)


if __name__ == "__main__":
    main()
