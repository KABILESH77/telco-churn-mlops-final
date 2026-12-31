"""Measure real model quality once it is known who left.

Reads outcomes/<name>.csv (customerID, Churn) for a file that was already scored,
publishes the quality, and adds the customers to the training data.
"""

import argparse
import json
import os
import sys

sys.path[:0] = [
    "/opt/ml/processing/input/lib",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "lib"),
]
import common

MIN_COVERAGE = 0.8  # outcomes for only some customers would give a misleading score


def check_file(s3, bucket, key):
    name = os.path.basename(key)[:-4]
    scored = "predictions/{}/predictions.csv".format(name)
    if not common.list_csv(s3, bucket, scored):
        raise common.DataError("No predictions found for this file name")

    def read(k):
        return common.read_csv(s3.get_object(Bucket=bucket, Key=k)["Body"].read())

    outcomes = read(key)
    if not {common.ID, common.TARGET} <= set(outcomes.columns):
        raise common.DataError("Outcome files need the columns customerID and Churn")
    outcomes = outcomes[[common.ID, common.TARGET]]
    if outcomes[common.ID].duplicated().any():
        raise common.DataError("Repeated customerID values")

    predictions = read(scored)
    if len(set(predictions[common.ID]) & set(outcomes[common.ID])) < MIN_COVERAGE * len(predictions):
        raise common.DataError(
            "Outcomes cover less than {:.0%} of the scored customers".format(MIN_COVERAGE)
        )

    customers = read("processed/{}.csv".format(name)).drop(columns=[common.TARGET], errors="ignore")
    labelled = customers.merge(outcomes, on=common.ID)
    checked = common.validate(labelled, need_target=True)
    joined = checked[[common.ID, common.TARGET]].merge(predictions, on=common.ID)

    # The model's own yes/no answers are graded, so its cutoff at the time is respected.
    result = common.quality(joined[common.TARGET], joined["probability"].astype(float), 0.5)
    truth, pred = joined[common.TARGET].values, joined["prediction"].astype(int).values
    result.update({k: v for k, v in common.quality(truth, pred, 0.5).items() if k != "roc_auc"})
    result["model_version"] = int(joined["model_version"].iloc[0])

    # The scoring time comes first in the name, so training can tell which rows are newest.
    stamp = str(joined["scored_at"].iloc[0]).replace(":", "")
    s3.put_object(
        Bucket=bucket,
        Key="training/{}_{}.csv".format(stamp, name),
        Body=checked.to_csv(index=False).encode("utf-8"),
    )
    common.put_json(s3, bucket, "predictions/{}/quality_report.json".format(name), result)
    common.move(s3, bucket, key, "outcomes-processed/{}.csv".format(name))
    print(name, json.dumps(result))
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--region", required=True)
    p.add_argument("--bucket", required=True)
    p.add_argument("--namespace", required=True)
    args = p.parse_args()

    import boto3

    s3 = boto3.client("s3", region_name=args.region)
    results, rejected = [], 0
    for key in common.list_csv(s3, args.bucket, "outcomes/"):
        try:
            results.append(check_file(s3, args.bucket, key))
        except common.DataError as err:
            rejected += 1
            target = "rejected/outcomes-" + os.path.basename(key)
            common.put_json(s3, args.bucket, target + ".reason.json", {"file": key, "reason": str(err)})
            common.move(s3, args.bucket, key, target)
            print("REJECTED {}: {}".format(key, err))

    # Published last: these can start retraining, and the new training data must be in place.
    if results:
        def worst(field):
            values = [r[field] for r in results if r[field] is not None]
            return min(values) if values else None

        common.put_metrics(
            boto3.client("cloudwatch", region_name=args.region),
            args.namespace,
            {
                "ModelAUC": worst("roc_auc"),
                "ModelF1Score": worst("f1"),
                "ModelAccuracy": worst("accuracy"),
                "ModelRecall": worst("recall"),
            },
        )
    elif not rejected:
        print("No new outcomes")

    if rejected:
        sys.exit("{} outcome file(s) rejected. See rejected/ in the bucket.".format(rejected))


if __name__ == "__main__":
    main()
