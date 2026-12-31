"""Score every new customer file in incoming/.

Each file is checked, compared with the training data, scored, then moved:
  good file -> predictions/<name>/ and processed/<name>.csv
  bad file  -> rejected/<name>.csv with the reason beside it

The job fails at the end if a file was rejected, which sends an alert.
"""

import argparse
import datetime
import json
import os
import sys

sys.path[:0] = [
    "/opt/ml/processing/input/lib",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "lib"),
]
import common


def score_file(s3, bucket, key, bundle, version, args):
    name = os.path.basename(key)[:-4]
    if common.list_csv(s3, bucket, "processed/{}.csv".format(name)):
        raise common.DataError("A file with this name was already scored; use a new name")

    df = common.validate(common.read_csv(s3.get_object(Bucket=bucket, Key=key)["Body"].read()))
    psi = common.drift_scores(bundle["meta"]["reference"], common.to_features(df))
    drifted = sorted(c for c, v in psi.items() if v >= args.psi_threshold)
    enough = len(df) >= args.min_rows
    now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    report = {
        "file": key,
        "rows": len(df),
        "model_version": version,
        "scored_at": now,
        "enough_rows_for_drift": enough,
        "drift_share": round(len(drifted) / len(psi), 4),
        "drifted_columns": drifted,
        "psi": psi,
    }

    out = common.predict_table(bundle, df)
    out["model_version"], out["scored_at"] = version, now
    s3.put_object(
        Bucket=bucket,
        Key="predictions/{}/predictions.csv".format(name),
        Body=out.to_csv(index=False).encode("utf-8"),
    )
    common.put_json(s3, bucket, "predictions/{}/drift_report.json".format(name), report)
    common.move(s3, bucket, key, "processed/{}.csv".format(name))
    print(json.dumps(report))
    return report


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--region", required=True)
    p.add_argument("--bucket", required=True)
    p.add_argument("--model-group", required=True)
    p.add_argument("--namespace", required=True)
    p.add_argument("--psi-threshold", type=float, default=0.2)
    p.add_argument("--min-rows", type=int, default=200)
    args = p.parse_args()

    import boto3

    s3 = boto3.client("s3", region_name=args.region)
    files = common.list_csv(s3, args.bucket, "incoming/")
    if not files:
        print("No new files")
        return

    champion = common.get_champion(boto3.client("sagemaker", region_name=args.region), args.model_group)
    if champion is None:
        sys.exit("No approved model. Approve one with 05_models.py first.")
    bundle = common.load_bundle(common.download(s3, champion["uri"]))

    reports, rejected = [], 0
    for key in files:
        try:
            reports.append(score_file(s3, args.bucket, key, bundle, champion["version"], args))
        except common.DataError as err:
            rejected += 1
            target = "rejected/" + os.path.basename(key)
            common.put_json(s3, args.bucket, target + ".reason.json", {"file": key, "reason": str(err)})
            common.move(s3, args.bucket, key, target)
            print("REJECTED {}: {}".format(key, err))

    # Drift in a small file is mostly noise, so it does not reach the alarm.
    shares = [r["drift_share"] for r in reports if r["enough_rows_for_drift"]]
    common.put_metrics(
        boto3.client("cloudwatch", region_name=args.region),
        args.namespace,
        {
            "DataDriftShare": max(shares) if shares else None,
            "FilesScored": len(reports),
            "FilesRejected": rejected,
        },
    )

    if rejected:
        sys.exit("{} file(s) rejected. See rejected/ in the bucket.".format(rejected))


if __name__ == "__main__":
    main()
