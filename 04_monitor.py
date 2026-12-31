"""Send files to the scoring pipeline and read the results. A daily run also happens on its own.

Usage:
  python 04_monitor.py score data_local/normal.csv              score customers
  python 04_monitor.py outcomes data_local/outcomes/normal.csv  later, say who left (same file name)
  python 04_monitor.py report normal                            show drift and quality
"""

import argparse
import json
import pathlib
import sys

import config


def upload(s3, path, folder):
    path = pathlib.Path(path)
    if path.suffix != ".csv":
        sys.exit("Use a .csv file")
    s3.upload_file(str(path), config.bucket(), f"{folder}/{path.name}")
    print(f"Uploaded {folder}/{path.name}")


def report(s3, name):
    sys.path.insert(0, str(config.ROOT / "scripts" / "lib"))
    import common

    base = f"s3://{config.bucket()}/predictions/{name}/"
    drift = json.loads(common.download(s3, base + "drift_report.json"))
    print(f"Scored {drift['rows']} customers with model version {drift['model_version']}")
    print(f"Drifted columns ({drift['drift_share']:.0%}): {', '.join(drift['drifted_columns']) or 'none'}")
    if not drift["enough_rows_for_drift"]:
        print("Too few rows for a reliable drift check, so the alarm ignores this file")
    try:
        print("Quality:", json.dumps(json.loads(common.download(s3, base + "quality_report.json"))))
    except s3.exceptions.NoSuchKey:
        print("Quality: waiting for outcomes")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["score", "outcomes", "report"])
    p.add_argument("name", help="a CSV file, or for report the file name without .csv")
    args = p.parse_args()

    s3 = config.client("s3")
    if args.command != "report":
        upload(s3, args.name, "incoming" if args.command == "score" else "outcomes")
        config.start(config.client("sagemaker"), config.SCORING_PIPELINE)
    report(s3, pathlib.Path(args.name).stem)


if __name__ == "__main__":
    main()
