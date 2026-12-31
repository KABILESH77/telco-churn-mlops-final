"""Check the customer data and make training/base.csv.

Usage:
  python 01_prepare_data.py                 demo data: 80% for training, 20% as demo files
  python 01_prepare_data.py --file my.csv   your own data: every row is used for training
  python 01_prepare_data.py --upload        also upload base.csv to the bucket
"""

import argparse
import pathlib
import sys

import numpy as np

import config

sys.path.insert(0, str(config.ROOT / "scripts" / "lib"))
import common

LOCAL = config.ROOT / "data_local"


def use_all(source, out):
    raw = common.read_csv(source)
    common.validate(raw, need_target=True)
    out = pathlib.Path(out)
    out.mkdir(exist_ok=True)
    raw.to_csv(out / "base.csv", index=False)
    print(f"{len(raw)} rows in {out / 'base.csv'}")


def make_files(source, out):
    """Keep 80% for training. The other 20% become demo files that arrive 'later'."""
    raw = common.read_csv(source)
    common.validate(raw, need_target=True)
    raw = raw.sample(frac=1, random_state=42).reset_index(drop=True)
    cut = int(len(raw) * 0.8)
    base, later = raw[:cut], raw[cut:].copy()

    # Changed customers: higher prices, shorter stays, and 30% of outcomes swapped.
    drifted = later.copy()
    tenure = (drifted["tenure"].astype(float) * 0.4).round().clip(1, 72).astype(int)
    charge = (drifted["MonthlyCharges"].astype(float) * 1.45 + 25).round(2)
    drifted["tenure"], drifted["MonthlyCharges"] = tenure.astype(str), charge.astype(str)
    drifted["TotalCharges"] = (tenure * charge).round(2).astype(str)
    drifted["Contract"], drifted["PaymentMethod"] = "Month-to-month", "Electronic check"
    flip = np.random.default_rng(42).random(len(drifted)) < 0.30
    drifted.loc[flip, "Churn"] = drifted.loc[flip, "Churn"].map({"Yes": "No", "No": "Yes"})

    out = pathlib.Path(out)
    out.mkdir(exist_ok=True)
    base.to_csv(out / "base.csv", index=False)
    for name, df in (("normal", later), ("drifted", drifted)):
        (out / "outcomes").mkdir(exist_ok=True)
        df.drop(columns="Churn").to_csv(out / f"{name}.csv", index=False)
        df[["customerID", "Churn"]].to_csv(out / "outcomes" / f"{name}.csv", index=False)
    print(f"{len(base)} rows in base.csv, {len(later)} rows in each demo file. Folder: {out}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--file", help="your own CSV; leave out for the demo data")
    p.add_argument("--upload", action="store_true")
    p.add_argument("--replace", action="store_true", help="overwrite base.csv in the bucket")
    args = p.parse_args()

    if args.upload and not args.file and config.ENV == "prod":
        sys.exit("Demo data must not go to prod. Use --file with real data.")

    source = pathlib.Path(args.file or LOCAL / "telco.csv")
    if not source.exists():
        sys.exit(f"{source} not found. For the public demo data run: python data/download_dataset.py")

    (use_all if args.file else make_files)(source, LOCAL)

    if args.upload:
        s3, key = config.client("s3"), "training/base.csv"
        if common.list_csv(s3, config.bucket(), key) and not args.replace:
            sys.exit(f"{key} already exists. Use --replace to overwrite it (the old version is kept).")
        s3.upload_file(str(LOCAL / "base.csv"), config.bucket(), key)
        print(f"Uploaded s3://{config.bucket()}/{key}")


if __name__ == "__main__":
    main()
