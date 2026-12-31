"""Check all training files, combine them and split them by customer."""

import argparse
import glob
import hashlib
import json
import os
import sys

import pandas as pd

sys.path[:0] = [
    "/opt/ml/processing/input/lib",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "lib"),
]
import common

BASE = "base.csv"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input-dir", default="/opt/ml/processing/input/training")
    p.add_argument("--output-dir", default="/opt/ml/processing/output")
    args = p.parse_args()

    # base.csv first, then later files oldest to newest: monitor.py starts their names with the timestamp.
    files = sorted(
        glob.glob(os.path.join(args.input_dir, "**", "*.csv"), recursive=True),
        key=lambda f: (os.path.basename(f) != BASE, os.path.basename(f)),
    )
    if not files:
        raise common.DataError("No training files found")

    frames, manifest = [], []
    for path in files:
        with open(path, "rb") as f:
            body = f.read()
        try:
            df = common.validate(common.read_csv(body), need_target=True)
        except common.DataError as err:
            raise common.DataError("{}: {}".format(os.path.basename(path), err))
        df["recent"] = int(os.path.basename(path) != BASE)
        frames.append(df)
        manifest.append({
            "file": os.path.basename(path),
            "rows": len(df),
            "sha256": hashlib.sha256(body).hexdigest(),
        })

    # A customer seen again keeps only the newest row.
    data = pd.concat(frames, ignore_index=True).drop_duplicates(common.ID, keep="last")
    where = data[common.ID].map(common.split_of)

    for name in ("train", "validation", "test"):
        part = data[where == name]
        if part[common.TARGET].nunique() < 2:
            raise common.DataError(
                "The {} split needs customers who left and customers who stayed".format(name)
            )
        os.makedirs(os.path.join(args.output_dir, name), exist_ok=True)
        part.to_csv(os.path.join(args.output_dir, name, name + ".csv"), index=False)
        print("{}: {} rows".format(name, len(part)))

    with open(os.path.join(args.output_dir, "train", "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)


if __name__ == "__main__":
    main()
