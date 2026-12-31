"""Download the IBM Telco Customer Churn dataset to data_local/telco.csv."""

import pathlib
import urllib.request

DATASET_URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
    "master/data/Telco-Customer-Churn.csv"
)
OUT = pathlib.Path(__file__).resolve().parent.parent / "data_local" / "telco.csv"


def main():
    OUT.parent.mkdir(exist_ok=True)
    urllib.request.urlretrieve(DATASET_URL, OUT)
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
