"""Serving code stored inside model.tar.gz, for SageMaker endpoints and batch transform."""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common


def model_fn(model_dir):
    return common.load_bundle_dir(model_dir)


def input_fn(body, content_type):
    if content_type.split(";")[0].strip() != "text/csv":
        raise ValueError("Send text/csv with a header row, not {}".format(content_type))
    raw = body.encode("utf-8") if isinstance(body, str) else bytes(body)
    return common.validate(common.read_csv(raw))


def predict_fn(df, bundle):
    return common.predict_table(bundle, df)


def output_fn(table, accept):
    return json.dumps(table.to_dict(orient="records"))
