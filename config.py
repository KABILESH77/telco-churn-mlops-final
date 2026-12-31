"""Settings for one environment. Shared values live in settings.json, which Terraform reads too.

Set these before running any script that uses AWS:
  CHURN_ENV         dev, test or prod
  CHURN_ACCOUNT_ID  the 12-digit account you mean to use
  AWS_REGION        for example ap-south-1
"""

import functools
import json
import os
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent
SETTINGS = json.loads((ROOT / "settings.json").read_text())

ENV = os.environ.get("CHURN_ENV", "dev")
if ENV not in ("dev", "test", "prod"):
    sys.exit("CHURN_ENV must be dev, test or prod")

PREFIX = f"{SETTINGS['project']}-{ENV}"
TRAINING_PIPELINE = f"{PREFIX}-training"
SCORING_PIPELINE = f"{PREFIX}-scoring"
MODEL_GROUP = f"{PREFIX}-models"
NAMESPACE = f"TelcoChurn/{ENV}"


def region():
    value = os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION")
    if not value:
        sys.exit("Set AWS_REGION to the region you want to use")
    return value


@functools.lru_cache()
def account():
    """The account in use. Stops if it is not the one named in CHURN_ACCOUNT_ID."""
    wanted = os.environ.get("CHURN_ACCOUNT_ID")
    if not wanted:
        sys.exit("Set CHURN_ACCOUNT_ID to the AWS account you mean to use")
    import boto3
    actual = boto3.client("sts", region_name=region()).get_caller_identity()["Account"]
    if actual != wanted:
        sys.exit(
            f"Signed in to account {actual}, but CHURN_ACCOUNT_ID is {wanted}. Nothing was changed."
        )
    return actual


def bucket():
    return f"{PREFIX}-{account()}-{region()}"


def job_role():
    return f"arn:aws:iam::{account()}:role/{PREFIX}-jobs"


def client(service):
    account()  # check the account before any call
    import boto3
    return boto3.client(service, region_name=region())


def start(sm, pipeline, wait=True):
    arn = sm.start_pipeline_execution(PipelineName=pipeline)["PipelineExecutionArn"]
    print(f"Started {pipeline}: {arn}")
    while wait:
        run = sm.describe_pipeline_execution(PipelineExecutionArn=arn)
        status = run["PipelineExecutionStatus"]
        if status in ("Succeeded", "Failed", "Stopped"):
            steps = sm.list_pipeline_execution_steps(PipelineExecutionArn=arn)["PipelineExecutionSteps"]
            for step in reversed(steps):
                print(f"  {step['StepName']:<28} {step['StepStatus']} {step.get('FailureReason', '')}")
            if status != "Succeeded":
                sys.exit(f"{pipeline}: {status}")
            return arn
        time.sleep(20)
    return arn
