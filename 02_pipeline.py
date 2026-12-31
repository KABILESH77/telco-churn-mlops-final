"""Create or update the two SageMaker pipelines.

Usage:
  python 02_pipeline.py          save both pipelines to AWS
  python 02_pipeline.py --train  also start training
"""

import argparse
import os
import subprocess

import boto3
from sagemaker import image_uris
from sagemaker.model import Model
from sagemaker.model_metrics import MetricsSource, ModelMetrics
from sagemaker.network import NetworkConfig
from sagemaker.processing import ProcessingInput, ProcessingOutput
from sagemaker.sklearn.processing import SKLearnProcessor
from sagemaker.workflow.condition_step import ConditionStep
from sagemaker.workflow.conditions import ConditionGreaterThanOrEqualTo
from sagemaker.workflow.execution_variables import ExecutionVariables
from sagemaker.workflow.functions import Join, JsonGet
from sagemaker.workflow.model_step import ModelStep
from sagemaker.workflow.pipeline import Pipeline
from sagemaker.workflow.pipeline_context import PipelineSession
from sagemaker.workflow.properties import PropertyFile
from sagemaker.workflow.retry import (
    SageMakerJobExceptionTypeEnum,
    SageMakerJobStepRetryPolicy,
    StepExceptionTypeEnum,
    StepRetryPolicy,
)
from sagemaker.workflow.steps import ProcessingStep

import config

S = config.SETTINGS
SCRIPTS = config.ROOT / "scripts"
OPT = "/opt/ml/processing"


def code_version():
    if os.environ.get("GITHUB_SHA"):
        return os.environ["GITHUB_SHA"]
    git = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=config.ROOT,
        capture_output=True,
        text=True,
    )
    return git.stdout.strip() if git.returncode == 0 else "unknown"


def retries():
    # Only faults on the AWS side are retried. A failure in our own code or data is not.
    return [
        StepRetryPolicy(
            exception_types=[StepExceptionTypeEnum.SERVICE_FAULT, StepExceptionTypeEnum.THROTTLING],
            interval_seconds=30,
            backoff_rate=2.0,
            max_attempts=3,
        ),
        SageMakerJobStepRetryPolicy(
            exception_types=[
                SageMakerJobExceptionTypeEnum.INTERNAL_ERROR,
                SageMakerJobExceptionTypeEnum.CAPACITY_ERROR,
            ],
            interval_seconds=60,
            backoff_rate=2.0,
            max_attempts=3,
        ),
    ]


def job(session, name, script, inputs=(), outputs=(), arguments=None, isolated=False, **step):
    kms = f"alias/{config.PREFIX}"
    processor = SKLearnProcessor(
        framework_version=S["framework_version"],
        instance_type=S["instance_type"],
        instance_count=1,
        role=config.job_role(),
        base_job_name=f"{config.PREFIX}-{script[:-3]}",
        max_runtime_in_seconds=S["max_job_seconds"],
        volume_kms_key=kms,
        output_kms_key=kms,
        network_config=NetworkConfig(enable_network_isolation=True) if isolated else None,
        tags=[{"Key": "Project", "Value": S["project"]}, {"Key": "Environment", "Value": config.ENV}],
        sagemaker_session=session,
    )
    lib = ProcessingInput(source=str(SCRIPTS / "lib"), destination=f"{OPT}/input/lib", input_name="lib")
    return ProcessingStep(
        name=name,
        step_args=processor.run(
            code=str(SCRIPTS / script),
            inputs=[lib, *inputs],
            outputs=list(outputs),
            arguments=[str(a) for a in arguments] if arguments else None,
        ),
        retry_policies=retries(),
        **step,
    )


def output_uri(step, name):
    return step.properties.ProcessingOutputConfig.Outputs[name].S3Output.S3Uri


def training_pipeline(session):
    bucket, gate = config.bucket(), S["gate"]
    run = Join(on="/", values=[f"s3://{bucket}/runs", ExecutionVariables.PIPELINE_EXECUTION_ID])

    def out(name, source):
        return ProcessingOutput(output_name=name, source=source, destination=Join(on="/", values=[run, name]))

    prepare = job(
        session,
        name="PrepareData",
        script="preprocess.py",
        isolated=True,
        inputs=[ProcessingInput(source=f"s3://{bucket}/training/", destination=f"{OPT}/input/training")],
        outputs=[out(n, source=f"{OPT}/output/{n}") for n in ("train", "validation", "test")],
    )

    train = job(
        session,
        name="TrainModel",
        script="train.py",
        isolated=True,
        inputs=[
            ProcessingInput(source=output_uri(prepare, n), destination=f"{OPT}/input/{n}", input_name=n)
            for n in ("train", "validation")
        ],
        outputs=[out(name="model", source=f"{OPT}/output/model")],
        arguments=["--cutoff-beta", S["cutoff_beta"], "--code-version", code_version()],
    )

    report = PropertyFile("Evaluation", output_name="evaluation", path="evaluation.json")
    evaluate = job(
        session,
        name="EvaluateModel",
        script="evaluate.py",
        inputs=[
            ProcessingInput(source=output_uri(train, name="model"), destination=f"{OPT}/model", input_name="model"),
            ProcessingInput(source=output_uri(prepare, name="test"), destination=f"{OPT}/test", input_name="test"),
        ],
        outputs=[out(name="evaluation", source=f"{OPT}/evaluation")],
        arguments=[
            "--region", config.region(),
            "--model-group", config.MODEL_GROUP,
            "--min-auc", gate["min_auc"],
            "--min-f1-gain", gate["min_f1_gain"],
            "--min-confidence", gate["min_confidence"],
            "--min-recent-rows", gate["min_recent_rows"],
            "--max-group-recall-gap", gate["max_group_recall_gap"],
        ],
        property_files=[report],
    )

    model = Model(
        image_uri=image_uris.retrieve(
            "sklearn", config.region(), version=S["framework_version"], instance_type="ml.m5.large"
        ),
        model_data=Join(on="/", values=[output_uri(train, name="model"), "model.tar.gz"]),
        env={"SAGEMAKER_PROGRAM": "inference.py", "SAGEMAKER_SUBMIT_DIRECTORY": "/opt/ml/model/code"},
        role=config.job_role(),
        sagemaker_session=session,
    )
    register = ModelStep(
        name="RegisterModel",
        step_args=model.register(
            content_types=["text/csv"],
            response_types=["application/json"],
            inference_instances=["ml.m5.large"],
            transform_instances=["ml.m5.large"],
            model_package_group_name=config.MODEL_GROUP,
            approval_status="PendingManualApproval",  # a person always approves
            model_metrics=ModelMetrics(
                model_statistics=MetricsSource(
                    s3_uri=Join(on="/", values=[output_uri(evaluate, name="evaluation"), "evaluation.json"]),
                    content_type="application/json",
                )
            ),
        ),
    )

    check = ConditionStep(
        name="IsModelBetter",
        conditions=[
            ConditionGreaterThanOrEqualTo(
                left=JsonGet(step_name=evaluate.name, property_file=report, json_path="decision.promote"),
                right=1,
            )
        ],
        if_steps=[register],
        else_steps=[],
    )
    return Pipeline(name=config.TRAINING_PIPELINE, steps=[prepare, train, evaluate, check], sagemaker_session=session)


def scoring_pipeline(session):
    where = ["--region", config.region(), "--bucket", config.bucket(), "--namespace", config.NAMESPACE]
    score = job(
        session,
        name="ScoreNewFiles",
        script="predict.py",
        arguments=where
        + [
            "--model-group", config.MODEL_GROUP,
            "--psi-threshold", S["drift"]["psi_threshold"],
            "--min-rows", S["drift"]["min_rows"],
        ],
    )
    outcomes = job(session, name="CheckOutcomes", script="monitor.py", arguments=where)
    return Pipeline(name=config.SCORING_PIPELINE, steps=[score, outcomes], sagemaker_session=session)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train", action="store_true", help="start training after saving the pipelines")
    args = p.parse_args()

    config.account()
    session = PipelineSession(
        boto_session=boto3.Session(region_name=config.region()),
        default_bucket=config.bucket(),
        default_bucket_prefix="code",
    )
    tags = [{"Key": "Project", "Value": S["project"]}, {"Key": "Environment", "Value": config.ENV}]
    for pipeline in (training_pipeline(session), scoring_pipeline(session)):
        pipeline.upsert(role_arn=config.job_role(), tags=tags)
        print(f"Saved {pipeline.name}")

    if args.train:
        config.start(config.client("sagemaker"), config.TRAINING_PIPELINE)
        print("Next: python 05_models.py list")


if __name__ == "__main__":
    main()
