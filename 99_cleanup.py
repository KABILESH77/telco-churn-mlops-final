"""Delete pipelines and registered model versions for a non-prod environment."""

import sys

import config

sys.path.insert(0, str(config.ROOT / "scripts" / "lib"))
import common


def main():
    if config.ENV == "prod":
        sys.exit("This script does not run against prod")

    sm = config.client("sagemaker")
    versions = common.list_versions(sm, config.MODEL_GROUP)
    print(
        f"Account {config.account()}, environment {config.ENV}: "
        f"this deletes 2 pipelines and {len(versions)} model version(s)."
    )
    if input(f"Type {config.PREFIX} to continue: ").strip() != config.PREFIX:
        sys.exit("Stopped. Nothing was deleted.")

    for v in versions:
        sm.delete_model_package(ModelPackageName=v["ModelPackageArn"])

    for name in (config.TRAINING_PIPELINE, config.SCORING_PIPELINE):
        try:
            sm.delete_pipeline(PipelineName=name)
            print(f"Deleted {name}")
        except sm.exceptions.ResourceNotFound:
            print(f"{name} was already gone")

    print("Next: ./00_setup.sh destroy (Terraform asks first, and refuses while the bucket holds data)")


if __name__ == "__main__":
    main()
