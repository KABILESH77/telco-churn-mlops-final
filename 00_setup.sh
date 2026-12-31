#!/usr/bin/env bash
# Create or update the AWS resources for one environment.
# Terraform shows its plan and asks before it changes anything.
# Usage:
#   CHURN_ENV=dev CHURN_ACCOUNT_ID=123456789012 AWS_REGION=ap-south-1 ALERT_EMAIL=team@example.com ./00_setup.sh
set -euo pipefail

cd "$(dirname "$0")"

: "${CHURN_ENV:?Set CHURN_ENV to dev, test or prod}"
: "${CHURN_ACCOUNT_ID:?Set CHURN_ACCOUNT_ID to the 12-digit account you mean to use}"
: "${AWS_REGION:?Set AWS_REGION}"
: "${ALERT_EMAIL:?Set ALERT_EMAIL to a team address}"

case "$CHURN_ENV" in
  dev|test|prod) ;;
  *) echo "CHURN_ENV must be dev, test or prod"; exit 1 ;;
esac

ACTUAL=$(aws sts get-caller-identity --query Account --output text)
if [ "$ACTUAL" != "$CHURN_ACCOUNT_ID" ]; then
  echo "Signed in to account $ACTUAL, but CHURN_ACCOUNT_ID is $CHURN_ACCOUNT_ID. Nothing was changed."
  exit 1
fi

STATE_BUCKET="telco-churn-tfstate-${CHURN_ACCOUNT_ID}-${AWS_REGION}"
if ! aws s3api head-bucket --bucket "$STATE_BUCKET" 2>/dev/null; then
  read -r -p "Create the bucket $STATE_BUCKET for Terraform state? [y/N] " OK
  [ "$OK" = "y" ] || exit 1
  if [ "$AWS_REGION" = "us-east-1" ]; then
    aws s3api create-bucket --bucket "$STATE_BUCKET" --region "$AWS_REGION"
  else
    aws s3api create-bucket --bucket "$STATE_BUCKET" --region "$AWS_REGION" \
      --create-bucket-configuration "LocationConstraint=$AWS_REGION"
  fi
  aws s3api put-bucket-versioning --bucket "$STATE_BUCKET" --versioning-configuration Status=Enabled
  aws s3api put-public-access-block --bucket "$STATE_BUCKET" \
    --public-access-block-configuration \
    BlockPublicAcls=true,IgnorePublicAcls=true,BlockPublicPolicy=true,RestrictPublicBuckets=true
fi

export TF_VAR_environment="$CHURN_ENV"
export TF_VAR_account_id="$CHURN_ACCOUNT_ID"
export TF_VAR_region="$AWS_REGION"
export TF_VAR_alert_email="$ALERT_EMAIL"

terraform -chdir=infra init -reconfigure \
  -backend-config="bucket=$STATE_BUCKET" \
  -backend-config="region=$AWS_REGION" \
  -backend-config="key=churn/$CHURN_ENV.tfstate"

terraform -chdir=infra "${1:-apply}"
