terraform {
  required_version = ">= 1.10"

  backend "s3" {
    encrypt      = true
    use_lockfile = true
  }

  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 6.0"
    }
  }
}

provider "aws" {
  region              = var.region
  allowed_account_ids = [var.account_id]

  default_tags {
    tags = {
      Project     = local.settings.project
      Environment = var.environment
      ManagedBy   = "terraform"
    }
  }
}

variable "environment" {
  type = string

  validation {
    condition     = contains(["dev", "test", "prod"], var.environment)
    error_message = "Use dev, test or prod."
  }
}

variable "account_id" {
  type = string
}

variable "region" {
  type = string
}

variable "alert_email" {
  type = string
}

variable "retention_days" {
  description = "Days to keep scored customer files, predictions and rejected files."
  type        = number
  default     = 365
}

locals {
  # Shared with config.py, so names and limits cannot differ between the two.
  settings   = jsondecode(file("${path.module}/../settings.json"))
  prefix     = "${local.settings.project}-${var.environment}"
  namespace  = "TelcoChurn/${var.environment}"
  sagemaker  = "arn:aws:sagemaker:${var.region}:${var.account_id}"
  training   = "${local.sagemaker}:pipeline/${local.prefix}-training"
  scoring    = "${local.sagemaker}:pipeline/${local.prefix}-scoring"
  bucket_arn = "arn:aws:s3:::${local.prefix}-${var.account_id}-${var.region}"
}

resource "aws_sagemaker_model_package_group" "models" {
  model_package_group_name = "${local.prefix}-models"
}

output "bucket" {
  value = aws_s3_bucket.data.bucket
}

output "job_role" {
  value = aws_iam_role.jobs.arn
}
