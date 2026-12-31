resource "aws_sns_topic" "alerts" {
  name              = "${local.prefix}-alerts"
  kms_master_key_id = aws_kms_key.main.id
}

resource "aws_sns_topic_subscription" "email" {
  topic_arn = aws_sns_topic.alerts.arn
  protocol  = "email"
  endpoint  = var.alert_email
}

data "aws_iam_policy_document" "topic" {
  statement {
    actions   = ["sns:Publish"]
    resources = [aws_sns_topic.alerts.arn]

    principals {
      type        = "Service"
      identifiers = ["events.amazonaws.com", "cloudwatch.amazonaws.com"]
    }
  }
}

resource "aws_sns_topic_policy" "alerts" {
  arn    = aws_sns_topic.alerts.arn
  policy = data.aws_iam_policy_document.topic.json
}

# --- Alarms ---

resource "aws_cloudwatch_metric_alarm" "drift" {
  alarm_name          = "${local.prefix}-data-drift"
  alarm_description   = "New customers look different from the training data. See predictions/<file>/drift_report.json."
  namespace           = local.namespace
  metric_name         = "DataDriftShare"
  statistic           = "Maximum"
  period              = 300
  evaluation_periods  = 1
  threshold           = local.settings.drift.share_alarm
  comparison_operator = "GreaterThanOrEqualToThreshold"
  treat_missing_data  = "notBreaching"
  alarm_actions       = [aws_sns_topic.alerts.arn]
}

resource "aws_cloudwatch_metric_alarm" "quality" {
  for_each = {
    "low-auc"      = { metric = "ModelAUC", limit = local.settings.quality.min_auc }
    "low-f1"       = { metric = "ModelF1Score", limit = local.settings.quality.min_f1 }
    "low-accuracy" = { metric = "ModelAccuracy", limit = local.settings.quality.min_accuracy }
  }

  alarm_name          = "${local.prefix}-${each.key}"
  namespace           = local.namespace
  metric_name         = each.value.metric
  statistic           = "Minimum"
  period              = 300
  evaluation_periods  = 1
  threshold           = each.value.limit
  comparison_operator = "LessThanThreshold"
  treat_missing_data  = "notBreaching"
}

# One alarm for all quality problems, so one bad file starts one retraining run.
resource "aws_cloudwatch_composite_alarm" "quality" {
  alarm_name        = "${local.prefix}-quality"
  alarm_description = "The model is making worse predictions. Retraining starts by itself; a new model will wait for approval."
  alarm_rule        = join(" OR ", [for a in aws_cloudwatch_metric_alarm.quality : "ALARM(\"${a.alarm_name}\")"])
  alarm_actions     = [aws_sns_topic.alerts.arn]
}

# The schedule or the retraining trigger could not start a pipeline.
resource "aws_cloudwatch_metric_alarm" "trigger" {
  alarm_name          = "${local.prefix}-trigger-failed"
  alarm_description   = "EventBridge could not start a pipeline."
  comparison_operator = "GreaterThanThreshold"
  threshold           = 0
  evaluation_periods  = 1
  treat_missing_data  = "notBreaching"
  alarm_actions       = [aws_sns_topic.alerts.arn]

  metric_query {
    id          = "total"
    expression  = "SUM(METRICS())"
    label       = "Failed starts"
    return_data = true
  }

  dynamic "metric_query" {
    for_each = {
      scoring = aws_cloudwatch_event_rule.schedule.name
      retrain = aws_cloudwatch_event_rule.retrain.name
    }
    content {
      id = metric_query.key
      metric {
        namespace   = "AWS/Events"
        metric_name = "FailedInvocations"
        period      = 300
        stat        = "Sum"
        dimensions = {
          RuleName = metric_query.value
        }
      }
    }
  }
}

# --- Triggers ---

resource "aws_cloudwatch_event_rule" "schedule" {
  name                = "${local.prefix}-daily-scoring"
  description         = "Score new files and check outcomes"
  schedule_expression = local.settings.scoring_schedule
}

resource "aws_cloudwatch_event_target" "schedule" {
  rule     = aws_cloudwatch_event_rule.schedule.name
  arn      = local.scoring
  role_arn = aws_iam_role.events.arn
}

resource "aws_cloudwatch_event_rule" "retrain" {
  name        = "${local.prefix}-retrain"
  description = "Start training when model quality drops"
  event_pattern = jsonencode({
    source      = ["aws.cloudwatch"]
    detail-type = ["CloudWatch Alarm State Change"]
    detail = {
      alarmName = [aws_cloudwatch_composite_alarm.quality.alarm_name]
      state     = { value = ["ALARM"] }
    }
  })
}

resource "aws_cloudwatch_event_target" "retrain" {
  rule     = aws_cloudwatch_event_rule.retrain.name
  arn      = local.training
  role_arn = aws_iam_role.events.arn
}

# --- Emails about runs and models ---

resource "aws_cloudwatch_event_rule" "failed" {
  name        = "${local.prefix}-run-failed"
  description = "A training or scoring run failed"
  event_pattern = jsonencode({
    source      = ["aws.sagemaker"]
    detail-type = ["SageMaker Model Building Pipeline Execution Status Change"]
    detail = {
      pipelineArn                    = [local.training, local.scoring]
      currentPipelineExecutionStatus = ["Failed", "Stopped"]
    }
  })
}

resource "aws_cloudwatch_event_target" "failed" {
  rule = aws_cloudwatch_event_rule.failed.name
  arn  = aws_sns_topic.alerts.arn

  input_transformer {
    input_paths = {
      status = "$.detail.currentPipelineExecutionStatus"
      run    = "$.detail.pipelineExecutionArn"
    }
    input_template = "\"Churn ${var.environment}: a pipeline run ended as <status>. Run: <run>\""
  }
}

resource "aws_cloudwatch_event_rule" "waiting" {
  name        = "${local.prefix}-model-waiting"
  description = "A new model needs approval"
  event_pattern = jsonencode({
    source      = ["aws.sagemaker"]
    detail-type = ["SageMaker Model Package State Change"]
    detail = {
      ModelPackageGroupName = [aws_sagemaker_model_package_group.models.model_package_group_name]
      ModelPackageStatus    = ["Completed"]
      ModelApprovalStatus   = ["PendingManualApproval"]
    }
  })
}

resource "aws_cloudwatch_event_target" "waiting" {
  rule = aws_cloudwatch_event_rule.waiting.name
  arn  = aws_sns_topic.alerts.arn

  input_transformer {
    input_paths = {
      version = "$.detail.ModelPackageVersion"
    }
    input_template = "\"Churn ${var.environment}: model version <version> beat the current one and is waiting for approval.\""
  }
}
