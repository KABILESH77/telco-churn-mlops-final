"""Check that schedules, alarms and alert emails are in place. Changes nothing.

The resources themselves are created by Terraform (see infra/ and 00_setup.sh).
"""

import sys

import config


def problems(sns, events, cw, sm):
    found = []
    topic = f"arn:aws:sns:{config.region()}:{config.account()}:{config.PREFIX}-alerts"
    subs = sns.list_subscriptions_by_topic(TopicArn=topic)["Subscriptions"]
    if not any(s["SubscriptionArn"].startswith("arn:") for s in subs):
        found.append("No confirmed alert email. Open the link in the message from AWS.")

    rules = {r["Name"]: r["State"] for r in events.list_rules(NamePrefix=config.PREFIX)["Rules"]}
    for name in ("daily-scoring", "retrain", "run-failed", "model-waiting"):
        if rules.get(f"{config.PREFIX}-{name}") != "ENABLED":
            found.append(f"Rule {config.PREFIX}-{name} is missing or disabled")

    alarms = cw.describe_alarms(
        AlarmNamePrefix=config.PREFIX,
        AlarmTypes=["MetricAlarm", "CompositeAlarm"],
    )
    names = {a["AlarmName"] for a in alarms["MetricAlarms"] + alarms["CompositeAlarms"]}
    for name in ("data-drift", "low-auc", "low-f1", "low-accuracy", "quality", "trigger-failed"):
        if f"{config.PREFIX}-{name}" not in names:
            found.append(f"Alarm {config.PREFIX}-{name} is missing")

    pipelines = {p["PipelineName"] for p in sm.list_pipelines(PipelineNamePrefix=config.PREFIX)["PipelineSummaries"]}
    for name in (config.TRAINING_PIPELINE, config.SCORING_PIPELINE):
        if name not in pipelines:
            found.append(f"Pipeline {name} is missing. Run 02_pipeline.py.")
    return found


def main():
    found = problems(*(config.client(s) for s in ("sns", "events", "cloudwatch", "sagemaker")))
    for line in found:
        print("PROBLEM:", line)
    if found:
        sys.exit(1)
    print("Alerts, schedules, alarms and pipelines are in place.")


if __name__ == "__main__":
    main()
