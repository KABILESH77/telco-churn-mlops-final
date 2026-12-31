# Telco Customer Churn — Production-Grade Automated Batch MLOps on AWS SageMaker AI & Terraform

![AWS Region](https://img.shields.io/badge/AWS_Region-ap--south--1_(Configurable)-1E293B?style=flat-square)
![IaC](https://img.shields.io/badge/Terraform->=1.10_(AWS_Provider_~>6.0)-7B42BC?style=flat-square)
![Compute](https://img.shields.io/badge/Compute-ml.t3.medium_(Serverless_Batch)-0D9488?style=flat-square)
![SageMaker SDK](https://img.shields.io/badge/SageMaker_SDK-2.257.10-D97706?style=flat-square)
![ML Stack](https://img.shields.io/badge/Model-scikit--learn_1.2.2_GBM-334155?style=flat-square)
![Environments](https://img.shields.io/badge/Environments-dev_%7C_test_%7C_prod-16A34A?style=flat-square)

An end-to-end, **Terraform-managed batch MLOps platform** on **Amazon SageMaker AI** for telecom customer churn prediction. Rather than a notebook prototype, this repository implements the complete production lifecycle:

1. **Automated Training & Hyperparameter Selection** (`telco-churn-<env>-training` pipeline) with deterministic customer-ID splitting, probability cutoff tuning, bootstrap statistical gating, and subgroup fairness auditing.
2. **Daily Unlabeled Batch Scoring** (`telco-churn-<env>-scoring` pipeline) producing retention-ready customer risk lists with **top 3 per-customer churn reasons** and **Population Stability Index (PSI) data drift checks**.
3. **Closed-Loop Outcome Feedback & Self-Healing Retraining** that matches real churn outcomes back to past predictions, publishes live **AUC / F1 / Accuracy** metrics to CloudWatch, appends newly labeled customers to training data, and triggers automatic retraining via **EventBridge** while protecting production with a hard **Champion vs. Challenger quality gate**.

---

## Implementation Demo Video

> **Watch the full end-to-end AWS walkthrough** (Terraform provisioning → Pipeline training → Manual approval → Healthy & Drifted batch scoring → CloudWatch Composite Alarm → Automatic EventBridge retraining → Quality Gate protection):

<!-- OPTION A (Easiest): Delete this comment and drag-and-drop your .mp4 video directly into GitHub's README editor! -->
<!-- OPTION B (YouTube/Loom): Uncomment the line below and replace VIDEO_ID with your link -->
https://www.youtube.com/watch?v=zkPu4b3CO_Q

---

## Table of Contents

1. [What Problem Are We Solving?](#1-what-problem-are-we-solving)
2. [End-to-End Architecture Diagram & Workflow](#2-end-to-end-architecture-diagram--workflow)
3. [Production Features & End-to-End Achievements](#3-production-features--end-to-end-achievements)
4. [Complete File-by-File & Code-Level Guide](#4-complete-file-by-file--code-level-guide)
5. [Step-by-Step Deployment Guide (Dev → Test → Production)](#5-step-by-step-deployment-guide-dev--test--production)
6. [Day-2 Operations (Scoring, Outcomes, Approval & Rollback)](#6-day-2-operations-scoring-outcomes-approval--rollback)
7. [Verified End-to-End AWS Run Results](#7-verified-end-to-end-aws-run-results)
8. [Troubleshooting & Real-World AWS Lessons Learned](#8-troubleshooting--real-world-aws-lessons-learned)
9. [Safe Teardown & Cost Control](#9-safe-teardown--cost-control)

---

## 1. What Problem Are We Solving?

**Customer Churn** occurs when a telecom subscriber cancels their plan (`Churn = 1`) instead of staying (`Churn = 0`). Acquiring a new subscriber costs roughly **5x–7x more** than retaining an existing one.

Using **19 customer attributes** (demographics, contract type, tenure, billing charges, and subscribed internet/streaming add-ons), this system outputs a daily actionable CSV (`predictions/<batch>/predictions.csv`) for retention teams:

```csv
customerID,probability,prediction,reason_1,reason_2,reason_3,model_version,scored_at
3926-CUQZX,0.6136,1,tenure=1.0,TotalCharges=45.1,,1,2026-12-31T14:39:52Z
9651-GTSAQ,0.2928,1,MonthlyCharges=106.1,StreamingTV=Yes,StreamingMovies=Yes,1,2026-12-31T14:39:52Z
3745-HRPHI,0.028,0,,,,1,2026-12-31T14:39:52Z
```

**Why MLOps instead of a one-time script?** Customer behavior shifts when pricing, competitors, or contract offers change. This system continuously checks whether incoming customers look different (**Data Drift**), measures real-world accuracy once actual cancellations arrive (**Model Drift**), retrains automatically when quality falls, and **refuses to promote a broken or noisy retrained model** over the live Champion.

---

## 2. End-to-End Architecture Diagram & Workflow

```mermaid
flowchart TB
    subgraph INFRA["0. INFRASTRUCTURE LAYER (Terraform >= 1.10 · infra/)"]
        direction LR
        Settings["settings.json<br/>Shared Single Source of Truth"]
        TF["Terraform (main, storage, iam, alerts)<br/>S3 Native Lockfile · KMS CMK · Least-Privilege IAM"]
        Settings --> TF
    end

    subgraph TRAIN["1. TRAINING PIPELINE (telco-churn-&lt;env&gt;-training · Network Isolated)"]
        direction LR
        S3Train[("S3 training/<br/>base.csv + labelled outcomes")] --> Prep["PrepareData<br/>preprocess.py<br/>Validate · Dedupe · SHA-256 Split"]
        Prep --> Trn["TrainModel<br/>train.py<br/>4 GBM Trials · Cutoff Tuning<br/>-> model.tar.gz"]
        Trn --> Eval["EvaluateModel<br/>evaluate.py<br/>Bootstrap F1 Gate · Fairness Audit"]
        Eval --> Gate{"IsModelBetter?<br/>AUC >= 0.80 &<br/>F1 Gain >= +0.005 (90% conf)"}
        Gate -- "YES (promote=1)" --> Reg["RegisterModel<br/>SageMaker Model Registry<br/>Status: PendingManualApproval"]
        Gate -- "NO (promote=0)" --> Keep["Blocked!<br/>Current Champion Stays Safe"]
        Reg --> Human["Human Approves / Rollback<br/>05_models.py"]
    end

    subgraph SCORE["2. DAILY SCORING PIPELINE (telco-churn-&lt;env&gt;-scoring · 02:00 UTC)"]
        direction LR
        S3In[("S3 incoming/<br/>Unlabeled CSVs")] --> Pred["ScoreNewFiles<br/>predict.py<br/>Validate · PSI Drift · Score + Top 3 Reasons"]
        Pred -- "Bad File" --> Rej[("S3 rejected/<br/>+ .reason.json")]
        Pred -- "Good File" --> S3Pred[("S3 predictions/&lt;name&gt;/<br/>predictions.csv + drift_report.json")]
        S3Pred --> Team["Retention Team<br/>Contacts High-Risk Customers"]
        S3Out[("S3 outcomes/<br/>Real Churn Labels")] --> Mon["CheckOutcomes<br/>monitor.py<br/>Match by ID · Grade Real Quality"]
        S3Pred -. "Matched by customerID" .-> Mon
    end

    subgraph AUTO["3. MONITORING, ALERTS & SELF-HEALING LOOP"]
        direction LR
        CW["CloudWatch Alarms<br/>DataDrift (>=20%)<br/>Composite Quality (AUC&lt;0.75 OR F1&lt;0.50 OR Acc&lt;0.70)<br/>TriggerFailed (&gt;0)"]
        SNS["Encrypted SNS Topic<br/>Email Alerts:<br/>Drift · Quality · Failed Run · Model Waiting"]
        EB["EventBridge Rules<br/>Daily 02:00 UTC Schedule<br/>Auto-Retrain on Quality ALARM"]
        CW --> SNS
        CW -- "Composite Quality ALARM" --> EB
    end

    Human -- "Latest Approved Champion" --> Pred
    Pred -- "DataDriftShare" --> CW
    Mon -- "ModelAUC, ModelF1Score, ModelAccuracy" --> CW
    Mon -- "Appends Labelled Rows -> training/" --> S3Train
    EB -- "StartPipelineExecution (IAM: events role)" --> TRAIN
    EB -. "Cron 02:00 UTC" .-> SCORE
```

### How the 3 Layers Work Together (Plain English)
1. **Training Layer (`telco-churn-<env>-training`):** Combines `training/base.csv` with all newly labeled outcome batches, hashes each `customerID` via SHA-256 into fixed `train` (68%), `validation` (12%), and `test` (20%) splits so a test customer is *never* trained on, tunes 4 `GradientBoostingClassifier` candidates + the optimal probability cutoff, runs a 1,000-round bootstrap F1 comparison and demographic fairness check against the live Champion, and registers a new version **only** if all gates pass. Every version waits in `PendingManualApproval` until a human approves it.
2. **Daily Scoring Layer (`telco-churn-<env>-scoring`):** Runs automatically every day at `02:00 UTC` (or on demand via `04_monitor.py`). `ScoreNewFiles` validates incoming CSVs (quarantining corrupt files into `rejected/` with an exact `.reason.json`), computes PSI drift on all 19 columns, scores customers with the latest `Approved` Champion, and writes retention predictions + top 3 risk reasons. `CheckOutcomes` matches real churn outcomes back to past predictions, grades true production quality, saves those labeled rows into `training/` for future retraining, and publishes CloudWatch metrics **last** (guaranteeing new training data is in S3 before retraining can fire).
3. **Monitoring & Self-Healing Layer:** Data drift alone emails operators (avoiding unnecessary retraining if predictions are still accurate). When real outcome quality drops (`AUC < 0.75` OR `F1 < 0.50` OR `Accuracy < 0.70`), a **CloudWatch Composite Alarm** sends one alert email and fires **EventBridge** to invoke `StartPipelineExecution` on the training pipeline automatically.

---

## 3. Production Features & End-to-End Achievements

| Area | What Was Implemented | Why It Matters in Production |
| :--- | :--- | :--- |
| **Infrastructure as Code** | Terraform `>= 1.10` (`infra/*.tf`) with **S3 native lockfile** (`use_lockfile = true`, no DynamoDB table needed) & AWS Provider `~> 6.0` | Reproducible, version-controlled `dev`, `test`, and `prod` environments with zero console drift |
| **Security & Encryption** | Customer-managed **KMS CMK** (auto-rotation enabled) encrypting S3 objects, SNS alerts, and SageMaker job volumes; HTTPS-only S3 policy; S3 Public Access Block; network-isolated `PrepareData`/`TrainModel` jobs | Protects customer PII in transit and at rest; prevents training containers from making outbound internet calls |
| **Least-Privilege IAM** | Dedicated `<prefix>-jobs` and `<prefix>-events` roles with `aws:SourceAccount` confused-deputy conditions and exact resource ARNs | Replaces broad `*FullAccess` sandbox policies with production-scoped permissions |
| **Wrong-Account Guard** | Both `00_setup.sh`, Terraform (`allowed_account_ids`), and `config.py` (`sts:GetCallerIdentity` check) halt immediately if `CHURN_ACCOUNT_ID` does not match the active AWS session | Prevents accidentally deploying `dev` experiments into a `prod` AWS account |
| **Zero-Quota-Wait Compute** | All steps run as ephemeral `ml.t3.medium` Processing Jobs (`$0/hour` when idle); no always-on Endpoints, Step Functions, Lambda, or retired SageMaker Model Monitor | Works immediately in new AWS accounts (bypassing `ml.m5.large` quota=0 blockers) and eliminates idle hourly bills |
| **Data Validation & Quarantine** | Strict schema, duplicate-ID, missing-rate (`<= 5%`), and range/category checks (`<= 1%` invalid) in `common.py`; bad files moved to `rejected/` with `.reason.json` | Stops corrupt upstream CRM exports from poisoning predictions or training data |
| **Deterministic Leakage-Free Splits** | `SHA-256(customerID) % 100` permanently assigns every customer to `test` (`<20`), `validation` (`20..31`), or `train` (`32..99`) | Test customers never leak into training across months of incremental retraining |
| **Cutoff & Model Tuning** | Evaluates 4 GBM hyperparameter configs on validation AUC, then scans thresholds `0.10–0.90` to optimize $F_\beta$ (`cutoff_beta = 1.0`) | Lifted baseline F1 from ~`0.58` (fixed 0.50 cutoff) to **`0.6519`** on the same dataset |
| **Per-Customer Explainability** | Counterfactual feature-attribution loop compares each customer against a typical median/mode customer and outputs `reason_1`, `reason_2`, `reason_3` | Gives retention agents concrete talking points (e.g., `MonthlyCharges=106.1`, `tenure=1.0`) |
| **Statistical & Fairness Gating** | Requires `AUC >= 0.80`, F1 gain `>= +0.005` with `>= 90%` bootstrap confidence (1,000 resamples), plus recall-gap auditing across `gender` and `SeniorCitizen` | Prevents random noise or corrupted data from overwriting a healthy live Champion |
| **Serving-Ready Bundles** | `model.tar.gz` bundles `model.joblib`, `metadata.json`, `code/inference.py`, and `code/common.py` | Ready for instant SageMaker Endpoint or Batch Transform deployment if real-time inference is needed later |
| **Human Approval & 1-Command Rollback** | Every registered model starts as `PendingManualApproval`; `05_models.py rollback <ver>` safely reverts the live Champion | Keeps humans in control of releases and enables instant recovery |
| **Prod Data Safety** | `01_prepare_data.py` blocks demo data in `prod`; `99_cleanup.py` refuses to run in `prod`; Terraform refuses to destroy a non-empty S3 data bucket | Guards live customer records against accidental deletion |

---

## 4. Complete File-by-File & Code-Level Guide

```text
telco-churn-mlops/
├── settings.json                # Shared config read by BOTH Python & Terraform
├── config.py                    # Env validation, AWS account guard & pipeline runner
├── requirements.txt             # Exact pinned SDK & ML dependencies (Python 3.11)
├── .gitignore                   # Excludes datasets, models, .terraform & tfstate
├── 00_setup.sh                  # Terraform state bucket bootstrap + init + apply/destroy
├── 01_prepare_data.py           # Data validation, demo splits & S3 training/base.csv upload
├── 02_pipeline.py               # Builds & upserts Training and Scoring SageMaker Pipelines
├── 03_automation.py             # Read-only audit of SNS, EventBridge, Alarms & Pipelines
├── 04_monitor.py                # CLI to submit score/outcomes batches & view reports
├── 05_models.py                 # CLI to list, approve, reject, rollback & train models
├── 99_cleanup.py                # Non-prod cleanup for pipelines & registered model versions
├── data/
│   └── download_dataset.py      # Downloads public IBM Telco CSV (7,043 rows)
├── infra/
│   ├── main.tf                  # Terraform backend, AWS provider, variables, locals & Registry group
│   ├── storage.tf               # KMS CMK, S3 data bucket, encryption, HTTPS policy & lifecycle
│   ├── iam.tf                   # Least-privilege IAM roles for SageMaker jobs & EventBridge
│   └── alerts.tf                # Encrypted SNS, 6 CloudWatch Alarms & 4 EventBridge Rules
└── scripts/
    ├── preprocess.py            # Container Step: combine training CSVs, dedupe & SHA-256 split
    ├── train.py                 # Container Step: 4 GBM trials, cutoff tuning & bundle packaging
    ├── evaluate.py              # Container Step: Champion vs Challenger bootstrap gate & fairness
    ├── predict.py               # Container Step: validate, PSI drift, batch score & explain
    ├── monitor.py               # Container Step: match outcomes, grade real quality & append data
    ├── plot_dashboard.py        # Local script: generates 3-panel drift/quality/version PNG
    └── lib/
        ├── common.py            # Shared validation, PSI, metrics, explainability, S3 & SM helpers
        └── inference.py         # SageMaker serving hooks (model_fn, input_fn, predict_fn, output_fn)
```

### A. Configuration & Environment Guardrails

| File | Key Code & Responsibilities |
| :--- | :--- |
| **`settings.json`** | Single source of truth for `project` (`telco-churn`), `instance_type` (`ml.t3.medium`), `framework_version` (`1.2-1`), `max_job_seconds` (`3600`), `drift` (`psi_threshold: 0.2`, `share_alarm: 0.2`, `min_rows: 200`), `quality` (`min_auc: 0.75`, `min_f1: 0.5`, `min_accuracy: 0.7`), `gate` (`min_auc: 0.8`, `min_f1_gain: 0.005`, `min_confidence: 0.9`, `min_recent_rows: 300`, `max_group_recall_gap: 0.15`), `cutoff_beta` (`1.0`), and `scoring_schedule` (`cron(0 2 * * ? *)`). |
| **`config.py`** | Reads `settings.json`, enforces `CHURN_ENV in ("dev", "test", "prod")`, derives all resource names (`PREFIX`, `TRAINING_PIPELINE`, `SCORING_PIPELINE`, `MODEL_GROUP`, `NAMESPACE`), verifies `sts:GetCallerIdentity()["Account"] == CHURN_ACCOUNT_ID` before any AWS client is created (`account()`, `client()`), and provides `start()` to trigger a pipeline and poll step statuses every 20s. |
| **`requirements.txt`** | Pins `sagemaker==2.257.10`, `boto3==1.45.11`, `numpy==1.26.4`, `pandas==2.3.3`, `scikit-learn==1.2.2`, and `matplotlib==3.10.0` so local execution matches the SageMaker `1.2-1` SKLearn container. |

### B. Terraform Infrastructure (`infra/` + `00_setup.sh`)

| File | Exact AWS Resources Provisioned |
| :--- | :--- |
| **`00_setup.sh`** | Validates required env vars (`CHURN_ENV`, `CHURN_ACCOUNT_ID`, `AWS_REGION`, `ALERT_EMAIL`), confirms active AWS account ID matches, bootstraps a versioned & public-blocked state bucket (`telco-churn-tfstate-<account>-<region>`), runs `terraform -chdir=infra init -reconfigure`, and executes `apply` (or `plan`/`destroy` when passed as `$1`). |
| **`infra/main.tf`** | Configures Terraform `>= 1.10`, encrypted S3 backend with `use_lockfile = true`, `hashicorp/aws ~> 6.0`, `allowed_account_ids = [var.account_id]`, global `default_tags`, shared `locals` decoded from `../settings.json`, and `aws_sagemaker_model_package_group.models` (`<prefix>-models`). |
| **`infra/storage.tf`** | Creates `aws_kms_key.main` (with key rotation & key policy allowing CloudWatch/EventBridge to publish to encrypted SNS), alias `alias/<prefix>`, `aws_s3_bucket.data` (`<prefix>-<account>-<region>`), S3 versioning, SSE-KMS (`bucket_key_enabled = true`), Public Access Block, an `HttpsOnly` deny bucket policy (`aws:SecureTransport = false`), and lifecycle expiration (`retention_days = 365` for operational prefixes, `90` days for old versions, `7` days for aborted multipart uploads). |
| **`infra/iam.tf`** | Provisions two least-privilege roles with `aws:SourceAccount` trust conditions: **(1) `<prefix>-jobs`** for SageMaker (scoped S3 bucket, KMS `DescribeKey`/`Encrypt`/`Decrypt`/`GenerateDataKey*`/`CreateGrant`, `processing-job/pipelines-*`, Model Registry `CreateModelPackage`/`CreateModelPackageGroup`/`Describe*`, self-only `iam:PassRole`, namespace-locked `cloudwatch:PutMetricData`, ProcessingJobs logs, and `sagemaker-scikit-learn` ECR pull); **(2) `<prefix>-events`** for EventBridge (allowed *only* `sagemaker:StartPipelineExecution` on the 2 pipelines). |
| **`infra/alerts.tf`** | Creates KMS-encrypted SNS topic `<prefix>-alerts` + email subscription + publish policy; **6 CloudWatch Alarms** (`data-drift`, `low-auc`, `low-f1`, `low-accuracy`, composite `quality` combining the 3 quality alarms via `OR`, and `trigger-failed` summing EventBridge `FailedInvocations`); and **4 EventBridge Rules** (`daily-scoring` cron, `retrain` listening for composite `quality` entering `ALARM`, `run-failed` emailing on Failed/Stopped runs, and `model-waiting` emailing on `PendingManualApproval` models). |

### C. Container ML & Monitoring Scripts (`scripts/` & `scripts/lib/`)

| File | Functions & Internal Logic |
| :--- | :--- |
| **`scripts/lib/common.py`** | Core shared library mounted into every Processing job and embedded in `model.tar.gz`. Implements strict schema/range `validate()` (`MAX_MISSING=5%`, `MAX_INVALID=1%`, normalizing `SeniorCitizen` values), deterministic `split_of(customer_id)` via SHA-256, PSI drift (`build_reference()` with a dedicated bin for missing numeric values, `drift_scores()`), `quality()` metrics, counterfactual `predict_table()` (measures how much each feature increases risk relative to the typical median/mode customer and extracts top 3 reasons with effect `> 0.005`), `save_bundle()`/`load_bundle()`, and AWS S3/SageMaker/CloudWatch helpers (notably `get_champion()` intentionally lets AWS errors bubble up rather than pretending no champion exists). |
| **`scripts/lib/inference.py`** | Standard SageMaker serving interface (`model_fn`, `input_fn`, `predict_fn`, `output_fn`) packaged under `code/` inside `model.tar.gz` so registered models work out-of-the-box with SageMaker Endpoints or Batch Transform. |
| **`scripts/preprocess.py`** | Reads all CSVs in `training/` (`base.csv` first, followed by timestamped outcome files oldest-to-newest), validates every file, flags `recent = 1` on non-base files, deduplicates by `customerID` (`keep="last"`), writes `train.csv`, `validation.csv`, and `test.csv` using `split_of()`, ensures both classes appear in every split, and writes `manifest.json` with SHA-256 hashes of every input file. |
| **`scripts/train.py`** | Fits 4 `GradientBoostingClassifier` candidate configs inside a `ColumnTransformer` (`SimpleImputer(median)` + `OneHotEncoder(handle_unknown="ignore")`), selects the highest validation ROC AUC model, scans probability thresholds `0.10–0.90` (`0.01` step) to maximize $F_\beta$ (`best_cutoff()`), computes PSI reference bins + typical customer medians/modes, records code SHA + Python/sklearn versions, and writes `model.tar.gz`. |
| **`scripts/evaluate.py`** | Evaluates the Challenger on `recent` test customers once `>= 300` rows are available (falling back to full `test.csv` initially). Downloads the live `Approved` Champion from Model Registry, runs 1,000-round paired bootstrap resampling (`f1_gain()`), audits recall parity across `gender` and `SeniorCitizen` (`by_group()`, flagging `fairness_review_needed` when gap `> 0.15` on groups with `>= 30` leavers), executes `decide()` (`min_auc >= 0.80`, `gain >= +0.005`, `confidence >= 90%`), and writes `evaluation.json`. |
| **`scripts/predict.py`** | Daily batch scoring job (`ScoreNewFiles`). Iterates over `incoming/*.csv`, rejects already-scored filenames or invalid schemas into `rejected/<name>.csv` + `.reason.json`, computes per-feature PSI (`enough_rows_for_drift = len >= 200`), generates `predictions/<name>/predictions.csv` and `drift_report.json`, archives raw input to `processed/<name>.csv`, publishes `DataDriftShare`, `FilesScored`, `FilesRejected` to CloudWatch, and exits non-zero if any file was rejected (triggering a failure email). |
| **`scripts/monitor.py`** | Ground-truth outcome job (`CheckOutcomes`). Iterates over `outcomes/*.csv`, verifies `customerID` & `Churn` columns, uniqueness, and `>= 80%` coverage against saved predictions, merges labels with `processed/<name>.csv`, validates rows, grades real AUC/F1/Accuracy/Recall/Precision (preserving the model's exact prediction cutoff from scoring time), writes newly labeled rows to `training/<timestamp>_<name>.csv` **before** publishing CloudWatch metrics (`ModelAUC`, `ModelF1Score`, `ModelAccuracy`, `ModelRecall`) so any triggered retraining immediately consumes the new data, saves `quality_report.json`, and moves outcomes to `outcomes-processed/`. |
| **`scripts/plot_dashboard.py`** | Downloads `drift_report.json`, `quality_report.json`, and Model Registry evaluation history to save a 3-panel PNG summary (`model_and_drift_dashboard.png`). |

### D. CLI Entry Points (`01`–`05`, `99`, `data/`)

| File | Purpose & Usage |
| :--- | :--- |
| **`data/download_dataset.py`** | Downloads the public IBM Telco Customer Churn CSV (`7,043` rows) to `data_local/telco.csv`. |
| **`01_prepare_data.py`** | Validates input data. Without `--file`, splits demo data into 80% `base.csv` + 20% `normal.csv` & synthetic `drifted.csv` (with matching `outcomes/*.csv`). With `--file my.csv`, uses 100% of your real dataset as `base.csv`. `--upload` uploads `training/base.csv` to S3 (blocks demo data in `prod` and requires `--replace` to overwrite). |
| **`02_pipeline.py`** | Builds and upserts both SageMaker Pipelines (`<prefix>-training` and `<prefix>-scoring`) with KMS disk/output encryption, network isolation on `PrepareData`/`TrainModel`, and AWS-fault-only retry policies (`SERVICE_FAULT`, `THROTTLING`, `INTERNAL_ERROR`, `CAPACITY_ERROR`). Passing `--train` starts an immediate training run. |
| **`03_automation.py`** | Read-only deployment health check verifying: confirmed SNS email subscription, all 4 EventBridge rules `ENABLED`, all 6 CloudWatch alarms present, and both SageMaker Pipelines deployed. |
| **`04_monitor.py`** | CLI helper for `score <csv>` (uploads to `incoming/`, runs scoring pipeline, prints report), `outcomes <csv>` (uploads to `outcomes/`, runs scoring pipeline, prints real quality), and `report <name>` (re-prints saved drift & quality reports). |
| **`05_models.py`** | Model Registry governance CLI: `list` (shows version, status, AUC/F1/Acc, fairness flag, gate reason), `approve <ver>`, `reject <ver>`, `rollback <ver>` (rejects newer approved versions so `<ver>` becomes the active Champion immediately), and `train` (starts a manual training run). |
| **`99_cleanup.py`** | Non-prod teardown helper (blocked when `CHURN_ENV=prod`; requires typing `<prefix>` to confirm) that deletes registered model versions and both SageMaker Pipelines before `./00_setup.sh destroy`. |

---

## 5. Step-by-Step Deployment Guide (Dev → Test → Production)

> **No SageMaker Studio Domain Required:** You can deploy and operate this entire codebase from **AWS CloudShell**, a local workstation, CI/CD, or a SageMaker JupyterLab terminal.

### Step 1: Prerequisites
1. **AWS Credentials & Region:** Authenticate with an IAM identity permitted to manage S3, KMS, IAM, SNS, CloudWatch, EventBridge, and SageMaker in your target region (e.g., `ap-south-1`). Configure an AWS Budgets alert (e.g., `$10 USD/month` for `dev`).
2. **Terraform `>= 1.10`:** Required for native S3 state locking (`use_lockfile = true`).
   ```bash
   # Quick user-local install on Linux / CloudShell / JupyterLab (no sudo required)
   mkdir -p ~/.local/bin
   curl -fsSL [https://releases.hashicorp.com/terraform/1.10.5/terraform_1.10.5_linux_amd64.zip](https://releases.hashicorp.com/terraform/1.10.5/terraform_1.10.5_linux_amd64.zip) -o /tmp/tf.zip
   unzip -o /tmp/tf.zip -d ~/.local/bin && rm -f /tmp/tf.zip
   export PATH="$HOME/.local/bin:$PATH"
   terraform -version
   ```
3. **Python 3.11 Environment** *(recommended because `scikit-learn==1.2.2` ships prebuilt wheels up to Python 3.11 and fails Cython compilation on Python 3.13)*:
   ```bash
   # Option A: Conda (recommended in SageMaker JupyterLab / Linux)
   eval "$(conda shell.bash hook)"
   conda create -n telco python=3.11 -c conda-forge --override-channels -y
   conda activate telco
   pip install -r requirements.txt

   # Option B: If running on Python 3.13 and only orchestrating AWS (containers already have sklearn 1.2-1)
   # pip install sagemaker==2.257.10 boto3==1.45.11 numpy pandas matplotlib
   ```

### Step 2: Set Environment Variables
Every script and Terraform run reads these 4 variables:
```bash
export CHURN_ENV=dev                    # dev | test | prod
export CHURN_ACCOUNT_ID=$(aws sts get-caller-identity --query Account --output text)
export AWS_REGION=ap-south-1            # your target AWS region
export ALERT_EMAIL="team@example.com"   # team distribution list for production
```

### Step 3: Provision AWS Infrastructure with Terraform
```bash
./00_setup.sh
```
1. Type **`y`** when prompted to create the Terraform state bucket (`telco-churn-tfstate-<account>-<region>`).
2. Inspect the Terraform plan and type **`yes`** to create KMS, S3, IAM roles, Model Registry group, SNS, CloudWatch Alarms, and EventBridge rules.
3. **CRITICAL:** Open your `ALERT_EMAIL` inbox and click **Confirm subscription** on the AWS SNS confirmation email.

### Step 4: Prepare & Upload Initial Training Data
* **For `dev` / Demo validation (IBM Telco public dataset):**
  ```bash
  python data/download_dataset.py
  python 01_prepare_data.py --upload
  ```
* **For `prod` (Your real historical customer CSV with `customerID`, 19 features, and `Churn`):**
  ```bash
  python 01_prepare_data.py --file /path/to/historical_customers.csv --upload
  ```
  *(Note: `01_prepare_data.py` blocks uploading demo data when `CHURN_ENV=prod`.)*

### Step 5: Deploy Both SageMaker Pipelines & Train Champion `v1`
```bash
python 02_pipeline.py --train
```
* Upserts `telco-churn-<env>-training` and `telco-churn-<env>-scoring`, then runs the first training execution (~12–18 minutes on `ml.t3.medium`).
* Once training finishes, verify all Terraform alerts, EventBridge schedules, and pipelines are healthy:
  ```bash
  python 03_automation.py
  # Expected: Alerts, schedules, alarms and pipelines are in place.
  ```

### Step 6: Review Metrics, Fairness Audit & Approve `v1`
```bash
python 05_models.py list
python 05_models.py approve 1
```
No model goes live automatically—scoring will refuse to run until a human reviews the AUC/F1/Accuracy/Fairness report and approves a version.

### Step 7: Promoting to `test` and `prod`
Repeat Steps 2–6 with `export CHURN_ENV=test` (and then `export CHURN_ENV=prod` using your production `CHURN_ACCOUNT_ID`, a team `ALERT_EMAIL`, and real customer data via `--file`). Because Terraform isolates state by key (`churn/<env>.tfstate`) and prefixes every AWS resource with `telco-churn-<env>`, all three environments stay completely isolated.

---

## 6. Day-2 Operations (Scoring, Outcomes, Approval & Rollback)

| Operational Task | Command (or Automatic Trigger) |
| :--- | :--- |
| **Daily automatic scoring** | Runs automatically via EventBridge at **`02:00 UTC`** (`settings.json -> scoring_schedule`). Just drop new unlabeled CSVs into `s3://<bucket>/incoming/`. |
| **On-demand batch scoring** | `python 04_monitor.py score data_local/normal.csv` |
| **Download predictions for retention team** | `aws s3 cp s3://telco-churn-<env>-<account>-<region>/predictions/<name>/predictions.csv .` |
| **Submit real churn outcomes (later)** | `python 04_monitor.py outcomes data_local/outcomes/normal.csv` (must match the scored filename and cover `>= 80%` of scored `customerID`s). |
| **Inspect drift & quality report** | `python 04_monitor.py report normal` |
| **Generate 3-panel dashboard chart** | `python scripts/plot_dashboard.py normal` |
| **Approve a new challenger (`v2`)** | `python 05_models.py list` → `python 05_models.py approve 2` |
| **Instant rollback to an earlier model** | `python 05_models.py rollback 1` |
| **Manual retraining run** | `python 05_models.py train` |

---

## 7. Verified End-to-End AWS Run Results

Below are the exact measured results from our verified deployment in **`ap-south-1`** (`CHURN_ENV=dev`, December 31, 2026) proving every stage—including **automatic retraining** and **Quality Gate rejection of corrupted data**.

![Drift, Real Quality & Model Version Dashboard](docs/diagrams/model_and_drift_dashboard.png)

### 1. Baseline Champion `v1` (Trained on 80% `base.csv` = 5,634 rows)
| Version | Status | Test AUC | Test F1 | Test Accuracy | Fairness Audit | Gate Decision |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| **v1** | `Approved` | **`0.8543`** | **`0.6519`** | **`0.7678`** | `ok` | First model, meets minimum AUC (`>= 0.80`) |

### 2. Live Batch Scoring & Real Outcome Monitoring (`04_monitor.py` using `v1`)
| Batch (1,409 customers each) | Drifted Features (`PSI >= 0.20`) | Real AUC | Real F1 | Real Accuracy | Real Recall | Real Precision | CloudWatch & EventBridge Outcome |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`normal.csv`** | **0 / 19 (`0%`)** | `0.8364` | `0.6058` | `0.7488` | `0.7619` | `0.5028` | All alarms stayed **`OK`**; labeled rows appended to `training/` |
| **`drifted.csv`** *(5 shifted cols + 30% label flips)* | **5 / 19 (`26%`)**: `Contract`, `MonthlyCharges`, `PaymentMethod`, `TotalCharges`, `tenure` | **`0.5957`** | `0.5844` | **`0.5145`** | `0.8208` | `0.4538` | **`data-drift`** fired email; **`low-auc`** + **`low-accuracy`** tripped composite **`quality`** alarm → **EventBridge auto-started training** (`0` failed triggers) |

### 3. Self-Healing Retrain & Quality Gate Verification
When `outcomes/drifted.csv` tripped `telco-churn-dev-quality`, EventBridge automatically launched `telco-churn-dev-training` (`PrepareData → TrainModel → EvaluateModel → IsModelBetter`):
* **Why `v2` was intentionally NOT registered (Safety Gate Success):** Because `outcomes/drifted.csv` contained 30% randomly flipped labels, `EvaluateModel` judged both the retrained Challenger and live Champion `v1` on the `328` recent test rows (`>= min_recent_rows=300`):
  * **Challenger:** `ROC AUC = 0.608`, `F1 = 0.6345` (`+0.0249` over `v1` with `92.1%` bootstrap confidence)
  * **Champion `v1`:** `ROC AUC = 0.5866`, `F1 = 0.6096`
  * **Gate Decision (`IsModelBetter = False`):** `"promote": 0` — **`"AUC 0.608 is below the minimum 0.8"`**
* **Result:** `RegisterModel` was skipped automatically, protecting clean Champion **`v1` (`0.8543` AUC)** from being overwritten by a model trained on noisy labels.

---

## 8. Troubleshooting & Real-World AWS Lessons Learned

| Issue | Root Cause | Solution Baked Into This Repo |
| :--- | :--- | :--- |
| **`Access denied to KMS Key: alias/telco-churn-dev`** on `PrepareData` | SageMaker calls `kms:DescribeKey` to resolve a KMS alias before launching a Processing job with encrypted volumes/outputs | `infra/iam.tf` explicitly includes `"kms:DescribeKey"` in the `UseKey` statement |
| **`not authorized to perform: sagemaker:CreateModelPackageGroup`** on `RegisterModel` | SageMaker `ModelStep` invokes `CreateModelPackageGroup` internally even when the group already exists | `infra/iam.tf` explicitly grants `"sagemaker:CreateModelPackageGroup"` scoped to `${local.prefix}-models` |
| **`scikit-learn==1.2.2` build error (`Cython CompileError`)** | Python 3.13 lacks prebuilt wheels for `scikit-learn 1.2.2` | Use a **Python 3.11** conda/venv environment (`conda create -n telco python=3.11`) |
| **`No confirmed alert email`** from `03_automation.py` | SNS email subscription stays `PendingConfirmation` until clicked | Click **Confirm subscription** in the AWS Notification email, then re-run `python 03_automation.py` |
| **Alarms show `In alarm: 0` (`OK`) minutes after firing** | Batch alarms use a `300s` window with `treat_missing_data = "notBreaching"` | Expected & desirable: after firing SNS/EventBridge, alarms auto-reset to `OK` so the next bad batch triggers cleanly without manual alarm resets |
| **Each `04_monitor.py` run takes ~8–15 minutes** | Ephemeral `ml.t3.medium` containers boot fresh, mount KMS volumes, pull ECR images, and shut down after finishing | Intentional serverless cost trade-off (`$0/hour` idle); in production EventBridge runs it unattended at `02:00 UTC` |
| **Why not SageMaker Model Monitor?** | AWS moved SageMaker Model Monitor to maintenance and closed it to new customers effective July 30, 2026 | Replaced with transparent, customizable Processing jobs (`scripts/predict.py` + `scripts/monitor.py`) |

---

## 9. Safe Teardown & Cost Control

### Pause Between Sessions (`$0.00/hour` Compute)
* If you used SageMaker Studio JupyterLab, click **Stop** on your JupyterLab space.
* Pipelines, Model Registry, EventBridge, and SNS incur **no hourly compute bills** while idle.

### Full Teardown of `dev` / `test`
```bash
# 1. Delete pipelines and registered model versions (blocked in prod)
python 99_cleanup.py

# 2. (Optional) Empty the versioned S3 data bucket ONLY if you want Terraform to delete it
#    Terraform intentionally refuses to delete a non-empty bucket to protect customer data.

# 3. Destroy all Terraform-managed AWS resources (KMS, S3, IAM, Alarms, SNS, EventBridge)
./00_setup.sh destroy
```

---

## 10. Beginner-Friendly Step-by-Step AWS Walkthrough (Verified Logs, Screenshots & Explanations)

> **Downloadable Word Guide:** Prefer an offline manual with embedded architecture diagrams and full screenshots? Download [`docs/Telco-Churn-MLOps-AWS-Beginner-Implementation-Guide-v2.docx`](docs/Telco-Churn-MLOps-AWS-Beginner-Implementation-Guide-v2.docx).
>
> **Reproducing in Your Own AWS Account:** Every command below uses `<ACCOUNT_ID>` and `<ALERT_EMAIL>` placeholders—just export your own 4 environment variables in Step 1 and run the exact same commands in `dev`, `test`, or `prod`.

---

### Step 1: Open Terminal, Create Python 3.11 Environment & Set Variables

```bash
cd ~/telco-churn-mlops
eval "$(conda shell.bash hook)"
conda create -n telco python=3.11 -c conda-forge --override-channels -y
conda activate telco
pip install -r requirements.txt

export CHURN_ENV=dev
export CHURN_ACCOUNT_ID=$(aws sts get-caller-identity --query Account --output text)
export AWS_REGION=ap-south-1
export ALERT_EMAIL="<ALERT_EMAIL>"
```

**Why is this showing / required?**
* **Python 3.11 instead of 3.13:** `scikit-learn==1.2.2` only provides prebuilt wheels up to Python 3.11. Running `pip install -r requirements.txt` on Python 3.13 triggers a Cython compilation error (`CompileError: sklearn/linear_model/_cd_fast.pyx`). Python 3.11 installs cleanly in seconds and matches the SageMaker `1.2-1` container.
* **Wrong-Account Guard:** Both `./00_setup.sh` and `config.py` check `CHURN_ACCOUNT_ID` against your active AWS session before executing, stopping immediately if you are logged into the wrong AWS account.

<!-- INSERT IMAGE 1 HERE: Drag-and-drop Screenshot 2026-12-31 190607.png or save it to docs/screenshots/01_jupyterlab_terminal.png -->
![Step 1 — SageMaker Studio JupyterLab Terminal Ready for Setup](docs/screenshots/01_jupyterlab_terminal.png)

> **Image 1 Description:** *Fresh SageMaker Studio JupyterLab workspace (`Terminal 1` open at `sagemaker-user@default:~$`) ready to create the Python 3.11 `telco` Conda environment, install Terraform `>= 1.10`, and run the deployment commands. (Note: AWS CloudShell works identically if you prefer not to create a Studio space.)*

---

### Step 2: Provision All 30 AWS Resources with Terraform (`./00_setup.sh`)

```bash
./00_setup.sh
```

**Verified Terminal Output (Sanitized):**
```text
Plan: 30 to add, 0 to change, 0 to destroy.

Changes to Outputs:
  + bucket   = "telco-churn-dev-<ACCOUNT_ID>-ap-south-1"
  + job_role = (known after apply)

Do you want to perform these actions?
  Enter a value: yes

aws_s3_bucket.data: Creation complete after 2s [id=telco-churn-dev-<ACCOUNT_ID>-ap-south-1]
aws_iam_role.events: Creation complete after 1s [id=telco-churn-dev-events]
aws_iam_role.jobs: Creation complete after 2s [id=telco-churn-dev-jobs]
aws_kms_key.main: Creation complete after 13s [id=<KMS_KEY_ID>]
aws_sns_topic.alerts: Creation complete after 0s [id=arn:aws:sns:ap-south-1:<ACCOUNT_ID>:telco-churn-dev-alerts]
aws_cloudwatch_composite_alarm.quality: Creation complete after 0s [id=telco-churn-dev-quality]
aws_s3_bucket_lifecycle_configuration.data: Creation complete after 1m1s

Apply complete! Resources: 30 added, 0 changed, 0 destroyed.
```

**Why is this showing?**
* **30 Resources Created Automatically:** Terraform builds your KMS encryption key + alias, versioned & HTTPS-only S3 data bucket + lifecycle rules (auto-expiring operational prefixes after 365 days), least-privilege IAM roles (`-jobs` and `-events`), SageMaker Model Registry group, KMS-encrypted SNS topic + email subscription, 6 CloudWatch Alarms, and 4 EventBridge Rules + Targets—using native S3 state locking (`use_lockfile = true`, no DynamoDB table needed).
* **1-Minute Wait on `aws_s3_bucket_lifecycle_configuration`:** Normal AWS propagation time—do not interrupt it.
* **Action Required Right After Apply:** Open your email inbox and click **Confirm subscription** on the AWS SNS email.

---

### Step 3: Download Dataset & Upload `training/base.csv`

```bash
python data/download_dataset.py
python 01_prepare_data.py --upload
```

**Verified Terminal Output:**
```text
Saved /home/sagemaker-user/telco-churn-mlops/data_local/telco.csv
5634 rows in base.csv, 1409 rows in each demo file. Folder: /home/sagemaker-user/telco-churn-mlops/data_local
Uploaded s3://telco-churn-dev-<ACCOUNT_ID>-ap-south-1/training/base.csv
```

**Why is this showing?**
* In `dev` (without `--file`), `01_prepare_data.py` validates all 7,043 IBM Telco records, uploads **80% (`5,634` rows)** as `training/base.csv`, and reserves **20% (`1,409` rows)** locally as `normal.csv` (clean traffic) and `drifted.csv` (shifted billing/contract/tenure + 30% flipped labels) plus matching `outcomes/*.csv` files.
* In `prod`, demo data is blocked automatically—use `python 01_prepare_data.py --file /path/to/real_data.csv --upload` instead.

---

### Step 4: Deploy Both Pipelines, Train Champion `v1` & Understand Real-World IAM Fixes

```bash
python 02_pipeline.py --train
```

**Verified Terminal Output (Warnings + IAM Lessons Learned):**
```text
SageMakerV2DeprecationWarning: You are using the SageMaker Python SDK v2, which is on path of deprecation.
WARNING:sagemaker.workflow.utilities:Popping out 'ProcessingJobName' from the pipeline definition by default...
Saved telco-churn-dev-training
Saved telco-churn-dev-scoring
Started telco-churn-dev-training: arn:aws:sagemaker:ap-south-1:<ACCOUNT_ID>:pipeline/telco-churn-dev-training/execution/<EXEC_ID>
  PrepareData                  Succeeded
  TrainModel                   Succeeded
  EvaluateModel                Succeeded
  IsModelBetter                Succeeded
  RegisterModel-RegisterModel  Succeeded
```

**Why is this showing? (Common Beginner Questions Answered)**
1. **Harmless SDK v2 & `ProcessingJobName` Warnings:** SageMaker Python SDK v2 is in Maintenance Mode (v3 is the new major release), so SDK `2.257.10` prints deprecation notices plus informational `Popping out 'ProcessingJobName'` warnings. They do **not** break execution (set `export SAGEMAKER_SUPPRESS_V2_WARNING=1` to silence them).
2. **Two Least-Privilege IAM Permissions Already Fixed in `infra/iam.tf`:**
   * If `PrepareData` ever prints `Access denied to KMS Key: alias/telco-churn-dev`, ensure `"kms:DescribeKey"` is inside `UseKey` in `infra/iam.tf` and re-run `./00_setup.sh`.
   * If `RegisterModel-RegisterModel` ever prints `not authorized to perform: sagemaker:CreateModelPackageGroup`, ensure `"sagemaker:CreateModelPackageGroup"` is inside `RegisterModels` in `infra/iam.tf` and re-run `./00_setup.sh`.
3. **20-Second Pipeline Retry Tip:** If only the final `RegisterModel` step fails after training already succeeded, **do not re-run 15 minutes of training**. Resume the exact same execution from the failed step:
   ```bash
   aws sagemaker retry-pipeline-execution --pipeline-execution-arn "<EXEC_ARN>" --region ap-south-1
   ```
4. **Harmless Terraform Tag Diff in Studio:** If you run `./00_setup.sh` again from SageMaker Studio, Terraform may show `sagemaker:domain-arn` / `space-arn` auto-tags being cleaned off `aws_sagemaker_model_package_group.models`—this is completely harmless.

---

### Step 5: Verify Alerts (`03_automation.py`), Inspect & Approve Champion `v1` (`05_models.py`)

```bash
python 03_automation.py
python 05_models.py list
python 05_models.py approve 1
```

**Verified Terminal Output:**
```text
# Before clicking the SNS email confirmation link:
PROBLEM: No confirmed alert email. Open the link in the message from AWS.

# After clicking "Confirm subscription" in your inbox:
Alerts, schedules, alarms and pipelines are in place.

Ver   Status                  AUC      F1       Acc      Fairness   Reason
--------------------------------------------------------------------------------------------
1     PendingManualApproval   0.8543   0.6519   0.7678   ok         First model, and it meets the minimum AUC

Version 1 -> Approved
```

**Why is this showing?**
* `03_automation.py` audits all 4 EventBridge rules, 6 CloudWatch alarms, both pipelines, and your SNS email confirmation so alerts never fail silently.
* Every model registers as `PendingManualApproval` so a human checks **AUC (`0.8543`)**, **F1 (`0.6519`)**, **Accuracy (`0.7678`)**, and **Subgroup Fairness (`ok`)** before promoting `v1` to live scoring.

---

### Step 6: Score Healthy Customers (`normal.csv`), Preview Churn Reasons & Grade Real Outcomes

```bash
python 04_monitor.py score data_local/normal.csv
aws s3 cp "s3://telco-churn-dev-${CHURN_ACCOUNT_ID}-${AWS_REGION}/predictions/normal/predictions.csv" - | head -n 6
python 04_monitor.py outcomes data_local/outcomes/normal.csv
python scripts/plot_dashboard.py normal
```

**Verified Terminal Output:**
```text
Scored 1409 customers with model version 1
Drifted columns (0%): none
Quality: waiting for outcomes

customerID,probability,prediction,reason_1,reason_2,reason_3,model_version,scored_at
3926-CUQZX,0.6136,1,tenure=1.0,TotalCharges=45.1,,1,2026-12-31T14:39:52Z
9651-GTSAQ,0.2928,1,MonthlyCharges=106.1,StreamingTV=Yes,StreamingMovies=Yes,1,2026-12-31T14:39:52Z
1113-IUJYX,0.3775,1,MonthlyCharges=105.95,tenure=14.0,StreamingTV=Yes,1,2026-12-31T14:39:52Z
3745-HRPHI,0.028,0,,,,1,2026-12-31T14:39:52Z
8375-KVTHK,0.1692,0,MonthlyCharges=100.3,gender=Male,StreamingTV=Yes,1,2026-12-31T14:39:52Z

# After submitting outcomes/normal.csv:
Quality: {"rows": 1409, "f1": 0.6058, "recall": 0.7619, "precision": 0.5028, "accuracy": 0.7488, "roc_auc": 0.8364, "model_version": 1}
Saved model_and_drift_dashboard.png
```

**Why is this showing?**
* **Why does scoring take ~8–15 minutes?** Your Python code runs for only ~20 seconds; the rest is AWS booting ephemeral `ml.t3.medium` Processing containers with KMS volumes and tearing them down afterward so idle cost stays **`$0.00/hour`**. In production, EventBridge runs this unattended at `02:00 UTC`.
* **Why is `probability=0.2928` predicted as `1` (Churn)?** Because `train.py` tuned a lower probability cutoff on validation data to maximize F1/Recall (`76.19%` of real churners caught).
* **Why does `head -n 6` print `BrokenPipeError`?** Harmless shell behavior: `head` stops reading after 6 lines while `aws s3 cp` is still streaming the remaining 1,403 lines.

---

### Step 7: Test Data Drift, CloudWatch Composite Alarms & Auto-Retraining (`drifted.csv`)

```bash
python 04_monitor.py score data_local/drifted.csv
python 04_monitor.py outcomes data_local/outcomes/drifted.csv
python scripts/plot_dashboard.py drifted

aws cloudwatch describe-alarms --region ap-south-1 --alarm-name-prefix telco-churn-dev \
  --query "MetricAlarms[].[AlarmName,StateValue]" --output table
aws cloudwatch describe-alarms --region ap-south-1 --alarm-name-prefix telco-churn-dev \
  --alarm-types CompositeAlarm --query "CompositeAlarms[].[AlarmName,StateValue]" --output table
aws sagemaker list-pipeline-executions --region ap-south-1 \
  --pipeline-name telco-churn-dev-training --max-results 5 \
  --query "PipelineExecutionSummaries[].[PipelineExecutionStatus,StartTime,PipelineExecutionArn]" --output table
```

**Verified Terminal Output:**
```text
Scored 1409 customers with model version 1
Drifted columns (26%): Contract, MonthlyCharges, PaymentMethod, TotalCharges, tenure
Quality: {"rows": 1409, "f1": 0.5844, "recall": 0.8208, "precision": 0.4538, "accuracy": 0.5145, "roc_auc": 0.5957, "model_version": 1}

+----------------------------------+--------+
|  telco-churn-dev-data-drift      |  OK    |
|  telco-churn-dev-low-accuracy    |  ALARM |
|  telco-churn-dev-low-auc         |  ALARM |
|  telco-churn-dev-low-f1          |  OK    |
|  telco-churn-dev-trigger-failed  |  OK    |
+----------------------------------+--------+
+--------------------------+---------+
|  telco-churn-dev-quality |  ALARM  |
+--------------------------+---------+
|  Executing | 2026-12-31T15:05:31Z | .../telco-churn-dev-training/execution/gzwg92btb57a |
```

<!-- INSERT IMAGE 2 HERE: Drag-and-drop Screenshot 2026-12-31 205021.png or save to docs/screenshots/02_auto_retrain_executing.png -->
![Step 7a — EventBridge Auto-Triggered Training Execution Running](docs/screenshots/02_auto_retrain_executing.png)

> **Image 2 Description:** *SageMaker Studio `telco-churn-dev-training` Executions tab showing `execution-1798729531309` (`gzwg92btb57a`) automatically launched by EventBridge (`Executing`, 14m 45s) immediately after the composite `telco-churn-dev-quality` CloudWatch alarm entered `ALARM`.*

<!-- INSERT IMAGE 3 HERE: Drag-and-drop Screenshot 2026-12-31 205623.png or save to docs/screenshots/03_cloudwatch_alarms_breach.png -->
![Step 7b — CloudWatch Overview Showing Red Quality Alarm Threshold Breaches](docs/screenshots/03_cloudwatch_alarms_breach.png)

> **Image 3 Description:** *CloudWatch Overview (3h UTC window) capturing both quality alarms breaching at 15:00 UTC: `telco-churn-dev-low-accuracy` dropping from `0.75` to `0.51` (below the `0.70` red threshold) and `telco-churn-dev-low-auc` dropping from `0.84` to `0.60` (below the `0.75` red threshold), which tripped the composite quality alarm.*

<!-- INSERT IMAGE 4 HERE: Drag-and-drop Screenshot 2026-12-31 210614.png or save to docs/screenshots/04_cloudwatch_auto_recovery.png -->
![Step 7c — CloudWatch Alarms Auto-Recovering to OK 7 After the 5-Minute Window](docs/screenshots/04_cloudwatch_auto_recovery.png)

> **Image 4 Description:** *CloudWatch Overview (1h UTC window) minutes later showing `In alarm 0` / `OK 7` with green checkmarks on both alarm cards. **Why did alarms return to `0` (`OK`)?** Batch alarms use a `300s` (5-minute) period with `treat_missing_data = "notBreaching"`. Auto-resetting back to `OK` after firing SNS/EventBridge is intentional—it means the next bad batch will trigger EventBridge cleanly without needing a manual alarm reset.*

---

### Step 8: Inspect the Auto-Retrain Quality Gate (Why No `v2` Was Registered!)

```bash
EXEC_ARN="arn:aws:sagemaker:ap-south-1:${CHURN_ACCOUNT_ID}:pipeline/telco-churn-dev-training/execution/<AUTO_EXEC_ID>"

aws sagemaker list-pipeline-execution-steps --pipeline-execution-arn "$EXEC_ARN" --region ap-south-1 \
  --query "PipelineExecutionSteps[].[StepName,StepStatus,FailureReason]" --output table

aws s3 cp "s3://telco-churn-dev-${CHURN_ACCOUNT_ID}-${AWS_REGION}/runs/<AUTO_EXEC_ID>/evaluation/evaluation.json" - | \
  python -c "import json,sys; r=json.load(sys.stdin); print(json.dumps({k: r[k] for k in ('decision','test_set','new_model','current_model','gain_confidence','fairness_review_needed')}, indent=2))"

python 05_models.py list
```

**Verified Terminal Output:**
```json
{
  "decision": {
    "promote": 0,
    "reason": "AUC 0.608 is below the minimum 0.8"
  },
  "test_set": "recent customers",
  "new_model": { "rows": 328, "f1": 0.6345, "recall": 0.92, "precision": 0.4842, "accuracy": 0.5152, "roc_auc": 0.608 },
  "current_model": { "rows": 328, "f1": 0.6096, "recall": 0.8067, "precision": 0.4899, "accuracy": 0.5274, "roc_auc": 0.5866 },
  "gain_confidence": 0.921,
  "fairness_review_needed": false
}
```

```text
Ver   Status                  AUC      F1       Acc      Fairness   Reason
--------------------------------------------------------------------------------------------
1     Approved                0.8543   0.6519   0.7678   ok         First model, and it meets the minimum AUC
```

**Why is this showing? (Why Retraining Succeeded, Yet There Is No `v2` in Model Registry)**
* **This is a production safety success, not a bug:** `outcomes/drifted.csv` injected 30% randomly corrupted labels into `training/`. When EventBridge automatically retrained the model, `EvaluateModel` tested both the new Challenger and live Champion `v1` on the `328` recent test customers (`>= min_recent_rows=300`).
* Even though the Challenger beat `v1` slightly on noisy F1 (`0.6345` vs. `0.6096`, `92.1%` confidence), `evaluate.py` enforces a hard minimum floor of **`min_auc = 0.80`** first.
* Because `0.608 < 0.80`, `IsModelBetter` evaluated to **`False`** (`promote: 0`), skipped `RegisterModel`, and kept your clean **Champion `v1` (`0.8543` AUC)** protected from corrupted data.

<!-- INSERT IMAGE 5 HERE: Drag-and-drop Screenshot 2026-12-31 205508.png or save to docs/screenshots/05_quality_gate_false_graph.png -->
![Step 8a — SageMaker Pipeline Graph Showing IsModelBetter Evaluated to False](docs/screenshots/05_quality_gate_false_graph.png)

> **Image 5 Description:** *SageMaker Pipeline Execution Graph for `execution-1798729531309` (`Succeeded`) with the `IsModelBetter` Condition step selected. The Details panel displays **`False`**, showing that `RegisterModel-RegisterModel` was intentionally bypassed to protect production.*

<!-- INSERT IMAGE 6 HERE: Drag-and-drop Screenshot 2026-12-31 205528.png or save to docs/screenshots/06_pipeline_executions_history.png -->
![Step 8b — Complete Training Pipeline Execution History](docs/screenshots/06_pipeline_executions_history.png)

> **Image 6 Description:** *Complete execution log for `telco-churn-dev-training`: Run 1 (`Failed` in `2m 34s` before the KMS IAM fix), Run 2 (`Succeeded` in `19m 34s` — registered & approved Champion `v1`), and Run 3 (`Succeeded` in `15m 11s` — EventBridge auto-retrain verified the Quality Gate).*
<img width="3028" height="1948" alt="arch_diagram_v2" src="https://github.com/user-attachments/assets/25c40bf9-0907-4087-90e4-89065f172709" />
<img width="2500" height="940" alt="results_summary_v2" src="https://github.com/user-attachments/assets/ae9ed747-9e1c-4ee1-8314-7fb2d08eab42" />
<img width="2828" height="1668" alt="arch_diagram_v2 (1)" src="https://github.com/user-attachments/assets/0e75a890-2817-4251-8c6c-ea15f35fc118" />
<img width="2479" height="899" alt="results_summary_v2 (1)" src="https://github.com/user-attachments/assets/a5e6224c-6549-473f-a49e-76964d3a9e2c" />

<img width="1896" height="880" alt="Screenshot 2026-12-31 205528" src="https://github.com/user-attachments/assets/9389366a-1fb0-4fc1-85a6-86d0a2082bac" />
<img width="1902" height="893" alt="Screenshot 2026-12-31 205623" src="https://github.com/user-attachments/assets/a8622c55-227c-4ac0-aa90-559e258cbdfb" />
<img width="1906" height="957" alt="Screenshot 2026-12-31 210614" src="https://github.com/user-attachments/assets/8fc92663-27f8-4bfb-ab88-5bdf0369f37c" />
<img width="547" height="860" alt="Screenshot 2026-12-31 212424" src="https://github.com/user-attachments/assets/fefdc586-a00c-4d7a-9a8c-bb9b57a1aa6f" />
<img width="1902" height="893" alt="Screenshot 2026-12-31 205623 - Copy" src="https://github.com/user-attachments/assets/b8816d6a-8eb1-49d5-aed4-1552779a93d1" />
<img width="1906" height="957" alt="Screenshot 2026-12-31 210614 - Copy" src="https://github.com/user-attachments/assets/a884d9c3-6a47-4453-a696-0cadf7fc4e52" />
<img width="1896" height="880" alt="Screenshot 2026-12-31 205528 - Copy" src="https://github.com/user-attachments/assets/9d8ddd5b-dfac-4635-9a37-6a7af121692d" />
<img width="898" height="435" alt="Screenshot 2026-12-31 190159" src="https://github.com/user-attachments/assets/544e37d6-b838-47fb-a7aa-8ebf315a3289" />
<img width="1895" height="947" alt="Screenshot 2026-12-31 190607" src="https://github.com/user-attachments/assets/0dc20524-58e0-4d7a-a1e7-f07ad5f6f89d" />
<img width="1855" height="870" alt="Screenshot 2026-12-31 205021" src="https://github.com/user-attachments/assets/de99a31a-5bd1-47e6-b706-fece0fb4942a" />
<img width="1917" height="912" alt="Screenshot 2026-12-31 205508" src="https://github.com/user-attachments/assets/d779da9b-9cc5-41ff-8e84-ef28fdbd7cd6" />

