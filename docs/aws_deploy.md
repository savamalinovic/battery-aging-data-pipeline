# AWS deployment

## Data pipeline

The one-off workflow pulls a Docker image from ECR, runs `python -m pipeline.cloud_main` in an ECS/Fargate task, downloads the raw `.mat` inputs from S3, and publishes the cleaned, quality, analytics, and dashboard Parquets back to S3.

The historical run completed at **23:15 CEST on 31 May 2026**. Read-only verification found the tagged image in ECR, an active Fargate task definition for the pipeline command, the completion event in the ECS CloudWatch log stream, and the health-cycle Parquet and dashboard manifest in S3 with timestamps from that run. The ECS task list was empty at the time of verification.

The [Dockerfile](../Dockerfile.pipeline) defaults to the local pipeline. The [ECS task definition](../ecs-task-definition.json) overrides the command and specifies the ECR image, IAM roles, S3 prefixes, and CloudWatch logging. The checked-in task and [S3 policy](../nasa-battery-s3-policy.json) reference the original account and bucket. To reuse them, substitute your own resource identifiers and configure the execution and task roles. The [trust policy](../ecs-task-trust-policy.json) specifies the ECS tasks service principal.

## ML batch inference and Streamlit

The [S3 ML runner](ml_neural_survival_s3.md) downloads verified input artifacts and a versioned model bundle, runs CPU inference, and publishes predictions and eligibility records. A verified `_SUCCESS.json` marks a completed run. The [local CPU inference container](ml_neural_survival_docker.md) uses mounted input and output files.

The AWS evidence above covers the data pipeline. A real-AWS run of the ML batch job and a hosted Streamlit deployment remain unverified. The dashboard reads local Parquet files. See the [local run guide](local_run.md) for the demo.
