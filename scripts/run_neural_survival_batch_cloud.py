#!/usr/bin/env python3
"""Run frozen neural-survival batch inference from S3 to versioned S3 outputs."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv

from pipeline.ml.cloud_neural_survival_inference import (
    cloud_inference_config_from_env,
    run_cloud_neural_survival_inference,
)
from pipeline.s3_io import get_s3_client


def main() -> int:
    load_dotenv()
    try:
        config = cloud_inference_config_from_env()
        # AWS_ENDPOINT_URL_S3 is boto3's standard endpoint override used by
        # LocalStack.  It is deliberately not part of the inference manifest.
        endpoint_url = os.environ.get("AWS_ENDPOINT_URL_S3") or None
        client = (
            get_s3_client(config.aws_region, endpoint_url=endpoint_url)
            if endpoint_url is not None
            else get_s3_client(config.aws_region)
        )
        result = run_cloud_neural_survival_inference(config=config, s3_client=client)
    except Exception as exc:
        print(f"cloud neural-survival inference failed: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({
        "status": result.status,
        "run_id": result.run_id,
        "prediction_key": result.prediction_key,
        "eligibility_key": result.eligibility_key,
        "success_key": result.success_key,
        "prediction_row_count": result.prediction_row_count,
        "eligibility_row_count": result.eligibility_row_count,
        "downloaded_bundle_artifact_count": result.downloaded_bundle_artifact_count,
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
