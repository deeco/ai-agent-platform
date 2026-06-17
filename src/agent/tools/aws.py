import boto3
from langchain_core.tools import tool


@tool
def aws_s3_list(bucket: str, prefix: str = "") -> str:
    """List objects in an S3 bucket."""
    s3 = boto3.client("s3")
    resp = s3.list_objects_v2(Bucket=bucket, Prefix=prefix)
    keys = [o["Key"] for o in resp.get("Contents", [])]
    return "\n".join(keys) if keys else "No objects found."
