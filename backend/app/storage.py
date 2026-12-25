import boto3
from botocore.client import Config
from botocore.exceptions import ClientError

from app.config import get_settings


def _client():
    s = get_settings()
    return boto3.client(
        "s3",
        endpoint_url=s.s3_endpoint_url,
        aws_access_key_id=s.s3_access_key,
        aws_secret_access_key=s.s3_secret_key,
        region_name=s.s3_region,
        config=Config(signature_version="s3v4"),
    )


def raw_key(video_id: str) -> str:
    return f"videos/{video_id}/raw.mp4"


def artifact_key(video_id: str, stage: str, stage_version: str, name: str) -> str:
    return f"videos/{video_id}/{stage}/{stage_version}/{name}"


def staging_key(job_id: str, name: str) -> str:
    """Where a job uploads a file before outcomes.apply_outcome files it under its version.

    A prefix of its own, so a bucket rule can expire leftovers (infra/s3/lifecycle.json).
    """
    return f"staging/{job_id}/{name}"


def presigned_get(key: str, expires: int = 3600) -> str:
    s = get_settings()
    if s.s3_public_url:
        return f"{s.s3_public_url}/{key}"
    return _client().generate_presigned_url(
        "get_object",
        Params={"Bucket": s.s3_bucket, "Key": key},
        ExpiresIn=expires,
    )


def presigned_put(key: str, headers: dict[str, str], expires: int = 3600) -> str:
    """A link for one PUT, which must carry exactly these headers.

    `headers` may hold Content-Type and Content-Encoding. Both are part of the signature and
    are stored with the object, so a browser later gets them back when it downloads it.
    """
    # boto3 names each header without its hyphen: Content-Type is ContentType.
    signed = {name.replace("-", ""): value for name, value in headers.items()}
    return _client().generate_presigned_url(
        "put_object",
        Params={"Bucket": get_settings().s3_bucket, "Key": key, **signed},
        ExpiresIn=expires,
    )


def object_exists(key: str) -> bool:
    try:
        read_head(key, 1)
    except ClientError as exc:
        # To a caller that may not list the bucket, S3 reports a missing key as AccessDenied
        # instead of NoSuchKey. The API may not list it, on purpose (infra/s3/bucket-policy.json),
        # but may read every key it asks about (api-iam-policy.json), so here both mean "no".
        # Bad credentials still raise: they have codes of their own. Only a GET shows them; S3
        # answers a refused HEAD request with a bare 403.
        if exc.response["Error"]["Code"] in ("NoSuchKey", "AccessDenied"):
            return False
        raise
    return True


def copy_object(source_key: str, target_key: str) -> None:
    """Server-side copy that keeps Content-Type and Content-Encoding. Overwrites the target."""
    bucket = get_settings().s3_bucket
    _client().copy_object(
        Bucket=bucket,
        Key=target_key,
        CopySource={"Bucket": bucket, "Key": source_key},
        MetadataDirective="COPY",
    )


def delete_objects(keys: list[str]) -> None:
    """Delete any number of objects. Keys that don't exist are fine; any other failure raises.

    Takes keys, not a prefix: the API's credentials may not list the bucket
    (infra/s3/bucket-policy.json), and the database knows every key it wrote.
    """
    client = _client()
    for start in range(0, len(keys), 1000):  # the most S3 takes in one request
        resp = client.delete_objects(
            Bucket=get_settings().s3_bucket,
            Delete={"Objects": [{"Key": k} for k in keys[start : start + 1000]], "Quiet": True},
        )
        # S3 answers 200 even if it could not delete some of the keys.
        if errors := resp.get("Errors"):
            raise ClientError({"Error": errors[0]}, "DeleteObjects")


def create_multipart_upload(key: str, content_type: str) -> str:
    resp = _client().create_multipart_upload(
        Bucket=get_settings().s3_bucket, Key=key, ContentType=content_type
    )
    return resp["UploadId"]


def presigned_upload_parts(
    key: str, upload_id: str, part_numbers: list[int], expires: int = 3600
) -> list[str]:
    client = _client()
    bucket = get_settings().s3_bucket
    return [
        client.generate_presigned_url(
            "upload_part",
            Params={"Bucket": bucket, "Key": key, "UploadId": upload_id, "PartNumber": n},
            ExpiresIn=expires,
        )
        for n in part_numbers
    ]


def list_parts(key: str, upload_id: str) -> list[dict]:
    """Parts S3 has received so far, in ascending part-number order."""
    pages = (
        _client()
        .get_paginator("list_parts")
        .paginate(Bucket=get_settings().s3_bucket, Key=key, UploadId=upload_id)
    )
    return [
        {"part_number": p["PartNumber"], "size_bytes": p["Size"], "etag": p["ETag"]}
        for page in pages
        for p in page.get("Parts", [])
    ]


def complete_multipart_upload(key: str, upload_id: str, parts: list[dict]) -> None:
    """`parts` is what `list_parts` returned."""
    _client().complete_multipart_upload(
        Bucket=get_settings().s3_bucket,
        Key=key,
        UploadId=upload_id,
        MultipartUpload={
            "Parts": [{"PartNumber": p["part_number"], "ETag": p["etag"]} for p in parts]
        },
    )


def abort_multipart_upload(key: str, upload_id: str) -> None:
    _client().abort_multipart_upload(
        Bucket=get_settings().s3_bucket, Key=key, UploadId=upload_id
    )


def read_head(key: str, n: int) -> bytes:
    """The first `n` bytes of an object (fewer if it is shorter)."""
    resp = _client().get_object(
        Bucket=get_settings().s3_bucket, Key=key, Range=f"bytes=0-{n - 1}"
    )
    return resp["Body"].read()


def delete_object(key: str) -> None:
    _client().delete_object(Bucket=get_settings().s3_bucket, Key=key)
