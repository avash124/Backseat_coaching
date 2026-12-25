"""app.storage against a stubbed boto3 client: the S3 calls the API fakes elsewhere."""

from io import BytesIO
from urllib.parse import parse_qs, urlsplit

import boto3
import pytest
from botocore.client import Config
from botocore.exceptions import ClientError
from botocore.response import StreamingBody
from botocore.stub import Stubber

from app import storage

KEY, UPLOAD = "videos/abc/raw.mp4", "upload-1"
BASE = {"Bucket": "test-bucket", "Key": KEY, "UploadId": UPLOAD}


@pytest.fixture
def stubbed(monkeypatch):
    client = boto3.client(
        "s3",
        endpoint_url="http://s3.test",
        aws_access_key_id="test",
        aws_secret_access_key="test",
        region_name="us-east-1",
        config=Config(signature_version="s3v4"),
    )
    monkeypatch.setattr(storage, "_client", lambda: client)
    with Stubber(client) as stub:
        yield stub
        stub.assert_no_pending_responses()


def _parts(numbers):
    return [{"PartNumber": n, "Size": 16 * 1024 * 1024, "ETag": f'"e{n}"'} for n in numbers]


def test_list_parts_follows_pagination(stubbed):
    stubbed.add_response(
        "list_parts",
        {"Parts": _parts(range(1, 1001)), "IsTruncated": True, "NextPartNumberMarker": 1000},
        BASE,
    )
    stubbed.add_response(
        "list_parts",
        {"Parts": _parts(range(1001, 1201)), "IsTruncated": False},
        {**BASE, "PartNumberMarker": 1000},
    )

    parts = storage.list_parts(KEY, UPLOAD)

    assert [p["part_number"] for p in parts] == list(range(1, 1201))
    assert parts[1199] == {"part_number": 1200, "size_bytes": 16 * 1024 * 1024, "etag": '"e1200"'}


def test_complete_sends_the_listed_etags(stubbed):
    stubbed.add_response(
        "complete_multipart_upload",
        {},
        {
            **BASE,
            "MultipartUpload": {
                "Parts": [{"PartNumber": 1, "ETag": '"e1"'}, {"PartNumber": 2, "ETag": '"e2"'}]
            },
        },
    )
    parts = [
        {"part_number": 1, "size_bytes": 10, "etag": '"e1"'},
        {"part_number": 2, "size_bytes": 5, "etag": '"e2"'},
    ]
    storage.complete_multipart_upload(KEY, UPLOAD, parts)


def test_read_head_is_a_ranged_get(stubbed):
    head = b"\x00\x00\x00\x14ftypisom"
    stubbed.add_response(
        "get_object",
        {"Body": StreamingBody(BytesIO(head), len(head))},
        {"Bucket": "test-bucket", "Key": KEY, "Range": "bytes=0-11"},
    )
    assert storage.read_head(KEY, 12) == head


def test_part_urls_need_no_extra_headers():
    """The browser PUTs raw bytes, so the signature must cover only the host header."""
    urls = storage.presigned_upload_parts(KEY, UPLOAD, [1, 2])

    for n, url in enumerate(urls, start=1):
        q = parse_qs(urlsplit(url).query)
        assert urlsplit(url).path == f"/test-bucket/{KEY}"
        assert q["partNumber"] == [str(n)]
        assert q["uploadId"] == [UPLOAD]
        assert q["X-Amz-SignedHeaders"] == ["host"]


@pytest.mark.parametrize(
    "headers",
    [
        {},
        {"Content-Type": "application/json"},
        {"Content-Type": "application/json", "Content-Encoding": "gzip"},
    ],
)
def test_put_url_signs_the_given_headers_and_nothing_else(headers):
    """The GPU job sends these and no others. A checksum that boto3 slipped into the link would
    turn its plain PUT into a 403."""
    url = urlsplit(storage.presigned_put("staging/job-1/overlay.json", headers, expires=86400))
    q = parse_qs(url.query)

    assert url.path == "/test-bucket/staging/job-1/overlay.json"
    assert q["X-Amz-SignedHeaders"] == [";".join(sorted(["host", *(h.lower() for h in headers)]))]
    assert q["X-Amz-Expires"] == ["86400"]
    assert set(q) == {
        "X-Amz-Algorithm", "X-Amz-Credential", "X-Amz-Date",
        "X-Amz-Expires", "X-Amz-SignedHeaders", "X-Amz-Signature",
    }


def test_object_exists(stubbed):
    stubbed.add_response(
        "get_object",
        {"Body": StreamingBody(BytesIO(b"v"), 1)},
        {"Bucket": "test-bucket", "Key": KEY, "Range": "bytes=0-0"},
    )
    assert storage.object_exists(KEY)


@pytest.mark.parametrize(("code", "status"), [("NoSuchKey", 404), ("AccessDenied", 403)])
def test_missing_object_with_and_without_permission_to_list(stubbed, code, status):
    stubbed.add_client_error("get_object", code, http_status_code=status)
    assert not storage.object_exists(KEY)


@pytest.mark.parametrize(
    ("code", "status"),
    [("InvalidAccessKeyId", 403), ("SignatureDoesNotMatch", 403), ("InternalError", 500)],
)
def test_storage_trouble_is_not_a_missing_object(stubbed, code, status):
    stubbed.add_client_error("get_object", code, http_status_code=status)
    with pytest.raises(ClientError, match=code):
        storage.object_exists(KEY)


def test_copy_keeps_the_stored_headers(stubbed):
    source, target = "staging/job-1/overlay.json", "videos/abc/overlay/v1/overlay.json"
    stubbed.add_response(
        "copy_object",
        {},
        {
            "Bucket": "test-bucket",
            "Key": target,
            "CopySource": {"Bucket": "test-bucket", "Key": source},
            "MetadataDirective": "COPY",
        },
    )
    storage.copy_object(source, target)


def test_delete_sends_at_most_1000_keys_at_a_time(stubbed):
    keys = [f"videos/abc/{n}" for n in range(2001)]
    for batch in (keys[:1000], keys[1000:2000], keys[2000:]):
        stubbed.add_response(
            "delete_objects",
            {},
            {
                "Bucket": "test-bucket",
                "Delete": {"Objects": [{"Key": k} for k in batch], "Quiet": True},
            },
        )
    storage.delete_objects(keys)


def test_delete_raises_if_one_key_could_not_be_deleted(stubbed):
    """S3 reports it inside a 200, which boto3 treats as success."""
    stubbed.add_response(
        "delete_objects",
        {"Errors": [{"Key": KEY, "Code": "AccessDenied", "Message": "Access Denied"}]},
    )
    with pytest.raises(ClientError, match="AccessDenied"):
        storage.delete_objects(["videos/abc/gone", KEY])


def test_deleting_no_keys_sends_no_request(stubbed):
    storage.delete_objects([])  # S3 rejects an empty list
