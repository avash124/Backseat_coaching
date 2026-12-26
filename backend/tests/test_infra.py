"""The two scripts in infra/. Nothing here reaches a network: AWS is a stand-in in memory, and the
live site is a small web server on this machine."""

import base64
import importlib.util
import json
import re
import socket
import ssl
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from copy import deepcopy
from datetime import UTC, datetime, timedelta
from fnmatch import fnmatchcase
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import ModuleType, SimpleNamespace
from urllib.parse import quote

import boto3
import pytest
from botocore.awsrequest import AWSResponse
from botocore.exceptions import EndpointConnectionError, NoCredentialsError
from botocore.validate import ParamValidator
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec

INFRA = Path(__file__).resolve().parents[2] / "infra"


def _script(path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


setup_bucket = _script(INFRA / "s3" / "setup_bucket.py")
check_live = _script(INFRA / "check_live.py")

SITE = "https://www.example.com"

# ---------------------------------------------------------------------------------------------
# setup_bucket.py
# ---------------------------------------------------------------------------------------------

ACCOUNT = "111122223333"
ADMIN = f"arn:aws:iam::{ACCOUNT}:user/admin"
BUCKET = "test-film"
API_USER = f"{BUCKET}-api"
AWS = boto3.session.Session("test", "test")  # keys that open nothing

# What can be set on a bucket: how the API calls the value, and the error if there is none.
SETTINGS = {
    "PublicAccessBlock": (
        "PublicAccessBlockConfiguration", "NoSuchPublicAccessBlockConfiguration"
    ),
    "BucketOwnershipControls": ("OwnershipControls", "OwnershipControlsNotFoundError"),
    "BucketEncryption": (
        "ServerSideEncryptionConfiguration", "ServerSideEncryptionConfigurationNotFoundError"
    ),
    "BucketPolicy": ("Policy", "NoSuchBucketPolicy"),
    "BucketCors": ("CORSConfiguration", "NoSuchCORSConfiguration"),
    "BucketLifecycleConfiguration": ("LifecycleConfiguration", "NoSuchLifecycleConfiguration"),
    "BucketVersioning": ("VersioningConfiguration", None),
}


class Refused(Exception):
    pass


class FakeAws:
    """S3, IAM and STS as far as the script uses them, behind boto3's own clients. So the requests
    are checked, and the answers read, by the code that does it for the real AWS."""

    def __init__(self):
        self.caller = self.principal = ADMIN  # what STS says, and what a bucket policy sees
        self.roles: dict[str, str] = {}
        self.buckets: dict[str, SimpleNamespace] = {}
        self.users: dict[str, SimpleNamespace] = {}
        self.writes: list[str] = []
        self.breaks_at: int | None = None  # the connection is lost at this write

    def client(self, service, region_name):
        client = AWS.client(service, region_name=region_name)
        client.meta.events.register("provide-client-params", self._note)
        client.meta.events.register("before-call", self._answer)
        return client

    def add_bucket(self, owner=ACCOUNT, region="us-east-1", **settings) -> SimpleNamespace:
        bucket = SimpleNamespace(
            owner=owner, region=region, acl="private", settings=settings, versions=[]
        )
        self.buckets[BUCKET] = bucket
        return bucket

    @property
    def bucket(self) -> SimpleNamespace:
        return self.buckets[BUCKET]

    @property
    def api_user(self) -> SimpleNamespace:
        return self.users[API_USER]

    def state(self):
        return deepcopy((self.buckets, self.users))

    def _note(self, params, context, **_):
        context["asked"] = params

    def _answer(self, model, context, **_):
        """Returning something here is what keeps botocore from sending the request."""
        params = context["asked"]
        if not model.name.startswith(("Get", "List", "Head")):
            self.writes.append(model.name)
            if len(self.writes) == self.breaks_at:
                raise EndpointConnectionError(endpoint_url="https://aws.test")
        try:
            if model.service_model.service_name == "s3" and model.name != "CreateBucket":
                parsed = self._ask_bucket(model.name, params)
            else:
                parsed = getattr(self, model.name)(region=context["client_region"], **params)
        except Refused as exc:
            status, parsed = 400, {"Error": {"Code": str(exc), "Message": "said the stand-in"}}
        else:
            status, parsed = 200, parsed or {}
            if model.output_shape and parsed:
                ParamValidator().validate(parsed, model.output_shape)
        metadata = {"ResponseMetadata": {"HTTPStatusCode": status}}
        return AWSResponse(None, status, {}, None), {**parsed, **metadata}

    # S3

    def CreateBucket(self, region, Bucket, CreateBucketConfiguration=None):
        if Bucket in self.buckets:
            raise Refused("BucketAlreadyExists")
        named = (CreateBucketConfiguration or {}).get("LocationConstraint")
        if named != (None if region == "us-east-1" else region):
            raise Refused("IllegalLocationConstraintException")
        assert Bucket == BUCKET
        self.add_bucket(  # with what AWS sets by itself since 2023
            region=region,
            PublicAccessBlock=dict.fromkeys(ALL_FOUR, True),
            BucketOwnershipControls={"Rules": [{"ObjectOwnership": "BucketOwnerEnforced"}]},
            BucketEncryption=encryption(),
        )

    def _ask_bucket(self, operation, params):
        bucket = self.buckets.get(params.pop("Bucket"))
        if not bucket:
            raise Refused("NoSuchBucket")
        # Only the waiter does without the owner.
        if params.pop("ExpectedBucketOwner", operation == "HeadBucket" and ACCOUNT) != bucket.owner:
            raise Refused("AccessDenied")
        if operation in ("HeadBucket", "ListObjectVersions") and not self.may_list(self.principal):
            raise Refused("AccessDenied")
        if operation == "HeadBucket":
            return None
        if operation == "GetBucketLocation":
            return {"LocationConstraint": None if bucket.region == "us-east-1" else bucket.region}
        if operation == "ListObjectVersions":
            return {"Versions": [{"Key": k, "VersionId": v} for k, v in bucket.versions]}
        if operation == "PutBucketAcl":
            bucket.acl = params["ACL"]
            return None

        verb, setting = operation[:3], operation[3:]
        name, not_set = SETTINGS[setting]
        if verb == "Put":
            if setting == "BucketOwnershipControls" and bucket.acl != "private":
                raise Refused("InvalidBucketAclWithObjectOwnership")
            bucket.settings[setting] = params[name]
            return None
        assert verb == "Get"
        value = bucket.settings.get(setting)
        if value is None and not_set:
            raise Refused(not_set)
        if setting == "BucketEncryption":  # S3 always says this too
            value = {"Rules": [{**rule, "BucketKeyEnabled": False} for rule in value["Rules"]]}
        if setting in ("BucketCors", "BucketLifecycleConfiguration"):
            return {rules: value[rules][::-1] for rules in value}  # in whatever order
        return (value or {}) if setting == "BucketVersioning" else {name: value}

    def may_list(self, principal) -> bool:
        policy = json.loads(self.bucket.settings.get("BucketPolicy", '{"Statement": []}'))
        return not any(
            statement["Effect"] == "Deny"
            and "s3:ListBucket" in statement["Action"]
            and not fnmatchcase(principal, statement["Condition"]["ArnNotEquals"][PRINCIPAL])
            for statement in policy["Statement"]
        )

    # STS and IAM

    def GetCallerIdentity(self, region):
        if isinstance(self.caller, Exception):
            raise self.caller
        return {"Account": ACCOUNT, "Arn": self.caller, "UserId": "test"}

    def GetRole(self, region, RoleName):
        arn, now = self.roles[RoleName], datetime.now(UTC)
        role = {"Path": "/", "RoleName": RoleName, "RoleId": "A" * 20, "Arn": arn}
        return {"Role": {**role, "CreateDate": now}}

    def _user(self, name) -> SimpleNamespace:
        if name not in self.users:
            raise Refused("NoSuchEntity")
        return self.users[name]

    def CreateUser(self, region, UserName):
        if UserName in self.users:
            raise Refused("EntityAlreadyExists")
        self.users[UserName] = SimpleNamespace(policies={}, attached=[], groups=[], keys=[])

    def GetUser(self, region, UserName):
        self._user(UserName)

    def PutUserPolicy(self, region, UserName, PolicyName, PolicyDocument):
        self._user(UserName).policies[PolicyName] = PolicyDocument

    def GetUserPolicy(self, region, UserName, PolicyName):
        policies = self._user(UserName).policies
        if PolicyName not in policies:
            raise Refused("NoSuchEntity")
        document = quote(policies[PolicyName])
        return {"UserName": UserName, "PolicyName": PolicyName, "PolicyDocument": document}

    def ListUserPolicies(self, region, UserName):
        return {"PolicyNames": list(self._user(UserName).policies)}

    def ListAttachedUserPolicies(self, region, UserName):
        attached = self._user(UserName).attached
        return {"AttachedPolicies": [{"PolicyName": name} for name in attached]}

    def ListGroupsForUser(self, region, UserName):
        rest = {"Path": "/", "GroupId": "A" * 20, "Arn": "a" * 20, "CreateDate": datetime.now(UTC)}
        return {"Groups": [{"GroupName": name, **rest} for name in self._user(UserName).groups]}

    def ListAccessKeys(self, region, UserName):
        return {"AccessKeyMetadata": [{"AccessKeyId": k} for k in self._user(UserName).keys]}


ALL_FOUR = ("BlockPublicAcls", "IgnorePublicAcls", "BlockPublicPolicy", "RestrictPublicBuckets")
PRINCIPAL = "aws:PrincipalArn"


def encryption(algorithm="AES256", blocked="SSE-C") -> dict:
    rule = {
        "ApplyServerSideEncryptionByDefault": {"SSEAlgorithm": algorithm},
        "BlockedEncryptionTypes": {"EncryptionType": [blocked]},
    }
    return {"Rules": [rule]}


@pytest.fixture
def aws(monkeypatch) -> FakeAws:
    fake = FakeAws()
    monkeypatch.setattr(boto3, "client", fake.client)
    # The script only looks up the regions in it. A new one needs a third of a second every time.
    monkeypatch.setattr(boto3.session, "Session", lambda: AWS)
    return fake


@pytest.fixture
def setup(aws, capsys):
    """Runs the script as from a terminal. Returns its exit code and what it printed."""

    def _setup(*mode: str, region="us-east-1", site=SITE) -> tuple[int, str]:
        code = setup_bucket.main(["--bucket", BUCKET, "--region", region, "--site", site, *mode])
        return code, capsys.readouterr().out

    return _setup


@pytest.mark.parametrize("region", ["us-east-1", "eu-central-1"])
def test_apply_makes_a_bucket_that_is_private_in_every_way(aws, setup, region):
    code, out = setup("--apply", region=region)
    assert code == 0, out

    settings = aws.bucket.settings
    assert aws.bucket.region == region
    assert settings["PublicAccessBlock"] == dict.fromkeys(ALL_FOUR, True)
    assert settings["BucketOwnershipControls"]["Rules"] == [
        {"ObjectOwnership": "BucketOwnerEnforced"}
    ]
    [rule] = settings["BucketEncryption"]["Rules"]
    assert rule["ApplyServerSideEncryptionByDefault"] == {"SSEAlgorithm": "AES256"}
    assert rule["BlockedEncryptionTypes"] == {"EncryptionType": ["SSE-C"]}
    assert "BucketVersioning" not in settings  # never on, so there is nothing to switch off

    http, listing = json.loads(settings["BucketPolicy"])["Statement"]
    assert (http["Effect"], http["Principal"], http["Action"]) == ("Deny", "*", "s3:*")
    assert http["Condition"] == {"Bool": {"aws:SecureTransport": "false"}}
    assert http["Resource"] == [f"arn:aws:s3:::{BUCKET}", f"arn:aws:s3:::{BUCKET}/*"]
    assert listing["Resource"] == f"arn:aws:s3:::{BUCKET}"
    assert aws.may_list(ADMIN)
    assert not aws.may_list(f"arn:aws:iam::{ACCOUNT}:user/{API_USER}")

    cors = settings["BucketCors"]["CORSRules"]
    assert [rule["AllowedOrigins"] for rule in cors] == [[SITE], [SITE]]
    days = {
        rule["Filter"]["Prefix"]: rule.get("Expiration") or rule["AbortIncompleteMultipartUpload"]
        for rule in settings["BucketLifecycleConfiguration"]["Rules"]
    }
    assert days == {"videos/": {"DaysAfterInitiation": 7}, "staging/": {"Days": 2}}

    [policy] = aws.api_user.policies.values()
    [rights] = json.loads(policy)["Statement"]
    folders = [f"arn:aws:s3:::{BUCKET}/videos/*", f"arn:aws:s3:::{BUCKET}/staging/*"]
    assert rights["Resource"] == folders
    assert not [action for action in rights["Action"] if "List" in action and "Parts" not in action]
    assert not aws.api_user.attached and not aws.api_user.groups
    assert "YOUR-" not in str(aws.state())


def test_without_apply_nothing_changes(aws, setup):
    code, out = setup()
    assert (code, aws.writes, aws.state()) == (0, [], ({}, {}))
    assert f"to do  bucket {BUCKET} in us-east-1" in out
    assert "--apply" in out
    assert setup("--check")[0] == 1
    assert aws.writes == []


def test_applying_again_changes_nothing(aws, setup):
    setup("--apply")
    aws.writes.clear()
    code, out = setup("--apply")
    assert (code, aws.writes) == (0, [])
    assert "done" not in out
    code, out = setup("--check")
    assert (code, aws.writes) == (0, [])
    assert "Everything is as it should be." in out


def _from_before_aws_set_anything_by_itself(aws):
    aws.add_bucket(BucketVersioning={"Status": "Enabled"}).acl = "public-read"


@pytest.mark.parametrize("prepare", [lambda aws: None, _from_before_aws_set_anything_by_itself])
def test_a_run_that_broke_off_is_finished_by_the_next(aws, setup, prepare):
    prepare(aws)
    assert setup("--apply")[0] == 0
    finished, steps = aws.state(), len(aws.writes)
    assert steps >= 6

    for step in range(1, steps + 1):
        aws.buckets, aws.users, aws.writes, aws.breaks_at = {}, {}, [], step
        prepare(aws)
        code, out = setup("--apply")
        assert (code, len(aws.writes)) == (1, step)
        assert "run the same command again" in out
        aws.breaks_at = None
        assert setup("--apply")[0] == 0
        assert aws.state() == finished
        assert setup("--check")[0] == 0


def _policy(aws) -> dict:
    return json.loads(aws.bucket.settings["BucketPolicy"])


def _open_to_a_stranger(aws):
    policy = _policy(aws)
    stranger = {"Effect": "Allow", "Principal": {"AWS": "444455556666"}, "Action": "s3:GetObject",
                "Resource": f"arn:aws:s3:::{BUCKET}/*"}
    policy["Statement"].append(stranger)
    aws.bucket.settings["BucketPolicy"] = json.dumps(policy)


def _another_admin(aws):
    changed = aws.bucket.settings["BucketPolicy"].replace("user/admin", "user/someone-else")
    aws.bucket.settings["BucketPolicy"] = changed


def _cors(aws) -> list[dict]:
    return aws.bucket.settings["BucketCors"]["CORSRules"]


def _lifecycle(aws) -> list[dict]:
    return aws.bucket.settings["BucketLifecycleConfiguration"]["Rules"]


def _delete_all_film(aws):
    rule = {"ID": "x", "Status": "Enabled", "Filter": {"Prefix": ""}, "Expiration": {"Days": 1}}
    _lifecycle(aws).append(rule)


def _more_rights(aws):
    [(name, policy)] = aws.api_user.policies.items()
    aws.api_user.policies[name] = policy.replace('"s3:GetObject"', '"s3:GetObject", "s3:List*"')


DRIFT = {
    "a public access switch is off": (
        lambda aws: aws.bucket.settings["PublicAccessBlock"].update(BlockPublicPolicy=False),
        "public access",
    ),
    "public access isn't blocked": (
        lambda aws: aws.bucket.settings.pop("PublicAccessBlock"), "public access"),
    "ACLs are on": (
        lambda aws: aws.bucket.settings.update(
            BucketOwnershipControls={"Rules": [{"ObjectOwnership": "ObjectWriter"}]}),
        "ACLs",
    ),
    "another encryption": (
        lambda aws: aws.bucket.settings.update(BucketEncryption=encryption("aws:kms")),
        "encrypted",
    ),
    "customers' keys are accepted": (
        lambda aws: aws.bucket.settings.update(BucketEncryption=encryption(blocked="NONE")),
        "encrypted",
    ),
    "no bucket policy": (
        lambda aws: aws.bucket.settings.pop("BucketPolicy"), "bucket-policy.json"),
    "a statement was added": (_open_to_a_stranger, "bucket-policy.json"),
    "the list is for somebody else": (_another_admin, "bucket-policy.json"),
    "no CORS": (lambda aws: aws.bucket.settings.pop("BucketCors"), "cors.json"),
    "another site was added": (
        lambda aws: _cors(aws)[0]["AllowedOrigins"].append("https://example.org"), "cors.json"),
    "a CORS rule was added": (
        lambda aws: _cors(aws).append({"AllowedOrigins": ["*"], "AllowedMethods": ["GET"]}),
        "cors.json",
    ),
    "no lifecycle": (
        lambda aws: aws.bucket.settings.pop("BucketLifecycleConfiguration"), "lifecycle.json"),
    "a lifecycle rule was added": (_delete_all_film, "lifecycle.json"),
    "a lifecycle rule is off": (
        lambda aws: _lifecycle(aws)[0].update(Status="Disabled"), "lifecycle.json"),
    "versioning is on": (
        lambda aws: aws.bucket.settings.update(BucketVersioning={"Status": "Enabled"}),
        "versioning",
    ),
    "the API may do more": (_more_rights, "api-iam-policy.json"),
    "the API has no rights": (lambda aws: aws.api_user.policies.clear(), "api-iam-policy.json"),
    "the API has no user": (lambda aws: aws.users.clear(), "api-iam-policy.json"),
}


@pytest.mark.parametrize("change, what", DRIFT.values(), ids=DRIFT)
def test_check_notices_a_difference_and_apply_repairs_it(aws, setup, change, what):
    setup("--apply")
    aws.bucket.settings["BucketVersioning"] = {"Status": "Suspended"}  # as good as never on
    right = aws.state()
    change(aws)
    wrong = aws.state()
    aws.writes.clear()

    code, out = setup("--check")
    assert (code, aws.writes, aws.state()) == (1, [], wrong)
    [line] = [line for line in out.splitlines() if line.startswith("WRONG")]
    assert what in line

    assert setup("--apply")[0] == 0
    assert aws.state() == right


def test_the_difference_is_shown(aws, setup):
    setup("--apply")
    _another_admin(aws)
    _, out = setup("--check")
    [before] = re.findall(r"^ +-.*", out, re.MULTILINE)
    [after] = re.findall(r"^ +\+.*", out, re.MULTILINE)
    assert "user/someone-else" in before
    assert ADMIN in after


def test_versioning_that_kept_files_is_explained_and_nothing_is_deleted(aws, setup):
    setup("--apply")
    aws.bucket.settings["BucketVersioning"] = {"Status": "Enabled"}
    aws.bucket.versions = [("videos/1/a.mp4", "null"), ("videos/2/b.mp4", "3HL4kqtJlcpXroDTDmJ")]
    for mode in ((), ("--check",), ("--apply",), ("--check",)):
        code, out = setup(*mode)
        assert code == 1
        assert "for example of videos/2/b.mp4" in out
        assert "even when a coach deletes the game" in out
    assert aws.bucket.settings["BucketVersioning"] == {"Status": "Suspended"}
    assert len(aws.bucket.versions) == 2

    aws.bucket.versions.pop()
    assert setup("--check")[0] == 0


@pytest.mark.parametrize(
    "change",
    [
        lambda user: user.attached.append("AmazonS3FullAccess"),
        lambda user: user.groups.append("AmazonS3FullAccess"),
        lambda user: user.policies.update(AmazonS3FullAccess="{}"),
    ],
    ids=["attached", "group", "inline"],
)
def test_other_rights_of_the_apis_user_are_reported_and_left_alone(aws, setup, change):
    setup("--apply")
    change(aws.api_user)
    before = aws.state()
    for mode in ("--check", "--apply"):
        code, out = setup(mode)
        assert code == 1
        assert "AmazonS3FullAccess" in out
    assert aws.state() == before


def test_the_api_key_is_left_to_the_console(aws, setup):
    _, out = setup("--apply")
    assert "CreateAccessKey" not in aws.writes
    assert f"IAM > Users > {API_USER} > Security credentials" in out
    aws.api_user.keys.append("AKIDEXAMPLE")
    _, out = setup("--apply")
    assert "Security credentials" not in out


SSO = "AWSReservedSSO_AdministratorAccess_0123456789abcdef"


@pytest.mark.parametrize(
    "path", ["aws-reserved/sso.amazonaws.com/eu-west-1/", "aws-reserved/sso.amazonaws.com/", ""]
)
def test_an_admin_with_a_role_can_still_list_the_bucket(aws, setup, path):
    aws.caller = f"arn:aws:sts::{ACCOUNT}:assumed-role/{SSO}/coach@example.com"
    aws.principal = aws.roles[SSO] = f"arn:aws:iam::{ACCOUNT}:role/{path}{SSO}"
    code, out = setup("--apply")
    assert code == 0
    assert aws.may_list(aws.principal)
    assert not aws.may_list(ADMIN)
    assert "coach@example.com" not in out


def test_an_admin_user_with_a_path_can_still_list_the_bucket(aws, setup):
    aws.caller = aws.principal = f"arn:aws:iam::{ACCOUNT}:user/staff/admin"
    assert setup("--apply")[0] == 0
    assert aws.may_list(aws.principal)


@pytest.mark.parametrize(
    "caller, advice",
    [
        (f"arn:aws:iam::{ACCOUNT}:root", "Create user"),
        (f"arn:aws:sts::{ACCOUNT}:federated-user/coach", "Create user"),
        (NoCredentialsError(), "aws login"),
        (Refused("ExpiredToken"), "aws login"),
    ],
    ids=["root", "federated", "not logged in", "login has run out"],
)
def test_a_login_that_cant_work_is_refused_with_advice(aws, setup, caller, advice):
    aws.caller = caller
    with pytest.raises(SystemExit, match=advice):
        setup("--apply")
    assert aws.writes == []


def test_a_bucket_of_somebody_else_is_left_alone(aws, setup):
    aws.add_bucket(owner="444455556666")
    with pytest.raises(SystemExit, match="Choose another"):
        setup("--apply")
    assert aws.writes == []


def test_a_bucket_in_another_region_is_left_alone(aws, setup):
    aws.add_bucket(region="eu-west-1")
    with pytest.raises(SystemExit, match="--region eu-west-1"):
        setup("--apply")
    assert aws.writes == []


@pytest.mark.parametrize(
    "name, value",
    [
        ("--bucket", "Test-Film"),
        ("--bucket", "test.film"),
        ("--bucket", "a" * 61),
        ("--region", "us-east"),
        ("--site", "http://www.example.com"),
        ("--site", "https://www.example.com/games"),
        ("--site", "https://*.example.com"),
        ("--site", "https://localhost"),
        ("--site", ""),
        ("--site", None),
    ],
)
def test_values_that_cant_be_right_are_refused(aws, name, value):
    values = {"--bucket": BUCKET, "--region": "us-east-1", "--site": SITE, name: value}
    given = [part for pair in values.items() if pair[1] is not None for part in pair]
    with pytest.raises(SystemExit) as refused:
        setup_bucket.main([*given, "--apply"])
    assert refused.value.code == 2
    assert aws.writes == []


def test_the_sites_address_is_written_the_way_browsers_send_it(aws, setup):
    setup("--apply", site="https://WWW.example.com/")
    assert _cors(aws)[0]["AllowedOrigins"] == [SITE]


# ---------------------------------------------------------------------------------------------
# check_live.py
# ---------------------------------------------------------------------------------------------

API = "https://api.example.com"
COMMIT = "0123456789abcdef0123456789abcdef01234567"
SUPABASE = "https://supabase.example.com"
KEY = "sb_publishable_only-for-tests"
FILM = "a-signed-link-to-film"  # in every body. The log is public, so it must never show up there


class Answer(SimpleNamespace):
    """status, headers and body of one answer."""


def good_api(request: str, headers) -> Answer:
    answer = Answer(status=404, headers=dict(check_live.API_HEADERS), body={"detail": FILM})
    if request == "GET /health":
        answer.status, answer.body = 200, {"status": "ok", "commit": COMMIT, "more": FILM}
    elif request in ("GET /videos", "POST /webhooks/modal"):
        answer.status = 401
    if request.startswith("OPTIONS"):  # as Starlette's CORSMiddleware does it
        answer.status = 200 if headers["Origin"] == SITE else 400
        answer.headers["Access-Control-Allow-Headers"] = headers["Access-Control-Request-Headers"]
    if headers["Origin"] == SITE:
        answer.headers["Access-Control-Allow-Origin"] = SITE
    return answer


def good_site(request: str, headers) -> Answer:
    headers = {**check_live.SITE_HEADERS, "X-Commit": COMMIT}
    return Answer(
        status=200 if request in ("GET /", "GET /login") else 404, headers=headers, body=FILM
    )


def good_supabase(request: str, headers) -> Answer:
    if request != "GET /auth/v1/settings" or headers["apikey"] != KEY:
        return Answer(status=401, headers={}, body={"message": "Invalid API key", "hint": FILM})
    settings = {"external": {"anonymous_users": False, "email": True}, "disable_signup": True}
    return Answer(status=200, headers={}, body={**settings, "sms_provider": FILM})


def redirect_to_https(request: str, headers) -> Answer:
    return Answer(status=301, headers={"Location": f"https://example.com/?{FILM}"}, body=FILM)


@contextmanager
def serve(respond, tls: ssl.SSLContext | None = None):
    """A web server that answers with what respond(request, headers) returns. Gives its address."""

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            answer = respond(f"{self.command} {self.path}", self.headers)
            body = answer.body if isinstance(answer.body, str) else json.dumps(answer.body)
            self.send_response(answer.status)
            for name, value in answer.headers.items():
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(body.encode())

        do_POST = do_OPTIONS = do_GET

        def log_message(self, *_):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    if tls:
        server.socket = tls.wrap_socket(server.socket, server_side=True)
    threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
    try:
        yield f"{'https' if tls else 'http'}://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()


@pytest.fixture
def live(monkeypatch, capsys):
    """Runs the script on a site at public addresses, which really is on this machine."""
    ask = check_live.ask
    monkeypatch.setattr(check_live, "PAUSE", 0.01)

    everything = ["--api", API, "--site", SITE, "--supabase", SUPABASE, "--supabase-key", KEY]

    def _live(
        *args, api=good_api, site=good_site, supabase=good_supabase, http=redirect_to_https
    ) -> tuple[int, str]:
        with (
            serve(api) as api_url, serve(site) as site_url, serve(supabase) as supabase_url,
            serve(http) as http_url,
        ):
            places = {API: api_url, SITE: site_url, SUPABASE: supabase_url}
            places |= {place.replace("https", "http"): http_url for place in places}

            def ask_here(url, *rest, **options):
                [place] = [place for place in places if url.startswith(f"{place}/")]
                return ask(url.replace(place, places[place], 1), *rest, **options)

            monkeypatch.setattr(check_live, "ask", ask_here)
            code = check_live.main(list(args) or everything)
        out = capsys.readouterr().out
        assert FILM not in out
        assert KEY not in out
        return code, out

    return _live


def test_a_good_site_passes(live):
    code, out = live()
    assert code == 0, out
    lines = out.splitlines()
    assert all(line.startswith("ok ") for line in lines[:-2])
    assert lines[-1] == f"All {len(lines) - 2} checks passed."
    assert sum("plain http" in line for line in lines) == 2
    assert sum(line.startswith("ok    Supabase: ") for line in lines) == 2


def test_on_this_machine_https_isnt_asked_for(capsys):
    with serve(good_api) as api, serve(good_site) as site:
        assert check_live.main(["--api", api]) == 0
        assert check_live.main(["--site", site]) == 0
    assert "plain http" not in capsys.readouterr().out


def _change(good, request: str, **changes):
    """The good site, but with something else in the answers to this request."""

    def respond(asked, headers):
        answer = good(asked, headers)
        if re.fullmatch(request, asked):
            vars(answer).update(changes)
        return answer

    return respond


def _without(good, request: str, header: str):
    def respond(asked, headers):
        answer = good(asked, headers)
        if re.fullmatch(request, asked):
            del answer.headers[header]
        return answer

    return respond


def _supabase_says(**changes):
    settings = {"external": {"anonymous_users": False}, "disable_signup": True, **changes}
    return _change(good_supabase, "GET /auth/v1/settings", body=settings)


def _videos_for(signed_in: bool, status: int):
    def respond(asked, headers):
        answer = good_api(asked, headers)
        if asked == "GET /videos" and ("Authorization" in headers) == signed_in:
            answer.status = status
        return answer

    return respond


def _allows(is_allowed):
    """An API whose CORS lets in whoever is_allowed says."""

    def respond(asked, headers):
        answer = good_api(asked, headers)
        answer.headers.pop("Access-Control-Allow-Origin", None)
        if headers["Origin"] and is_allowed(headers["Origin"]):
            answer.headers["Access-Control-Allow-Origin"] = headers["Origin"]
            answer.status = 200 if asked.startswith("OPTIONS") else answer.status
        return answer

    return respond


def _built_with(asked, headers):
    answer = good_site(asked, headers)
    answer.headers["X-Powered-By"] = "Next.js"
    return answer


FRAMES = {**check_live.SITE_HEADERS, "Content-Security-Policy": "frame-ancestors *"}

BROKEN = {
    "film without a sign-in": ({"api": _videos_for(False, 200)}, "/videos needs a sign-in"),
    "any token will do": ({"api": _videos_for(True, 200)}, "/videos refuses a made-up sign-in"),
    "no keys to check a token": ({"api": _videos_for(True, 503)}, "look at SUPABASE_JWKS_URL"),
    "anybody reports results": (
        {"api": _change(good_api, "POST /webhooks/modal", status=200)}, "/webhooks/modal"),
    "docs": ({"api": _change(good_api, "GET /docs", status=200)}, "/docs is hidden"),
    "redoc": ({"api": _change(good_api, "GET /redoc", status=200)}, "/redoc is hidden"),
    "openapi": ({"api": _change(good_api, "GET /openapi.json", status=200)}, "/openapi.json is"),
    "cached": ({"api": _without(good_api, "GET /videos", "Cache-Control")}, "Cache-Control on"),
    "sniffed": (
        {"api": _without(good_api, "GET /docs", "X-Content-Type-Options")},
        "API: X-Content-Type-Options on",
    ),
    "API in search engines": (
        {"api": _without(good_api, "GET /health", "X-Robots-Tag")}, "API: X-Robots-Tag on"),
    "the site may not use the API": ({"api": _allows(lambda _: False)}, "the site's pages may"),
    "every site may use the API": ({"api": _allows(lambda _: True)}, "other sites' pages may not"),
    "a lookalike may use the API": (
        {"api": _allows(lambda origin: origin.startswith(SITE))}, "other sites' pages may not"),
    "preflight fails": (
        {"api": _change(good_api, "OPTIONS /uploads", status=500)}, "the site's pages may"),
    "site in search engines": (
        {"site": _without(good_site, "GET /", "X-Robots-Tag")}, "Site: X-Robots-Tag on"),
    "site sniffed": (
        {"site": _without(good_site, "GET /login", "X-Content-Type-Options")},
        "Site: X-Content-Type-Options on",
    ),
    "referrer": (
        {"site": _without(good_site, "GET /no-such-page", "Referrer-Policy")}, "Referrer-Policy"),
    "frames": ({"site": _change(good_site, "GET /", headers=FRAMES)}, "Content-Security-Policy on"),
    "built with": ({"site": _built_with}, "doesn't say what it is built with"),
    "anybody signs up": (
        {"supabase": _supabase_says(disable_signup=False)}, "strangers can't make themselves"),
    "guests": (
        {"supabase": _supabase_says(external={"anonymous_users": True})}, "nobody gets in without"),
    "Supabase says nothing about guests": (
        {"supabase": _supabase_says(external={})}, "got something else"),
    "Supabase answers with a page": (
        {"supabase": _change(good_supabase, ".*", body="<html>")}, "got something else"),
    "Supabase is down": ({"supabase": _change(good_supabase, ".*", status=503)}, "got 503"),
    "another project's key": (
        {"supabase": _change(good_supabase, ".*", status=401)}, "doesn't know this key"),
}


@pytest.mark.parametrize("broken, line", BROKEN.values(), ids=BROKEN)
def test_each_thing_that_can_be_wrong_fails_its_own_check(live, broken, line):
    code, out = live(**broken)
    assert code == 1
    [failed] = [text for text in out.splitlines() if text.startswith("FAIL")]
    assert line in failed
    assert "expected" in failed


def test_a_header_may_say_more_and_in_another_order(live):
    more = {
        **check_live.SITE_HEADERS,
        "X-Robots-Tag": "NOFOLLOW,noindex",
        "Content-Security-Policy": (
            "form-action 'self';object-src 'none'; base-uri  'self'; frame-ancestors 'none'; "
            "upgrade-insecure-requests"
        ),
    }
    code, out = live(site=_change(good_site, ".*", headers=more))
    assert code == 0, out


@pytest.mark.parametrize(
    "status, location, fine",
    [
        (301, "https://api.example.com/health", True),
        (308, "https://api.example.com/health", True),
        (403, None, True),
        (502, None, True),
        (200, None, False),
        (302, f"http://api.example.com/other?{FILM}", False),
        (302, "/other", False),
    ],
)
def test_plain_http_may_redirect_or_fail_but_not_answer(live, status, location, fine):
    def http(request, headers):
        return Answer(status=status, headers={"Location": location} if location else {}, body=FILM)

    code, out = live(http=http)
    assert code == (0 if fine else 1)
    assert out.count("FAIL") == (0 if fine else 2)


def test_nobody_listening_is_fine_for_plain_http_only():
    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        address = f"http://127.0.0.1:{free.getsockname()[1]}"
    assert check_live.plain_http_problem(f"{address}/health") is None
    assert "no answer" in check_live.health_problem(address, COMMIT)


def test_a_deploy_is_waited_for(live):
    old = _change(good_api, "GET /health", body={"status": "ok", "commit": "f" * 40})
    not_a_commit = _change(good_api, "GET /health", body={"status": "ok", "commit": None})
    down = _change(good_api, "GET /health", status=502, headers={})
    not_ours = _change(good_api, "GET /health", body="<html>starting</html>")
    turns = iter([down, down, not_ours, not_a_commit, old, old])

    def api(request, headers):
        return (next(turns, good_api) if request == "GET /health" else good_api)(request, headers)

    code, out = live("--api", API, "--commit", COMMIT, "--wait", "30", api=api)
    assert code == 0, out
    seen = [line for line in out.splitlines() if line.startswith("...")]
    assert len(seen) == 4  # the same thing again isn't news
    for line, words in zip(
        seen, ["got 502", "something else", "without a commit", "got fffffff"], strict=True
    ):
        assert words in line


@pytest.mark.parametrize(
    "expected, running, fine",
    [
        (COMMIT, COMMIT, True),
        (COMMIT[:7], COMMIT, True),
        (COMMIT, f"{COMMIT}-12-1", True),
        (f"{COMMIT}-12-1", f"{COMMIT}-12-1", True),
        (f"{COMMIT}-12-2", f"{COMMIT}-12-1", False),  # the job was re-run, the old one still answers
        (f"{COMMIT}-12-1", f"{COMMIT}-12-10", False),
        (f"{COMMIT}-12-1", COMMIT, False),
        (COMMIT, None, False),
    ],
)
def test_both_have_to_show_the_commit_and_the_run_that_deployed_it(live, expected, running, fine):
    api = _change(good_api, "GET /health", body={"status": "ok", "commit": running})
    headers = {**check_live.SITE_HEADERS, **({"X-Commit": running} if running else {})}
    site = _change(good_site, "GET /", headers=headers)
    for args in (["--api", API], ["--site", SITE]):
        code, out = live(*args, "--commit", expected, api=api, site=site)
        assert code == (0 if fine else 1), out
        if not fine:
            assert f"expected commit {expected.replace(COMMIT, COMMIT[:7])}, got " in out
            assert "1 of 1 checks failed." in out


def test_a_server_cannot_write_lines_of_the_log(live):
    """GitHub would obey this one. A header that goes on in the next line can bring a line's end."""
    headers = {"Location": "https://example.com/##[error]\r\n ::error::made up"}
    api = _change(good_api, "GET /videos", status=302, headers=headers)
    late = _change(good_api, "GET /health", status=302, headers=headers)
    turns = iter([late])
    code, out = live("--api", API, "--wait", "30", api=lambda *a: next(turns, api)(*a))
    assert code == 1
    assert out.count("::error::made up") >= 2
    assert not [line for line in out.splitlines() if line.strip().startswith("::") or "##[" in line]


def test_a_strange_commit_is_not_printed(live):
    api = _change(good_api, "GET /health", body={"status": "ok", "commit": FILM})
    code, out = live("--api", API, "--commit", COMMIT, api=api)
    assert code == 1
    assert "an answer without a commit" in out
    assert FILM not in out


def test_waiting_ends_and_says_what_was_seen_last(live):
    old = _change(good_api, "GET /health", body={"status": "ok", "commit": "f" * 40})
    start = time.monotonic()
    code, out = live("--api", API, "--commit", COMMIT, "--wait", "0.3", api=old)
    assert 0.3 <= time.monotonic() - start < 10
    assert code == 1
    [failed] = [line for line in out.splitlines() if line.startswith("FAIL")]
    assert "expected commit 0123456, got fffffff, still after 0 s" in failed
    assert "1 of 1 checks failed." in out  # the others would only say the same again


def test_a_bad_certificate_is_no_answer(tmp_path):
    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(x509.NameOID.COMMON_NAME, "127.0.0.1")])
    now = datetime.now(UTC)
    cert = (
        x509.CertificateBuilder(name, name, key.public_key(), x509.random_serial_number())
        .not_valid_before(now - timedelta(days=1))
        .not_valid_after(now + timedelta(days=1))
        .sign(key, hashes.SHA256())
    )
    pem = tmp_path / "server.pem"
    encoding = serialization.Encoding.PEM
    private = key.private_bytes(
        encoding, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()
    )
    pem.write_bytes(private + cert.public_bytes(encoding))
    tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    tls.load_cert_chain(pem)

    with serve(good_site, tls) as url:
        answer = check_live.ask(f"{url}/")
    assert answer.status == 0
    assert "certificate" in answer.seen.lower()


def test_a_server_that_hangs_is_given_up(monkeypatch):
    monkeypatch.setattr(check_live, "TIMEOUT", 0.1)
    let_go = threading.Event()

    def hang(request, headers):
        let_go.wait(10)
        return good_site(request, headers)

    with serve(hang) as url:
        answer = check_live.ask(f"{url}/")
        let_go.set()
    assert answer.status == 0
    assert "timed out" in answer.seen


@pytest.mark.parametrize(
    "args",
    [
        [],
        ["--api", ""],
        ["--api", "http://api.example.com"],
        ["--api", "https://api.example.com/v1"],
        ["--api", "api.example.com"],
        ["--api", API, "--commit", ""],
        ["--api", API, "--commit", "main"],
        ["--api", API, "--commit", f"{COMMIT}-12"],
        ["--supabase", SUPABASE, "--supabase-key", KEY, "--commit", COMMIT],
        ["--supabase", SUPABASE],
        ["--api", API, "--supabase-key", KEY],
        ["--supabase", "", "--supabase-key", KEY],
    ],
)
def test_a_forgotten_or_wrong_address_isnt_a_pass(args):
    with pytest.raises(SystemExit) as refused:
        check_live.main(args)
    assert refused.value.code == 2


def _legacy_key(role: str) -> str:
    claims = json.dumps({"iss": "supabase", "ref": "test", "role": role}).encode()
    return f"eyJhbGciOiJIUzI1NiJ9.{base64.urlsafe_b64encode(claims).decode().rstrip('=')}.c2ln"


@pytest.mark.parametrize("key", [KEY, _legacy_key("anon")])
def test_supabase_gets_either_kind_of_key_in_its_own_header(live, key):
    seen = []

    def supabase(request, headers):
        seen.append((request, headers["apikey"], headers["Authorization"]))
        return good_supabase(request, {"apikey": KEY})

    code, out = live("--supabase", SUPABASE, "--supabase-key", key, supabase=supabase)
    assert (code, seen) == (0, [("GET /auth/v1/settings", key, None)])
    assert key not in out


@pytest.mark.parametrize(
    "key, why",
    [
        ("sb_secret_only-for-tests", "this is a secret key"),
        (_legacy_key("service_role"), "this is a secret key"),
        ("", "expected the publishable key"),
        ("[SENSITIVE]", "expected the publishable key"),  # what Vercel gives for a hidden one
        (f"{KEY}\n", "expected the publishable key"),
        (_legacy_key("anon") + "\n", "expected the publishable key"),
    ],
)
def test_a_key_that_isnt_for_browsers_is_refused_and_not_repeated(capsys, key, why):
    with pytest.raises(SystemExit) as refused:
        check_live.main(["--supabase", SUPABASE, "--supabase-key", key])
    assert refused.value.code == 2
    printed = "".join(capsys.readouterr())
    assert why in printed
    assert not key or key.strip() not in printed


def test_check_live_needs_no_packages():
    """The deploy job runs it with a bare Python. -S leaves out everything that was installed."""
    command = [sys.executable, "-I", "-S", "-B", str(INFRA / "check_live.py"), "--help"]
    subprocess.run(command, check=True, capture_output=True, timeout=60)
