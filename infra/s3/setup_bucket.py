"""Sets up the film bucket on AWS, and the user that the API reads and writes it as.

From the repository's root, logged in to AWS as your own admin user (not as root):

    backend/.venv/Scripts/python.exe infra/s3/setup_bucket.py --bucket NAME --region us-east-1
        --site https://your-site.vercel.app

(all on one line). This only prints what it would change. --apply does it, but only where something
isn't right yet, so it can be repeated, also after a run that broke off. --check compares AWS with
the files in this folder and exits with 1 if anything differs, a rule that somebody added included.
Nothing is ever deleted.
"""

import argparse
import contextlib
import difflib
import json
import re
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any, NamedTuple

import boto3
from botocore.exceptions import BotoCoreError, ClientError

HERE = Path(__file__).resolve().parent
POLICY_NAME = "api-iam-policy"
VERSIONING = "versioning off, so that deleted film is gone"

LOG_IN = """
If you aren't logged in, or not any more, open a new terminal (PowerShell) in the repository's root,
run these two lines and try again there. The second one hands the login over to this script, which
can't find it by itself. In the old terminal it would hand over the old one again.

    aws login
    aws configure export-credentials --format powershell | Invoke-Expression"""

NOT_AN_ADMIN_USER = """
Log in as an admin user of your own instead. Afterwards only the one who ran this can list the film,
and that shouldn't be root, which is for emergencies. To make an admin user, in the AWS console:
IAM > Users > Create user, with access to the console and the policy AdministratorAccess."""

OLD_VERSIONS = """old versions of files, for example of {key}
         Versioning was on for a while. S3 still has what was deleted or replaced in that time, and
         it will keep the files from that time even when a coach deletes the game. Switching
         versioning off removes none of that. It only means that from then on, a new file that is
         deleted or replaced is gone for good.
         This script deletes nothing. Remove the old versions yourself (S3 console > the bucket >
         Show versions), or start again with a new bucket."""

# How AWS says that something was never set. NoSuchBucket: a dry run, before there is a bucket.
NOT_SET = {
    "NoSuchBucket",
    "NoSuchPublicAccessBlockConfiguration",
    "OwnershipControlsNotFoundError",
    "ServerSideEncryptionConfigurationNotFoundError",
    "NoSuchBucketPolicy",
    "NoSuchCORSConfiguration",
    "NoSuchLifecycleConfiguration",
    "NoSuchEntity",
}


class Setting(NamedTuple):
    what: str
    read: Callable[[], Any]
    wanted: Any
    write: Callable[[], Any]


def log_in() -> tuple[str, str]:
    """The account, and the ARN by which the bucket policy recognizes the admin."""
    try:
        caller = boto3.client("sts", region_name="us-east-1").get_caller_identity()
    except (BotoCoreError, ClientError) as exc:
        raise SystemExit(f"Can't log in to AWS: {exc}\n{LOG_IN}") from exc
    arn = caller["Arn"]
    kind, _, name = arn.split(":", 5)[5].partition("/")
    if kind == "assumed-role":
        # IAM Identity Center (SSO), or another role. The policy compares the role's own ARN, not
        # this one of the session, and only IAM knows it: the path in it is missing here.
        iam = boto3.client("iam", region_name="us-east-1")
        arn = iam.get_role(RoleName=name.split("/")[0])["Role"]["Arn"]
    elif kind != "user":
        raise SystemExit(f"This can't be done as {arn}.\n{NOT_AN_ADMIN_USER}")
    return caller["Account"], arn


def load(name: str, values: dict[str, str]) -> dict:
    """One of the JSON files, with your own values in place of the placeholders."""
    text = (HERE / name).read_text(encoding="utf-8")
    for placeholder, value in values.items():
        text = text.replace(placeholder, value)
    return json.loads(text)


def find_bucket(s3, bucket: dict[str, str]) -> str | None:
    """The region the bucket is in, or None if there is no bucket of that name.

    AWS recommends HeadBucket for this, but that needs the right to list the bucket. The bucket
    policy leaves that to one admin, and to any other the bucket would look like a stranger's.
    """
    try:
        region = s3.get_bucket_location(**bucket)["LocationConstraint"]
    except ClientError as exc:
        code = exc.response["Error"]["Code"]
        if code == "NoSuchBucket":
            return None
        if code == "AccessDenied":
            raise SystemExit(
                f"There is a bucket {bucket['Bucket']}, but AWS doesn't let you see it. Most "
                "likely it belongs to somebody else, because all of AWS shares one list of names. "
                "Choose another."
            ) from exc
        raise
    return {None: "us-east-1", "EU": "eu-west-1"}.get(region, region)  # the names from S3's youth


def create_bucket(s3, name: str, region: str) -> None:
    # us-east-1 is where a bucket goes if no region is named, and S3 refuses it as a name.
    elsewhere = {"CreateBucketConfiguration": {"LocationConstraint": region}}
    s3.create_bucket(Bucket=name, **({} if region == "us-east-1" else elsewhere))
    s3.get_waiter("bucket_exists").wait(Bucket=name)


def bucket_settings(s3, bucket: dict[str, str], values: dict[str, str]) -> list[Setting]:
    blocked = dict.fromkeys(
        ("BlockPublicAcls", "IgnorePublicAcls", "BlockPublicPolicy", "RestrictPublicBuckets"), True
    )
    no_acls = {"Rules": [{"ObjectOwnership": "BucketOwnerEnforced"}]}
    encryption = {
        "Rules": [
            {
                "ApplyServerSideEncryptionByDefault": {"SSEAlgorithm": "AES256"},
                # Refuse files encrypted with a key that only the uploader has.
                "BlockedEncryptionTypes": {"EncryptionType": ["SSE-C"]},
            }
        ]
    }
    policy = load("bucket-policy.json", values)
    cors = load("cors.json", values)
    lifecycle = load("lifecycle.json", values)

    def turn_off_acls():
        # S3 refuses that as long as an ACL gives somebody else access.
        s3.put_bucket_acl(**bucket, ACL="private")
        s3.put_bucket_ownership_controls(**bucket, OwnershipControls=no_acls)

    def read_encryption():
        rules = s3.get_bucket_encryption(**bucket)["ServerSideEncryptionConfiguration"]["Rules"]
        # BucketKeyEnabled only matters for KMS keys, and the console sets it for no reason.
        return {"Rules": [{k: v for k, v in r.items() if k != "BucketKeyEnabled"} for r in rules]}

    return [
        Setting(
            "public access blocked, by all four switches",
            lambda: s3.get_public_access_block(**bucket)["PublicAccessBlockConfiguration"],
            blocked,
            lambda: s3.put_public_access_block(**bucket, PublicAccessBlockConfiguration=blocked),
        ),
        Setting(
            "ACLs off, so that only policies can give access",
            lambda: s3.get_bucket_ownership_controls(**bucket)["OwnershipControls"],
            no_acls,
            turn_off_acls,
        ),
        Setting(
            "files encrypted with S3's own key",
            read_encryption,
            encryption,
            lambda: s3.put_bucket_encryption(
                **bucket, ServerSideEncryptionConfiguration=encryption
            ),
        ),
        Setting(
            "bucket-policy.json: https only, and nobody but you can list the files",
            lambda: json.loads(s3.get_bucket_policy(**bucket)["Policy"]),
            policy,
            lambda: s3.put_bucket_policy(**bucket, Policy=json.dumps(policy)),
        ),
        Setting(
            f"cors.json: pages of {values['https://YOUR-VERCEL-DOMAIN']} may use it, no others",
            lambda: {"CORSRules": s3.get_bucket_cors(**bucket)["CORSRules"]},
            cors,
            lambda: s3.put_bucket_cors(**bucket, CORSConfiguration=cors),
        ),
        Setting(
            "lifecycle.json: unfinished uploads and a job's leftovers are removed after some days",
            lambda: {"Rules": s3.get_bucket_lifecycle_configuration(**bucket)["Rules"]},
            lifecycle,
            lambda: s3.put_bucket_lifecycle_configuration(
                **bucket, LifecycleConfiguration=lifecycle
            ),
        ),
        Setting(
            VERSIONING,
            # Once on, it can only be suspended. For new files that is the same as never on.
            lambda: s3.get_bucket_versioning(**bucket).get("Status", "Suspended"),
            "Suspended",
            lambda: s3.put_bucket_versioning(
                **bucket, VersioningConfiguration={"Status": "Suspended"}
            ),
        ),
    ]


def api_user(iam, user: str, policy: dict) -> Setting:
    def write():
        with contextlib.suppress(iam.exceptions.EntityAlreadyExistsException):
            iam.create_user(UserName=user)
            iam.get_waiter("user_exists").wait(UserName=user)
        iam.put_user_policy(
            UserName=user, PolicyName=POLICY_NAME, PolicyDocument=json.dumps(policy)
        )

    return Setting(
        f"IAM user {user} for the API, with the rights in api-iam-policy.json",
        lambda: iam.get_user_policy(UserName=user, PolicyName=POLICY_NAME)["PolicyDocument"],
        policy,
        write,
    )


def other_rights(iam, user: str) -> list[str]:
    """Whatever else gives the API's user a right."""
    inline = iam.list_user_policies(UserName=user)["PolicyNames"]
    attached = iam.list_attached_user_policies(UserName=user)["AttachedPolicies"]
    groups = iam.list_groups_for_user(UserName=user)["Groups"]
    return [
        *(f"policy {name}" for name in inline if name != POLICY_NAME),
        *(f"policy {policy['PolicyName']}" for policy in attached),
        *(f"group {group['GroupName']}" for group in groups),
    ]


def old_version(s3, bucket: dict[str, str]) -> str | None:
    """The key of a file that S3 keeps a version of, or None. Without versioning the id is null."""
    if "Status" not in s3.get_bucket_versioning(**bucket):
        return None  # never on
    for page in s3.get_paginator("list_object_versions").paginate(**bucket):
        for version in page.get("Versions", []) + page.get("DeleteMarkers", []):
            if version["VersionId"] != "null":
                return version["Key"]
    return None


def read(call: Callable[[], Any]) -> Any:
    """What AWS has now, or None if that was never set."""
    try:
        return call()
    except ClientError as exc:
        if exc.response["Error"]["Code"] in NOT_SET:
            return None
        raise


def canonical(value: Any) -> Any:
    """AWS may give a rule back in another order, or a list of one as just that one."""
    if isinstance(value, dict):
        return {key: canonical(value[key]) for key in sorted(value)}
    if isinstance(value, list):
        items = sorted((canonical(item) for item in value), key=json.dumps)
        return items[0] if len(items) == 1 else items
    return value


def difference(now: Any, wanted: Any) -> list[str]:
    before, after = (json.dumps(canonical(v), indent=2).splitlines() for v in (now, wanted))
    lines = list(difflib.unified_diff(before, after, n=1, lineterm=""))[2:]
    return [line for line in lines if not line.startswith("@@")]


def bucket_name(text: str) -> str:
    # S3 allows more, but a dot breaks https, and the API's user is called NAME-api, which may have
    # 64 characters.
    if not re.fullmatch("[a-z0-9][a-z0-9-]{1,58}[a-z0-9]", text):
        raise argparse.ArgumentTypeError("use 3 to 60 lowercase letters, digits and hyphens")
    return text


def region_name(text: str) -> str:
    if text not in boto3.session.Session().get_available_regions("s3"):
        raise argparse.ArgumentTypeError(f"AWS has no region {text!r}. One it has is us-east-1")
    return text


def origin(text: str) -> str:
    """The site's address as browsers send it. With any other, uploads fail without a reason."""
    bare = text.lower().rstrip("/")
    if not re.fullmatch(r"https://[a-z0-9-]+(\.[a-z0-9-]+)+", bare):
        raise argparse.ArgumentTypeError(
            f"expected https:// and a host name with nothing after it, got {text!r}"
        )
    return bare


def run(args: argparse.Namespace) -> int:
    account, admin = log_in()
    print(f"AWS account {account}, as {admin}\n")

    s3 = boto3.client("s3", region_name=args.region)
    iam = boto3.client("iam", region_name="us-east-1")
    # With the owner in every request, S3 refuses it if the bucket turns out to be somebody else's.
    bucket = {"Bucket": args.bucket, "ExpectedBucketOwner": account}
    user = f"{args.bucket}-api"
    values = {
        "YOUR-BUCKET": args.bucket,
        "arn:aws:iam::YOUR-ACCOUNT-ID:user/YOUR-ADMIN-USER": admin,
        "https://YOUR-VERCEL-DOMAIN": args.site,
    }
    not_right = "done " if args.apply else "WRONG" if args.check else "to do"

    region = find_bucket(s3, bucket)
    if region not in (None, args.region):
        raise SystemExit(
            f"The bucket {args.bucket} is in {region}, and a bucket can't be moved. Run this again "
            f"with --region {region}, or choose another name."
        )
    if region is None and args.apply:
        create_bucket(s3, args.bucket, args.region)
    print(f"{'ok   ' if region else not_right}  bucket {args.bucket} in {args.region}")

    changes, by_hand, explained = int(region is None), 0, False
    settings = bucket_settings(s3, bucket, values)
    settings.append(api_user(iam, user, load("api-iam-policy.json", values)))
    for setting in settings:
        now = read(setting.read)
        right = canonical(now) == canonical(setting.wanted)
        # Said before it is switched off, and not sooner: a policy that was wrong until a moment ago
        # may have kept the list of files from you.
        if setting.what == VERSIONING and (key := read(lambda: old_version(s3, bucket))):
            print(f"WRONG  {OLD_VERSIONS.format(key=key)}")
            by_hand += 1
        if not right and args.apply:
            setting.write()
        print(f"{'ok   ' if right else not_right}  {setting.what}")
        if not right and now is not None:
            print("\n".join(f"         {line}" for line in difference(now, setting.wanted)))
            explained = True
        changes += not right
    if others := read(lambda: other_rights(iam, user)):
        print(f"WRONG  IAM user {user} has more rights than that: {', '.join(others)}")
        print(f"         Take them away yourself: AWS console > IAM > Users > {user}")
        by_hand += 1

    print()
    if explained:
        print("Lines with - are what AWS had, lines with + are what it should be.")
    if by_hand:
        print("This script can't put everything right: see what it says after WRONG.")
    if changes and not args.apply:
        print("Nothing was changed. To do it, run the same command with --apply.")
    elif not by_hand:
        print("Everything is as it should be.")
    if args.apply:
        next_steps(iam, args, user)
    return 1 if by_hand or (args.check and changes) else 0


def next_steps(iam, args: argparse.Namespace, user: str) -> None:
    print("\nThe variables that the API needs on Railway for this bucket:\n")
    print(f"    S3_ENDPOINT_URL=https://s3.{args.region}.amazonaws.com")
    print(f"    S3_REGION={args.region}")
    print(f"    S3_BUCKET={args.bucket}")
    print(f"    FRONTEND_ORIGIN={args.site}")
    # The key isn't made here, because it would be printed: to a terminal that remembers it, and to
    # whoever reads along. From the console it goes from one browser tab straight into the other.
    if not iam.list_access_keys(UserName=user)["AccessKeyMetadata"]:
        print(f"""    S3_ACCESS_KEY and S3_SECRET_KEY: make them in the AWS console, under
        IAM > Users > {user} > Security credentials > Create access key > Other.
        The secret is shown only once. Copy both straight into Railway and nowhere else. If one gets
        lost, delete that key there and make another.""")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Set up the film bucket on AWS.")
    parser.add_argument("--bucket", type=bucket_name, required=True, help="its name, new or not")
    parser.add_argument("--region", type=region_name, required=True, help="such as us-east-1")
    parser.add_argument(
        "--site", type=origin, required=True, metavar="URL",
        help="the address at which coaches open the website, the same as FRONTEND_ORIGIN",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--apply", action="store_true", help="make the changes")
    mode.add_argument("--check", action="store_true", help="exit with 1 if anything differs")
    args = parser.parse_args(argv)
    try:
        return run(args)
    except (BotoCoreError, ClientError) as exc:
        print(f"\nStopped: {exc}")
        print("Once that is solved, run the same command again. What is done stays done.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
