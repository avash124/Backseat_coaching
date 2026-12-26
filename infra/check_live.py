"""Is the live site all right? Looks at it from outside, as a stranger would.

    python infra/check_live.py --api https://api.example.com --site https://www.example.com

With --supabase and --supabase-key, the website's NEXT_PUBLIC_SUPABASE_URL and _ANON_KEY, it also
looks whether strangers can still make themselves an account.

Prints one line per check and exits with 1 if any of them failed. It needs no secrets and no
packages. The deploy job runs it too, with --commit and --wait: only the API and the website showing
the new version prove that a deploy worked. That job's log is public, so the content of an answer is
never printed.
"""

import argparse
import base64
import http.client
import json
import os
import re
import sys
import time
import uuid
from collections.abc import Callable, Iterator
from email.message import Message
from typing import NamedTuple
from urllib.parse import urlsplit

TIMEOUT = 10  # seconds without a sign of life before a request is given up
PAUSE = 5  # seconds between two tries of --wait

API_HEADERS = {
    "Cache-Control": "no-store",
    "X-Content-Type-Options": "nosniff",
    "X-Robots-Tag": "noindex, nofollow",
}
SITE_HEADERS = {
    "X-Robots-Tag": "noindex, nofollow",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "Content-Security-Policy": (
        "frame-ancestors 'none'; base-uri 'self'; object-src 'none'; form-action 'self'"
    ),
}

# What the deploy job makes of a commit: a dash, the run's number, a dash and which try it is.
VERSION = r"[0-9a-f]{7,40}(-\d+-\d+)?"

# What a check yields: what should be true, and what was wrong with it, if anything.
Result = tuple[str, str | None]


class Answer(NamedTuple):
    request: str
    status: int  # 0 if there was no answer
    seen: str  # the same in words
    headers: Message
    body: bytes = b""


def ask(url: str, method: str = "GET", headers: dict[str, str] | None = None) -> Answer:
    """One request, whatever comes of it.

    http.client and not urllib, which would follow a redirect and raise on an error. Here both
    are answers like any other. https is only an answer if the certificate is good.
    """
    address = urlsplit(url)
    https = address.scheme == "https"
    connect = http.client.HTTPSConnection if https else http.client.HTTPConnection
    connection = connect(address.hostname, address.port, timeout=TIMEOUT)
    request = f"{method} {address.path}"
    try:
        connection.request(
            method, address.path, headers={"User-Agent": "check-live", **(headers or {})}
        )
        response = connection.getresponse()
        seen = str(response.status)
        if target := response.headers.get("Location"):
            seen += f" (a redirect to {target.split('?')[0]})"
        return Answer(request, response.status, seen, response.headers, response.read(100_000))
    except (OSError, http.client.HTTPException) as exc:
        return Answer(request, 0, f"no answer ({type(exc).__name__}: {exc})", Message())
    finally:
        connection.close()


def one_line(text: str) -> str:
    """GitHub obeys lines of a log that start with "::", and an older "##[" anywhere in one. So a
    server must not be able to write either."""
    return " ".join(text.split()).replace("##[", "## [")


def keep_asking(check: Callable[[], str | None], seconds: float) -> str | None:
    """What is still wrong when the time is up, or None as soon as nothing is.

    While a deploy is under way anything can be wrong: nobody answers, the host answers for an
    API that isn't up yet, or the old version still does.
    """
    start, last = time.monotonic(), None
    while problem := check():
        waited = time.monotonic() - start
        if waited >= seconds:
            return f"{problem}, still after {waited:.0f} s" if seconds else problem
        if problem != last:
            print(one_line(f"... after {waited:.0f} s: {problem}"), flush=True)
            last = problem
        time.sleep(min(PAUSE, seconds - waited))
    return None


def status_problem(answer: Answer, expected: int) -> str | None:
    return None if answer.status == expected else f"expected {expected}, got {answer.seen}"


def short(version: str) -> str:
    return re.sub("^([0-9a-f]{7})[0-9a-f]*", r"\1", version)


def commit_problem(running: str, expected: str | None) -> str | None:
    """The first digits of a commit are enough, but the number of a run has to be the same: after a
    setting was changed, the same commit is deployed again."""
    if not expected or running == expected or ("-" not in expected and running.startswith(expected)):
        return None
    seen = short(running) if re.fullmatch(VERSION, running) else "an answer without a commit"
    return f"expected commit {short(expected)}, got {seen}"


def with_commit(commit: str | None) -> str:
    return f" with commit {short(commit)}" if commit else ""


def health_problem(api: str, commit: str | None) -> str | None:
    answer = ask(f"{api}/health")
    if problem := status_problem(answer, 200):
        return problem
    try:
        health = json.loads(answer.body)
    except ValueError:
        health = None
    if not isinstance(health, dict) or health.get("status") != "ok":
        return "expected the API's own answer, got something else with status 200"
    return commit_problem(str(health.get("commit")), commit)


def front_page_problem(site: str, commit: str | None) -> str | None:
    answer = ask(f"{site}/")
    running = answer.headers.get("X-Commit", "")
    return status_problem(answer, 200) or commit_problem(running, commit)


def words(text: str) -> set[str]:
    """The parts of a header that lists several things, in whatever order and spacing."""
    return {" ".join(part.lower().split()) for part in re.split("[,;]", text)}


def header_problem(answers: list[Answer], name: str, expected: str) -> str | None:
    """Every answer has to carry the header with all of the expected words. It may have more."""
    for answer in answers:
        got = ", ".join(answer.headers.get_all(name, []))
        if answer.status and not words(expected) <= words(got):
            return f"expected {expected!r} on {answer.request}, got {got or 'none'!r}"
    return None


def plain_http_problem(url: str) -> str | None:
    """A redirect to https, an error and no answer at all are fine. Content isn't."""
    answer = ask(url)
    if answer.status == 0 or answer.status >= 400:
        return None
    if answer.status >= 300 and answer.headers.get("Location", "").startswith("https://"):
        return None
    return f"expected a redirect to https or no answer, got {answer.seen}"


def made_up_token() -> str:
    """Looks like one from Supabase, so the API has to look for its key before it can refuse it.

    That is why it doesn't matter that no issuer is named: the API never gets as far as reading it.
    """

    def part(data: bytes) -> str:
        return base64.urlsafe_b64encode(data).rstrip(b"=").decode()

    now = int(time.time())
    header = {"alg": "ES256", "typ": "JWT", "kid": str(uuid.uuid4())}
    claims = {"sub": str(uuid.uuid4()), "aud": "authenticated", "iat": now, "exp": now + 3600}
    signed = [part(json.dumps(data).encode()) for data in (header, claims)]
    return ".".join([*signed, part(os.urandom(64))])


def ask_from_page(api: str, origin: str) -> tuple[Answer, Answer]:
    """What a browser sends for a page of this origin: may it send that? And then the request."""
    wanted = {
        "Access-Control-Request-Method": "POST",
        "Access-Control-Request-Headers": "authorization,content-type",
    }
    return (
        ask(f"{api}/uploads", "OPTIONS", {"Origin": origin, **wanted}),
        ask(f"{api}/videos", headers={"Origin": origin}),
    )


def site_let_in_problem(api: str, site: str) -> str | None:
    permission, answer = ask_from_page(api, site)
    if problem := status_problem(permission, 200):
        return problem
    allowed = permission.headers.get("Access-Control-Allow-Headers", "")
    if not {"authorization", "content-type"} <= words(allowed):
        return f"expected the headers authorization and content-type to be allowed, got {allowed!r}"
    for got in (permission, answer):
        let_in = got.headers.get("Access-Control-Allow-Origin")
        if let_in != site:
            return f"expected {site} to be allowed on {got.request}, got {let_in or 'none'}"
    return None


def others_let_in_problem(api: str, site: str) -> str | None:
    # The second one is allowed by an API that compares only the start of the address.
    for stranger in ("https://example.com", f"{site}.example.com", "null"):
        for answer in ask_from_page(api, stranger):
            if answer.headers.get("Access-Control-Allow-Origin") in (stranger, "*"):
                return f"expected {stranger} to be refused, but {answer.request} allows it"
    return None


def check_api(api: str, site: str | None, commit: str | None, wait: float) -> Iterator[Result]:
    problem = keep_asking(lambda: health_problem(api, commit), wait)
    yield f"API: /health answers{with_commit(commit)}", problem
    if problem:
        return  # the rest would only say the same again

    stranger = ask(f"{api}/videos")
    yield "API: /videos needs a sign-in", status_problem(stranger, 401)

    forger = ask(f"{api}/videos", headers={"Authorization": f"Bearer {made_up_token()}"})
    problem = status_problem(forger, 401)
    if forger.status == 503:
        problem += ": it can't load Supabase's signing keys, so look at SUPABASE_JWKS_URL"
    yield "API: /videos refuses a made-up sign-in", problem

    unsigned = ask(f"{api}/webhooks/modal", "POST")
    yield "API: /webhooks/modal needs a signature", status_problem(unsigned, 401)

    hidden = [ask(f"{api}{path}") for path in ("/docs", "/redoc", "/openapi.json")]
    for answer in hidden:
        yield f"API: {answer.request.split()[1]} is hidden", status_problem(answer, 404)

    answers = [ask(f"{api}/health"), stranger, forger, unsigned, *hidden]
    for name, expected in API_HEADERS.items():
        yield f"API: {name} on every answer", header_problem(answers, name, expected)

    if site:
        yield "API: the site's pages may use it (CORS)", site_let_in_problem(api, site)
        yield "API: other sites' pages may not (CORS)", others_let_in_problem(api, site)
    if not is_local(api):
        http = f"http://{urlsplit(api).hostname}/health"
        yield "API: nothing over plain http", plain_http_problem(http)


def check_site(site: str, commit: str | None, wait: float) -> Iterator[Result]:
    problem = keep_asking(lambda: front_page_problem(site, commit), wait)
    yield f"Site: / answers{with_commit(commit)}", problem
    if problem:
        return

    answers = [ask(f"{site}{path}") for path in ("/", "/login", "/no-such-page")]
    for name, expected in SITE_HEADERS.items():
        yield f"Site: {name} on every answer", header_problem(answers, name, expected)
    named = [a.request for a in answers if "X-Powered-By" in a.headers]
    problem = f"expected no X-Powered-By, got one on {named[0]}" if named else None
    yield "Site: doesn't say what it is built with", problem
    if not is_local(site):
        http = f"http://{urlsplit(site).hostname}/"
        yield "Site: nothing over plain http", plain_http_problem(http)


def check_sign_ups(supabase: str, key: str) -> Iterator[Result]:
    """Whoever has an account can use the site, so only its owner may hand them out."""
    # Both kinds of key go into this header, and the new kind only here: it is no JWT, so it can't
    # be a bearer token.
    answer = ask(f"{supabase}/auth/v1/settings", headers={"apikey": key})
    problem = status_problem(answer, 200)
    if answer.status == 401:
        problem += ": Supabase doesn't know this key, so it may be another project's, or an old one"
    if not problem:
        try:
            settings = json.loads(answer.body)
            closed, guests = settings["disable_signup"], settings["external"]["anonymous_users"]
        except (ValueError, KeyError, TypeError):
            problem = "expected Supabase's settings, got something else with status 200"
    name = "Supabase: strangers can't make themselves an account"
    if problem:
        yield name, problem
        return  # the other would only say the same again

    to_do = "to be off, got on. Switch it off under Authentication > Sign In / Providers"
    yield name, None if closed is True else f"expected 'Allow new users to sign up' {to_do}"
    name = "Supabase: nobody gets in without an account"
    yield name, None if guests is False else f"expected 'Allow anonymous sign-ins' {to_do}"


def is_local(origin: str) -> bool:
    return urlsplit(origin).hostname in ("localhost", "127.0.0.1")


def origin(text: str) -> str:
    """An address without a path, written the way browsers write it."""
    bare = text.lower().rstrip("/")
    if not re.fullmatch(r"https://[a-z0-9.-]+(:\d+)?|http://(localhost|127\.0\.0\.1)(:\d+)?", bare):
        raise argparse.ArgumentTypeError(f"expected an address like https://a.com, got {text!r}")
    return bare


def commit_id(text: str) -> str:
    # Every commit starts with "", which is what a forgotten variable gives.
    if not re.fullmatch(VERSION, text):
        raise argparse.ArgumentTypeError(f"expected 7 to 40 hexadecimal digits, got {text!r}")
    return text


def public_key(text: str) -> str:
    """The key that Supabase makes for browsers. What was given instead is never repeated."""
    try:
        role = json.loads(base64.urlsafe_b64decode(text.split(".")[1] + "=="))["role"]
    except (IndexError, ValueError, KeyError, TypeError):
        role = None  # not a legacy key, which is a JWT
    if text.startswith("sb_secret_") or role == "service_role":
        raise argparse.ArgumentTypeError(
            "this is a secret key. It opens the whole database, and command lines are remembered: "
            "replace it in Supabase, and give the publishable key here"
        )
    known = role == "anon" or text.startswith("sb_publishable_")
    # With anything else in it, such as a line's end, the error about the header would quote it.
    if not (known and re.fullmatch("[A-Za-z0-9_.-]+", text)):
        raise argparse.ArgumentTypeError(
            "expected the publishable key (sb_publishable_...) or the legacy anon key"
        )
    return text


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check the live site from outside.")
    parser.add_argument("--api", type=origin, metavar="URL", help="the API's address")
    parser.add_argument("--site", type=origin, metavar="URL", help="the website's address")
    parser.add_argument("--commit", type=commit_id, help="the commit that both have to show")
    parser.add_argument(
        "--wait", type=float, default=0, metavar="SECONDS",
        help="how long to keep asking until the first answer is right (for a deploy)",
    )
    parser.add_argument(
        "--supabase", type=origin, metavar="URL", help="the Supabase project's address"
    )
    parser.add_argument(
        "--supabase-key", type=public_key, metavar="KEY", help="its publishable key, never a secret"
    )
    args = parser.parse_args(argv)
    if not (args.api or args.site or args.supabase):
        parser.error("give --api, --site or --supabase")
    if args.commit and not (args.api or args.site):
        parser.error("--commit needs --api or --site")
    if bool(args.supabase) != bool(args.supabase_key):
        parser.error("--supabase and --supabase-key need each other")

    failed = total = 0
    checks = [check_api(args.api, args.site, args.commit, args.wait)] if args.api else []
    checks += [check_site(args.site, args.commit, args.wait)] if args.site else []
    checks += [check_sign_ups(args.supabase, args.supabase_key)] if args.supabase else []
    for name, problem in (result for check in checks for result in check):
        print(f"FAIL  {name}: {one_line(problem)}" if problem else f"ok    {name}", flush=True)
        failed += bool(problem)
        total += 1
    print(f"\n{failed} of {total} checks failed." if failed else f"\nAll {total} checks passed.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
