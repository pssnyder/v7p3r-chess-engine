"""Check Secret Manager and Lichess authentication without starting games."""

import json
import os
import re
import subprocess
import sys
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def check_auth():
    try:
        result = subprocess.run(
            [
                "gcloud", "secrets", "versions", "access", "latest",
                "--project=v7p3r-lichess-bot", "--secret=lichess-bot-token",
                "--quiet", "--verbosity=error",
            ],
            capture_output=True, text=True, timeout=30, check=False,
            env={
                **os.environ,
                "CLOUDSDK_CORE_LOG_HTTP": "false",
                "CLOUDSDK_CORE_DISABLE_FILE_LOGGING": "true",
            },
        )
    except (OSError, subprocess.TimeoutExpired):
        raise RuntimeError("Secret retrieval failed: check gcloud and VM access.") from None
    if result.returncode:
        raise RuntimeError("Secret retrieval failed: check the VM identity and secret IAM.")
    token = result.stdout.strip()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", token):
        raise RuntimeError("Secret is empty or has an invalid token format.")

    request = Request(
        "https://lichess.org/api/account",
        headers={"Authorization": f"Bearer {token}", "Accept": "application/json"},
    )
    try:
        with urlopen(request, timeout=15) as response:
            account = json.load(response)
            scopes = response.headers.get("X-OAuth-Scopes", "").split(",")
    except HTTPError as error:
        raise RuntimeError(f"Lichess authentication failed: HTTP {error.code}.") from None
    except (URLError, TimeoutError, ValueError):
        raise RuntimeError("Lichess authentication failed: network or response error.") from None
    if not isinstance(account, dict) or account.get("id") != "v7p3r_bot":
        raise RuntimeError("Token does not belong to the expected v7p3r_bot account.")
    if account.get("title") != "BOT":
        raise RuntimeError("The expected account does not have BOT status.")
    if "bot:play" not in {scope.strip() for scope in scopes}:
        raise RuntimeError("Token does not report bot:play permission.")
    return "PASS: v7p3r_bot authenticated with BOT status and bot:play permission. No games started."


if __name__ == "__main__":
    try:
        print(check_auth())
    except RuntimeError as error:
        print(str(error), file=sys.stderr)
        sys.exit(1)
