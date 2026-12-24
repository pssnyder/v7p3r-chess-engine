"""Test the non-playing authentication check with fake credentials."""

import importlib.util
import io
import subprocess
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError


source = Path(__file__).resolve().parent.parent / "scripts" / "check_lichess_auth.py"
spec = importlib.util.spec_from_file_location("secret_auth", source)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class Response(io.BytesIO):
    headers = {"X-OAuth-Scopes": "challenge:write, bot:play"}


class AuthTests(unittest.TestCase):
    def test_expected_bot(self):
        result = subprocess.CompletedProcess([], 0, "fake_token\n", "")
        response = Response(b'{"id":"v7p3r_bot","title":"BOT"}')
        with patch.object(module.subprocess, "run", return_value=result), \
                patch.object(module, "urlopen", return_value=response) as request:
            self.assertIn("PASS:", module.check_auth())
            self.assertEqual(request.call_args.args[0].full_url, "https://lichess.org/api/account")

    def test_retrieval_failure_does_not_expose_output(self):
        result = subprocess.CompletedProcess([], 1, "fake_token", "private detail")
        with patch.object(module.subprocess, "run", return_value=result), \
                patch.object(module, "urlopen") as request:
            with self.assertRaisesRegex(RuntimeError, "^Secret retrieval failed:"):
                module.check_auth()
            request.assert_not_called()

    def test_wrong_account_and_missing_scope(self):
        result = subprocess.CompletedProcess([], 0, "fake_token", "")
        for payload, scopes, error in [
            (b'{"id":"other","title":"BOT"}', "bot:play", "expected"),
            (b'{"id":"v7p3r_bot","title":"BOT"}', "", "permission"),
            (b'{"id":"v7p3r_bot"}', "bot:play", "BOT status"),
        ]:
            with self.subTest(error=error):
                response = Response(payload)
                response.headers = {"X-OAuth-Scopes": scopes}
                with patch.object(module.subprocess, "run", return_value=result), \
                        patch.object(module, "urlopen", return_value=response):
                    with self.assertRaisesRegex(RuntimeError, error):
                        module.check_auth()

    def test_http_failure_is_sanitized(self):
        result = subprocess.CompletedProcess([], 0, "fake_token", "")
        error = HTTPError("https://lichess.org/api/account", 401, "fake_token", {}, None)
        with patch.object(module.subprocess, "run", return_value=result), \
                patch.object(module, "urlopen", side_effect=error):
            with self.assertRaisesRegex(RuntimeError, "^Lichess authentication failed: HTTP 401.$"):
                module.check_auth()


if __name__ == "__main__":
    unittest.main()
