"""REST backend ordered endpoint failover: retry policy and request reuse.

These tests are fully isolated: ``requests`` is imported only for its real
exception classes and every HTTP call is replaced with a mock. Nothing here
touches the network, the user's config, or the credential store.
"""
import io
import json
import sys
import threading
import time
import types
import unittest
import wave
from pathlib import Path
from unittest import mock

import numpy as np
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "lib" / "src"))

from backends.rest_api_backend import RestApiBackend, collapse_repetition_loops, hedge_delay_for  # noqa: E402

PRIMARY = "https://primary.test/v1/audio/transcriptions"
FALLBACK = "https://fallback.test/v1/audio/transcriptions"


class Config:
    def __init__(self, **settings):
        self.settings = {
            "rest_endpoint_url": PRIMARY,
            "rest_fallback_endpoint_urls": [FALLBACK],
            "rest_timeout": 30,
            "rest_headers": {},
            "rest_body": {},
            "rest_api_provider": None,
            "rest_api_key": None,
            "language": None,
            "whisper_prompt": None,
            **settings,
        }

    def get_setting(self, key, default=None):
        return self.settings.get(key, default)

    def migrate_api_key_to_credential_manager(self):
        return False


class Manager:
    def __init__(self, config):
        self.config = config
        self.ready = False
        self.current_model = None
        self._last_use_time = 0


def response(status=200, payload=None, text="error"):
    result = mock.Mock(status_code=status, text=text, headers={})
    result.json.return_value = payload if payload is not None else {"text": "hello"}
    return result


def attempted_urls(post):
    return [call.args[0] for call in post.call_args_list]


class RestApiFailoverTests(unittest.TestCase):
    def backend(self, **settings):
        backend = RestApiBackend(Manager(Config(**settings)))
        backend._requests = requests
        backend._numpy_to_wav_bytes = mock.Mock(return_value=b"wav-bytes")
        return backend

    def transcribe(self, backend):
        # 10 ms of silence; the WAV conversion itself is mocked per test.
        return backend.transcribe(np.zeros(160, dtype=np.float32))

    # -- primary path --------------------------------------------------

    def test_primary_success_does_not_call_fallback(self):
        backend = self.backend()
        with mock.patch.object(requests.Session, "post", return_value=response()) as post:
            self.assertEqual(self.transcribe(backend), "hello")
        self.assertEqual(post.call_count, 1)
        self.assertEqual(attempted_urls(post), [PRIMARY])

    # -- transport fallback --------------------------------------------

    def test_connection_error_and_timeout_use_fallback(self):
        for failure in (requests.ConnectionError("down"), requests.ConnectTimeout("slow")):
            with self.subTest(failure=type(failure).__name__):
                backend = self.backend()
                with mock.patch.object(requests.Session, "post", side_effect=[failure, response()]) as post:
                    self.assertEqual(self.transcribe(backend), "hello")
                self.assertEqual(attempted_urls(post), [PRIMARY, FALLBACK])

    def test_batch_connect_timeout_can_use_configured_fallback(self):
        backend = self.backend()
        with mock.patch.object(requests.Session, "post",
                               side_effect=[requests.ConnectTimeout("slow"), response()]) as post:
            text = backend.transcribe(np.zeros(160, dtype=np.float32), recover_timeout=True)
        self.assertEqual(text, "hello")
        self.assertEqual(attempted_urls(post), [PRIMARY, FALLBACK])

    def test_other_request_exception_is_not_retried(self):
        # A malformed URL / TLS config error is a RequestException but is not a
        # transient transport failure and must not be masked by a fallback.
        for failure in (requests.exceptions.HTTPError("bad"), requests.exceptions.InvalidURL("bad")):
            with self.subTest(failure=type(failure).__name__):
                backend = self.backend()
                with mock.patch.object(requests.Session, "post", side_effect=failure) as post:
                    self.assertEqual(self.transcribe(backend), "")
                self.assertEqual(attempted_urls(post), [PRIMARY])

    # -- HTTP status fallback ------------------------------------------

    def test_retryable_http_status_uses_fallback(self):
        for status in (429, 500, 503):
            with self.subTest(status=status):
                backend = self.backend()
                with mock.patch.object(requests.Session, "post", side_effect=[response(status), response()]) as post:
                    self.assertEqual(self.transcribe(backend), "hello")
                self.assertEqual(attempted_urls(post), [PRIMARY, FALLBACK])

    def test_non_retryable_http_status_stops(self):
        for status in (400, 401, 403, 404):
            with self.subTest(status=status):
                backend = self.backend()
                with mock.patch.object(requests.Session, "post", return_value=response(status)) as post:
                    self.assertEqual(self.transcribe(backend), "")
                self.assertEqual(attempted_urls(post), [PRIMARY])

    # -- success payload handling --------------------------------------

    def test_invalid_json_does_not_fail_over(self):
        bad = response()
        bad.json.side_effect = ValueError("not json")
        backend = self.backend()
        with mock.patch.object(requests.Session, "post", return_value=bad) as post:
            self.assertEqual(self.transcribe(backend), "")
        self.assertEqual(attempted_urls(post), [PRIMARY])

    def test_unsupported_success_payload_does_not_fail_over(self):
        backend = self.backend()
        with mock.patch.object(requests.Session, "post", return_value=response(payload={"unexpected": 1})) as post:
            self.assertEqual(self.transcribe(backend), "")
        self.assertEqual(attempted_urls(post), [PRIMARY])

    def test_fallback_parses_common_success_payloads(self):
        # Every format the backend accepts must parse from a fallback response,
        # not just from the primary.
        for key in ("text", "transcription", "result"):
            with self.subTest(key=key):
                backend = self.backend()
                with mock.patch.object(
                        requests.Session, "post",
                        side_effect=[requests.ConnectTimeout("slow"), response(payload={key: "hi"})]) as post:
                    self.assertEqual(self.transcribe(backend), "hi")
                self.assertEqual(attempted_urls(post), [PRIMARY, FALLBACK])

    # -- fallback configuration ----------------------------------------

    def test_malformed_fallback_setting_is_ignored_with_warning(self):
        backend = self.backend(rest_fallback_endpoint_urls="not-a-list")
        with mock.patch("backends.rest_api_backend.log") as logger:
            backend.initialize()
        with mock.patch.object(requests.Session, "post", side_effect=requests.ConnectionError("down")) as post:
            self.assertEqual(self.transcribe(backend), "")
        self.assertEqual(attempted_urls(post), [PRIMARY])
        messages = [str(call.args[0]) for call in logger.call_args_list if call.args]
        self.assertTrue(any("rest_fallback_endpoint_urls" in m and "ignoring" in m for m in messages),
                        messages)

    def test_padded_primary_is_normalized_and_matching_fallback_deduplicated(self):
        padded_primary = "  " + PRIMARY + "  "
        backend = self.backend(
            rest_endpoint_url=padded_primary,
            rest_fallback_endpoint_urls=[PRIMARY, FALLBACK],
        )
        with mock.patch.object(requests.Session, "post",
                               side_effect=[requests.ConnectTimeout("slow"), response()]) as post:
            self.assertEqual(self.transcribe(backend), "hello")
        # The padded primary is attempted stripped, and the clean fallback that
        # matches it is dropped instead of being tried twice.
        self.assertEqual(attempted_urls(post), [PRIMARY, FALLBACK])

    def test_fallback_list_skips_invalid_and_normalizes_valid_urls(self):
        other = "https://other.test/v1/audio/transcriptions"
        padded = "  https://padded.test/v1/audio/transcriptions  "
        backend = self.backend(
            rest_api_key="super-secret-key",
            rest_fallback_endpoint_urls=[
                "  " + PRIMARY + "  ",   # duplicate of primary after strip -> skipped
                "",                      # empty -> skipped
                "   ",                   # whitespace only -> skipped
                None,                    # non-string -> skipped
                123,                     # non-string -> skipped
                "ftp://files.test/x",    # non-HTTP scheme -> skipped
                "primary.test/x",        # missing scheme -> skipped
                FALLBACK,                # kept
                FALLBACK,                # duplicate -> skipped
                padded,                  # stripped and kept
                other,                   # kept
            ],
        )
        with mock.patch("backends.rest_api_backend.log") as logger:
            backend.initialize()
            with mock.patch.object(requests.Session, "post",
                                   side_effect=[requests.ConnectionError("down"), response(429),
                                                response(429), response()]) as post:
                self.assertEqual(self.transcribe(backend), "hello")
        self.assertEqual(attempted_urls(post), [PRIMARY, FALLBACK, padded.strip(), other])
        warnings = [str(c.args[0]) for c in logger.call_args_list
                    if c.args and "Ignoring" in str(c.args[0])]
        joined = "\n".join(str(c.args[0]) for c in logger.call_args_list if c.args)
        # Indexes 1-6 invalid, 0 and 8 duplicates; each warned exactly once.
        self.assertEqual(sum("invalid" in w for w in warnings), 6, warnings)
        self.assertEqual(sum("duplicate" in w for w in warnings), 2, warnings)
        self.assertNotIn("super-secret-key", joined)

    def test_duplicate_fallback_entry_is_ignored_with_indexed_warning(self):
        backend = self.backend(rest_fallback_endpoint_urls=[FALLBACK, FALLBACK])
        with mock.patch("backends.rest_api_backend.log") as logger:
            backend.initialize()
            with mock.patch.object(requests.Session, "post",
                                   side_effect=[requests.ConnectionError("down"), response()]) as post:
                self.assertEqual(self.transcribe(backend), "hello")
        self.assertEqual(attempted_urls(post), [PRIMARY, FALLBACK])
        messages = [str(c.args[0]) for c in logger.call_args_list if c.args]
        duplicate = [m for m in messages if "duplicate" in m]
        self.assertTrue(duplicate, messages)
        self.assertTrue(any("index 1" in m for m in duplicate), duplicate)
        # Credential-safe: the ignored URL value is never echoed.
        self.assertFalse(any(FALLBACK in m for m in duplicate), duplicate)

    def test_read_timeout_does_not_fail_over(self):
        # The server already has the audio; a retry would transcribe it twice.
        backend = self.backend()
        with mock.patch.object(requests.Session, "post", side_effect=requests.ReadTimeout("slow")) as post:
            self.assertEqual(self.transcribe(backend), "")
        self.assertEqual(attempted_urls(post), [PRIMARY])

    def test_hostless_fallback_is_skipped_and_chain_continues(self):
        backend = self.backend(rest_fallback_endpoint_urls=["https://", "http://:0/x", FALLBACK])
        with mock.patch.object(requests.Session, "post",
                               side_effect=[requests.ConnectionError("down"), response()]) as post:
            self.assertEqual(self.transcribe(backend), "hello")
        self.assertEqual(attempted_urls(post), [PRIMARY, FALLBACK])

    def test_case_and_trailing_slash_variants_are_one_endpoint(self):
        backend = self.backend(rest_fallback_endpoint_urls=[
            "https://PRIMARY.test/v1/audio/transcriptions/", FALLBACK])
        with mock.patch.object(requests.Session, "post",
                               side_effect=[requests.ConnectionError("down"), response()]) as post:
            self.assertEqual(self.transcribe(backend), "hello")
        self.assertEqual(attempted_urls(post), [PRIMARY, FALLBACK])

    def test_keyed_https_primary_skips_plain_http_fallback(self):
        plain = "http://mirror.test/v1/audio/transcriptions"
        for settings in ({"rest_api_key": "k"},
                         {"rest_headers": {"authorization": "Bearer k"}}):
            with self.subTest(settings=settings):
                backend = self.backend(rest_fallback_endpoint_urls=[plain, FALLBACK], **settings)
                with mock.patch("backends.rest_api_backend.log") as logger:
                    backend.initialize()
                with mock.patch.object(requests.Session, "post",
                                       side_effect=[requests.ConnectionError("down"), response()]) as post:
                    self.assertEqual(self.transcribe(backend), "hello")
                self.assertEqual(attempted_urls(post), [PRIMARY, FALLBACK])
                messages = [str(c.args[0]) for c in logger.call_args_list if c.args]
                self.assertTrue(any("plain-http" in m and "index 0" in m for m in messages), messages)

    def test_plain_http_fallback_allowed_without_key_or_from_http_primary(self):
        plain = "http://mirror.test/v1/audio/transcriptions"
        for settings in ({}, {"rest_api_key": "k", "rest_endpoint_url": "http://primary.test/v1"}):
            with self.subTest(settings=settings):
                backend = self.backend(rest_fallback_endpoint_urls=[plain], **settings)
                with mock.patch.object(requests.Session, "post",
                                       side_effect=[requests.ConnectionError("down"), response()]) as post:
                    self.assertEqual(self.transcribe(backend), "hello")
                self.assertEqual(attempted_urls(post)[1], plain)

    def test_fallback_warnings_only_at_initialize(self):
        backend = self.backend(rest_fallback_endpoint_urls=["nope", FALLBACK])
        with mock.patch("backends.rest_api_backend.log") as logger:
            backend.initialize()
        init_messages = [str(c.args[0]) for c in logger.call_args_list if c.args]
        self.assertTrue(any("Ignoring invalid" in m for m in init_messages), init_messages)
        self.assertTrue(any("Fallbacks: " + FALLBACK in m for m in init_messages), init_messages)
        with mock.patch("backends.rest_api_backend.log") as logger:
            with mock.patch.object(requests.Session, "post", return_value=response()):
                self.transcribe(backend)
        self.assertFalse(any("Ignoring" in str(c.args[0]) for c in logger.call_args_list if c.args))

    def test_connection_failure_logs_reason_with_urllib3_target_redacted(self):
        error = requests.ConnectionError(
            "HTTPSConnectionPool(host='primary.test', port=443): Max retries exceeded "
            "with url: /v1/audio/transcriptions?key=leak-query (Caused by NameResolutionError)")
        backend = self.backend(rest_fallback_endpoint_urls=[])
        with mock.patch.object(requests.Session, "post", side_effect=error):
            with mock.patch("backends.rest_api_backend.log") as logger:
                self.assertEqual(self.transcribe(backend), "")
        joined = "\n".join(str(c.args[0]) for c in logger.call_args_list if c.args)
        self.assertIn("NameResolutionError", joined)
        self.assertNotIn("leak-query", joined)

    def test_unconfigured_endpoint_logs_its_message(self):
        backend = self.backend(rest_endpoint_url=None)
        with mock.patch("backends.rest_api_backend.log") as logger:
            self.assertEqual(self.transcribe(backend), "")
        joined = "\n".join(str(c.args[0]) for c in logger.call_args_list if c.args)
        self.assertIn("REST endpoint URL not configured", joined)

    def test_retryable_http_status_closes_response_before_failover(self):
        rejected = response(503)
        backend = self.backend()
        with mock.patch.object(requests.Session, "post", side_effect=[rejected, response()]) as post:
            self.assertEqual(self.transcribe(backend), "hello")
        rejected.close.assert_called_once()
        self.assertEqual(attempted_urls(post), [PRIMARY, FALLBACK])

    # -- exhaustion ----------------------------------------------------

    def test_exhausted_endpoints_return_empty_transcript(self):
        backend = self.backend()
        with mock.patch.object(requests.Session, "post", side_effect=[requests.ConnectTimeout("slow"), response(503)]) as post:
            self.assertEqual(self.transcribe(backend), "")
        self.assertEqual(attempted_urls(post), [PRIMARY, FALLBACK])

    def test_exhausted_transport_errors_return_empty_transcript(self):
        backend = self.backend()
        with mock.patch.object(requests.Session, "post",
                               side_effect=[requests.ConnectionError("a"), requests.ConnectionError("b")]) as post:
            self.assertEqual(self.transcribe(backend), "")
        self.assertEqual(attempted_urls(post), [PRIMARY, FALLBACK])

    # -- preparation and content reuse ---------------------------------

    def test_request_is_prepared_once_and_reused_across_attempts(self):
        backend = self.backend()
        with mock.patch.object(requests.Session, "post", side_effect=[requests.ConnectTimeout("slow"), response()]) as post:
            self.transcribe(backend)
        backend._numpy_to_wav_bytes.assert_called_once()
        first, second = post.call_args_list
        self.assertIs(first.kwargs["files"], second.kwargs["files"])
        self.assertIs(first.kwargs["data"], second.kwargs["data"])
        self.assertIs(first.kwargs["headers"], second.kwargs["headers"])

    def test_auth_and_body_are_reused_across_attempts(self):
        backend = self.backend(
            rest_api_key="super-secret-key",
            rest_headers={"X-Custom": "yes"},
            rest_body={"model": "whisper-1"},
            language="en",
            whisper_prompt="preserve this prompt",
        )
        with mock.patch.object(requests.Session, "post", side_effect=[requests.ConnectTimeout("slow"), response()]) as post:
            self.assertEqual(self.transcribe(backend), "hello")
        first, second = post.call_args_list
        for call in (first, second):
            self.assertEqual(call.kwargs["headers"]["Authorization"], "Bearer super-secret-key")
            self.assertEqual(call.kwargs["headers"]["X-Custom"], "yes")
            self.assertEqual(call.kwargs["data"]["model"], "whisper-1")
            self.assertEqual(call.kwargs["data"]["language"], "en")
            self.assertEqual(call.kwargs["data"]["prompt"], "preserve this prompt")

    # -- logging -------------------------------------------------------

    def test_failover_logs_reason_and_never_credentials(self):
        # The reason must be explicit for both a transport exception type and an
        # HTTP status, and no attempt may leak the credential.
        scenarios = {
            "exception": ([requests.ConnectTimeout("slow"), response()], "Could not reach"),
            "http-status": ([response(503), response()], "503"),
        }
        for name, (side_effect, reason) in scenarios.items():
            with self.subTest(scenario=name):
                backend = self.backend(rest_api_key="super-secret-key")
                with mock.patch.object(requests.Session, "post", side_effect=side_effect):
                    with mock.patch("backends.rest_api_backend.log") as logger:
                        self.transcribe(backend)
                joined = "\n".join(str(call.args[0]) for call in logger.call_args_list if call.args)
                self.assertIn(PRIMARY, joined)
                self.assertIn(FALLBACK, joined)
                self.assertIn(reason, joined)
                self.assertIn("trying fallback endpoint", joined)
                self.assertNotIn("super-secret-key", joined)


    # -- endpoint redaction --------------------------------------------

    def test_redact_endpoint_strips_userinfo_query_and_fragment(self):
        from backend_utils import redact_url as _redact_endpoint
        raw = ("https://alice:s3cr3t-pw@api.example.com:8443"
               "/v1/audio/transcriptions?api_key=query-secret#frag")
        redacted = _redact_endpoint(raw)
        self.assertIn("api.example.com:8443", redacted)
        self.assertIn("/v1/audio/transcriptions", redacted)
        for secret in ("alice", "s3cr3t-pw", "query-secret", "api_key", "frag"):
            self.assertNotIn(secret, redacted)

    def test_redact_endpoint_placeholders_urls_without_authority(self):
        # Anything without a valid non-empty host has no safe authority to
        # name: the "path" may actually be userinfo/query, so refuse to echo.
        from backend_utils import redact_url as _redact_endpoint
        cases = (
            "https:/alice:pw@host/path",
            "https:///alice:pw@host/path",
            "/alice:pw@host/path",
            "user:pw@host/path?token=query-secret",
            "https://alice:pw@/path?token=query-secret",
            "no-scheme-host/path?token=query-secret",
            "env:MY_TOKEN",
            "not a url",
        )
        for raw in cases:
            with self.subTest(raw=raw):
                self.assertEqual(_redact_endpoint(raw), "<redacted-endpoint>", raw)

    def test_redact_endpoint_keeps_well_formed_authority_without_secrets(self):
        from backend_utils import redact_url as _redact_endpoint
        cases = {
            "userinfo-with-at": (
                "https://alice:p@ss@host.test:9443/v1/audio/transcriptions?token=q#frag-secret",
                ("host.test:9443", "/v1/audio/transcriptions"),
                ("alice", "p@ss", "token=", "frag-secret"),
            ),
            "fragment-only": (
                "https://host.test/path#frag-secret",
                ("host.test", "/path"),
                ("frag-secret",),
            ),
            "plain-userinfo": (
                "https://user:pass@host.test/path?x=secret",
                ("host.test", "/path"),
                ("user", "pass", "secret"),
            ),
        }
        for name, (raw, present, absent) in cases.items():
            with self.subTest(name=name):
                redacted = _redact_endpoint(raw)
                for token in present:
                    self.assertIn(token, redacted)
                for token in absent:
                    self.assertNotIn(token, redacted)

    def test_endpoint_logs_redact_userinfo_and_query_secrets(self):
        primary = ("https://alice:s3cr3t-pw@primary.test"
                   "/v1/audio/transcriptions?api_key=query-secret#frag")
        fallback = ("https://bob:hunter2@fallback.test"
                    "/v1/audio/transcriptions?token=fb-secret")
        scenarios = {
            "transport": [requests.ConnectTimeout("slow"), response()],
            "http-status": [response(503), response()],
        }
        for name, side_effect in scenarios.items():
            with self.subTest(scenario=name):
                backend = self.backend(rest_endpoint_url=primary,
                                       rest_fallback_endpoint_urls=[fallback])
                with mock.patch.object(requests.Session, "post", side_effect=side_effect) as post:
                    with mock.patch("backends.rest_api_backend.log") as logger:
                        self.assertEqual(self.transcribe(backend), "hello")
                # The request still uses the exact configured URLs.
                self.assertEqual(attempted_urls(post), [primary, fallback])
                joined = "\n".join(str(c.args[0]) for c in logger.call_args_list if c.args)
                self.assertIn("primary.test", joined)
                self.assertIn("fallback.test", joined)
                self.assertIn("/v1/audio/transcriptions", joined)
                for secret in ("alice", "s3cr3t-pw", "query-secret", "frag",
                               "bob", "hunter2", "fb-secret", "token="):
                    self.assertNotIn(secret, joined, secret)


    # -- initialization and exhausted-handler redaction -----------------

    def test_initialize_logs_redact_userinfo_and_query(self):
        primary = ("https://alice:s3cr3t-pw@primary.test"
                   "/v1/audio/transcriptions?api_key=query-secret#frag")
        backend = self.backend(rest_endpoint_url=primary)
        with mock.patch("backends.rest_api_backend.log") as logger:
            self.assertTrue(backend.initialize())
        joined = "\n".join(str(c.args[0]) for c in logger.call_args_list if c.args)
        self.assertIn("primary.test", joined)
        self.assertIn("/v1/audio/transcriptions", joined)
        for secret in ("alice", "s3cr3t-pw", "query-secret", "api_key", "frag"):
            self.assertNotIn(secret, joined, secret)

    def test_initialize_warning_placeholders_authority_less_endpoint(self):
        # The warning fires exactly for non-HTTP endpoints. Without a real
        # authority the path itself may be userinfo/query, so nothing but the
        # placeholder is safe to echo.
        primary = ("user:s3cr3t-pw@primary.test"
                   "/v1/audio/transcriptions?api_key=query-secret")
        backend = self.backend(rest_endpoint_url=primary)
        with mock.patch("backends.rest_api_backend.log") as logger:
            backend.initialize()
        joined = "\n".join(str(c.args[0]) for c in logger.call_args_list if c.args)
        self.assertIn("<redacted-endpoint>", joined)
        self.assertNotIn("primary.test", joined)
        for secret in ("s3cr3t-pw", "query-secret", "api_key"):
            self.assertNotIn(secret, joined, secret)

    def _exhausted_log(self, error):
        primary = "https://primary.test/v1/audio/transcriptions"
        backend = self.backend(rest_endpoint_url=primary,
                               rest_fallback_endpoint_urls=[])
        with mock.patch.object(requests.Session, "post", side_effect=error):
            with mock.patch("backends.rest_api_backend.log") as logger:
                self.assertEqual(self.transcribe(backend), "")
        return "\n".join(str(c.args[0]) for c in logger.call_args_list if c.args)

    def test_exhausted_connection_error_logs_redacted_reason(self):
        secret_url = ("https://leakuser:leak-pw@secret.test"
                      "/leak/path?token=leak-query#leak-frag")
        joined = self._exhausted_log(
            requests.ConnectionError(f"Max retries exceeded with url: {secret_url}"))
        self.assertIn("ConnectionError", joined)
        self.assertIn("primary.test", joined)
        self.assertIn("/v1/audio/transcriptions", joined)
        for secret in ("leakuser", "leak-pw", "leak-query", "leak-frag", "token="):
            self.assertNotIn(secret, joined, secret)

    def test_exhausted_request_exception_logs_redacted_reason(self):
        secret_url = ("https://leakuser:leak-pw@secret.test"
                      "/leak/path?token=leak-query#leak-frag")
        joined = self._exhausted_log(
            requests.exceptions.InvalidURL(f"bad endpoint {secret_url}"))
        self.assertIn("InvalidURL", joined)
        self.assertIn("primary.test", joined)
        self.assertIn("/v1/audio/transcriptions", joined)
        for secret in ("leakuser", "leak-pw", "leak-query", "leak-frag", "token="):
            self.assertNotIn(secret, joined, secret)

    def test_exhausted_unexpected_exception_logs_redacted_reason(self):
        secret_url = ("https://leakuser:leak-pw@secret.test"
                      "/leak/path?token=leak-query#leak-frag")
        joined = self._exhausted_log(ValueError(f"boom {secret_url}"))
        self.assertIn("ValueError", joined)
        self.assertIn("primary.test", joined)
        for secret in ("leakuser", "leak-pw", "leak-query", "leak-frag", "token="):
            self.assertNotIn(secret, joined, secret)



class RestApiRequestShapeTests(unittest.TestCase):
    def backend(self, **settings):
        backend = RestApiBackend(Manager(Config(rest_fallback_endpoint_urls=[], **settings)))
        backend._requests = requests
        backend._numpy_to_wav_bytes = mock.Mock(return_value=b"wav-bytes")
        return backend

    def sent(self, backend, credential=None, **transcribe_kwargs):
        """Transcribe once and return the kwargs of the single POST."""
        with mock.patch("backends.rest_api_backend.get_credential", return_value=credential):
            with mock.patch.object(requests.Session, "post", return_value=response()) as post:
                self.assertEqual(backend.transcribe(np.zeros(160, dtype=np.float32), **transcribe_kwargs), "hello")
        return post.call_args.kwargs

    # -- body arrays ---------------------------------------------------

    def test_array_body_values_are_sent_as_repeated_form_fields(self):
        kwargs = self.sent(self.backend(rest_body={"keyterms": ["Claude Code", "Hyprland"]}))
        body = requests.Request("POST", PRIMARY, files=kwargs["files"], data=kwargs["data"]).prepare().body
        self.assertEqual(body.count(b'name="keyterms"'), 2)

    def test_mapping_and_nested_body_values_are_skipped(self):
        backend = self.backend(rest_body={"ok": "yes", "mapping": {"a": 1}, "nested": [["x"]], "unordered": {"x"}})
        with mock.patch("backends.rest_api_backend.log") as logger:
            kwargs = self.sent(backend)
        self.assertEqual(kwargs["data"], {"ok": "yes"})
        joined = "\n".join(str(call.args[0]) for call in logger.call_args_list if call.args)
        for key in ("mapping", "nested", "unordered"):
            self.assertIn(f"key: {key}", joined)

    # -- provider key header -------------------------------------------

    def test_provider_key_header_replaces_bearer(self):
        kwargs = self.sent(self.backend(rest_api_provider="elevenlabs"), credential="el-key")
        self.assertEqual(kwargs["headers"]["xi-api-key"], "el-key")
        self.assertNotIn("Authorization", kwargs["headers"])
        # requests keeps custom headers on a cross-host redirect.
        self.assertFalse(kwargs["allow_redirects"])

    def test_explicit_authorization_suppresses_provider_key_header(self):
        # Two auth headers make ElevenLabs answer 401, so the configured one wins.
        backend = self.backend(rest_api_provider="elevenlabs", rest_headers={"authorization": "Bearer proxy-token"})
        kwargs = self.sent(backend, credential="el-key")
        self.assertEqual(kwargs["headers"]["authorization"], "Bearer proxy-token")
        self.assertNotIn("xi-api-key", kwargs["headers"])

    def test_explicit_provider_key_header_counts_for_plain_http_fallback_guard(self):
        backend = RestApiBackend(Manager(Config(
            rest_api_provider="elevenlabs",
            rest_headers={"XI-API-KEY": "from-config"},
            rest_fallback_endpoint_urls=["http://plain.test/v1/speech-to-text"],
        )))
        with mock.patch("backends.rest_api_backend.get_credential", return_value=None):
            self.assertEqual(backend._resolve_endpoints(PRIMARY), [PRIMARY])

    def test_providers_without_key_header_keep_bearer(self):
        for provider in ("openai", "custom"):
            with self.subTest(provider=provider):
                kwargs = self.sent(self.backend(rest_api_provider=provider), credential="the-key")
                self.assertEqual(kwargs["headers"]["Authorization"], "Bearer the-key")
                self.assertTrue(kwargs["allow_redirects"])

    # -- provider language field ---------------------------------------

    def test_provider_language_field_carries_the_language(self):
        kwargs = self.sent(self.backend(rest_api_provider="elevenlabs", language="de"), credential="el-key")
        self.assertEqual(kwargs["data"]["language_code"], "de")
        self.assertNotIn("language", kwargs["data"])

    def test_secondary_shortcut_language_reaches_the_provider_field(self):
        backend = self.backend(rest_api_provider="elevenlabs", language="en")
        kwargs = self.sent(backend, credential="el-key", language_override="it")
        self.assertEqual(kwargs["data"]["language_code"], "it")

    def test_language_pinned_in_rest_body_wins(self):
        backend = self.backend(rest_api_provider="elevenlabs", language="de",
                               rest_body={"language_code": "fr"})
        kwargs = self.sent(backend, credential="el-key")
        self.assertEqual(kwargs["data"]["language_code"], "fr")


    # -- AssemblyAI Dictation ------------------------------------------

    def dictation_config(self, kwargs):
        return json.loads(kwargs["files"]["config"][1])

    def test_dictation_sends_audio_part_and_bare_key(self):
        kwargs = self.sent(self.backend(rest_api_provider="assemblyai"), credential="aai-key")
        self.assertEqual(kwargs["files"]["audio"][0], "audio.wav")
        self.assertNotIn("file", kwargs["files"])
        self.assertEqual(kwargs["headers"]["Authorization"], "aai-key")
        self.assertFalse(kwargs["allow_redirects"])
        self.assertEqual(kwargs["data"], {})

    def test_dictation_puts_language_and_body_in_one_json_config_part(self):
        backend = self.backend(rest_api_provider="assemblyai", language="de",
                               rest_body={"keyterms_prompt": ["hyprwhspr", "Hyprland"], "rewrite_mode": "smart"})
        kwargs = self.sent(backend, credential="aai-key")
        self.assertEqual(self.dictation_config(kwargs), {
            "keyterms_prompt": ["hyprwhspr", "Hyprland"], "rewrite_mode": "smart", "language_codes": ["de"]})
        self.assertEqual(kwargs["files"]["config"][2], "application/json")
        self.assertEqual(kwargs["data"], {})

    def test_dictation_language_codes_pinned_in_rest_body_win(self):
        backend = self.backend(rest_api_provider="assemblyai", language="de",
                               rest_body={"language_codes": ["en", "fr"]})
        kwargs = self.sent(backend, credential="aai-key", language_override="it")
        self.assertEqual(self.dictation_config(kwargs)["language_codes"], ["en", "fr"])

    def test_dictation_without_options_sends_no_config_part_or_prompt(self):
        backend = self.backend(rest_api_provider="assemblyai", whisper_prompt="Use proper punctuation.")
        kwargs = self.sent(backend, credential="aai-key")
        self.assertNotIn("config", kwargs["files"])
        self.assertEqual(kwargs["data"], {})

    def dictation_result(self, payload):
        backend = self.backend(rest_api_provider="assemblyai")
        with mock.patch("backends.rest_api_backend.get_credential", return_value="aai-key"):
            with mock.patch.object(requests.Session, "post", return_value=response(payload=payload)):
                return backend.transcribe(np.zeros(160, dtype=np.float32))

    def test_dictation_returns_the_cleaned_up_text(self):
        self.assertEqual(self.dictation_result({"text": "um so the the meeting", "llm_response": "So the meeting."}),
                         "So the meeting.")

    def test_dictation_falls_back_to_the_transcript_when_the_rewrite_is_empty(self):
        for llm_response in ("", "   ", None):
            with self.subTest(llm_response=llm_response):
                self.assertEqual(self.dictation_result({"text": "so the meeting", "llm_response": llm_response}),
                                 "so the meeting")

    def test_other_providers_ignore_llm_response(self):
        with mock.patch("backends.rest_api_backend.get_credential", return_value="the-key"):
            with mock.patch.object(requests.Session, "post",
                                   return_value=response(payload={"text": "raw", "llm_response": "clean"})):
                self.assertEqual(self.backend(rest_api_provider="openai").transcribe(np.zeros(160, dtype=np.float32)),
                                 "raw")


class EndpointHelperTests(unittest.TestCase):
    def test_is_valid_http_url(self):
        from backend_utils import is_valid_http_url
        for url in ("https://h.test/x", "http://127.0.0.1:9000/asr", "https://[::1]:8443/"):
            self.assertTrue(is_valid_http_url(url), url)
        for url in (None, "", "https://", "http://:0/x", "http://h.test:0/x", "ftp://h.test/x",
                    "h.test/x", "https://h .test/x", "https://h.test/x\n", "https://[::1/x"):
            self.assertFalse(is_valid_http_url(url), url)

    def test_endpoint_key_ignores_case_and_trailing_slash(self):
        from backend_utils import endpoint_key
        self.assertEqual(endpoint_key("https://Host.test/x/"), endpoint_key("HTTPS://host.test/x"))
        self.assertNotEqual(endpoint_key("https://h.test/x"), endpoint_key("http://h.test/x"))
        self.assertNotEqual(endpoint_key("https://h.test/x"), endpoint_key("https://h.test:8443/x"))

    def test_backend_info_redacts_and_counts_fallbacks(self):
        from whisper_manager import WhisperManager
        fake = mock.Mock(config=Config(
            rest_endpoint_url="https://u:pw@primary.test/v1?key=secret",
            rest_fallback_endpoint_urls=[FALLBACK, FALLBACK + "2"]))
        fake._current_backend_name.return_value = "rest-api"
        self.assertEqual(WhisperManager.get_backend_info(fake),
                         "REST API (https://primary.test/v1, +2 fallbacks)")


LOOPED = ("Check these two tweets. I want a conclusion which " + "Delegate " * 120
          + "Check on X all this information.")


class RepetitionLoopTests(unittest.TestCase):
    """A transcript stuck repeating one phrase is retried once, then collapsed."""

    def backend(self, **settings):
        backend = RestApiBackend(Manager(Config(rest_fallback_endpoint_urls=[], **settings)))
        backend._requests = requests
        backend._numpy_to_wav_bytes = mock.Mock(return_value=b"wav-bytes")
        return backend

    def run_take(self, backend, *replies, **kwargs):
        with mock.patch.object(requests.Session, "post",
                               side_effect=[response(payload={"text": text}) for text in replies]) as post:
            text = backend.transcribe(np.zeros(160, dtype=np.float32), **kwargs)
        return text, [call.kwargs["data"] for call in post.call_args_list]

    def test_collapse_keeps_normal_speech_untouched(self):
        for text in ("no no no no no, really", "very  very very good\nthanks", "a b a b a b a b a b", ""):
            self.assertEqual(collapse_repetition_loops(text), (text, 0))

    def test_collapse_keeps_one_copy_of_each_looping_phrase(self):
        expected = "Check these two tweets. I want a conclusion which Delegate Check on X all this information."
        self.assertEqual(collapse_repetition_loops(LOOPED), (expected, 1))
        self.assertEqual(collapse_repetition_loops("go " + "to the shop, " * 7 + "now"),
                         ("go to the shop, now", 1))
        self.assertEqual(collapse_repetition_loops("Delegate, delegate. DELEGATE " * 3), ("Delegate,", 1))

    def test_clean_transcript_makes_one_request(self):
        text, sent = self.run_take(self.backend(), "hello there")
        self.assertEqual(text, "hello there")
        self.assertEqual(len(sent), 1)
        self.assertNotIn("temperature", sent[0])

    def test_looping_transcript_is_retried_with_temperature(self):
        text, sent = self.run_take(self.backend(rest_body={"model_id": "scribe_v3"}), LOOPED, "the real words")
        self.assertEqual(text, "the real words")
        self.assertEqual([data.get("temperature") for data in sent], [None, 0.4])
        self.assertEqual(sent[1]["model_id"], "scribe_v3")

    def test_retry_that_loops_again_delivers_the_collapsed_text(self):
        text, sent = self.run_take(self.backend(), LOOPED, LOOPED)
        self.assertEqual(len(sent), 2)
        self.assertNotIn("Delegate Delegate", text)
        self.assertTrue(text.endswith("Check on X all this information."))

    def test_failed_retry_delivers_the_collapsed_text(self):
        backend = self.backend()
        with mock.patch.object(requests.Session, "post", side_effect=[
                response(payload={"text": LOOPED}), requests.exceptions.ConnectionError("reset")]):
            text = backend.transcribe(np.zeros(160, dtype=np.float32))
        self.assertEqual(text, collapse_repetition_loops(LOOPED)[0])

    def test_manual_retry_never_sends_a_second_request(self):
        backend = self.backend()
        with (mock.patch.object(RestApiBackend, "_new_session") as new_session,
              mock.patch("backends.rest_api_backend._post_with_diagnostics",
                         return_value=response(payload={"text": LOOPED})) as post):
            text = backend.transcribe(np.zeros(160, dtype=np.float32), manual_retry=True)
        session = new_session.return_value.__enter__.return_value
        self.assertEqual(post.call_count, 1)
        self.assertIs(post.call_args.args[0], session)
        self.assertEqual(text, collapse_repetition_loops(LOOPED)[0])


class RestApiUploadRateTests(unittest.TestCase):
    """The REST upload is a real 16 kHz mono PCM16 WAV, whatever the mic rate."""

    def setUp(self):
        # The suite runs without soxr (see test_audio_resampler); interpolate instead.
        def fake_resample(samples, source_rate, target_rate, quality="HQ"):
            count = round(len(samples) * target_rate / source_rate)
            old_x = np.linspace(0.0, 1.0, len(samples), endpoint=False)
            return np.interp(np.linspace(0.0, 1.0, count, endpoint=False), old_x, samples)

        soxr = mock.patch.dict(sys.modules, {"soxr": types.SimpleNamespace(resample=fake_resample)})
        soxr.start()
        self.addCleanup(soxr.stop)

    def sent_wav(self, audio, sample_rate, provider=None):
        backend = RestApiBackend(Manager(Config(rest_fallback_endpoint_urls=[], rest_api_provider=provider)))
        backend._requests = requests
        with mock.patch("backends.rest_api_backend.get_credential", return_value="key"):
            with mock.patch.object(requests.Session, "post", return_value=response()) as post:
                self.assertEqual(backend.transcribe(audio, sample_rate=sample_rate), "hello")
        files = post.call_args.kwargs["files"]
        name, wav_bytes, mime = files.get("file") or files["audio"]
        self.assertEqual((name, mime), ("audio.wav", "audio/wav"))
        with wave.open(io.BytesIO(wav_bytes)) as wav:
            return wav.getframerate(), wav.getnchannels(), wav.getsampwidth(), wav.getnframes(), len(wav_bytes)

    def tone(self, seconds, rate):
        t = np.arange(int(seconds * rate), dtype=np.float32) / rate
        return (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)

    def test_high_capture_rates_post_a_16k_mono_pcm16_wav(self):
        for rate in (44100, 48000):
            with self.subTest(rate=rate):
                framerate, channels, width, frames, size = self.sent_wav(self.tone(2.0, rate), rate)
                self.assertEqual((framerate, channels, width, frames), (16000, 1, 2, 32000))
                # ~32 kB per second of audio plus the 44-byte header.
                self.assertEqual(size, 32000 * 2 + 44)

    def test_every_provider_request_format_gets_the_16k_upload(self):
        for provider in ("elevenlabs", "openai", "assemblyai", None):
            with self.subTest(provider=provider):
                framerate, *_ = self.sent_wav(self.tone(0.5, 44100), 44100, provider=provider)
                self.assertEqual(framerate, 16000)

    def test_rates_at_or_below_16k_are_uploaded_unchanged(self):
        for rate in (16000, 8000):
            with self.subTest(rate=rate):
                audio = self.tone(1.0, rate)
                with mock.patch("backends.rest_api_backend.resample_audio") as resample:
                    framerate, _, _, frames, _ = self.sent_wav(audio, rate)
                resample.assert_not_called()
                self.assertEqual((framerate, frames), (rate, len(audio)))

    def test_downsampled_audio_keeps_its_content(self):
        rate, audio = 44100, self.tone(1.0, 44100)
        converted, upload_rate = RestApiBackend._downsample_for_upload(audio, rate)
        self.assertEqual((upload_rate, converted.dtype, converted.shape), (16000, np.float32, (16000,)))
        spectrum = np.abs(np.fft.rfft(converted))
        self.assertAlmostEqual(np.argmax(spectrum) * 16000 / len(converted), 440, delta=2)

    def test_resample_failure_uploads_the_original_rate(self):
        audio = self.tone(0.5, 44100)
        with mock.patch("backends.rest_api_backend.resample_audio", side_effect=RuntimeError("no soxr")), \
                mock.patch("backends.rest_api_backend.log") as logger:
            framerate, _, _, frames, _ = self.sent_wav(audio, 44100)
        self.assertEqual((framerate, frames), (44100, len(audio)))
        self.assertTrue(any("downsampling failed" in str(c.args[0]) for c in logger.call_args_list if c.args))


if __name__ == "__main__":
    unittest.main()


class FakeTransport:
    """Scripted stand-in for requests sessions: no sockets, no network.

    Each POST takes the next step in order. A step is a response, an exception
    to raise, or ``(gate, outcome)``: the POST blocks until ``gate`` is set.
    """

    def __init__(self, *steps):
        self.steps = list(steps)
        self.sessions = []
        self.calls = []  # (session, url, kwargs, monotonic time, thread name)
        self.lock = threading.Lock()

    def new_session(self):
        session = FakeSession(self)
        self.sessions.append(session)
        return session

    def post(self, session, url, kwargs):
        with self.lock:
            self.calls.append((session, url, kwargs, time.monotonic(), threading.current_thread().name))
            step = self.steps.pop(0)
        if isinstance(step, tuple):
            gate, step = step
            assert gate.wait(5), "test gate never opened"
        if isinstance(step, BaseException):
            raise step
        return step


class FakeSession:
    def __init__(self, transport):
        self.transport = transport
        self.closed = threading.Event()

    def post(self, url, **kwargs):
        return self.transport.post(self, url, kwargs)

    def close(self):
        self.closed.set()


class RestApiConnectionTests(unittest.TestCase):
    """Keep-alive pool, stale-connection retry and the hedged duplicate."""

    def backend(self, transport, **settings):
        settings.setdefault("rest_fallback_endpoint_urls", [])
        backend = RestApiBackend(Manager(Config(**settings)))
        backend._requests = requests
        backend._numpy_to_wav_bytes = mock.Mock(return_value=b"wav-bytes")
        backend._new_session = transport.new_session
        return backend

    def transcribe(self, backend):
        with mock.patch("backends.rest_api_backend.log") as logger:
            text = backend.transcribe(np.zeros(160, dtype=np.float32))
        return text, "\n".join(str(call.args[0]) for call in logger.call_args_list)

    # -- keep-alive pool -----------------------------------------------

    def test_session_is_reused_across_takes(self):
        transport = FakeTransport(response(), response())
        backend = self.backend(transport)
        self.assertEqual(self.transcribe(backend)[0], "hello")
        self.assertEqual(self.transcribe(backend)[0], "hello")
        self.assertEqual(len(transport.sessions), 1)
        self.assertIs(transport.calls[0][0], transport.calls[1][0])
        self.assertFalse(transport.sessions[0].closed.is_set())

    def test_connection_idle_past_limit_is_replaced_before_sending(self):
        # Routers drop idle keep-alive sockets silently; the next upload would
        # stall until the timeout, so an idle pooled connection is not reused.
        transport = FakeTransport(response(), response())
        backend = self.backend(transport)
        self.assertEqual(self.transcribe(backend)[0], "hello")
        backend._pooled.idle_since -= 1000
        self.assertEqual(self.transcribe(backend)[0], "hello")
        self.assertEqual(len(transport.sessions), 2)
        self.assertTrue(transport.sessions[0].closed.is_set())
        self.assertIs(transport.calls[1][0], transport.sessions[1])

    def test_stale_pooled_connection_is_retried_once_on_fresh_connection(self):
        transport = FakeTransport(response(), requests.ConnectionError("reset"), response())
        backend = self.backend(transport)
        self.transcribe(backend)
        text, logs = self.transcribe(backend)
        self.assertEqual(text, "hello")
        self.assertEqual([call[1] for call in transport.calls], [PRIMARY] * 3)
        # close() drops the pooled sockets, so the retry dials a new connection.
        self.assertTrue(transport.sessions[0].closed.is_set())
        self.assertIn("retrying once on a fresh connection", logs)

    def test_stale_retry_happens_only_once(self):
        transport = FakeTransport(response(), requests.ConnectionError("reset"),
                                  requests.ConnectionError("still down"), response())
        backend = self.backend(transport, rest_fallback_endpoint_urls=[FALLBACK])
        self.transcribe(backend)
        self.assertEqual(self.transcribe(backend)[0], "hello")
        self.assertEqual([call[1] for call in transport.calls], [PRIMARY, PRIMARY, PRIMARY, FALLBACK])

    def test_cold_connection_error_and_connect_timeout_are_not_retried(self):
        for failure in (requests.ConnectionError("down"), requests.ConnectTimeout("slow")):
            with self.subTest(failure=type(failure).__name__):
                transport = FakeTransport(response(), failure)
                backend = self.backend(transport)
                if isinstance(failure, requests.ConnectTimeout):
                    self.transcribe(backend)  # warm the pool first
                else:
                    transport.steps.pop(0)
                text, logs = self.transcribe(backend)
                self.assertEqual(text, "")
                self.assertNotIn("retrying once", logs)
                self.assertEqual(transport.steps, [])

    # -- hedged duplicate ----------------------------------------------

    def test_fast_response_sends_no_hedge(self):
        transport = FakeTransport(response())
        text, logs = self.transcribe(self.backend(transport, rest_hedge_enabled=True, rest_hedge_delay=0.05))
        self.assertEqual(text, "hello")
        self.assertEqual(len(transport.calls), 1)
        self.assertNotIn("Hedged", logs)

    def test_hedged_recoverable_take_never_reposts_a_dropped_warm_connection(self):
        # The body may have reached the server before the reset: a fresh POST
        # would bill the same audio twice.
        transport = FakeTransport(response(), requests.ConnectionError("reset"), response())
        backend = self.backend(transport, rest_hedge_enabled=True, rest_hedge_delay=5)
        self.transcribe(backend)  # warm the pool
        with mock.patch("backends.rest_api_backend.log") as logger, self.assertRaises(ConnectionError):
            backend.transcribe(np.zeros(160, dtype=np.float32), recover_timeout=True)
        logs = "\n".join(str(call.args[0]) for call in logger.call_args_list)
        self.assertEqual(len(transport.calls), 2)
        self.assertEqual(transport.calls[1][4], "rest-primary")  # went through the hedged path
        self.assertNotIn("retrying once", logs)

    def test_fast_failure_before_delay_keeps_old_error(self):
        transport = FakeTransport(response(503))
        text, logs = self.transcribe(self.backend(transport, rest_hedge_enabled=True, rest_hedge_delay=5))
        self.assertEqual(text, "")
        self.assertEqual(len(transport.calls), 1)
        self.assertIn("status 503", logs)

    def test_hedge_fires_only_after_delay_and_first_success_wins(self):
        release_primary = threading.Event()
        late = response(payload={"text": "primary"})
        transport = FakeTransport((release_primary, late), response(payload={"text": "hedged"}))
        backend = self.backend(transport, rest_hedge_enabled=True, rest_hedge_delay=0.2)
        try:
            text, logs = self.transcribe(backend)
        finally:
            release_primary.set()
        self.assertEqual(text, "hedged")
        (primary_session, _, _, sent, _), (hedge_session, url, kwargs, hedged_at, _) = transport.calls
        self.assertGreaterEqual(hedged_at - sent, 0.2)
        self.assertIsNot(hedge_session, primary_session)  # separate fresh connection
        self.assertEqual(url, PRIMARY)
        self.assertLessEqual(kwargs["timeout"], 30)
        self.assertIn("Hedged request sent after", logs)
        self.assertIn("hedge request won", logs)
        # The loser finishes later: its response and connection are released unread.
        self.assertTrue(primary_session.closed.wait(5))
        late.close.assert_called()
        late.json.assert_not_called()
        # The winning, warm connection becomes the pool for the next take.
        transport.steps.append(response())
        self.assertEqual(self.transcribe(backend)[0], "hello")
        self.assertIs(transport.calls[-1][0], hedge_session)

    def test_primary_can_still_win_after_hedge_is_sent(self):
        release_primary, release_hedge = threading.Event(), threading.Event()
        hedge_reply = response(payload={"text": "hedged"})
        transport = FakeTransport((release_primary, response(payload={"text": "primary"})),
                                  (release_hedge, hedge_reply))
        backend = self.backend(transport, rest_hedge_enabled=True, rest_hedge_delay=0.05)
        threading.Timer(0.2, release_primary.set).start()
        try:
            text, logs = self.transcribe(backend)
        finally:
            release_hedge.set()
        self.assertEqual(text, "primary")
        self.assertIn("primary request won", logs)
        self.assertTrue(transport.calls[1][0].closed.wait(5))
        hedge_reply.close.assert_called()
        hedge_reply.json.assert_not_called()

    def test_failed_first_reply_waits_for_the_other(self):
        release_primary = threading.Event()
        rejected = response(503)
        transport = FakeTransport((release_primary, response(payload={"text": "primary"})), rejected)
        backend = self.backend(transport, rest_hedge_enabled=True, rest_hedge_delay=0.05)
        # Primary answers only after the hedge's 503 has been reported.
        threading.Timer(0.3, release_primary.set).start()
        text, logs = self.transcribe(backend)
        self.assertEqual(text, "primary")
        self.assertEqual(len(transport.calls), 2)
        self.assertIn("primary request won", logs)
        rejected.close.assert_called()

    def test_both_failing_keeps_primary_error(self):
        release_primary = threading.Event()
        transport = FakeTransport((release_primary, requests.ReadTimeout("slow")), response(503))
        backend = self.backend(transport, rest_hedge_enabled=True, rest_hedge_delay=0.05)
        threading.Timer(0.3, release_primary.set).start()
        text, logs = self.transcribe(backend)
        self.assertEqual(text, "")
        self.assertIn("timed out after 30s", logs)
        self.assertIn("both requests failed", logs)
        self.assertEqual(len(transport.calls), 2)

    def test_one_hedge_per_take_across_fallbacks(self):
        gate_a, gate_b = threading.Event(), threading.Event()
        release_fallback = threading.Event()
        transport = FakeTransport((gate_a, requests.ConnectionError("down")),
                                  (gate_b, requests.ConnectionError("down")),
                                  (release_fallback, response(payload={"text": "fallback"})))
        backend = self.backend(transport, rest_hedge_enabled=True, rest_hedge_delay=0.05, rest_fallback_endpoint_urls=[FALLBACK])
        threading.Timer(0.2, lambda: (gate_a.set(), gate_b.set())).start()
        threading.Timer(0.5, release_fallback.set).start()
        text, logs = self.transcribe(backend)
        self.assertEqual(text, "fallback")
        self.assertEqual([call[1] for call in transport.calls], [PRIMARY, PRIMARY, FALLBACK])
        self.assertEqual(logs.count("Hedged request sent"), 1)

    def test_hedge_disabled_keeps_single_blocking_request(self):
        release_primary = threading.Event()
        threading.Timer(0.2, release_primary.set).start()
        transport = FakeTransport((release_primary, response()))
        backend = self.backend(transport, rest_hedge_enabled=False, rest_hedge_delay=0.01)
        text, logs = self.transcribe(backend)
        self.assertEqual(text, "hello")
        self.assertEqual(len(transport.calls), 1)
        self.assertEqual(transport.calls[0][4], threading.current_thread().name)
        self.assertNotIn("Hedge", logs)

    def test_hedge_is_off_by_default(self):
        release_primary = threading.Event()
        threading.Timer(0.2, release_primary.set).start()
        transport = FakeTransport((release_primary, response()))
        backend = self.backend(transport, rest_hedge_delay=0.01)
        text, logs = self.transcribe(backend)
        self.assertEqual(text, "hello")
        self.assertEqual(len(transport.calls), 1)
        self.assertNotIn("Hedge", logs)
        self.assertIsNone(backend._hedge_delay(62))

    def test_no_hedge_when_delay_reaches_timeout(self):
        release_primary = threading.Event()
        threading.Timer(0.2, release_primary.set).start()
        transport = FakeTransport((release_primary, response()))
        backend = self.backend(transport, rest_timeout=1, rest_hedge_enabled=True, rest_hedge_delay=1)
        self.assertEqual(self.transcribe(backend)[0], "hello")
        self.assertEqual(len(transport.calls), 1)

    # -- delay ---------------------------------------------------------

    def test_automatic_delay_scales_with_audio_length(self):
        self.assertEqual(hedge_delay_for(0), 2.5)
        self.assertEqual(hedge_delay_for(20), 2.5)
        self.assertAlmostEqual(hedge_delay_for(62), 4.6)

    def test_invalid_delay_override_falls_back_to_automatic(self):
        for value in (0, -1, "3", True):
            with self.subTest(value=value):
                backend = self.backend(FakeTransport(), rest_hedge_enabled=True, rest_hedge_delay=value)
                with mock.patch("backends.rest_api_backend.log") as logger:
                    self.assertEqual(backend._hedge_delay(62), hedge_delay_for(62))
                logger.assert_called_once()
        self.assertEqual(self.backend(FakeTransport(), rest_hedge_enabled=True, rest_hedge_delay=1)._hedge_delay(62), 1.0)
