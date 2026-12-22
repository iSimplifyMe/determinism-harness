"""The Bedrock project header (2026-12-22).

A model configured with `bedrock_project_env` is invoked on Bedrock with a
signed `X-Amzn-Bedrock-ProjectIdentifier` header whose value comes from that
environment variable. Three things are proven here:

1. Every other model's request is what it was: same bytes, same headers,
   same signed-header list. The handler adds nothing without a project.
2. With a project the header is on the request and inside the signature,
   the body bytes and their hash are unchanged, and the project id reaches
   no record.
3. With the variable unset or empty the call is not sent at all.

No network. The pure pieces run on a stdlib interpreter. The signing proofs
drive a real boto3 bedrock-runtime client that cannot reach anything: fake
static credentials, no AWS config files, a loopback endpoint, and a
before-send handler that answers every request itself. They are skipped
where boto3 is not installed.
"""
import io
import json
import os
import threading
import unittest
from unittest import mock

from harness.config import MODELS
from harness.planes import (
    BEDROCK_PROJECT_EVENTS,
    BEDROCK_PROJECT_HEADER,
    BedrockPlane,
    _add_bedrock_project_header,
    _BedrockProjectScope,
)
from harness.request_builder import canonical_body, sha256_hex
from harness.tasks import TASKS

try:
    import boto3
    from botocore.awsrequest import AWSResponse
    from botocore.config import Config
    from botocore.exceptions import ClientError

    HAVE_BOTO3 = True
except ImportError:
    HAVE_BOTO3 = False

PROJECT_ENV = "CANARY_BEDROCK_PROJECT_OPUS_5_6"
PROJECT_ID = "offline-project-id-not-real"
OPUS56 = "us.anthropic.claude-opus-5-6"
OPUS5 = MODELS["opus-5"]["profiles"]["us"]
BODY = canonical_body(
    MODELS["opus-5"], TASKS["extraction"]["prompt"], "adaptive"
)
OK_PAYLOAD = {
    "id": "msg_offline",
    "model": "claude-offline",
    "stop_reason": "end_turn",
    "usage": {"input_tokens": 1, "output_tokens": 1},
    "content": [{"type": "text", "text": "PO-83614-QN"}],
}
OK_BODY = json.dumps(OK_PAYLOAD).encode("utf-8")
# Headers whose VALUES differ between any two calls: the timestamp, the
# signature computed over it, and the SDK's random invocation id.
VOLATILE = {"authorization", "x-amz-date", "amz-sdk-invocation-id"}


class _FakeRequest:
    def __init__(self):
        self.headers = {"Content-Type": "application/json", "Accept": "x"}


class TestHandlerAddsNothingWithoutAProject(unittest.TestCase):
    def test_no_call_in_flight(self):
        request = _FakeRequest()
        before = dict(request.headers)
        self.assertIsNone(
            _add_bedrock_project_header(request, signing_name="bedrock")
        )
        self.assertEqual(request.headers, before)

    def test_a_call_without_a_project(self):
        """What every study-model call looks like to the handler."""
        request = _FakeRequest()
        before = dict(request.headers)
        with _BedrockProjectScope(None) as scope:
            _add_bedrock_project_header(request)
        self.assertEqual(request.headers, before)
        self.assertFalse(scope.sent)
        with _BedrockProjectScope("") as scope:
            _add_bedrock_project_header(request)
        self.assertEqual(request.headers, before)
        self.assertFalse(scope.sent)

    def test_a_call_with_a_project_and_the_one_after_it(self):
        request = _FakeRequest()
        with _BedrockProjectScope(PROJECT_ID) as scope:
            _add_bedrock_project_header(request)
        self.assertEqual(request.headers[BEDROCK_PROJECT_HEADER], PROJECT_ID)
        self.assertTrue(scope.sent)
        after = _FakeRequest()
        before = dict(after.headers)
        _add_bedrock_project_header(after)
        self.assertEqual(after.headers, before)

    def test_scope_is_cleared_when_the_call_raises(self):
        with self.assertRaises(RuntimeError):
            with _BedrockProjectScope(PROJECT_ID):
                raise RuntimeError("call failed")
        request = _FakeRequest()
        before = dict(request.headers)
        _add_bedrock_project_header(request)
        self.assertEqual(request.headers, before)

    def test_redaction_of_text_bound_for_a_record(self):
        scope = _BedrockProjectScope(PROJECT_ID)
        self.assertEqual(
            scope.redact(f"project {PROJECT_ID} refused ({PROJECT_ID})"),
            "project <bedrock-project> refused (<bedrock-project>)",
        )
        arn = "arn:aws:bedrock:us-east-1:111122223333:project/proj-a1b2c3"
        scope = _BedrockProjectScope(arn)
        self.assertEqual(scope.redact(f"no access to {arn}"),
                         "no access to <bedrock-project>")
        self.assertEqual(scope.redact("unknown project proj-a1b2c3"),
                         "unknown project <bedrock-project>")
        # a short last segment alone is too common a string to strip
        short = _BedrockProjectScope("team/ab12")
        self.assertEqual(short.redact("ab12 and team/ab12"),
                         "ab12 and <bedrock-project>")
        for nothing in (None, ""):
            self.assertEqual(
                _BedrockProjectScope(nothing).redact("left alone"),
                "left alone",
            )
        self.assertIsNone(scope.redact(None))

    def test_threads_do_not_share_a_project(self):
        inside = threading.Event()
        release = threading.Event()
        seen = {}

        def with_project():
            with _BedrockProjectScope(PROJECT_ID):
                inside.set()
                release.wait(5)
                request = _FakeRequest()
                _add_bedrock_project_header(request)
                seen["with"] = request.headers.get(BEDROCK_PROJECT_HEADER)

        worker = threading.Thread(target=with_project)
        worker.start()
        self.assertTrue(inside.wait(5))
        request = _FakeRequest()  # this thread: no project, mid-call there
        _add_bedrock_project_header(request)
        seen["without"] = request.headers.get(BEDROCK_PROJECT_HEADER)
        release.set()
        worker.join(5)
        self.assertEqual(seen, {"with": PROJECT_ID, "without": None})


class _Events:
    def __init__(self):
        self.registered = []

    def register(self, event, handler):
        self.registered.append((event, handler))


class _Meta:
    def __init__(self):
        self.events = _Events()


class _FakeClient:
    """Records calls; emits before-sign to its registered handlers the way
    botocore would, so the plane's own wiring is what gets exercised."""

    def __init__(self):
        self.meta = _Meta()
        self.calls = []
        self.requests = []

    def invoke_model(self, **kwargs):
        self.calls.append(kwargs)
        request = _FakeRequest()
        for event, handler in self.meta.events.registered:
            if event == "before-sign.bedrock-runtime.InvokeModel":
                handler(request=request, signing_name="bedrock")
        self.requests.append(request)
        return {
            "body": io.BytesIO(OK_BODY),
            "ResponseMetadata": {"RequestId": "rid-fake"},
        }


class TestPlaneWiring(unittest.TestCase):
    def test_only_the_two_invoke_model_operations(self):
        self.assertEqual(BEDROCK_PROJECT_EVENTS, (
            "before-sign.bedrock-runtime.InvokeModel",
            "before-sign.bedrock-runtime.InvokeModelWithResponseStream",
        ))
        self.assertEqual(
            BEDROCK_PROJECT_HEADER, "X-Amzn-Bedrock-ProjectIdentifier"
        )
        client = _FakeClient()
        BedrockPlane(client=client)
        self.assertEqual(
            client.meta.events.registered,
            [(event, _add_bedrock_project_header)
             for event in BEDROCK_PROJECT_EVENTS],
        )


class TestCallIsNotSentWithoutTheProject(unittest.TestCase):
    """No botocore needed: the refusal comes before anything is built."""

    def _refused(self, environ, plane=None, client=None):
        client = client or _FakeClient()
        plane = plane or BedrockPlane(client=client)
        with mock.patch.dict(os.environ, environ, clear=True):
            record = plane.invoke(OPUS56, BODY, project_env=PROJECT_ENV)
        self.assertEqual(client.calls, [])  # nothing was sent
        self.assertFalse(record["ok"])
        self.assertFalse(record["retryable"])
        self.assertFalse(record["bedrock_project_header"])
        self.assertIsNone(record["wire_sha256"])
        self.assertIsNone(record["status_code"])
        return record

    def test_variable_unset(self):
        record = self._refused({})
        self.assertEqual(record["error_code"], "MissingBedrockProject")
        self.assertEqual(
            record["error_message"],
            f"environment variable {PROJECT_ENV} is unset or empty; "
            f"{OPUS56} is configured to be invoked with a Bedrock project "
            f"header, so the call was not sent",
        )

    def test_variable_empty_or_blank(self):
        for value in ("", "   ", "\n"):
            record = self._refused({PROJECT_ENV: value})
            self.assertEqual(record["error_code"], "MissingBedrockProject")
            self.assertIn(PROJECT_ENV, record["error_message"])

    def test_streamed_call_is_refused_the_same_way(self):
        client = _FakeClient()
        plane = BedrockPlane(client=client)
        with mock.patch.dict(os.environ, {}, clear=True):
            record = plane.invoke(
                OPUS56, BODY, stream=True, project_env=PROJECT_ENV
            )
        self.assertEqual(client.calls, [])
        self.assertEqual(record["error_code"], "MissingBedrockProject")

    def test_a_client_that_never_got_the_handler(self):
        client = _FakeClient()
        plane = BedrockPlane.__new__(BedrockPlane)  # __init__ skipped
        plane.client = client
        record = self._refused(
            {PROJECT_ENV: PROJECT_ID}, plane=plane, client=client
        )
        self.assertEqual(
            record["error_code"], "BedrockProjectHeaderUnavailable"
        )
        self.assertNotIn(PROJECT_ID, json.dumps(record))


@unittest.skipUnless(HAVE_BOTO3, "boto3 not installed")
class TestPlaneAgainstAFakeClient(unittest.TestCase):
    def test_project_call_then_plain_call(self):
        client = _FakeClient()
        plane = BedrockPlane(client=client)
        with mock.patch.dict(os.environ, {PROJECT_ENV: PROJECT_ID}):
            first = plane.invoke(OPUS56, BODY, project_env=PROJECT_ENV)
            second = plane.invoke(OPUS5, BODY)
        self.assertTrue(first["ok"])
        self.assertTrue(first["bedrock_project_header"])
        self.assertTrue(second["ok"])
        self.assertFalse(second["bedrock_project_header"])
        self.assertEqual(
            client.requests[0].headers[BEDROCK_PROJECT_HEADER], PROJECT_ID
        )
        self.assertNotIn(BEDROCK_PROJECT_HEADER, client.requests[1].headers)
        # the same keyword arguments either way: the id is not a parameter
        expected = {
            "body": BODY, "contentType": "application/json",
            "accept": "application/json",
        }
        self.assertEqual(client.calls[0], dict(expected, modelId=OPUS56))
        self.assertEqual(client.calls[1], dict(expected, modelId=OPUS5))
        for record in (first, second):
            self.assertEqual(record["wire_sha256"], sha256_hex(BODY))
            self.assertNotIn(PROJECT_ID, json.dumps(record))
            self.assertNotIn(PROJECT_ENV, json.dumps(record))


class _Raw(io.BytesIO):
    """Minimal raw body for a botocore AWSResponse."""

    def stream(self, **kwargs):
        chunk = self.read()
        while chunk:
            yield chunk
            chunk = self.read()


class _OfflineBedrock:
    """A real bedrock-runtime client with no way out: fake static
    credentials, no AWS config or credential file, a loopback endpoint,
    and a before-send handler on every operation that keeps the signed
    request and returns the response itself."""

    def __init__(self, status=200):
        self.status = status
        self.requests = []
        hermetic = {
            "AWS_CONFIG_FILE": "/nonexistent/aws-config",
            "AWS_SHARED_CREDENTIALS_FILE": "/nonexistent/aws-credentials",
            "AWS_EC2_METADATA_DISABLED": "true",
        }
        with mock.patch.dict(os.environ, hermetic, clear=True):
            self.client = boto3.client(
                "bedrock-runtime",
                region_name="us-east-1",
                endpoint_url="http://127.0.0.1:9",
                aws_access_key_id="offline-test-access-key",
                aws_secret_access_key="offline-test-secret-key",
                config=Config(
                    read_timeout=1, connect_timeout=1,
                    retries={"max_attempts": 0},
                ),
            )
        self.client.meta.events.register(
            "before-send.bedrock-runtime", self._answer
        )

    def _answer(self, request, **kwargs):
        self.requests.append(request)
        if self.status != 200:
            # A service error can quote the project identifier back.
            quoted = _headers(request).get(
                BEDROCK_PROJECT_HEADER.lower(), "none"
            )
            body = json.dumps(
                {"message": f"offline refusal for project {quoted}"}
            ).encode("utf-8")
            headers = {
                "content-type": "application/json",
                "x-amzn-errortype": "ValidationException",
                "x-amzn-requestid": "rid-offline",
            }
            return AWSResponse(request.url, self.status, headers, _Raw(body))
        headers = {
            "content-type": "application/json",
            "x-amzn-requestid": "rid-offline",
            "content-length": str(len(OK_BODY)),
        }
        return AWSResponse(request.url, 200, headers, _Raw(OK_BODY))


def _headers(request):
    return {
        name.lower(): value.decode() if isinstance(value, bytes) else value
        for name, value in request.headers.items()
    }


def _signed_headers(request):
    authorization = _headers(request)["authorization"]
    return authorization.split("SignedHeaders=")[1].split(",")[0].split(";")


def _body(request):
    body = request.body
    return body if isinstance(body, bytes) else body.read()


@unittest.skipUnless(HAVE_BOTO3, "boto3 not installed")
class TestSignedRequestsOffline(unittest.TestCase):
    def test_study_model_requests_are_header_for_header_what_they_were(self):
        """Before the change the plane was a bare boto3 client and this
        exact invoke_model call. Same call through the plane now: same
        URL, same bytes, same header names, same signed-header list, same
        value for every header that is not a timestamp, a signature or a
        random id. And no project header."""
        for model_key, cfg in MODELS.items():
            model_id = cfg["profiles"]["us"]
            before = _OfflineBedrock()
            before.client.invoke_model(
                modelId=model_id, body=BODY,
                contentType="application/json", accept="application/json",
            )
            after = _OfflineBedrock()
            record = BedrockPlane(client=after.client).invoke(model_id, BODY)

            self.assertEqual(len(before.requests), 1)
            self.assertEqual(len(after.requests), 1)
            old, new = before.requests[0], after.requests[0]
            self.assertEqual(new.url, old.url, model_key)
            self.assertEqual(new.method, old.method)
            self.assertEqual(_body(new), BODY)
            self.assertEqual(_body(old), BODY)
            old_headers, new_headers = _headers(old), _headers(new)
            self.assertEqual(sorted(new_headers), sorted(old_headers))
            self.assertNotIn(BEDROCK_PROJECT_HEADER.lower(), new_headers)
            self.assertEqual(_signed_headers(new), _signed_headers(old))
            for name in old_headers:
                if name not in VOLATILE:
                    self.assertEqual(
                        new_headers[name], old_headers[name], name
                    )
            self.assertTrue(record["ok"])
            self.assertFalse(record["bedrock_project_header"])
            self.assertEqual(record["wire_sha256"], sha256_hex(BODY))
            self.assertEqual(record["request_id"], "rid-offline")

    def test_project_call_carries_a_signed_header_and_the_same_bytes(self):
        offline = _OfflineBedrock()
        plane = BedrockPlane(client=offline.client)
        with mock.patch.dict(os.environ, {PROJECT_ENV: PROJECT_ID}):
            record = plane.invoke(OPUS56, BODY, project_env=PROJECT_ENV)
        request = offline.requests[0]
        headers = _headers(request)
        self.assertEqual(headers[BEDROCK_PROJECT_HEADER.lower()], PROJECT_ID)
        self.assertIn(
            BEDROCK_PROJECT_HEADER.lower(), _signed_headers(request)
        )
        self.assertTrue(request.url.endswith(f"/model/{OPUS56}/invoke"))
        self.assertEqual(_body(request), BODY)
        self.assertTrue(record["ok"])
        self.assertTrue(record["bedrock_project_header"])
        self.assertEqual(record["wire_sha256"], sha256_hex(BODY))
        self.assertEqual(record["text"], "PO-83614-QN")
        self.assertNotIn(PROJECT_ID, json.dumps(record))

    def test_the_header_is_the_only_difference_a_project_makes(self):
        plain = _OfflineBedrock()
        BedrockPlane(client=plain.client).invoke(OPUS56, BODY)
        with_project = _OfflineBedrock()
        with mock.patch.dict(os.environ, {PROJECT_ENV: PROJECT_ID}):
            BedrockPlane(client=with_project.client).invoke(
                OPUS56, BODY, project_env=PROJECT_ENV
            )
        old, new = plain.requests[0], with_project.requests[0]
        self.assertEqual(new.url, old.url)
        self.assertEqual(_body(new), _body(old))
        name = BEDROCK_PROJECT_HEADER.lower()
        self.assertEqual(
            sorted(_headers(new)), sorted(list(_headers(old)) + [name])
        )
        self.assertEqual(
            _signed_headers(new), sorted(_signed_headers(old) + [name])
        )

    def test_next_call_on_the_same_plane_has_no_header(self):
        offline = _OfflineBedrock()
        plane = BedrockPlane(client=offline.client)
        with mock.patch.dict(os.environ, {PROJECT_ENV: PROJECT_ID}):
            plane.invoke(OPUS56, BODY, project_env=PROJECT_ENV)
            record = plane.invoke(OPUS5, BODY)
        self.assertIn(
            BEDROCK_PROJECT_HEADER.lower(), _headers(offline.requests[0])
        )
        self.assertNotIn(
            BEDROCK_PROJECT_HEADER.lower(), _headers(offline.requests[1])
        )
        self.assertFalse(record["bedrock_project_header"])

    def test_streamed_operation_gets_the_header_and_errors_are_recorded(self):
        offline = _OfflineBedrock(status=400)
        plane = BedrockPlane(client=offline.client)
        with mock.patch.dict(os.environ, {PROJECT_ENV: PROJECT_ID}):
            record = plane.invoke(
                OPUS56, BODY, stream=True, project_env=PROJECT_ENV
            )
        request = offline.requests[0]
        self.assertTrue(
            request.url.endswith(
                f"/model/{OPUS56}/invoke-with-response-stream"
            )
        )
        self.assertEqual(
            _headers(request)[BEDROCK_PROJECT_HEADER.lower()], PROJECT_ID
        )
        self.assertIn(
            BEDROCK_PROJECT_HEADER.lower(), _signed_headers(request)
        )
        self.assertEqual(_body(request), BODY)
        self.assertFalse(record["ok"])
        self.assertEqual(record["error_code"], "ValidationException")
        self.assertEqual(record["status_code"], 400)
        self.assertFalse(record["retryable"])
        self.assertTrue(record["bedrock_project_header"])
        self.assertNotIn(PROJECT_ID, json.dumps(record))
        self.assertIn(
            "offline refusal for project <bedrock-project>",
            record["error_message"],
        )

    def test_an_error_that_quotes_the_project_is_redacted(self):
        """Run files are committed when a day is not GREEN, which is when
        errors happen: the id must not ride out in an error message."""
        offline = _OfflineBedrock(status=400)
        plane = BedrockPlane(client=offline.client)
        with mock.patch.dict(os.environ, {PROJECT_ENV: PROJECT_ID}):
            record = plane.invoke(OPUS56, BODY, project_env=PROJECT_ENV)
        self.assertFalse(record["ok"])
        self.assertTrue(record["bedrock_project_header"])
        self.assertNotIn(PROJECT_ID, json.dumps(record))
        self.assertIn(
            "offline refusal for project <bedrock-project>",
            record["error_message"],
        )
        self.assertEqual(record["wire_sha256"], sha256_hex(BODY))
        # a study-model error message is passed through untouched
        plain = BedrockPlane(client=_OfflineBedrock(status=400).client).invoke(
            OPUS5, BODY
        )
        self.assertIn("offline refusal for project none", plain["error_message"])

    def test_streamed_study_model_call_has_no_header(self):
        offline = _OfflineBedrock(status=400)
        record = BedrockPlane(client=offline.client).invoke(
            OPUS5, BODY, stream=True
        )
        self.assertNotIn(
            BEDROCK_PROJECT_HEADER.lower(), _headers(offline.requests[0])
        )
        self.assertFalse(record["bedrock_project_header"])

    def test_no_other_operation_ever_gets_it(self):
        """Registered on InvokeModel and its streaming twin only: a
        Converse call made while a project is bound goes out without it."""
        offline = _OfflineBedrock(status=400)
        BedrockPlane(client=offline.client)
        with _BedrockProjectScope(PROJECT_ID) as scope:
            with self.assertRaises(ClientError):
                offline.client.converse(
                    modelId=OPUS56,
                    messages=[{"role": "user", "content": [{"text": "x"}]}],
                )
        self.assertFalse(scope.sent)
        request = offline.requests[0]
        self.assertTrue(request.url.endswith("/converse"))
        self.assertNotIn(BEDROCK_PROJECT_HEADER.lower(), _headers(request))

    def test_concurrent_calls_keep_their_own_headers(self):
        offline = _OfflineBedrock()
        plane = BedrockPlane(client=offline.client)
        records = {}

        def call(index):
            if index % 2:
                records[index] = plane.invoke(
                    OPUS56, BODY, project_env=PROJECT_ENV
                )
            else:
                records[index] = plane.invoke(OPUS5, BODY)

        with mock.patch.dict(os.environ, {PROJECT_ENV: PROJECT_ID}):
            threads = [
                threading.Thread(target=call, args=(i,)) for i in range(12)
            ]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(30)
        self.assertEqual(len(offline.requests), 12)
        for request in offline.requests:
            has_header = BEDROCK_PROJECT_HEADER.lower() in _headers(request)
            self.assertEqual(
                has_header, request.url.endswith(f"/model/{OPUS56}/invoke"),
                request.url,
            )
        for index, record in records.items():
            self.assertTrue(record["ok"])
            self.assertEqual(record["bedrock_project_header"], bool(index % 2))


if __name__ == "__main__":
    unittest.main()
