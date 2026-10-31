# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""CPU-only checks: python -m unittest discover -s tests/kalypso."""

import json
import unittest
from urllib.parse import urlparse, urlsplit

import httpx
from fastapi import Request

from vllm.kalypso import op_usage
from vllm.kalypso.execution.remote_executor import RemoteExecutor


class RemoteExecutorTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.requests = []
        self.response = {
            "id": "remote-request",
            "choices": [
                {
                    "text": "remote completion",
                    "message": {"content": "remote chat"},
                    "finish_reason": "stop",
                }
            ],
        }
        self.status = 200
        self.error = None

        def handle(request):
            self.requests.append(request)
            if self.error is not None:
                raise self.error
            return httpx.Response(self.status, json=self.response)

        self.client = httpx.AsyncClient(transport=httpx.MockTransport(handle))
        self.addAsyncCleanup(self.client.aclose)
        self.raw_request = Request(
            {
                "type": "http",
                "headers": [
                    (b"authorization", b"Bearer remote-key"),
                    (b"x-request-id", b"query-id"),
                ],
            }
        )
        self.executor = RemoteExecutor(
            model="test-model",
            url=urlparse("http://worker:8001"),
            client=self.client,
        )

    async def test_text_execution_calls_remote_completion_endpoint(self):
        self.response["usage"] = {
            "prompt_tokens": 20,
            "prompt_tokens_details": {"cached_tokens": 12},
            "completion_tokens": 3,
        }
        op_usage.snapshot_and_reset()
        result = await self.executor.execute(
            self.raw_request,
            "question",
            20000,
            priority=7,
        )
        request = self.requests[0]
        self.assertEqual(str(request.url), "http://worker:8001/v1/completions")
        self.assertEqual(request.method, "POST")
        self.assertEqual(
            json.loads(request.content),
            {
                "model": "test-model",
                "prompt": "question",
                "max_tokens": 16384,
                "temperature": 0.0,
                "seed": 42,
                "top_p": 1.0,
                "frequency_penalty": 0.5,
                "repetition_penalty": 1.3,
                "priority": 7,
                "vllm_xargs": {"pinned": False},
            },
        )
        self.assertEqual(request.headers["authorization"], "Bearer remote-key")
        self.assertNotIn("x-request-id", request.headers)
        self.assertEqual(result.text, "remote completion")
        self.assertEqual(result.request_id, "remote-request")
        self.assertEqual(result.finish_reason, "stop")
        self.assertEqual(
            op_usage.snapshot_and_reset(),
            {
                "unknown": {
                    "calls": 1,
                    "prompt_tokens": 20,
                    "cached_tokens": 12,
                    "generated_tokens": 3,
                    "materialized_tokens": 11,
                },
            },
        )

    async def test_chat_execution_calls_remote_chat_endpoint(self):
        messages = [{"role": "user", "content": "question"}]
        result = await self.executor.execute(self.raw_request, messages, 12)
        request = self.requests[0]
        self.assertEqual(str(request.url), "http://worker:8001/v1/chat/completions")
        body = json.loads(request.content)
        self.assertEqual(body["messages"], messages)
        self.assertEqual(body["model"], "test-model")
        self.assertEqual(body["max_tokens"], 12)
        self.assertNotIn("chat_template_kwargs", body)
        self.assertNotIn("prompt", body)
        self.assertEqual(result.text, "remote chat")

    async def test_parsed_url_types_and_api_prefixes(self):
        cases = [
            (urlparse("http://worker:8001/"), "http://worker:8001/v1/completions"),
            (urlsplit("http://worker:8001/v1"), "http://worker:8001/v1/completions"),
            (
                httpx.URL("https://worker/service/v1/"),
                "https://worker/service/v1/completions",
            ),
            (
                urlparse("https://worker/service/"),
                "https://worker/service/v1/completions",
            ),
        ]
        for url, expected in cases:
            with self.subTest(url=url):
                executor = RemoteExecutor("test-model", url, client=self.client)
                await executor.complete(
                    raw_request=self.raw_request, prompt="text", max_tokens=12
                )
                self.assertEqual(str(self.requests[-1].url), expected)

    async def test_raw_strings_and_invalid_parsed_urls_are_rejected(self):
        with self.assertRaisesRegex(TypeError, "already parsed URL"):
            RemoteExecutor("test-model", "http://worker:8001", client=self.client)
        for value in (
            "ftp://worker",
            "/relative",
            "http://worker?query=1",
            "http://worker/#fragment",
        ):
            with self.subTest(value=value), self.assertRaises(ValueError):
                RemoteExecutor("test-model", urlparse(value), client=self.client)
        self.assertEqual(self.requests, [])

    async def test_remote_http_error_propagates(self):
        self.status = 503
        self.response = {"error": {"message": "worker unavailable"}}
        with self.assertRaises(httpx.HTTPStatusError) as raised:
            await self.executor.execute(self.raw_request, "text", 12)
        self.assertEqual(raised.exception.response.status_code, 503)
        self.assertEqual(len(self.requests), 1)

    async def test_connection_error_propagates(self):
        self.error = httpx.ConnectError("worker unavailable")
        with self.assertRaises(httpx.ConnectError):
            await self.executor.execute(self.raw_request, "text", 12)
        self.assertEqual(len(self.requests), 1)

    async def test_virtual_pinning_rejects_physical_pin_and_cleanup(self):
        with self.assertRaisesRegex(NotImplementedError, "virtual pinning"):
            await self.executor.execute(self.raw_request, "text", 12, pin=True)
        with self.assertRaisesRegex(NotImplementedError, "does not support unpin"):
            await self.executor.unpin(self.raw_request, "remote-request")
        with self.assertRaisesRegex(NotImplementedError, "does not support abort"):
            await self.executor.abort(self.raw_request, "remote-request")
        self.assertEqual(self.requests, [])

    async def test_missing_finish_reason_and_absent_authorization(self):
        del self.response["choices"][0]["finish_reason"]
        result = await self.executor.execute(
            Request({"type": "http", "headers": []}), "text", 12
        )
        self.assertEqual(result.finish_reason, "")
        self.assertNotIn("authorization", self.requests[0].headers)

    async def test_close_only_closes_owned_client(self):
        await self.executor.aclose()
        self.assertFalse(self.client.is_closed)
        executor = RemoteExecutor("test-model", urlparse("http://worker:8001"))
        await executor.aclose()
        self.assertTrue(executor._client.is_closed)


if __name__ == "__main__":
    unittest.main()
