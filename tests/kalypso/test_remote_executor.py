# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""CPU-only checks: python -m unittest discover -s tests/kalypso."""

import asyncio
import json
import unittest
from unittest.mock import AsyncMock, patch
from urllib.parse import urlparse, urlsplit

import httpx
from fastapi import Request
from prometheus_client import CollectorRegistry

from vllm.kalypso.execution.remote_executor import RemoteExecutor
from vllm.kalypso.metrics import SchedulerMetrics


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
        self.failures = []
        self.registry = CollectorRegistry()
        self.metrics = SchedulerMetrics(self.registry)
        patcher = patch(
            "vllm.kalypso.execution.remote_executor.scheduler_metrics",
            return_value=self.metrics,
        )
        patcher.start()
        self.addCleanup(patcher.stop)

        def handle(request):
            self.requests.append(request)
            error = self.failures.pop(0) if self.failures else self.error
            if error is not None:
                raise error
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
            retry_backoff=0,
        )

    def count(self, name, error, endpoint="completions"):
        return (
            self.registry.get_sample_value(
                f"kalypso:remote_transport_{name}_total",
                {"endpoint": endpoint, "error": error},
            )
            or 0
        )

    async def test_text_execution_calls_remote_completion_endpoint(self):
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

    async def test_chat_execution_calls_remote_chat_endpoint(self):
        messages = [{"role": "user", "content": "question"}]
        result = await self.executor.execute(self.raw_request, messages, 12)
        request = self.requests[0]
        self.assertEqual(str(request.url), "http://worker:8001/v1/chat/completions")
        body = json.loads(request.content)
        self.assertEqual(body["messages"], messages)
        self.assertEqual(body["model"], "test-model")
        self.assertEqual(body["max_tokens"], 12)
        self.assertEqual(body["chat_template_kwargs"], {"enable_thinking": False})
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

    async def test_persistent_connection_error_propagates_after_retry_budget(self):
        self.error = httpx.ConnectError("worker unavailable")
        with self.assertRaises(httpx.ConnectError) as raised:
            await self.executor.execute(self.raw_request, "text", 12)
        self.assertIs(raised.exception, self.error)
        self.assertEqual(len(self.requests), 3)
        self.assertEqual(self.count("retries", "ConnectError"), 2)
        self.assertEqual(self.count("failures", "ConnectError"), 1)

    async def test_transient_transport_errors_retry_identical_request_on_same_worker(
        self,
    ):
        for error in (
            httpx.ReadError,
            httpx.ConnectError,
            httpx.ConnectTimeout,
            httpx.WriteError,
            httpx.RemoteProtocolError,
        ):
            with self.subTest(error=error):
                self.requests.clear()
                self.failures = [error("transient")]
                result = await self.executor.execute(self.raw_request, "text", 12)
                self.assertEqual(result.text, "remote completion")
                self.assertEqual(len(self.requests), 2)
                self.assertEqual(self.requests[0].url, self.requests[1].url)
                self.assertEqual(self.requests[0].content, self.requests[1].content)
                self.assertEqual(self.requests[0].headers, self.requests[1].headers)
                self.assertEqual(self.count("retries", error.__name__), 1)
                self.assertEqual(self.count("failures", error.__name__), 0)

    async def test_two_read_failures_then_chat_success(self):
        self.failures = [httpx.ReadError("lost"), httpx.ReadError("lost again")]
        result = await self.executor.execute(
            self.raw_request, [{"role": "user", "content": "text"}], 12
        )
        self.assertEqual(result.text, "remote chat")
        self.assertEqual(len(self.requests), 3)
        self.assertEqual(self.count("retries", "ReadError", "chat/completions"), 2)

    async def test_retry_backoff_grows_and_uses_async_sleep(self):
        self.executor.retry_backoff = 0.5
        self.failures = [httpx.ReadError("lost"), httpx.ReadError("lost again")]
        with (
            patch(
                "vllm.kalypso.execution.remote_executor.random.uniform", return_value=1
            ),
            patch(
                "vllm.kalypso.execution.remote_executor.asyncio.sleep",
                new_callable=AsyncMock,
            ) as sleep,
        ):
            await self.executor.execute(self.raw_request, "text", 12)
        self.assertEqual([call.args[0] for call in sleep.await_args_list], [0.5, 1.0])

    async def test_cancellation_during_backoff_does_not_retry(self):
        self.error = httpx.ReadError("lost")
        with (
            patch(
                "vllm.kalypso.execution.remote_executor.asyncio.sleep",
                side_effect=asyncio.CancelledError,
            ),
            self.assertRaises(asyncio.CancelledError),
        ):
            await self.executor.execute(self.raw_request, "text", 12)
        self.assertEqual(len(self.requests), 1)
        self.assertEqual(self.count("retries", "ReadError"), 0)
        self.assertEqual(self.count("failures", "ReadError"), 0)

    async def test_read_and_pool_timeouts_and_client_protocol_errors_do_not_retry(self):
        for error in (httpx.ReadTimeout, httpx.PoolTimeout, httpx.LocalProtocolError):
            with self.subTest(error=error):
                self.requests.clear()
                self.error = error("not retryable")
                with self.assertRaises(error):
                    await self.executor.execute(self.raw_request, "text", 12)
                self.assertEqual(len(self.requests), 1)
                self.assertEqual(self.count("retries", error.__name__), 0)
                self.assertEqual(self.count("failures", error.__name__), 1)

    async def test_retries_can_be_disabled(self):
        executor = RemoteExecutor(
            "test-model",
            urlparse("http://worker:8001"),
            client=self.client,
            max_retries=0,
        )
        self.error = httpx.ReadError("lost")
        with self.assertRaises(httpx.ReadError):
            await executor.execute(self.raw_request, "text", 12)
        self.assertEqual(len(self.requests), 1)

    async def test_bad_response_body_does_not_retry(self):
        self.response = {"bad": "response"}
        with self.assertRaises(KeyError):
            await self.executor.execute(self.raw_request, "text", 12)
        self.assertEqual(len(self.requests), 1)

    async def test_real_worker_disconnect_is_retried_without_gpu(self):
        bodies = []

        async def handle(reader, writer):
            try:
                header = await reader.readuntil(b"\r\n\r\n")
                length = next(
                    int(line.split(b":", 1)[1])
                    for line in header.split(b"\r\n")
                    if line.lower().startswith(b"content-length:")
                )
                bodies.append(await reader.readexactly(length))
                if len(bodies) == 1:
                    return  # Simulate a worker dropping the response connection.
                body = json.dumps(self.response).encode()
                writer.write(
                    b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                    + (
                        f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n"
                    ).encode()
                    + body
                )
                await writer.drain()
            finally:
                writer.close()
                await writer.wait_closed()

        server = await asyncio.start_server(handle, "127.0.0.1", 0)
        port = server.sockets[0].getsockname()[1]
        async with server, httpx.AsyncClient(trust_env=False) as client:
            executor = RemoteExecutor(
                "test-model",
                urlparse(f"http://127.0.0.1:{port}"),
                client=client,
                retry_backoff=0,
            )
            result = await asyncio.wait_for(
                executor.execute(self.raw_request, "text", 12), timeout=5
            )
        self.assertEqual(result.text, "remote completion")
        self.assertEqual(len(bodies), 2)
        self.assertEqual(bodies[0], bodies[1])
        self.assertEqual(self.count("retries", "RemoteProtocolError"), 1)

    async def test_invalid_retry_configuration(self):
        for settings in (
            {"max_retries": -1},
            {"max_retries": 1.5},
            {"retry_backoff": -1},
            {"retry_backoff": float("nan")},
            {"retry_backoff": float("inf")},
        ):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                RemoteExecutor(
                    "test-model",
                    urlparse("http://worker:8001"),
                    client=self.client,
                    **settings,
                )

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
