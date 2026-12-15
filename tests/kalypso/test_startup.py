# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""CPU-only checks: python -m unittest discover -s tests/kalypso."""

import unittest
from types import SimpleNamespace

import httpx

from vllm.kalypso.startup import (
    KV_BUDGET_PATH,
    engine_kv_budget,
    fetch_worker_kv_budgets,
    parse_worker_urls,
)

GIB = 1024**3


def parallel(tp=1, pp=1):
    return SimpleNamespace(tensor_parallel_size=tp, pipeline_parallel_size=pp)


class EngineKVBudgetTests(unittest.TestCase):
    def test_multiplies_per_gpu_budget_by_tp_and_pp(self):
        self.assertEqual(engine_kv_budget(3 * GIB, parallel(tp=2, pp=2)), 12 * GIB)

    def test_rejects_a_nonpositive_budget(self):
        for budget in (0, -1):
            with self.assertRaises(ValueError):
                engine_kv_budget(budget, parallel())


class FetchWorkerKVBudgetsTests(unittest.IsolatedAsyncioTestCase):
    async def fetch(self, workers, handle, **kwargs):
        client = httpx.AsyncClient(transport=httpx.MockTransport(handle))
        self.addAsyncCleanup(client.aclose)
        return await fetch_worker_kv_budgets(
            parse_worker_urls(workers), client=client, interval=0, **kwargs
        )

    async def test_returns_each_workers_own_budget_in_order(self):
        # Two engines sharing one GPU and one engine alone on another report
        # different budgets; each is counted as reported.
        budgets = {8001: 4 * GIB, 8002: 4 * GIB, 8003: 9 * GIB}
        paths = []

        def handle(request):
            paths.append(request.url.path)
            return httpx.Response(
                200, json={"kv_budget_bytes": budgets[request.url.port]}
            )

        result = await self.fetch(
            ["127.0.0.1:8001", "127.0.0.1:8002", "http://127.0.0.1:8003/v1"],
            handle,
        )

        self.assertEqual(result, [4 * GIB, 4 * GIB, 9 * GIB])
        self.assertEqual(paths, [KV_BUDGET_PATH] * 3)

    async def test_waits_for_a_worker_that_is_still_starting(self):
        attempts = []

        def handle(request):
            attempts.append(request)
            if len(attempts) < 3:
                raise httpx.ConnectError("connection refused", request=request)
            return httpx.Response(200, json={"kv_budget_bytes": GIB})

        self.assertEqual(await self.fetch(["127.0.0.1:8001"], handle), [GIB])
        self.assertEqual(len(attempts), 3)

    async def test_gives_up_on_an_unreachable_worker_after_the_timeout(self):
        def handle(request):
            raise httpx.ConnectError("connection refused", request=request)

        with self.assertRaisesRegex(RuntimeError, "did not answer"):
            await self.fetch(["127.0.0.1:8001"], handle, timeout=0)

    async def test_waits_through_proxy_errors_from_a_tunnel(self):
        # A Modal tunnel to a worker in another sandbox answers 502-504 until
        # the worker's server listens.
        statuses = [502, 503, 504, 200]

        def handle(request):
            status = statuses.pop(0)
            if status != 200:
                return httpx.Response(status)
            return httpx.Response(200, json={"kv_budget_bytes": GIB})

        result = await self.fetch(["https://worker.modal.host"], handle)

        self.assertEqual(result, [GIB])
        self.assertEqual(statuses, [])

    async def test_gives_up_on_proxy_errors_after_the_timeout(self):
        with self.assertRaisesRegex(RuntimeError, "did not answer.*HTTP 503"):
            await self.fetch(
                ["https://worker.modal.host"],
                lambda request: httpx.Response(503),
                timeout=0,
            )

    async def test_fails_at_once_on_an_http_error(self):
        attempts = []

        def handle(request):
            attempts.append(request)
            return httpx.Response(404)

        with self.assertRaisesRegex(RuntimeError, "HTTP 404"):
            await self.fetch(["127.0.0.1:8001"], handle)
        self.assertEqual(len(attempts), 1)

    async def test_rejects_malformed_or_nonpositive_budgets(self):
        for body in ({}, {"kv_budget_bytes": 0}, {"kv_budget_bytes": "1"},
                     {"kv_budget_bytes": True}):
            with self.subTest(body=body):
                with self.assertRaises(RuntimeError):
                    await self.fetch(
                        ["127.0.0.1:8001"],
                        lambda request, body=body: httpx.Response(200, json=body),
                    )


if __name__ == "__main__":
    unittest.main()
