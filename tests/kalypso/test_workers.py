"""CPU-only tests: python -m unittest discover -s tests/kalypso."""

import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx
from fastapi import FastAPI
from fastapi.testclient import TestClient

from vllm.kalypso.workers import (
    check_registered_worker,
    poll_workers,
    register_with_leader,
    router,
    worker_lifespan,
)


class WorkerRouteTests(unittest.TestCase):
    def setUp(self):
        self.app = FastAPI(lifespan=worker_lifespan)
        self.app.state.args = SimpleNamespace(leader_url=None)
        self.app.state.engine_client = SimpleNamespace(check_health=AsyncMock())
        self.app.include_router(router)

    def test_registration_is_idempotent_and_validated(self):
        with TestClient(self.app) as client:
            for _ in range(2):
                response = client.post("/register-worker", json={
                    "worker_url": "http://worker:8001/",
                })
                self.assertEqual(response.status_code, 200)
            self.assertEqual(len(self.app.state.kalypso_workers), 1)
            self.assertIn("http://worker:8001", self.app.state.kalypso_workers)
            for url in ("file:///tmp/test", "http://0.0.0.0:8001", "http://x/?y=1"):
                response = client.post("/register-worker", json={"worker_url": url})
                self.assertEqual(response.status_code, 422)

    def test_registration_uses_peer_address_for_wildcard_worker(self):
        with TestClient(self.app, client=("10.0.0.2", 1234)) as client:
            response = client.post("/register-worker", json={"port": 8001})
            self.assertEqual(response.json()["worker_url"], "http://10.0.0.2:8001")

    def test_check_worker_checks_engine_and_reports_failure(self):
        with TestClient(self.app) as client:
            self.assertEqual(client.get("/check-worker").json(), {"status": "ok"})
            self.app.state.engine_client.check_health.side_effect = RuntimeError("dead")
            self.assertEqual(client.get("/check-worker").status_code, 503)
            self.assertEqual(self.app.state.engine_client.check_health.await_count, 2)


class WorkerLifecycleTests(unittest.IsolatedAsyncioTestCase):
    def args(self, **kwargs):
        return SimpleNamespace(**dict(
            leader_url="http://leader:8000", host="0.0.0.0", port=8001, **kwargs
        ))

    async def test_required_registration_payload(self):
        requests = []

        def respond(request):
            requests.append(request)
            return httpx.Response(200, json={
                "status": "registered", "worker_url": "http://worker:8001",
            })

        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            await register_with_leader(
                client, self.args(worker_url="http://worker:8001")
            )
        self.assertEqual(str(requests[0].url), "http://leader:8000/register-worker")
        self.assertIn(b'"worker_url":"http://worker:8001/"', requests[0].content)

    async def test_failed_or_invalid_registration_aborts(self):
        for code, data in ((503, {}), (200, {"status": "ok"})):
            async with httpx.AsyncClient(transport=httpx.MockTransport(
                lambda request: httpx.Response(code, json=data)
            )) as client:
                with self.assertRaisesRegex(
                    RuntimeError, "Required Kalypso registration"
                ):
                    await register_with_leader(client, self.args())

        app = FastAPI()
        app.state.args = self.args()
        with patch(
            "vllm.kalypso.workers.register_with_leader",
            side_effect=RuntimeError("offline"),
        ):
            with self.assertRaisesRegex(RuntimeError, "offline"):
                async with worker_lifespan(app):
                    self.fail("Startup must not succeed without registration")

    async def test_poll_detects_failure_and_recovery(self):
        worker = {"worker_url": "http://worker:8001"}
        replies = iter([
            httpx.Response(503), httpx.Response(200, json={"status": "ok"}),
        ])
        async with httpx.AsyncClient(transport=httpx.MockTransport(
            lambda request: next(replies)
        )) as client:
            await check_registered_worker(client, worker)
            self.assertEqual(worker["status"], "unhealthy")
            await check_registered_worker(client, worker)
            self.assertEqual(worker["status"], "healthy")
            self.assertIsNone(worker["last_error"])
            self.assertIsNotNone(worker["last_checked_at"])

    async def test_network_failure_blocks_registration_but_not_other_workers(self):
        def respond(request):
            if request.url.host == "offline":
                raise httpx.ConnectError("connection refused", request=request)
            return httpx.Response(200, json={"status": "ok"})

        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            args = self.args()
            args.leader_url = "http://offline:8000"
            with self.assertRaisesRegex(RuntimeError, "connection refused"):
                await register_with_leader(client, args)
            offline = {"worker_url": "http://offline:8001"}
            online = {"worker_url": "http://online:8001"}
            await asyncio.gather(
                check_registered_worker(client, offline),
                check_registered_worker(client, online),
            )
            self.assertEqual(offline["status"], "unhealthy")
            self.assertEqual(online["status"], "healthy")

    async def test_poll_interval_and_shutdown_cleanup(self):
        with patch(
            "vllm.kalypso.workers.asyncio.sleep", new_callable=AsyncMock
        ) as sleep:
            sleep.side_effect = asyncio.CancelledError
            with self.assertRaises(asyncio.CancelledError):
                await poll_workers(None, {})
            delay = sleep.call_args.args[0]
            self.assertGreater(delay, 4.9)
            self.assertLessEqual(delay, 5.0)
        app = FastAPI()
        app.state.args = SimpleNamespace(leader_url=None)
        async with worker_lifespan(app):
            tasks = [
                t for t in asyncio.all_tasks()
                if t.get_name() == "kalypso-worker-health"
            ]
            self.assertEqual(len(tasks), 1)
        self.assertTrue(tasks[0].done())


if __name__ == "__main__":
    unittest.main()
