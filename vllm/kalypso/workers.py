"""Kalypso worker discovery and leader-driven health checks."""

import asyncio
from contextlib import asynccontextmanager, suppress
from datetime import datetime, timezone

import httpx
from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from pydantic import AnyHttpUrl, BaseModel, Field, field_validator

from vllm.logger import init_logger

logger = init_logger(__name__)
POLL_INTERVAL = 5.0
REQUEST_TIMEOUT = 3.0
router = APIRouter()


class WorkerRegistration(BaseModel):
    worker_url: AnyHttpUrl | None = None
    port: int = Field(default=8000, ge=1, le=65535)
    scheme: str = "http"

    @field_validator("scheme")
    @classmethod
    def validate_scheme(cls, value):
        if value not in ("http", "https"):
            raise ValueError("scheme must be http or https")
        return value

    @field_validator("worker_url")
    @classmethod
    def validate_url(cls, value):
        if value is not None and (
            value.username or value.password or value.query or value.fragment
            or value.host in ("0.0.0.0", "[::]", "::")
        ):
            raise ValueError("worker_url must be a reachable HTTP(S) base URL")
        return value


def _host_url(scheme, host, port):
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    return f"{scheme}://{host}:{port}"


@router.post("/register-worker")
async def register_worker(body: WorkerRegistration, request: Request):
    # For wildcard listeners, use the source IP seen by the leader. An explicit
    # URL handles proxies, NAT, TLS termination, and different advertised ports.
    worker_url = (
        str(body.worker_url).rstrip("/") if body.worker_url
        else _host_url(body.scheme, request.client.host, body.port)
    )
    workers = request.app.state.kalypso_workers
    if worker_url not in workers:
        workers[worker_url] = {
            "worker_url": worker_url,
            "status": "registered",
            "last_checked_at": None,
            "last_error": None,
        }
    logger.info("[Kalypso leader] Registered worker %s", worker_url)
    return {"status": "registered", "worker_url": worker_url}


@router.get("/check-worker")
async def check_worker(request: Request):
    peer = request.client.host if request.client else "unknown"
    logger.info("[Kalypso worker] Health check received from %s", peer)
    try:
        await request.app.state.engine_client.check_health()
    except Exception as exc:
        logger.warning("[Kalypso worker] Health check FAILED: %s", exc)
        return JSONResponse({"status": "unhealthy"}, status_code=503)
    logger.info("[Kalypso worker] Health check OK")
    return {"status": "ok"}


async def check_registered_worker(client, worker):
    url = worker["worker_url"]
    try:
        response = await client.get(f"{url}/check-worker")
        response.raise_for_status()
        if response.json().get("status") != "ok":
            raise ValueError("worker did not report status=ok")
    except (httpx.HTTPError, ValueError, AttributeError) as exc:
        worker.update(status="unhealthy", last_error=f"{type(exc).__name__}: {exc}")
        logger.warning("[Kalypso leader] Health check FAILED for %s: %s", url, exc)
    else:
        worker.update(status="healthy", last_error=None)
        logger.info("[Kalypso leader] Health check OK for %s", url)
    worker["last_checked_at"] = datetime.now(timezone.utc).isoformat()


async def poll_workers(client, workers):
    while True:
        started = asyncio.get_running_loop().time()
        await asyncio.gather(*(
            check_registered_worker(client, worker)
            for worker in list(workers.values())
        ))
        elapsed = asyncio.get_running_loop().time() - started
        await asyncio.sleep(max(0, POLL_INTERVAL - elapsed))


async def register_with_leader(client, args):
    leader_url = str(AnyHttpUrl(args.leader_url)).rstrip("/")
    worker_url = getattr(args, "worker_url", None)
    scheme = "https" if getattr(args, "ssl_certfile", None) else "http"
    host = getattr(args, "host", None)
    if not worker_url and host not in (None, "", "0.0.0.0", "::"):
        worker_url = _host_url(scheme, host, args.port)
    body = WorkerRegistration(worker_url=worker_url, port=args.port, scheme=scheme)
    logger.info("[Kalypso worker] Registering with leader %s", leader_url)
    try:
        response = await client.post(
            f"{leader_url}/register-worker", json=body.model_dump(mode="json")
        )
        response.raise_for_status()
        data = response.json()
        if data.get("status") != "registered" or not data.get("worker_url"):
            raise ValueError("leader did not acknowledge registration")
    except (httpx.HTTPError, ValueError, AttributeError) as exc:
        raise RuntimeError(
            f"Required Kalypso registration with {leader_url} failed: {exc}"
        ) from exc
    logger.info("[Kalypso worker] Registered as %s", data["worker_url"])


@asynccontextmanager
async def worker_lifespan(app):
    """Registration must succeed before FastAPI completes worker startup."""
    app.state.kalypso_workers = {}
    async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT, trust_env=False) as client:
        args = app.state.args
        if getattr(args, "leader_url", None):
            await register_with_leader(client, args)
        task = asyncio.create_task(
            poll_workers(client, app.state.kalypso_workers),
            name="kalypso-worker-health",
        )
        try:
            yield
        finally:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task
