# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from urllib.parse import ParseResult, SplitResult

import httpx
from fastapi import Request

from vllm.kalypso import op_usage

from .executor import CompletionResult
from .vllm_executor import VLLMExecutor


class RemoteExecutor(VLLMExecutor):
    """Call a remote vLLM's completion endpoints using virtual pinning.

    The caller supplies a parsed server URL, optionally ending in /v1, and
    the model name served by that endpoint. Call aclose() when finished;
    an injected HTTP client remains owned by the caller.
    """

    def __init__(
        self,
        model: str,
        url: ParseResult | SplitResult | httpx.URL,
        *,
        client: httpx.AsyncClient | None = None,
    ):
        super().__init__(model)
        if isinstance(url, (ParseResult, SplitResult)):
            url = httpx.URL(url.geturl())
        elif not isinstance(url, httpx.URL):
            raise TypeError("RemoteExecutor requires an already parsed URL")
        if (
            url.scheme not in ("http", "https")
            or not url.host
            or url.query
            or url.fragment
        ):
            raise ValueError("RemoteExecutor requires an absolute HTTP(S) server URL")
        path = url.path.rstrip("/")
        if not path.endswith("/v1"):
            path += "/v1"
        self.base_url = url.copy_with(path=path + "/")
        self._owns_client = client is None
        self._client = (
            client
            if client is not None
            else httpx.AsyncClient(timeout=httpx.Timeout(None, connect=10.0))
        )

    async def _complete(
        self,
        raw_request: Request,
        prompt,
        max_tokens: int,
        pin: bool,
        priority: int,
        *,
        chat: bool,
    ) -> CompletionResult:
        if pin:
            raise NotImplementedError("RemoteExecutor supports virtual pinning only")
        build = self._build_chat_request if chat else self._build_request
        request = build(prompt, max_tokens, pin, priority)
        endpoint = "chat/completions" if chat else "completions"
        authorization = raw_request.headers.get("authorization")
        response = await self._client.post(
            self.base_url.join(endpoint),
            json=request.model_dump(mode="json", exclude_none=True, exclude_unset=True),
            headers={"Authorization": authorization} if authorization else {},
        )
        response.raise_for_status()
        data = response.json()
        op_usage.record(data.get("usage"))
        choice = data["choices"][0]
        return CompletionResult(
            text=choice["message"]["content"] if chat else choice["text"],
            request_id=data["id"],
            finish_reason=choice.get("finish_reason", ""),
        )

    async def complete(
        self,
        *,
        raw_request: Request,
        prompt,
        max_tokens: int,
        pin: bool = False,
        priority: int = 0,
    ) -> CompletionResult:
        return await self._complete(
            raw_request, prompt, max_tokens, pin, priority, chat=False
        )

    async def chatcomplete(
        self,
        raw_request: Request,
        prompt,
        max_tokens: int,
        pin: bool = False,
        priority: int = 0,
    ) -> CompletionResult:
        return await self._complete(
            raw_request, prompt, max_tokens, pin, priority, chat=True
        )

    async def unpin(self, raw_request: Request, request_id: str):
        raise NotImplementedError("RemoteExecutor does not support unpin")

    async def abort(self, raw_request: Request, request_id: str):
        raise NotImplementedError("RemoteExecutor does not support abort")

    async def aclose(self):
        if self._owns_client:
            await self._client.aclose()
