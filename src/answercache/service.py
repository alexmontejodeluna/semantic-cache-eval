"""An OpenAI-compatible proxy: put it in front of the model and point the application at it.

The application says who is asking with headers (X-Tenant, X-Audience, X-Documents, X-User). Without X-Tenant nothing is reused.
"""

from __future__ import annotations

import hashlib
import json
import random
import threading
import time
from collections import Counter

from fastapi import FastAPI, Header, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse, PlainTextResponse

from .cache import AnswerCache, Scope
from .text import content


def agree(a: str, b: str) -> bool:
    """Rough comparison for the audit: half of the words that matter are the same."""
    x, y = set(content(a)), set(content(b))
    return not (x | y) or len(x & y) / max(1, min(len(x), len(y))) >= 0.5


def cacheable(body: dict) -> str:
    """The question, or nothing when the answer depends on more than the question."""
    messages = body.get("messages") or []
    said = [m for m in messages if m.get("role") != "system"]
    if len(said) != 1 or said[0].get("role") != "user" or not isinstance(said[0].get("content"), str):
        return ""  # a conversation, a tool result or a picture
    if body.get("tools") or body.get("stream") or (body.get("n") or 1) != 1 or (body.get("temperature") or 0) > 0.5:
        return ""
    return said[0]["content"].strip()


def create_app(cache: AnswerCache, ask, audit: float = 0.0, draw=random.random):
    """`ask`: request body -> response body of the model. `audit`: share of the hits that are also asked to the model, to compare."""
    app = FastAPI(title="answercache", docs_url=None, redoc_url=None)
    count, seconds, lock = Counter(), Counter(), threading.Lock()

    def add(name: str, spent: float = 0.0) -> None:
        with lock:
            count[name] += 1
            seconds[name] += spent

    def answer(body: dict, scope: Scope | None, user: str) -> tuple[dict, dict]:
        question = cacheable(body)
        if scope is None or not question:
            add("bypass")
            return ask(body), {"X-Answer-Cache": "bypass"}
        start = time.perf_counter()
        found = cache.find(question, scope, user)
        head = {"X-Answer-Cache": "miss", "X-Answer-Cache-Why": ",".join(found.why), "X-Answer-Cache-Similarity": f"{found.similarity:.3f}"}
        if found.answer is None:
            add("miss", time.perf_counter() - start)
            for why in found.why:
                add("miss: " + why)
            out = ask(body)
            text = ((out.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
            if (out.get("choices") or [{}])[0].get("finish_reason") in (None, "stop"):  # an answer cut short is not kept
                cache.store(question, text, scope, user)
            return out, head
        add("hit", time.perf_counter() - start)
        head |= {"X-Answer-Cache": "hit", "X-Answer-Cache-Id": str(found.id)}
        if audit and draw() < audit:
            out = ask(body)
            fresh = ((out.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
            add("audit" if agree(fresh, found.answer) else "audit: different")
            return out, head | {"X-Answer-Cache": "audit"}
        return {
            "id": f"cache-{found.id}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": body.get("model", ""),
            "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": found.answer}}],
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        }, head

    @app.post("/v1/chat/completions")
    async def chat(
        request: Request,
        x_tenant: str = Header(""),
        x_audience: str = Header("public"),
        x_documents: str = Header(""),
        x_user: str = Header(""),
        x_answer_cache: str = Header(""),
    ):
        body = await request.json()
        system = [m for m in body.get("messages") or [] if m.get("role") == "system"]
        assistant = hashlib.sha256(
            json.dumps([body.get("model"), system, body.get("temperature"), body.get("max_tokens"), body.get("response_format")], sort_keys=True).encode()
        ).hexdigest()
        scope = Scope(x_tenant, x_audience, x_documents, assistant) if x_tenant and x_answer_cache != "bypass" else None
        out, head = await run_in_threadpool(answer, body, scope, x_user)
        return JSONResponse(out, headers=head)

    @app.delete("/answers/{id}")
    def wrong(id: int):
        return {"forgotten": cache.forget(id)}

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.get("/metrics", response_class=PlainTextResponse)
    def metrics():
        lines = ["# TYPE answercache_requests_total counter"]
        lines += [f'answercache_requests_total{{result="{k}"}} {v}' for k, v in sorted(count.items())]
        lines += ["# TYPE answercache_lookup_seconds_total counter"]
        lines += [f'answercache_lookup_seconds_total{{result="{k}"}} {seconds[k]:.6f}' for k in ("hit", "miss")]
        return "\n".join(lines) + "\n"

    return app
