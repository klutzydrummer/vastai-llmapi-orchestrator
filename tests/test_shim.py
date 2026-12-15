#!/usr/bin/env python3
"""Shim tests against a fake Vast autoscaler + fake PyWorker, using the real
vastai SDK client. Run: python3 tests/test_shim.py (needs vastai, aiohttp)."""

import asyncio
import json
import os
import sys
import time

from aiohttp import ClientSession, web

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "shim"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "worker"))
import pyworker_worker  # noqa: E402
import shim as shim_mod  # noqa: E402
from vastai import CoroutineServerless  # noqa: E402
from vastai.serverless.client.endpoint import Endpoint  # noqa: E402

FAKE_PORT, SHIM_PORT = 18601, 18602
FAKE = f"http://127.0.0.1:{FAKE_PORT}"


class Fake:
    """Autoscaler (/route/) and worker (/v1/...) in one server."""

    def __init__(self):
        self.ready_at = 0.0          # route returns no worker until this time
        self.worker_status = 200
        self.received = []
        self.costs = []              # cost of every /route/ call
        self.paths = []              # path of every request the worker got
        self.workers = []            # get_endpoint_workers answer
        self.hold_event = None       # optional asyncio.Event to pause worker response in flight

    async def route(self, request):
        body = await request.json()
        self.costs.append(body.get("cost"))
        if time.time() < self.ready_at:
            return web.json_response({"request_idx": 7})
        return web.json_response({"request_idx": 7, "url": FAKE, "signature": "x", "reqnum": 1})

    async def endpoint_workers(self, request):
        return web.json_response(self.workers)

    async def worker(self, request):
        body = await request.json()
        assert "auth_data" in body and "payload" in body, body
        payload = body["payload"]
        self.received.append(payload)
        self.paths.append(request.path)
        if self.hold_event is not None:
            await self.hold_event.wait()
        if self.worker_status != 200:
            return web.json_response({"error": {"message": "worker exploded"}}, status=self.worker_status)
        if request.path == "/orch/info":
            return web.json_response({"chat": {"slots": 2, "ctx_per_slot": 16384, "ctx_total": 32768}})
        if request.path == "/v1/embeddings":
            n = len(payload["input"]) if isinstance(payload["input"], list) else 1
            return web.json_response({"object": "list", "model": payload["model"], "data": [
                {"object": "embedding", "index": i, "embedding": [0.1, 0.2]} for i in range(n)]})
        if payload.get("stream"):
            resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await resp.prepare(request)
            for word in ("Hello", " there"):
                chunk = {"choices": [{"delta": {"content": word}, "index": 0}]}
                await resp.write(f"data: {json.dumps(chunk)}\n\n".encode())
            await resp.write(b"data: [DONE]\n\n")
            return resp
        return web.json_response({"choices": [{"message": {"role": "assistant", "content": "Hello there"}}]})


async def make_shim(vast_client=None, **overrides):
    cfg = shim_mod.Config(vast_api_key="k", endpoint_name="ep", served_model_name="waifu",
                          port=SHIM_PORT, keepalive_interval=0.5, request_timeout=8,
                          fast_fail_window=0.3, max_retries=2)
    for k, v in overrides.items():
        setattr(cfg, k, v)
    client = CoroutineServerless(api_key="k", autoscaler_url=FAKE, max_poll_interval=0.5)

    async def no_ssl():
        return None
    client.get_ssl_context = no_ssl
    await client.__aenter__()
    ep = Endpoint(client, name="ep", id=1, api_key="k")
    s = shim_mod.Shim(cfg, client=client, endpoint=ep, vast_client=vast_client)
    runner = web.AppRunner(shim_mod.make_app(s))
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", SHIM_PORT).start()
    return s, runner


PASSED = []


def ok(name):
    PASSED.append(name)
    print(f"PASS  {name}")


async def main():
    fake = Fake()
    app = web.Application(client_max_size=64 * 1024 * 1024)
    app.router.add_post("/route/", fake.route)
    app.router.add_post("/v1/chat/completions", fake.worker)
    app.router.add_post("/v1/completions", fake.worker)
    app.router.add_post("/v1/embeddings", fake.worker)
    app.router.add_post("/orch/info", fake.worker)
    app.router.add_post("/get_endpoint_workers/", fake.endpoint_workers)
    frunner = web.AppRunner(app)
    await frunner.setup()
    await web.TCPSite(frunner, "127.0.0.1", FAKE_PORT).start()

    base = f"http://127.0.0.1:{SHIM_PORT}"
    s, runner = await make_shim()
    async with ClientSession() as http:
        # /v1/models never touches the autoscaler
        async with http.get(base + "/v1/models") as r:
            d = await r.json()
            assert r.status == 200 and d["data"][0]["id"] == "waifu"
        ok("/v1/models answered locally")

        # no embedding model configured: /v1/embeddings is refused without waking a GPU
        n0 = len(fake.received)
        async with http.post(base + "/v1/embeddings", json={"input": "hi"}) as r:
            assert r.status == 404 and len(fake.received) == n0, r.status
        ok("/v1/embeddings refused when no embedding model is set")

        # non-streaming during a cold start: whitespace keepalive, valid JSON at the end
        fake.ready_at = time.time() + 2.5
        t0 = time.time()
        async with http.post(base + "/v1/chat/completions", json={
                "model": "whatever", "max_tokens": 50,
                "messages": [{"role": "user", "content": "hi"}]}) as r:
            raw = await r.read()
        assert r.status == 200, raw
        assert raw.startswith(b" "), raw[:20]
        assert json.loads(raw)["choices"][0]["message"]["content"] == "Hello there"
        assert time.time() - t0 >= 2.0
        assert fake.received[-1]["model"] == "waifu"
        ok("non-streaming waits through a cold start with keepalives")

        # streaming during a cold start: SSE comments, then chunks, then [DONE]
        fake.ready_at = time.time() + 1.5
        async with http.post(base + "/v1/chat/completions", json={
                "stream": True, "messages": [{"role": "user", "content": "hi"}]}) as r:
            text = (await r.read()).decode()
        assert r.headers["Content-Type"].startswith("text/event-stream")
        assert ": waiting for a GPU worker" in text, text
        events = [json.loads(l[6:]) for l in text.splitlines() if l.startswith("data: {")]
        assert "".join(e["choices"][0]["delta"]["content"] for e in events) == "Hello there"
        assert text.rstrip().endswith("data: [DONE]")
        ok("streaming waits through a cold start and relays chunks")

        # image payloads pass through untouched (and big bodies are accepted)
        img = "data:image/png;base64," + "A" * 3_000_000
        async with http.post(base + "/v1/chat/completions", json={"messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": img}}, {"type": "text", "text": "?"}]}]}) as r:
            await r.read()
        assert fake.received[-1]["messages"][0]["content"][0]["image_url"]["url"] == img
        ok("image payload forwarded intact")

        # worker error returned fast -> real status code, not a 200
        fake.ready_at = 0
        fake.worker_status = 400
        async with http.post(base + "/v1/chat/completions", json={"messages": []}) as r:
            d = await r.json()
            assert r.status == 400, (r.status, d)
            assert "worker exploded" in json.dumps(d)
        ok("immediate worker error keeps its status code")

        # worker 5xx is retried a bounded number of times, then surfaced
        fake.worker_status = 500
        n0 = len(fake.received)
        t0 = time.time()
        async with http.post(base + "/v1/chat/completions", json={"messages": []}) as r:
            raw = await r.read()
        assert len(fake.received) - n0 <= 3, len(fake.received) - n0
        assert time.time() - t0 < 8
        assert b"worker exploded" in raw
        ok("5xx retries are bounded")
        fake.worker_status = 200

        # no worker ever becomes ready -> timeout error, streamed as an SSE error event
        fake.ready_at = time.time() + 999
        async with http.post(base + "/v1/chat/completions", json={
                "stream": True, "messages": []}) as r:
            text = (await r.read()).decode()
        assert "no worker became ready" in text and text.rstrip().endswith("data: [DONE]"), text
        ok("cold-start timeout reported to the client")
        fake.ready_at = 0

    await runner.cleanup()

    # embeddings, with an embedding model configured
    s, runner = await make_shim(embed_model_name="qwen3-embed")
    async with ClientSession() as http:
        async with http.get(base + "/v1/models") as r:
            ids = [m["id"] for m in (await r.json())["data"]]
        assert ids == ["waifu", "qwen3-embed"], ids
        async with http.post(base + "/v1/embeddings", json={
                "model": "text-embedding-3-small", "input": ["a", "b"], "stream": True}) as r:
            raw = await r.read()
        assert r.status == 200, raw
        d = json.loads(raw)
        assert len(d["data"]) == 2 and d["data"][1]["embedding"] == [0.1, 0.2], d
        assert fake.received[-1]["model"] == "qwen3-embed" and "stream" not in fake.received[-1]
        assert s._cost({"input": "x" * 400}) == 100
        # /wake uses the embedding model, leaving the chat model's slots alone
        n0 = len(fake.received)
        async with http.post(base + "/wake") as r:
            assert r.status == 202
        for _ in range(20):
            if len(fake.received) > n0:
                break
            await asyncio.sleep(0.1)
        assert fake.received[n0:] == [{"model": "qwen3-embed", "input": "hi"}], fake.received[n0:]
    ok("/v1/embeddings reaches the worker with the embedding model's name")
    await runner.cleanup()

    # Release rule: every kind of client work goes through the router with a
    # cost above zero, and the worker reports the same number as load.
    table = [
        {"input": "x" * 400}, {"input": ["ab", "cd", "e" * 4000]}, {"input": ""}, {"input": [1, 2]},
        {"messages": [{"role": "user", "content": "hi"}]},                     # no limit named
        {"messages": [], "max_tokens": 300}, {"messages": [], "max_tokens": 0},
        {"messages": [], "max_tokens": -1}, {"messages": [], "max_tokens": True},
        {"messages": [], "max_completion_tokens": 77}, {"prompt": "hi", "n_predict": 9},
        {"prompt": "hi", "max_tokens": "200"}, {"prompt": "hi", "max_tokens": 0.5},
    ]
    for body in table:
        w, c = pyworker_worker.request_workload(body), shim_mod.request_cost(body)
        assert w >= 1 and c >= 1 and int(w) == c, (body, w, c)
    assert shim_mod.request_cost({"messages": []}) == pyworker_worker.DEFAULT_WORKLOAD == shim_mod.DEFAULT_COST
    assert pyworker_worker.request_workload({"messages": [], "max_tokens": 64}) == 64
    ok("shim routing cost and worker load agree, and are never zero")

    s, runner = await make_shim(embed_model_name="qwen3-embed")
    async with ClientSession() as http:
        fake.costs.clear()
        fake.paths.clear()
        async with http.post(base + "/v1/embeddings", json={"input": "a short query"}) as r:
            await r.read()
        async with http.post(base + "/v1/chat/completions", json={
                "stream": True, "messages": [{"role": "user", "content": "hi"}]}) as r:
            await r.read()
        async with http.post(base + "/v1/completions", json={"prompt": "hi"}) as r:
            await r.read()
        assert fake.paths == ["/v1/embeddings", "/v1/chat/completions", "/v1/completions"], fake.paths
        assert fake.costs == [3, 512, 512], fake.costs
    ok("embedding, chat and completion requests all reach Vast's router with a load")
    await runner.cleanup()

    # status page: never sends anything to a worker; values come from the
    # worker right after client work, while one is listed as running
    cache = os.path.join(os.environ.get("TMPDIR", "/tmp"), f"shim-info-{os.getpid()}.json")
    s, runner = await make_shim(info_cache=cache, info_min_interval=0.2)
    async with ClientSession() as http:
        async with http.get(base + "/") as r:
            html = await r.text()
        assert r.status == 200 and "Copy all" in html and "info.json" in html
        async with http.get(base + "/v1/info") as r:   # for a proxy that only passes /v1/*
            assert r.status == 200 and await r.text() == html
        fake.workers = []
        fake.costs.clear()
        fake.paths.clear()
        async with http.get(base + "/info.json") as r:
            d = await r.json()
        assert d["live"] is None and not d["live_fresh"] and not fake.costs, d
        assert d["models"] == {"chat": "waifu", "embedding": None} and d["api_key_required"] is False
        ok("status page with no worker running asks no worker")
        fake.workers = [{"id": 5, "status": "running"}]
        for _ in range(5):
            async with http.get(base + "/info.json") as r:
                d = await r.json()
        assert not fake.costs and d["live"] is None and d["workers"][0]["status"] == "running", (fake.costs, d)
        ok("status page never sends a request to a running worker (it would count as activity)")
        async with http.post(base + "/v1/chat/completions", json={"messages": [], "max_tokens": 5}) as r:
            await r.read()
        for _ in range(30):
            if "/orch/info" in fake.paths:
                break
            await asyncio.sleep(0.1)
        assert fake.paths == ["/v1/chat/completions", "/orch/info"] and fake.costs == [5, 1], (fake.paths, fake.costs)
        for _ in range(30):
            if s._info is not None:
                break
            await asyncio.sleep(0.05)
        async with http.get(base + "/info.json") as r:
            d = await r.json()
        assert d["live_fresh"] and d["live"]["chat"]["ctx_per_slot"] == 16384 and os.path.exists(cache), d
        ok("worker info is refreshed right after client work")
        # Vast Serverless autoscaler reports warm ready workers as "idle" (or "ready"/"working").
        fake.workers = [{"id": 5, "status": "idle"}]
        fake.costs.clear()
        fake.paths.clear()
        s._info = None
        await asyncio.sleep(0.3)
        async with http.post(base + "/v1/chat/completions", json={"messages": [], "max_tokens": 5}) as r:
            await r.read()
        for _ in range(30):
            if "/orch/info" in fake.paths:
                break
            await asyncio.sleep(0.1)
        assert fake.paths == ["/v1/chat/completions", "/orch/info"], fake.paths
        for _ in range(30):
            if s._info is not None:
                break
            await asyncio.sleep(0.05)
        async with http.get(base + "/info.json") as r:
            d = await r.json()
        assert d["live_fresh"] and d["live"]["chat"]["ctx_per_slot"] == 16384, d
        ok("worker info is refreshed and live_fresh is true when autoscaler reports idle")
        # Stopped worker must NOT trigger an info refresh or report live_fresh.
        fake.workers = [{"id": 5, "status": "stopped"}]
        fake.costs.clear()
        fake.paths.clear()
        await asyncio.sleep(0.3)
        async with http.post(base + "/v1/chat/completions", json={"messages": [], "max_tokens": 5}) as r:
            await r.read()
        await asyncio.sleep(0.5)
        assert fake.paths == ["/v1/chat/completions"] and len(fake.costs) == 1, (fake.paths, fake.costs)
        async with http.get(base + "/info.json") as r:
            d = await r.json()
        assert not d["live_fresh"], d
        ok("info refresh skipped and live_fresh is false when worker is stopped")
        # A finished request while no worker is listed running: no info
        # request, since a routed one would start a worker.
        fake.workers = []
        fake.costs.clear()
        fake.paths.clear()
        await asyncio.sleep(0.3)
        async with http.post(base + "/v1/chat/completions", json={"messages": [], "max_tokens": 5}) as r:
            await r.read()
        await asyncio.sleep(0.5)
        assert fake.paths == ["/v1/chat/completions"] and len(fake.costs) == 1, (fake.paths, fake.costs)
        ok("info refresh skipped when no worker is listed running")
    await runner.cleanup()
    s, runner = await make_shim(info_cache=cache)
    fake.workers = []
    async with ClientSession() as http:
        async with http.get(base + "/info.json") as r:
            d = await r.json()
        assert not d["live_fresh"] and d["live"]["chat"]["slots"] == 2 and d["live_at"], d
    ok("status page shows the last answer, with its age, once the worker is gone")
    os.remove(cache)
    await runner.cleanup()

    # auth
    s, runner = await make_shim(shim_api_key="secret")
    async with ClientSession() as http:
        async with http.get(base + "/v1/models") as r:
            assert r.status == 401
        async with http.get(base + "/v1/models", headers={"Authorization": "Bearer secret"}) as r:
            assert r.status == 200
        async with http.get(base + "/info.json") as r:
            assert r.status == 401
        async with http.get(base + "/info") as r:
            assert r.status == 200   # the page has no data of its own; it asks for the key
        async with http.get(base + "/v1/info.json") as r:
            assert r.status == 401
        async with http.get(base + "/v1/info.json", headers={"Authorization": "Bearer secret"}) as r:
            assert r.status == 200 and "models" in await r.json()
    ok("SHIM_API_KEY enforced")
    await runner.cleanup()

    # paused endpoint detection, fast-fail on completions, and resume on POST /wake
    class FakeVast:
        def __init__(self, state="stopped", fail_update=False):
            self.state = state
            self.fail_update = fail_update
            self.updates = []

        def show_endpoints(self):
            return [{
                "id": 48989,
                "endpoint_name": "ep",
                "endpoint_state": self.state,
                "max_workers": 1,
                "cold_workers": 1,
                "min_load": 0,
                "target_util": 0.9,
                "cold_mult": 1.5,
                "inactivity_timeout": 600,
            }]

        def update_endpoint(self, ep_id, **kwargs):
            if self.fail_update:
                raise RuntimeError("vast API unavailable")
            self.updates.append((ep_id, kwargs))
            self.state = kwargs["endpoint_state"]
            return {"success": True}

    fake_vast = FakeVast(state="stopped")
    fake.workers = [{"id": 7, "status": "exited"}]
    fake.paths.clear()
    fake.ready_at = time.time() + 0.8
    s, runner = await make_shim(vast_client=fake_vast, endpoint_state_ttl=0.01)
    async with ClientSession() as http:
        async with http.get(base + "/info.json") as r:
            d = await r.json()
        assert d["paused"] is True and d["endpoint_state"] == "stopped" and d["state"] == "paused" and not d["live_fresh"], d
        async with http.get(base + "/status") as r:
            d = await r.json()
        assert d["paused"] is True and d["endpoint_state"] == "stopped" and d["state"] == "paused", d
        ok("paused endpoint reported in /info.json and /status")

        # Completions fail fast with 503 endpoint_paused without queueing on autoscaler
        async with http.post(base + "/v1/chat/completions", json={"messages": [{"role": "user", "content": "hi"}]}) as r:
            assert r.status == 503, r.status
            err = await r.json()
        assert err["error"]["code"] == "endpoint_paused" and "paused" in err["error"]["message"].lower(), err
        assert fake.paths == [], fake.paths
        ok("chat completions fail fast with 503 when endpoint is paused")

        # POST /wake resumes paused endpoint preserving limits, transitions state -> waking, and dispatches wake
        async with http.post(base + "/wake") as r:
            assert r.status == 202, r.status
            w = await r.json()
        assert w["ok"] is True and w["resumed"] is True and w["endpoint_state"] == "active" and w["state"] == "waking", w
        assert len(fake_vast.updates) == 1, fake_vast.updates
        ep_id, upd = fake_vast.updates[0]
        assert ep_id == 48989 and upd["endpoint_state"] == "active" and upd["max_workers"] == 1 and upd["inactivity_timeout"] == 600, (ep_id, upd)
        async with http.get(base + "/info.json") as r:
            d = await r.json()
        assert d["paused"] is False and d["endpoint_state"] == "active" and d["state"] == "waking", d
        for _ in range(30):
            if "/v1/completions" in fake.paths:
                break
            await asyncio.sleep(0.05)
        assert "/v1/completions" in fake.paths, fake.paths
        ok("POST /wake resumes paused endpoint with preserved limits and triggers wake")

        # Once active, chat completions proceed normally
        fake.ready_at = 0.0
        fake.workers = [{"id": 7, "status": "idle"}]
        async with http.post(base + "/v1/chat/completions", json={"messages": [{"role": "user", "content": "hi"}]}) as r:
            assert r.status == 200, r.status
        async with http.get(base + "/info.json") as r:
            d = await r.json()
        assert d["state"] == "ready" and d["paused"] is False, d
        ok("resumed endpoint serves chat completions and reports ready")
    await runner.cleanup()

    # POST /wake reports 502 if Vast API fails while resuming paused endpoint
    bad_vast = FakeVast(state="stopped", fail_update=True)
    s, runner = await make_shim(vast_client=bad_vast, endpoint_state_ttl=0.01)
    async with ClientSession() as http:
        async with http.post(base + "/wake") as r:
            assert r.status == 502, r.status
            w = await r.json()
        assert w["ok"] is False and "resume" in w["error"].lower(), w
    ok("POST /wake returns 502 when Vast resume fails")
    await runner.cleanup()

    # Activity tracking, external client cooldown, draining, and POST /sleep
    sleep_vast = FakeVast(state="active")
    fake.workers = [{"id": 7, "status": "idle"}]
    fake.ready_at = 0.0
    fake.hold_event = None
    s, runner = await make_shim(vast_client=sleep_vast, endpoint_state_ttl=0.01, external_client_cooldown=300.0)
    async with ClientSession() as http:
        # 1. External client (no X-Client-App header -> "external") + limelight client tracked independently
        async with http.post(base + "/v1/chat/completions", json={"messages": [{"role": "user", "content": "st"}]}) as r:
            assert r.status == 200
            await r.read()
        async with http.post(
            base + "/v1/chat/completions",
            headers={"X-Client-App": "limelight"},
            json={"messages": [{"role": "user", "content": "ll"}]},
        ) as r:
            assert r.status == 200
            await r.read()
        async with http.get(base + "/status") as r:
            st = await r.json()
        assert st["active_requests"] == 0 and st["draining"] is False, st
        assert st["last_request_client"] == "limelight", st
        assert "external" in st["recent_clients"] and "limelight" in st["recent_clients"], st
        ok("request tracking records recent_clients for both external and limelight")

        # 2. Non-forced sleep from limelight blocked with 409 because external client was active within cooldown
        async with http.post(base + "/sleep", json={"client_app": "limelight"}) as r:
            assert r.status == 409, r.status
            err = await r.json()
        assert err["error"] == "external_client_active" and err["clients"][0]["client"] == "external", err
        assert sleep_vast.state == "active"
        ok("POST /sleep returns 409 when external client is within cooldown")

        # 3. Forced sleep succeeds and pauses endpoint preserving limits
        async with http.post(base + "/sleep", json={"client_app": "limelight", "force": True}) as r:
            assert r.status == 200, r.status
            res = await r.json()
        assert res["ok"] is True and res["state"] == "paused" and res["already_paused"] is False, res
        assert sleep_vast.state == "stopped" and sleep_vast.updates[-1][1]["max_workers"] == 1
        # Idempotent when already paused
        async with http.post(base + "/sleep", json={"client_app": "limelight"}) as r:
            assert r.status == 200
            res = await r.json()
        assert res["already_paused"] is True and res["state"] == "paused", res
        ok("POST /sleep pauses endpoint preserving limits and is idempotent")

        # 4. Resume, then verify drain waits for in-flight request before pausing
        sleep_vast.state = "active"
        s._ep_meta = None
        s._client_last_seen.pop("external", None)
        gate = asyncio.Event()
        fake.hold_event = gate

        async def _inflight():
            async with http.post(
                base + "/v1/chat/completions",
                headers={"X-Client-App": "limelight"},
                json={"messages": [{"role": "user", "content": "slow"}]},
            ) as resp:
                return resp.status, await resp.read()

        req_task = asyncio.create_task(_inflight())
        for _ in range(40):
            if s._active_requests == 1:
                break
            await asyncio.sleep(0.05)
        assert s._active_requests == 1, s._active_requests

        # drain=False & force=False rejects with 409 requests_inflight
        async with http.post(base + "/sleep", json={"client_app": "limelight", "drain": False}) as r:
            assert r.status == 409, r.status
            err = await r.json()
        assert err["error"] == "requests_inflight" and err["active_requests"] == 1, err

        # drain=True returns 202 draining and pauses once request finishes
        async with http.post(base + "/sleep", json={"client_app": "limelight", "drain": True}) as r:
            assert r.status == 202, r.status
            res = await r.json()
        assert res["state"] == "draining" and res["active_requests"] == 1, res
        async with http.get(base + "/status") as r:
            st = await r.json()
        assert st["state"] == "draining" and st["draining"] is True and st["active_requests"] == 1, st

        # Release the in-flight request -> drain completes -> endpoint pauses
        gate.set()
        status_code, _ = await req_task
        assert status_code == 200
        for _ in range(40):
            if sleep_vast.state == "stopped":
                break
            await asyncio.sleep(0.05)
        assert sleep_vast.state == "stopped" and s._sleep_draining is False, (sleep_vast.state, s._sleep_draining)
        ok("POST /sleep drains in-flight request before pausing endpoint")

        # 5. POST /sleep/cancel aborts a pending drain cleanly
        sleep_vast.state = "active"
        s._ep_meta = None
        gate2 = asyncio.Event()
        fake.hold_event = gate2
        req_task2 = asyncio.create_task(_inflight())
        for _ in range(40):
            if s._active_requests == 1:
                break
            await asyncio.sleep(0.05)
        async with http.post(base + "/sleep", json={"client_app": "limelight", "drain": True}) as r:
            assert r.status == 202
        async with http.post(base + "/sleep/cancel") as r:
            assert r.status == 200
            cres = await r.json()
        assert cres["cancelled"] is True and cres["draining"] is False, cres
        gate2.set()
        await req_task2
        await asyncio.sleep(0.15)
        assert sleep_vast.state == "active", sleep_vast.state
        fake.hold_event = None
        ok("POST /sleep/cancel aborts drain and keeps endpoint active")
    await runner.cleanup()

    # parse_boot_logs + workers cache 429 stale fallback + live boot telemetry in /info.json
    parsed = shim_mod.parse_boot_logs(
        "\n".join([
            "[00:52:31] [boot] boot start (orch ref abc)",
            "[00:52:44] [fetch] 33.0 GiB to download, budget DOWNLOAD_MAX_S=3600s",
            "[00:52:44] [fetch] repo@rev:Model.strata — 21.08 GiB, sha256 deadbeef",
            "[00:53:14] [fetch] Model.strata: 17.96/21.08 GiB (85%), 642.9 MB/s, ~0 min left",
        ]),
        status_msg="success, running image",
        worker_id=65924808,
        worker_status="model_loading",
        gpu_name="RTX PRO 4000",
        dph_total=0.262,
    )
    assert parsed["phase"] == "downloading", parsed
    assert parsed["download"]["file_pct"] == 85, parsed
    assert parsed["download"]["overall_pct"] == 54, parsed
    assert parsed["download"]["speed_mb_s"] == 642.9, parsed

    crash_parsed = shim_mod.parse_boot_logs(
        "\n".join([
            "[01:01:00] [boot] boot start (orch ref abc)",
            "[01:02:01] [boot] ORCH_FATAL: smoke test failed",
            "[01:02:11] [boot] boot start (orch ref abc)",
            "[01:02:13] [fetch] Model.strata: already verified, skipping",
        ]),
        worker_id=65925665,
        worker_status="model_loading",
    )
    assert crash_parsed["restarts"] == 2 and "ORCH_FATAL" in (crash_parsed["fatal_error"] or ""), crash_parsed
    ok("parse_boot_logs extracts download %, speed, ETA, restarts, and ORCH_FATAL")

    class BootVast(FakeVast):
        def show_instance(self, id=None):
            return {"status_msg": "success, running image", "gpu_name": "RTX PRO 4000", "dph_total": 0.262}

        def logs(self, iid, tail="200"):
            return (
                "[00:52:31] [boot] boot start\n"
                "[00:52:44] [fetch] 33.0 GiB to download\n"
                "[00:52:44] [fetch] repo@rev:Model.strata — 21.08 GiB, sha256 deadbeef\n"
                "[00:53:14] [fetch] Model.strata: 16.5/21.08 GiB (78%), 500.0 MB/s, ~1 min left\n"
            )

    fake.workers = [{"id": 999, "status": "model_loading", "reqs_working": 0}]
    s, runner = await make_shim(vast_client=BootVast(state="active"), workers_cache_ttl=0.05, boot_log_ttl=0.05)
    async with ClientSession() as http:
        async with http.get(base + "/info.json") as r:
            info = await r.json()
        assert info["state"] == "waking" and info["boot"]["phase"] == "downloading", info
        assert info["boot"]["download"]["file_pct"] == 78 and info["boot"]["gpu_name"] == "RTX PRO 4000", info

        # Simulate Vast HTTP 429 on next poll: cached worker must be preserved (workers_stale=True)
        orig_get = s.client.get_endpoint_workers
        async def _rate_limited(_ep):
            raise RuntimeError("HTTP 429 - API requests too frequent")
        s.client.get_endpoint_workers = _rate_limited
        await asyncio.sleep(0.06)
        async with http.get(base + "/info.json") as r:
            info2 = await r.json()
        s.client.get_endpoint_workers = orig_get
        assert info2["state"] == "waking" and info2.get("workers_stale") is True and len(info2["workers"]) == 1, info2
        assert "429" in info2.get("workers_error", ""), info2
    ok("/info.json exposes live boot progress and preserves cached workers on HTTP 429")
    await runner.cleanup()

    await frunner.cleanup()
    print(f"---- {len(PASSED)} passed")


if __name__ == "__main__":
    asyncio.run(main())
