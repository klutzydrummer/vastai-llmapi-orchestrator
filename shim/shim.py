#!/usr/bin/env python3
"""OpenAI-compatible front door for a Vast.ai Serverless endpoint.

Point SillyTavern (or anything OpenAI-compatible) at this instead of a fixed
GPU box. Each request is routed through Vast's autoscaler; when no worker is
running, the request waits while one starts, and the connection is kept alive
in the meantime (SSE comments for streaming, leading whitespace for plain JSON)
so clients don't time out during a cold start.

Endpoints:
  POST /v1/chat/completions, /v1/completions   proxied to a worker
  POST /v1/embeddings                          proxied to a worker (when
                                               EMBED_MODEL_NAME is set)
  GET  /v1/models                              answered locally, never wakes a GPU
  POST /wake                                   start a worker ahead of use
  GET  /status                                 worker states from the autoscaler
  GET  /, /info                                status page for people: URL, model,
                                               slots, context per slot, with copy
                                               buttons (shim/status.html)
  GET  /info.json                              what that page shows, from the
                                               worker's last answer; never asks
                                               a worker itself
  GET  /health                                 the shim itself
  /v1/info, /v1/info.json, /v1/status,         the same, for a proxy that only
  POST /v1/wake                                passes /v1/* to the shim

Release rule (README, "When a worker is released"): a worker is kept while
client work is in flight and for inactivity_timeout after it, and only client
work counts. Client work is a chat, completion or embedding request, streamed
or not, or POST /wake; each goes through Vast's router with a cost from
request_cost(), the same numbers the worker reports as load. Nothing else the
shim answers (/v1/models, /status, the status page, /health) sends anything
to a worker, so leaving the status page open never keeps a GPU billing. The
worker's /orch/info is asked only right after client work succeeded, while a
worker is listed as running (_refresh_info).

Configuration is by environment variable; see config.example.env.
"""

import asyncio
import json
import logging
import os
import re
import time
from dataclasses import asdict, dataclass

from aiohttp import web

try:
    from budget import SpendTracker
except ImportError:
    from .budget import SpendTracker

log = logging.getLogger("shim")


def _env_bool(name, default):
    return os.environ.get(name, str(int(default))).strip().lower() in ("1", "true", "yes", "on")


DEFAULT_COST = 512   # a generation request that names no limit; = worker DEFAULT_WORKLOAD


def request_cost(body, default=DEFAULT_COST):
    """Load of one client request, in tokens: the routing cost sent to Vast.
    Same rule as request_workload() in worker/pyworker_worker.py (a test
    keeps them equal): embeddings about 4 characters per input token,
    generations the token limit they name, else `default`; never below 1."""
    if "input" in body and "messages" not in body and "prompt" not in body:
        inp = body["input"]
        items = inp if isinstance(inp, list) else [inp]
        return max(1, int(sum(len(x) if isinstance(x, str) else len(str(x)) for x in items) / 4))
    for k in ("max_tokens", "max_completion_tokens", "n_predict"):
        v = body.get(k)
        if isinstance(v, (int, float)) and not isinstance(v, bool) and v >= 1:
            return int(v)
    return max(1, int(default))


@dataclass
class Config:
    vast_api_key: str
    endpoint_name: str
    served_model_name: str = "model"
    embed_model_name: str = ""        # the worker's embedding model; empty = no /v1/embeddings
    host: str = "127.0.0.1"
    port: int = 8787
    shim_api_key: str = ""
    request_timeout: float = 1800.0   # max wait for a worker, cold start included
    worker_timeout: float = 900.0     # max time a non-streaming generation may take
    keepalive_interval: float = 10.0
    default_cost: int = DEFAULT_COST
    nonstream_keepalive: bool = True
    fast_fail_window: float = 1.5
    max_retries: int = 3              # worker 5xx/429 retries before giving up
    info_cache: str = ""              # last worker info, kept across restarts; "" = memory only
    info_timeout: float = 20.0        # how long an /orch/info refresh waits on the running worker
    info_min_interval: float = 30.0   # at most one /orch/info refresh per this many seconds
    endpoint_state_ttl: float = 5.0   # cache Vast endpoint_state lookups for this many seconds
    workers_cache_ttl: float = 0.0    # cache get_endpoint_workers lookups (default 6s in from_env)
    boot_log_ttl: float = 12.0        # cache live Vast boot-log scraping while a worker is loading
    external_client_cooldown: float = 300.0  # block non-forced sleep if another client used shim recently
    budget_state_path: str = ""       # persisted LLM spend ledger + runtime cap overrides; "" = memory only
    session_cap_usd: float = 2.0      # default per-session USD spend cap
    daily_budget_usd: float = 5.0     # default UTC daily USD spend cap
    max_session_cap_usd: float = 10.0 # hard upper safety ceiling for UI/runtime session cap
    max_daily_budget_usd: float = 25.0 # hard upper safety ceiling for UI/runtime daily budget
    budget_poll_seconds: float = 30.0 # background spend monitor interval (0 = disabled)
    default_worker_dph: float = 0.45  # fallback $/hr if Vast omits worker dph_total

    @classmethod
    def from_env(cls):
        key = os.environ.get("VAST_API_KEY", "").strip()
        name = os.environ.get("ENDPOINT_NAME", "").strip()
        if not key or not name:
            raise SystemExit("VAST_API_KEY and ENDPOINT_NAME must be set")
        info_cache = os.environ.get(
            "INFO_CACHE",
            os.path.join(os.path.dirname(os.path.abspath(__file__)), ".info-cache.json"),
        )
        default_budget_path = (
            "/data/llm-budget.json"
            if os.path.isdir("/data")
            else os.path.join(os.path.dirname(os.path.abspath(info_cache)), ".llm-budget.json")
        )
        return cls(
            vast_api_key=key,
            endpoint_name=name,
            served_model_name=os.environ.get("SERVED_MODEL_NAME", "model"),
            embed_model_name=os.environ.get("EMBED_MODEL_NAME", "").strip(),
            host=os.environ.get("SHIM_HOST", "127.0.0.1"),
            port=int(os.environ.get("SHIM_PORT", "8787")),
            shim_api_key=os.environ.get("SHIM_API_KEY", "").strip(),
            request_timeout=float(os.environ.get("REQUEST_TIMEOUT", "1800")),
            worker_timeout=float(os.environ.get("WORKER_TIMEOUT", "900")),
            keepalive_interval=float(os.environ.get("KEEPALIVE_INTERVAL", "10")),
            default_cost=int(os.environ.get("DEFAULT_COST", str(DEFAULT_COST))),
            nonstream_keepalive=_env_bool("NONSTREAM_KEEPALIVE", True),
            max_retries=int(os.environ.get("MAX_RETRIES", "3")),
            info_cache=info_cache,
            info_timeout=float(os.environ.get("INFO_TIMEOUT", "20")),
            info_min_interval=float(os.environ.get("INFO_MIN_INTERVAL", "30")),
            endpoint_state_ttl=float(os.environ.get("ENDPOINT_STATE_TTL", "5")),
            workers_cache_ttl=float(os.environ.get("WORKERS_CACHE_TTL", "6")),
            boot_log_ttl=float(os.environ.get("BOOT_LOG_TTL", "12")),
            external_client_cooldown=float(os.environ.get("EXTERNAL_CLIENT_COOLDOWN_SECONDS", "300")),
            budget_state_path=os.environ.get("BUDGET_STATE_PATH", default_budget_path).strip(),
            session_cap_usd=float(os.environ.get("SESSION_CAP_USD", "2.00")),
            daily_budget_usd=float(os.environ.get("DAILY_BUDGET_USD", "5.00")),
            max_session_cap_usd=float(os.environ.get("MAX_SESSION_CAP_USD", "10.00")),
            max_daily_budget_usd=float(os.environ.get("MAX_DAILY_BUDGET_USD", "25.00")),
            budget_poll_seconds=float(os.environ.get("BUDGET_POLL_SECONDS", "30")),
            default_worker_dph=float(os.environ.get("DEFAULT_WORKER_DPH_USD", "0.45")),
        )


class UpstreamError(Exception):
    def __init__(self, status, message, body=None):
        super().__init__(message)
        self.status = status
        self.body = body


def _error_body(status, message, code=None):
    return {"error": {"message": message, "type": "orchestrator_error", "code": code or status}}


_RE_TOTAL_GIB = re.compile(r"\[fetch\]\s+([0-9]+(?:\.[0-9]+)?)\s+GiB to download")
_RE_FILE_ANNOUNCE = re.compile(r"\[fetch\]\s+\S+:(\S+)\s+[—-]\s+([0-9]+(?:\.[0-9]+)?)\s+GiB")
_RE_FILE_PROGRESS = re.compile(
    r"\[fetch\]\s+([^:\s]+):\s+([0-9]+(?:\.[0-9]+)?)/([0-9]+(?:\.[0-9]+)?)\s+GiB\s+\((\d+)%\),\s+([0-9]+(?:\.[0-9]+)?)\s+MB/s,\s+~(\d+)\s+min left"
)
_RE_FILE_DONE = re.compile(
    r"\[fetch\]\s+([^:\s]+):\s+downloaded in\s+\d+s\s+\(([0-9]+(?:\.[0-9]+)?)\s+MB/s\)"
)
_RE_FILE_HASHING = re.compile(r"\[fetch\]\s+hashing\s+([^\s(]+)\s+\(([0-9]+(?:\.[0-9]+)?)\s+GiB\)")
_RE_FILE_VERIFIED = re.compile(r"\[fetch\]\s+([^:\s]+):\s+(?:verified|already verified, skipping)")

_PHASE_LABELS = {
    "creating": "Allocating Vast.ai GPU",
    "pulling_image": "Pulling container image",
    "installing": "Preparing worker environment",
    "downloading": "Downloading model weights",
    "hashing": "Verifying downloaded weights",
    "loading_model": "Loading model into VRAM",
    "smoke_test": "Running worker self-test",
    "ready": "Worker ready",
    "fatal": "Worker boot failed",
    "starting": "Starting GPU worker",
}


def _log_text(out):
    if isinstance(out, str):
        return out
    if isinstance(out, dict):
        return str(out.get("msg") or out.get("error") or json.dumps(out))
    return "" if out is None else str(out)


def parse_boot_logs(
    text,
    status_msg=None,
    worker_id=None,
    worker_status=None,
    gpu_name=None,
    dph_total=None,
):
    """Parse Vast worker boot/fetch logs into structured progress for /info.json."""
    lines = [ln.strip() for ln in (text or "").splitlines() if ln.strip()]
    ws = str(worker_status or "").lower()
    phase = "creating" if ws in ("creating", "created", "pending") else "starting"
    if status_msg and any(tok in status_msg for tok in ("extracting", "Download", "Verifying", "Get:", "Pulling", "#")):
        phase = "pulling_image"

    total_gib = None
    file_sizes = {}
    verified_files = set()
    current_file = None
    file_done_gib = None
    file_total_gib = None
    file_pct = None
    speed_mb_s = None
    eta_min = None
    fatal_error = None
    restarts = 0
    all_verified = False
    recent_logs = []

    for ln in lines:
        if any(tag in ln for tag in ("[boot]", "[fetch]", "[chat]", "[smoke]", "[router]", "ORCH_FATAL", "ORCH_READY")):
            recent_logs.append(ln[-240:])

        if "[boot] boot start" in ln:
            restarts += 1
            phase = "installing"
            total_gib = None
            file_sizes = {}
            verified_files = set()
            current_file = None
            file_done_gib = None
            file_total_gib = None
            file_pct = None
            speed_mb_s = None
            eta_min = None
            all_verified = False
            continue

        if "ORCH_FATAL" in ln:
            idx = ln.find("ORCH_FATAL")
            fatal_error = ln[idx:][:240]
            phase = "fatal"
            continue

        if "ORCH_READY" in ln:
            phase = "ready"
            continue

        if "[boot] installing:" in ln or "[boot] cloning " in ln or "[boot] starting pyworker" in ln:
            phase = "installing"
            continue

        if "[boot] downloading and verifying weights" in ln:
            phase = "downloading"
            continue

        m = _RE_TOTAL_GIB.search(ln)
        if m:
            total_gib = float(m.group(1))
            phase = "downloading"
            continue

        m = _RE_FILE_ANNOUNCE.search(ln)
        if m:
            fname = os.path.basename(m.group(1))
            fsize = float(m.group(2))
            file_sizes[fname] = fsize
            current_file = fname
            file_total_gib = fsize
            file_done_gib = 0.0
            file_pct = 0
            phase = "downloading"
            continue

        m = _RE_FILE_PROGRESS.search(ln)
        if m:
            fname = os.path.basename(m.group(1))
            current_file = fname
            file_done_gib = float(m.group(2))
            file_total_gib = float(m.group(3))
            file_sizes[fname] = file_total_gib
            file_pct = int(m.group(4))
            speed_mb_s = float(m.group(5))
            eta_min = int(m.group(6))
            phase = "downloading"
            continue

        m = _RE_FILE_DONE.search(ln)
        if m:
            fname = os.path.basename(m.group(1))
            current_file = fname
            speed_mb_s = float(m.group(2))
            if fname in file_sizes:
                file_done_gib = file_sizes[fname]
                file_total_gib = file_sizes[fname]
            file_pct = 100
            continue

        m = _RE_FILE_HASHING.search(ln)
        if m:
            fname = os.path.basename(m.group(1))
            fsize = float(m.group(2))
            current_file = fname
            file_sizes[fname] = fsize
            file_done_gib = fsize
            file_total_gib = fsize
            file_pct = 100
            phase = "hashing"
            continue

        m = _RE_FILE_VERIFIED.search(ln)
        if m:
            fname = os.path.basename(m.group(1))
            verified_files.add(fname)
            if current_file == fname and fname in file_sizes:
                file_done_gib = file_sizes[fname]
                file_total_gib = file_sizes[fname]
                file_pct = 100
            continue

        if "[fetch] all files present and verified" in ln:
            all_verified = True
            phase = "loading_model"
            continue

        if "[boot] loading the model" in ln or "[chat] loading the model" in ln or "[boot] launching strata" in ln:
            phase = "loading_model"
            continue

        if "[boot] smoke test" in ln or "[smoke]" in ln:
            phase = "smoke_test"
            continue

    verified_gib = sum(file_sizes.get(f, 0.0) for f in verified_files)
    in_flight_gib = 0.0
    if current_file and current_file not in verified_files and file_done_gib is not None:
        in_flight_gib = file_done_gib
    denom_gib = total_gib if (total_gib and total_gib > 0) else (sum(file_sizes.values()) or None)
    overall_pct = None
    if all_verified:
        overall_pct = 100
    elif denom_gib and denom_gib > 0:
        overall_pct = min(100, max(0, int(round(100.0 * (verified_gib + in_flight_gib) / denom_gib))))

    download = None
    if denom_gib or current_file or verified_files:
        download = {
            "total_gib": round(denom_gib, 2) if denom_gib is not None else None,
            "completed_gib": round(min(denom_gib, verified_gib + in_flight_gib) if denom_gib else (verified_gib + in_flight_gib), 2),
            "overall_pct": overall_pct,
            "current_file": current_file,
            "file_done_gib": round(file_done_gib, 2) if file_done_gib is not None else None,
            "file_total_gib": round(file_total_gib, 2) if file_total_gib is not None else None,
            "file_pct": file_pct,
            "speed_mb_s": round(speed_mb_s, 1) if speed_mb_s is not None else None,
            "eta_min": eta_min,
            "verified_files": len(verified_files),
            "all_verified": all_verified,
        }

    return {
        "worker_id": worker_id,
        "worker_status": worker_status,
        "gpu_name": gpu_name,
        "dph_total": round(float(dph_total), 3) if isinstance(dph_total, (int, float)) else None,
        "phase": phase,
        "phase_label": _PHASE_LABELS.get(phase, phase),
        "status_msg": (str(status_msg).strip()[:240] if status_msg else None),
        "download": download,
        "fatal_error": fatal_error,
        "restarts": restarts,
        "recent_logs": recent_logs[-10:],
        "updated_at": time.time(),
    }


class Shim:
    _PRESERVE_ENDPOINT_FIELDS = (
        "min_load", "min_cold_load", "target_util", "cold_mult",
        "cold_workers", "max_workers", "max_queue_time", "target_queue_time",
        "inactivity_timeout",
    )

    def __init__(self, cfg: Config, client=None, endpoint=None, vast_client=None):
        self.cfg = cfg
        self.client = client
        self._vast = vast_client
        self._endpoint = endpoint
        self._injected_endpoint = endpoint is not None
        self._endpoint_lock = asyncio.Lock()
        self._ep_meta, self._ep_meta_at, self._ep_meta_lock = None, 0.0, asyncio.Lock()
        self._workers_cache, self._workers_cache_at, self._workers_lock = None, 0.0, asyncio.Lock()
        self._boot_cache, self._boot_cache_at, self._boot_lock = None, 0.0, asyncio.Lock()
        self._wake_lock = asyncio.Lock()
        self._wake_inflight = False
        self._wake_error = None
        self._active_requests = 0
        self._idle_event = asyncio.Event()
        self._idle_event.set()
        self._last_request_at = None
        self._last_request_client = None
        self._client_last_seen = {}
        self._sleep_lock = asyncio.Lock()
        self._sleep_draining = False
        self._drain_task = None
        self.budget = SpendTracker(
            state_path=cfg.budget_state_path,
            default_session_cap_usd=cfg.session_cap_usd,
            default_daily_budget_usd=cfg.daily_budget_usd,
            max_session_cap_usd=cfg.max_session_cap_usd,
            max_daily_budget_usd=cfg.max_daily_budget_usd,
            default_worker_dph=cfg.default_worker_dph,
            max_sample_gap_s=max(180.0, float(cfg.budget_poll_seconds) * 4.0),
        )
        self._worker_meta_cache = {}
        self._budget_task = None
        self._budget_enforce_lock = asyncio.Lock()
        self.stats = {"requests": 0, "errors": 0, "last_wait_s": None, "last_ok_at": None}
        self._info, self._info_at, self._info_lock = None, 0.0, asyncio.Lock()
        self._info_tried, self._info_error = 0.0, None
        try:
            with open(cfg.info_cache) as f:
                saved = json.load(f)
            self._info, self._info_at = saved["info"], float(saved["at"])
        except (OSError, ValueError, KeyError, TypeError):
            pass

    # ── lifecycle ────────────────────────────────────────────────────────────
    async def start(self, app):
        if self.client is None:
            from vastai import CoroutineServerless
            self.client = CoroutineServerless(api_key=self.cfg.vast_api_key)
            await self.client.__aenter__()
            if self._vast is None:
                from vastai import VastAI
                self._vast = VastAI(api_key=self.cfg.vast_api_key)
        if self.cfg.budget_poll_seconds > 0 and (self._budget_task is None or self._budget_task.done()):
            self._budget_task = asyncio.create_task(self._budget_monitor_loop())

    async def stop(self, app):
        self._cancel_drain()
        if self._budget_task is not None and not self._budget_task.done():
            self._budget_task.cancel()
            try:
                await self._budget_task
            except asyncio.CancelledError:
                pass
        self._budget_task = None
        if self.client is not None:
            try:
                await self.client.close()
            except Exception:
                pass

    async def endpoint(self):
        if self._endpoint is not None:
            return self._endpoint
        async with self._endpoint_lock:
            if self._endpoint is None:
                try:
                    self._endpoint = await self.client.get_endpoint(name=self.cfg.endpoint_name)
                except Exception as e:
                    raise UpstreamError(503, f"endpoint {self.cfg.endpoint_name!r} unavailable: {e}")
                log.info("using endpoint %s", self._endpoint)
        return self._endpoint

    # ── helpers ──────────────────────────────────────────────────────────────
    def _authorized(self, request):
        if not self.cfg.shim_api_key:
            return True
        return request.headers.get("Authorization", "") == f"Bearer {self.cfg.shim_api_key}"

    def _cost(self, body):
        return request_cost(body, self.cfg.default_cost)

    async def _dispatch(self, route, body, stream, cost=None, timeout=None):
        """Route to a worker and return the SDK result dict; raise UpstreamError."""
        ep = await self.endpoint()
        attempts = 0
        t0 = time.time()
        timeout = timeout or self.cfg.request_timeout
        while True:
            attempts += 1
            try:
                result = await self.client.queue_endpoint_request(
                    endpoint=ep,
                    worker_route=route,
                    worker_payload=body,
                    cost=cost or self._cost(body),
                    timeout=timeout,
                    worker_timeout=self.cfg.worker_timeout,
                    stream=stream,
                    max_retries=self.cfg.max_retries,
                )
            except asyncio.TimeoutError:
                raise UpstreamError(504, f"no worker became ready within {timeout:.0f}s")
            except Exception as e:
                # The SDK does not retry a failed /route/ call; one transient
                # autoscaler error shouldn't fail the whole request.
                remaining = timeout - (time.time() - t0)
                if "route" in str(e).lower() and attempts < 3 and remaining > 10:
                    log.warning("route failed (%s), retrying", e)
                    await asyncio.sleep(2 * attempts)
                    continue
                raise UpstreamError(502, f"upstream request failed: {e}")
            if not result.get("ok"):
                status = result.get("status") or 502
                resp = result.get("response")
                msg = (resp.get("error") if isinstance(resp, dict) else None) or result.get("text") or "worker error"
                if isinstance(msg, dict):
                    msg = msg.get("message", json.dumps(msg))
                raise UpstreamError(status, str(msg)[:1000], resp if isinstance(resp, dict) else None)
            return result

    # ── handlers ─────────────────────────────────────────────────────────────
    async def health(self, request):
        return web.json_response({"ok": True})

    async def models(self, request):
        if not self._authorized(request):
            return web.json_response(_error_body(401, "unauthorized"), status=401)
        ids = [self.cfg.served_model_name] + ([self.cfg.embed_model_name] if self.cfg.embed_model_name else [])
        return web.json_response({"object": "list", "data": [{
            "id": i, "object": "model", "created": 0, "owned_by": "vast-serverless"} for i in ids]})

    @staticmethod
    def _worker_ready(worker) -> bool:
        return str(getattr(worker, "status", "")).lower().strip() in {"running", "idle", "ready", "working"}

    @staticmethod
    def _worker_sleeping(worker) -> bool:
        return str(getattr(worker, "status", "")).lower().strip() in {
            "stopped", "exited", "offline", "destroyed", "inactive",
        }

    @staticmethod
    def _is_paused_state(endpoint_state) -> bool:
        return str(endpoint_state or "").lower().strip() in {"stopped", "paused", "inactive"}

    @staticmethod
    def _extract_endpoint_state(ep_meta):
        if isinstance(ep_meta, dict) and ep_meta.get("endpoint_state"):
            return str(ep_meta["endpoint_state"]).lower().strip()
        return None

    async def _get_endpoint_meta(self, force=False):
        if self._vast is None:
            return None
        now = time.time()
        if not force and self._ep_meta is not None and (now - self._ep_meta_at) < self.cfg.endpoint_state_ttl:
            return self._ep_meta
        async with self._ep_meta_lock:
            now = time.time()
            if not force and self._ep_meta is not None and (now - self._ep_meta_at) < self.cfg.endpoint_state_ttl:
                return self._ep_meta
            try:
                raw = await asyncio.to_thread(self._vast.show_endpoints)
                rows = raw if isinstance(raw, list) else (
                    raw.get("results") or raw.get("endpoints") or []
                    if isinstance(raw, dict) else []
                )
                ep_id = getattr(self._endpoint, "id", None)
                match = next((r for r in rows if isinstance(r, dict) and r.get("endpoint_name") == self.cfg.endpoint_name), None)
                if match is None and ep_id is not None:
                    match = next((r for r in rows if isinstance(r, dict) and r.get("id") == ep_id), None)
                if match is not None:
                    self._ep_meta = dict(match)
                    self._ep_meta_at = time.time()
                return self._ep_meta
            except Exception as e:
                log.warning("endpoint state lookup failed: %s", e)
                return self._ep_meta

    async def _set_endpoint_state(self, ep_meta, target_state: str):
        if self._vast is None:
            raise RuntimeError("Vast API client is not configured on this shim")
        if not isinstance(ep_meta, dict) or ep_meta.get("id") is None:
            raise RuntimeError(f"endpoint {self.cfg.endpoint_name!r} metadata not found")
        kwargs = {
            "endpoint_name": ep_meta.get("endpoint_name") or self.cfg.endpoint_name,
            "endpoint_state": target_state,
        }
        for key in self._PRESERVE_ENDPOINT_FIELDS:
            if ep_meta.get(key) is not None:
                kwargs[key] = ep_meta[key]
        if ep_meta.get("autoscaler_instance") is not None:
            kwargs["auto_instance"] = ep_meta["autoscaler_instance"]
        await asyncio.to_thread(self._vast.update_endpoint, int(ep_meta["id"]), **kwargs)
        updated = dict(ep_meta)
        updated["endpoint_state"] = target_state
        self._ep_meta = updated
        self._ep_meta_at = time.time()
        if not self._injected_endpoint:
            self._endpoint = None
        log.info("updated Vast endpoint %s (id=%s) -> %s", kwargs["endpoint_name"], ep_meta["id"], target_state)
        return updated

    async def _resume_endpoint(self, ep_meta):
        return await self._set_endpoint_state(ep_meta, "active")

    async def _pause_endpoint(self, ep_meta):
        return await self._set_endpoint_state(ep_meta, "stopped")

    def _cancel_drain(self) -> bool:
        was = self._sleep_draining
        self._sleep_draining = False
        task = self._drain_task
        self._drain_task = None
        if task is not None and not task.done():
            task.cancel()
        return was

    async def _drain_then_pause(self):
        try:
            await self._idle_event.wait()
            async with self._sleep_lock:
                if not self._sleep_draining or self._active_requests > 0:
                    return
                self._sleep_draining = False
                self._drain_task = None
                ep_meta = await self._get_endpoint_meta(force=True)
                if ep_meta is None:
                    log.warning("drain pause skipped: endpoint metadata unavailable")
                    return
                if not self._is_paused_state(self._extract_endpoint_state(ep_meta)):
                    await self._pause_endpoint(ep_meta)
        except asyncio.CancelledError:
            return
        except Exception as e:
            log.warning("drain pause failed: %s", e)
            self._sleep_draining = False
            self._drain_task = None

    def _activity_fields(self):
        now = time.time()
        recent_clients = {
            client: int(max(0, round(now - ts)))
            for client, ts in self._client_last_seen.items()
            if (now - ts) <= 3600
        }
        return {
            "active_requests": self._active_requests,
            "draining": self._sleep_draining,
            "last_request_at": self._last_request_at,
            "last_request_seconds_ago": (
                int(max(0, round(now - self._last_request_at)))
                if self._last_request_at is not None else None
            ),
            "last_request_client": self._last_request_client,
            "recent_clients": recent_clients,
        }

    def _compute_state(self, endpoint_state, workers, wake_inflight=None):
        if self._is_paused_state(endpoint_state):
            return "paused"
        if self._sleep_draining:
            return "draining"
        if any(self._worker_ready(w) for w in workers):
            return "ready"
        if any(not self._worker_sleeping(w) for w in workers):
            return "waking"
        if self._wake_inflight if wake_inflight is None else wake_inflight:
            return "waking"
        return "sleeping"

    async def _get_endpoint_workers(self, force=False):
        now = time.time()
        ttl = max(0.0, float(self.cfg.workers_cache_ttl))
        if not force and ttl > 0 and self._workers_cache is not None and (now - self._workers_cache_at) < ttl:
            return self._workers_cache, None, False
        async with self._workers_lock:
            now = time.time()
            if not force and ttl > 0 and self._workers_cache is not None and (now - self._workers_cache_at) < ttl:
                return self._workers_cache, None, False
            try:
                workers = await self.client.get_endpoint_workers(await self.endpoint())
                self._workers_cache = workers
                self._workers_cache_at = time.time()
                return workers, None, False
            except Exception as e:
                err = str(e)[:300]
                if self._workers_cache is not None and (time.time() - self._workers_cache_at) < 120.0:
                    return self._workers_cache, err, True
                return [], err, False

    def _fetch_boot_snapshot(self, worker_id, worker_status):
        status_msg = None
        gpu_name = None
        dph_total = None
        log_text = ""
        if self._vast is not None:
            show_fn = getattr(self._vast, "show_instance", None)
            if callable(show_fn):
                try:
                    inst = show_fn(id=int(worker_id))
                    if isinstance(inst, dict):
                        row = inst.get("instances") if isinstance(inst.get("instances"), dict) else inst
                        status_msg = row.get("status_msg")
                        gpu_name = row.get("gpu_name")
                        dph_total = row.get("dph_total")
                except Exception:
                    pass
            logs_fn = getattr(self._vast, "logs", None)
            if callable(logs_fn):
                try:
                    log_text = _log_text(logs_fn(int(worker_id), tail="200"))
                except Exception:
                    pass
        return parse_boot_logs(
            log_text,
            status_msg=status_msg,
            worker_id=worker_id,
            worker_status=worker_status,
            gpu_name=gpu_name,
            dph_total=dph_total,
        )

    async def _get_boot_progress(self, workers):
        booting = next(
            (w for w in workers if not self._worker_ready(w) and not self._worker_sleeping(w)),
            None,
        )
        if booting is None:
            self._boot_cache = None
            self._boot_cache_at = 0.0
            return None
        wid = getattr(booting, "id", None) if not isinstance(booting, dict) else booting.get("id")
        wstatus = getattr(booting, "status", None) if not isinstance(booting, dict) else booting.get("status")
        if wid is None:
            return None
        now = time.time()
        ttl = max(1.0, float(self.cfg.boot_log_ttl))
        if (
            self._boot_cache is not None
            and self._boot_cache.get("worker_id") == wid
            and (now - self._boot_cache_at) < ttl
        ):
            return self._boot_cache
        if self._vast is None or (
            not callable(getattr(self._vast, "logs", None))
            and not callable(getattr(self._vast, "show_instance", None))
        ):
            return parse_boot_logs("", worker_id=wid, worker_status=wstatus)
        async with self._boot_lock:
            now = time.time()
            if (
                self._boot_cache is not None
                and self._boot_cache.get("worker_id") == wid
                and (now - self._boot_cache_at) < ttl
            ):
                return self._boot_cache
            try:
                snap = await asyncio.to_thread(self._fetch_boot_snapshot, wid, wstatus)
                self._boot_cache = snap
                self._boot_cache_at = time.time()
                return snap
            except Exception as e:
                log.debug("boot log scrape failed for worker %s: %s", wid, e)
                return self._boot_cache or parse_boot_logs("", worker_id=wid, worker_status=wstatus)

    def _extract_billable_workers(self, workers, boot=None):
        now = time.time()
        boot_wid = boot.get("worker_id") if isinstance(boot, dict) else None
        boot_dph = boot.get("dph_total") if isinstance(boot, dict) else None
        boot_gpu = boot.get("gpu_name") if isinstance(boot, dict) else None
        if boot_wid is not None and (boot_dph is not None or boot_gpu):
            self._worker_meta_cache[str(boot_wid)] = (now, boot_dph, boot_gpu)
        out = []
        for w in workers or []:
            if self._worker_sleeping(w):
                continue
            wid = w.get("id") if isinstance(w, dict) else getattr(w, "id", None)
            dph = (
                (w.get("dph_total") if isinstance(w, dict) else getattr(w, "dph_total", None))
                or (w.get("dph") if isinstance(w, dict) else getattr(w, "dph", None))
            )
            gpu = w.get("gpu_name") if isinstance(w, dict) else getattr(w, "gpu_name", None)
            if wid is not None:
                cached = self._worker_meta_cache.get(str(wid))
                if dph is None and cached and (now - cached[0]) < 300.0:
                    dph = cached[1]
                if not gpu and cached and (now - cached[0]) < 300.0:
                    gpu = cached[2]
                if dph is not None or gpu:
                    self._worker_meta_cache[str(wid)] = (now, dph, gpu)
            out.append({"id": wid, "dph": dph, "gpu_name": gpu})
        return out

    async def _enrich_worker_rates(self, billable_workers):
        if self._vast is None:
            return
        show_fn = getattr(self._vast, "show_instance", None)
        if not callable(show_fn):
            return
        now = time.time()
        for entry in billable_workers:
            wid = entry.get("id")
            if wid is None or entry.get("dph") is not None:
                continue
            cached = self._worker_meta_cache.get(str(wid))
            if cached and (now - cached[0]) < 120.0:
                entry["dph"] = cached[1]
                entry["gpu_name"] = entry.get("gpu_name") or cached[2]
                continue
            try:
                inst = await asyncio.to_thread(show_fn, id=int(wid))
                row = inst.get("instances") if isinstance(inst, dict) and isinstance(inst.get("instances"), dict) else inst
                if isinstance(row, dict):
                    dph = row.get("dph_total")
                    gpu = row.get("gpu_name")
                    self._worker_meta_cache[str(wid)] = (time.time(), dph, gpu)
                    if dph is not None:
                        entry["dph"] = dph
                    if gpu:
                        entry["gpu_name"] = gpu
            except Exception:
                self._worker_meta_cache[str(wid)] = (time.time(), None, entry.get("gpu_name"))

    async def _enforce_budget_cap(self, reason: str):
        async with self._budget_enforce_lock:
            log.warning("LLM spend cap reached (%s): pausing endpoint", reason)
            self.budget.mark_paused_for_cap(reason)
            async with self._sleep_lock:
                ep_meta = await self._get_endpoint_meta(force=True)
                if ep_meta is None:
                    return
                if self._is_paused_state(self._extract_endpoint_state(ep_meta)):
                    self._cancel_drain()
                    return
                if self._active_requests > 0:
                    self._sleep_draining = True
                    if self._drain_task is None or self._drain_task.done():
                        self._drain_task = asyncio.create_task(self._drain_then_pause())
                    return
                try:
                    await self._pause_endpoint(ep_meta)
                    self._cancel_drain()
                except Exception as e:
                    log.warning("budget auto-pause failed (%s): %s", reason, e)

    async def _budget_monitor_loop(self):
        interval = max(5.0, float(self.cfg.budget_poll_seconds))
        while True:
            try:
                await asyncio.sleep(interval)
                if self.client is None:
                    continue
                ep_meta = await self._get_endpoint_meta()
                ep_state = self._extract_endpoint_state(ep_meta)
                paused = self._is_paused_state(ep_state)
                if paused:
                    self.budget.sample([], paused=True)
                    continue
                workers, _, _ = await self._get_endpoint_workers()
                billable = self._extract_billable_workers(workers, boot=self._boot_cache)
                if billable:
                    await self._enrich_worker_rates(billable)
                breach = self.budget.sample(billable, paused=False)
                if breach:
                    await self._enforce_budget_cap(breach)
            except asyncio.CancelledError:
                raise
            except Exception as e:
                log.debug("budget monitor tick error: %s", e)

    def _sample_budget_now(self, workers, paused: bool, boot=None):
        billable = self._extract_billable_workers(workers, boot=boot)
        breach = self.budget.sample(billable, paused=paused)
        if breach and not paused and self._vast is not None:
            asyncio.create_task(self._enforce_budget_cap(breach))
        return self.budget.snapshot()

    async def budget_get(self, request):
        if not self._authorized(request):
            return web.json_response(_error_body(401, "unauthorized"), status=401)
        return web.json_response({"ok": True, "budget": self.budget.snapshot()})

    async def budget_update(self, request):
        if not self._authorized(request):
            return web.json_response(_error_body(401, "unauthorized"), status=401)
        try:
            body = await request.json()
            assert isinstance(body, dict)
        except Exception:
            return web.json_response(_error_body(400, "body must be a JSON object"), status=400)
        allowed = {"sessionCapUsd", "dailyBudgetUsd", "reset"}
        if set(body) - allowed:
            return web.json_response(_error_body(400, "unexpected fields in budget update"), status=400)
        reset = body.get("reset", False)
        if not isinstance(reset, bool):
            return web.json_response(_error_body(400, "reset must be a boolean"), status=400)
        try:
            snap, breach = self.budget.update_caps(
                session_cap_usd=body.get("sessionCapUsd"),
                daily_budget_usd=body.get("dailyBudgetUsd"),
                reset=reset,
            )
        except ValueError as e:
            return web.json_response(_error_body(400, str(e)), status=400)
        if breach and self._vast is not None:
            asyncio.create_task(self._enforce_budget_cap(breach))
            snap = self.budget.snapshot()
        return web.json_response({"ok": True, "budget": snap})

    async def status(self, request):
        if not self._authorized(request):
            return web.json_response(_error_body(401, "unauthorized"), status=401)
        ep_meta = await self._get_endpoint_meta()
        ep_state = self._extract_endpoint_state(ep_meta)
        paused = self._is_paused_state(ep_state)
        out = {
            "endpoint": self.cfg.endpoint_name,
            "endpoint_state": ep_state,
            "paused": paused,
            "shim": self.stats,
            **self._activity_fields(),
        }
        workers, workers_err, workers_stale = await self._get_endpoint_workers()
        if workers or not workers_err:
            out["workers"] = [self._serialize_worker(w) for w in workers]
        if workers_err:
            out["workers_error"] = workers_err
        if workers_stale:
            out["workers_stale"] = True
        boot = await self._get_boot_progress(workers)
        if boot is not None:
            out["boot"] = boot
        out["budget"] = self._sample_budget_now(workers, paused=paused, boot=boot)
        wake_inflight = self._wake_inflight
        out["wake_inflight"] = wake_inflight
        if self._wake_error:
            out["wake_error"] = self._wake_error
        out["state"] = self._compute_state(ep_state, workers, wake_inflight=wake_inflight)
        return web.json_response(out)

    async def info_page(self, request):
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "status.html"), encoding="utf-8") as f:
            return web.Response(text=f.read(), content_type="text/html")

    @staticmethod
    def _serialize_worker(worker):
        try:
            data = asdict(worker)
            if isinstance(data, dict):
                return data
        except TypeError:
            pass
        return {
            "id": getattr(worker, "id", None),
            "status": getattr(worker, "status", None),
            "reqs_working": getattr(worker, "reqs_working", 0),
        }

    async def info_json(self, request):
        """The status page's data: the worker's last /orch/info answer and its
        age, plus the autoscaler's worker list. Never sends anything to a
        worker: a request here would count as activity and keep a GPU up for
        as long as the page stays open. The answer is refreshed after client
        work instead (_refresh_info)."""
        if not self._authorized(request):
            return web.json_response(_error_body(401, "unauthorized"), status=401)
        ep_meta = await self._get_endpoint_meta()
        ep_state = self._extract_endpoint_state(ep_meta)
        paused = self._is_paused_state(ep_state)
        ep_config = (
            {
                k: ep_meta[k]
                for k in ("inactivity_timeout", "min_load", "max_workers", "cold_workers", "target_util")
                if ep_meta.get(k) is not None
            }
            if isinstance(ep_meta, dict)
            else {}
        )
        out = {"endpoint": self.cfg.endpoint_name,
               "endpoint_state": ep_state,
               "paused": paused,
               "shim": dict(self.stats),
               "models": {"chat": self.cfg.served_model_name, "embedding": self.cfg.embed_model_name or None},
               "api_key_required": bool(self.cfg.shim_api_key), "workers": [], "live_fresh": False,
               **({"endpoint_config": ep_config} if ep_config else {}),
               **({"inactivity_timeout": ep_config["inactivity_timeout"]} if "inactivity_timeout" in ep_config else {}),
               **self._activity_fields()}
        workers, workers_err, workers_stale = await self._get_endpoint_workers()
        out["workers"] = [self._serialize_worker(w) for w in workers]
        running = any(self._worker_ready(w) for w in workers)
        if workers_err:
            out["workers_error"] = workers_err
        if workers_stale:
            out["workers_stale"] = True
        boot = await self._get_boot_progress(workers)
        if boot is not None:
            out["boot"] = boot
        out["budget"] = self._sample_budget_now(workers, paused=paused, boot=boot)
        wake_inflight = self._wake_inflight
        out["wake_inflight"] = wake_inflight
        if self._wake_error:
            out["wake_error"] = self._wake_error
        out["state"] = self._compute_state(ep_state, workers, wake_inflight=wake_inflight)
        out["live_fresh"] = (not paused) and running and self._info is not None
        if self._info_error:
            out["live_error"] = self._info_error
        out["live"], out["live_at"] = self._info, (self._info_at or None)
        return web.json_response(out)

    def _after_work(self):
        """Client work just succeeded, so a worker is up and the endpoint is
        active anyway: refresh the status page's worker info in the
        background, at most once per info_min_interval."""
        if time.time() - self._info_tried < self.cfg.info_min_interval or self._info_lock.locked():
            return
        self._info_tried = time.time()
        self._info_task = asyncio.create_task(self._refresh_info())   # held so it isn't collected

    async def _refresh_info(self):
        async with self._info_lock:
            try:
                ep_meta = await self._get_endpoint_meta()
                if self._is_paused_state(self._extract_endpoint_state(ep_meta)):
                    return
                # Only a worker the autoscaler lists as ready/active: a routed
                # request with none up would start one.
                workers, _, _ = await self._get_endpoint_workers()
                if not any(self._worker_ready(w) for w in workers):
                    return
                result = await self._dispatch("/orch/info", {}, False, cost=1, timeout=self.cfg.info_timeout)
                if not isinstance(result.get("response"), dict):
                    raise UpstreamError(502, "worker sent no info")
                self._info, self._info_at, self._info_error = result["response"], time.time(), None
                self._save_info()
            except Exception as e:
                self._info_error = f"the running worker didn't answer: {str(e)[:200]}"
                log.warning("worker info refresh failed: %s", e)

    def _save_info(self):
        if not self.cfg.info_cache:
            return
        try:
            tmp = self.cfg.info_cache + ".tmp"
            with open(tmp, "w") as f:
                json.dump({"info": self._info, "at": self._info_at}, f)
            os.replace(tmp, self.cfg.info_cache)
        except OSError as e:
            log.warning("could not save %s: %s", self.cfg.info_cache, e)

    async def wake(self, request):
        if not self._authorized(request):
            return web.json_response(_error_body(401, "unauthorized"), status=401)

        if self.budget.is_daily_exhausted():
            snap = self.budget.snapshot()
            msg = (
                f"Daily LLM spend cap (${snap['dailySpentUsd']:.2f} / ${snap['dailyBudgetUsd']:.2f}) reached. "
                "Raise the LLM Daily Budget in Limelight Compute & Settings or wait until UTC midnight."
            )
            return web.json_response(
                {"ok": False, "error": "daily_budget_exhausted", "message": msg, "budget": snap},
                status=503,
            )

        self.budget.clear_session_cap_reason()
        self._cancel_drain()
        resumed = False
        async with self._wake_lock:
            ep_meta = await self._get_endpoint_meta(force=True)
            ep_state = self._extract_endpoint_state(ep_meta)
            if self._is_paused_state(ep_state):
                try:
                    ep_meta = await self._resume_endpoint(ep_meta)
                    ep_state = self._extract_endpoint_state(ep_meta)
                    resumed = True
                except Exception as e:
                    self._wake_error = str(e)[:300]
                    log.warning("wake: failed to resume paused endpoint: %s", e)
                    return web.json_response(
                        {"ok": False, "resumed": False, "endpoint_state": ep_state,
                         "error": f"failed to resume paused endpoint: {e}"},
                        status=502,
                    )

            self._wake_error = None
            should_dispatch = not self._wake_inflight
            if should_dispatch:
                self._wake_inflight = True

        async def _go():
            # With an embedding model the request goes to that llama-server,
            # so waking a worker that is already up doesn't take a chat slot
            # (and push a conversation's cached prompt out of it).
            if self.cfg.embed_model_name:
                route, body = "/v1/embeddings", {"model": self.cfg.embed_model_name, "input": "hi"}
            else:
                route, body = "/v1/completions", {"model": self.cfg.served_model_name, "prompt": "hi",
                                                  "max_tokens": 1}
            try:
                await self._dispatch(route, body, False)
                log.info("wake: a worker is ready")
                self._after_work()
            except Exception as e:
                self._wake_error = str(e)[:300]
                log.warning("wake failed: %s", e)
            finally:
                self._wake_inflight = False

        if should_dispatch:
            asyncio.create_task(_go())
        return web.json_response(
            {
                "ok": True,
                "resumed": resumed,
                "endpoint_state": ep_state,
                "state": "waking",
                "message": "endpoint resumed; worker requested" if resumed else "worker requested",
            },
            status=202,
        )

    async def sleep(self, request):
        if not self._authorized(request):
            return web.json_response(_error_body(401, "unauthorized"), status=401)

        body = {}
        try:
            raw = await request.text()
            if raw.strip():
                parsed = json.loads(raw)
                if isinstance(parsed, dict):
                    body = parsed
        except Exception:
            return web.json_response(_error_body(400, "body must be a JSON object"), status=400)

        force = bool(body.get("force", False))
        drain = bool(body.get("drain", True))
        caller_client = (body.get("client_app") or request.headers.get("X-Client-App") or "").strip().lower() or None
        try:
            cooldown = float(body.get("cooldown_seconds", self.cfg.external_client_cooldown))
        except (TypeError, ValueError):
            cooldown = self.cfg.external_client_cooldown

        async with self._sleep_lock:
            ep_meta = await self._get_endpoint_meta(force=True)
            ep_state = self._extract_endpoint_state(ep_meta)
            if self._is_paused_state(ep_state):
                self._cancel_drain()
                return web.json_response({
                    "ok": True,
                    "state": "paused",
                    "endpoint_state": ep_state,
                    "paused": True,
                    "already_paused": True,
                })

            if not force and cooldown > 0 and caller_client:
                now = time.time()
                other_clients = [
                    {"client": c, "seconds_ago": int(max(0, round(now - ts)))}
                    for c, ts in self._client_last_seen.items()
                    if c != caller_client and (now - ts) < cooldown
                ]
                other_clients.sort(key=lambda item: item["seconds_ago"])
                if other_clients:
                    lead = other_clients[0]
                    return web.json_response(
                        {
                            "ok": False,
                            "error": "external_client_active",
                            "message": f"Another client ({lead['client']}) used the LLM {lead['seconds_ago']}s ago.",
                            "clients": other_clients,
                            "cooldown_seconds": int(cooldown),
                        },
                        status=409,
                    )

            if self._active_requests > 0:
                if drain:
                    self._sleep_draining = True
                    if self._drain_task is None or self._drain_task.done():
                        self._drain_task = asyncio.create_task(self._drain_then_pause())
                    return web.json_response(
                        {
                            "ok": True,
                            "state": "draining",
                            "draining": True,
                            "active_requests": self._active_requests,
                            "message": f"Draining {self._active_requests} active request(s) before pausing.",
                        },
                        status=202,
                    )
                if not force:
                    return web.json_response(
                        {
                            "ok": False,
                            "error": "requests_inflight",
                            "active_requests": self._active_requests,
                            "message": f"{self._active_requests} request(s) still in flight.",
                        },
                        status=409,
                    )

            try:
                updated = await self._pause_endpoint(ep_meta)
            except Exception as e:
                log.warning("sleep: failed to pause endpoint: %s", e)
                return web.json_response(
                    {
                        "ok": False,
                        "paused": False,
                        "endpoint_state": ep_state,
                        "error": f"failed to pause endpoint: {e}",
                    },
                    status=502,
                )

            self._cancel_drain()
            return web.json_response(
                {
                    "ok": True,
                    "state": "paused",
                    "endpoint_state": self._extract_endpoint_state(updated),
                    "paused": True,
                    "already_paused": False,
                    "message": "endpoint paused ($0/hr GPU compute)",
                },
                status=200,
            )

    async def sleep_cancel(self, request):
        if not self._authorized(request):
            return web.json_response(_error_body(401, "unauthorized"), status=401)
        cancelled = self._cancel_drain()
        return web.json_response({"ok": True, "cancelled": cancelled, "draining": False})

    async def generate(self, request, route):
        if not self._authorized(request):
            return web.json_response(_error_body(401, "unauthorized"), status=401)
        try:
            body = await request.json()
            assert isinstance(body, dict)
        except Exception:
            return web.json_response(_error_body(400, "body must be a JSON object"), status=400)

        if route == "/v1/embeddings":
            if not self.cfg.embed_model_name:
                return web.json_response(_error_body(404, "no embedding model configured (EMBED_MODEL_NAME)"),
                                         status=404)
            body["model"] = self.cfg.embed_model_name
            body.pop("stream", None)
        else:
            body["model"] = self.cfg.served_model_name

        if self.budget.is_daily_exhausted():
            self.stats["errors"] += 1
            snap = self.budget.snapshot()
            return web.json_response(
                _error_body(
                    503,
                    f"Daily LLM spend cap (${snap['dailySpentUsd']:.2f} / ${snap['dailyBudgetUsd']:.2f}) reached. "
                    "Raise the LLM Daily Budget in Limelight Compute & Settings or wait until UTC midnight.",
                    code="daily_budget_exhausted",
                ),
                status=503,
            )

        ep_meta = await self._get_endpoint_meta()
        ep_state = self._extract_endpoint_state(ep_meta)
        if self._is_paused_state(ep_state):
            self.stats["errors"] += 1
            return web.json_response(
                _error_body(
                    503,
                    f"LLM endpoint {self.cfg.endpoint_name!r} is paused (endpoint_state={ep_state}). "
                    "Click Wake LLM in Limelight (or run 'llmapi resume') before sending messages.",
                    code="endpoint_paused",
                ),
                status=503,
            )

        stream = bool(body.get("stream"))
        client_app = (request.headers.get("X-Client-App") or "external").strip().lower() or "external"
        if self._sleep_draining:
            self._cancel_drain()
        self.stats["requests"] += 1
        t0 = time.time()
        self._last_request_at = t0
        self._last_request_client = client_app
        self._client_last_seen[client_app] = t0
        self._active_requests += 1
        self._idle_event.clear()
        try:
            task = asyncio.create_task(self._dispatch(route, body, stream))

            # Fast path: fail with a real status code if the error is immediate
            # (bad API key, unknown endpoint) before committing a 200.
            await asyncio.wait({task}, timeout=self.cfg.fast_fail_window)
            if task.done() and task.exception() is not None:
                return self._error_response(task.exception())

            if not stream and not self.cfg.nonstream_keepalive:
                try:
                    result = await task
                except Exception as e:
                    return self._error_response(e)
                self._ok(t0)
                self._after_work()
                return web.json_response(result["response"])

            resp = web.StreamResponse(status=200, headers={
                "Content-Type": "text/event-stream" if stream else "application/json",
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            })
            await resp.prepare(request)
            upstream = None
            try:
                while not task.done():
                    await asyncio.wait({task}, timeout=self.cfg.keepalive_interval)
                    if not task.done():
                        await resp.write(b": waiting for a GPU worker\n\n" if stream else b" ")
                try:
                    result = task.result()
                except Exception as e:
                    await self._write_error(resp, e, stream)
                    return resp
                wait_s = time.time() - t0
                if stream:
                    upstream = result["response"]
                    async for event in upstream:
                        await resp.write(b"data: " + json.dumps(event).encode() + b"\n\n")
                    await resp.write(b"data: [DONE]\n\n")
                else:
                    await resp.write(json.dumps(result["response"]).encode())
                self._ok(t0, wait_s)
                self._after_work()
                await resp.write_eof()
            except ConnectionResetError:
                log.info("client went away; cancelling request")
                task.cancel()
                if upstream is not None:
                    try:
                        await upstream.aclose()
                    except Exception:
                        pass
                return resp
            except asyncio.CancelledError:
                log.info("client went away; cancelling request")
                task.cancel()
                if upstream is not None:
                    try:
                        await upstream.aclose()
                    except Exception:
                        pass
                raise
            return resp
        finally:
            done_at = time.time()
            self._last_request_at = done_at
            self._last_request_client = client_app
            self._client_last_seen[client_app] = done_at
            self._active_requests = max(0, self._active_requests - 1)
            if self._active_requests == 0:
                self._idle_event.set()

    def _ok(self, t0, wait_s=None):
        self.stats["last_ok_at"] = int(time.time())
        self.stats["last_wait_s"] = round(wait_s if wait_s is not None else time.time() - t0, 1)

    def _error_response(self, e):
        self.stats["errors"] += 1
        status = e.status if isinstance(e, UpstreamError) else 502
        body = (e.body if isinstance(e, UpstreamError) and e.body else _error_body(status, str(e)))
        log.warning("request failed: %s %s", status, e)
        return web.json_response(body, status=status)

    async def _write_error(self, resp, e, stream):
        self.stats["errors"] += 1
        status = e.status if isinstance(e, UpstreamError) else 502
        log.warning("request failed after headers were sent: %s %s", status, e)
        body = json.dumps(_error_body(status, str(e))).encode()
        if stream:
            await resp.write(b"data: " + body + b"\n\ndata: [DONE]\n\n")
        else:
            await resp.write(body)
        await resp.write_eof()


def make_app(shim: Shim):
    app = web.Application(client_max_size=64 * 1024 * 1024)  # base64 images are large
    app.on_startup.append(shim.start)
    app.on_cleanup.append(shim.stop)
    app.router.add_get("/health", shim.health)
    app.router.add_get("/v1/models", shim.models)
    app.router.add_get("/status", shim.status)
    app.router.add_get("/", shim.info_page)
    app.router.add_get("/info", shim.info_page)
    app.router.add_get("/info.json", shim.info_json)
    app.router.add_get("/budget", shim.budget_get)
    app.router.add_patch("/budget", shim.budget_update)
    app.router.add_put("/budget", shim.budget_update)
    app.router.add_post("/wake", shim.wake)
    app.router.add_post("/sleep", shim.sleep)
    app.router.add_post("/sleep/cancel", shim.sleep_cancel)
    # The same page and its calls under /v1 too, for a proxy or tunnel that
    # only passes /v1/* to the shim. The page's fetches are relative, so from
    # /v1/info they go to /v1/info.json and /v1/wake.
    app.router.add_get("/v1/info", shim.info_page)
    app.router.add_get("/v1/info.json", shim.info_json)
    app.router.add_get("/v1/status", shim.status)
    app.router.add_get("/v1/budget", shim.budget_get)
    app.router.add_patch("/v1/budget", shim.budget_update)
    app.router.add_put("/v1/budget", shim.budget_update)
    app.router.add_post("/v1/wake", shim.wake)
    app.router.add_post("/v1/sleep", shim.sleep)
    app.router.add_post("/v1/sleep/cancel", shim.sleep_cancel)
    app.router.add_post("/v1/chat/completions", lambda r: shim.generate(r, "/v1/chat/completions"))
    app.router.add_post("/v1/completions", lambda r: shim.generate(r, "/v1/completions"))
    app.router.add_post("/v1/embeddings", lambda r: shim.generate(r, "/v1/embeddings"))
    return app


def main():
    logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"),
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = Config.from_env()
    web.run_app(make_app(Shim(cfg)), host=cfg.host, port=cfg.port, access_log=None)


if __name__ == "__main__":
    main()
