"""USD session and daily spend tracking + runtime cap overrides for llmapi-shim.

Stdlib only. Tracks billable Vast.ai Serverless LLM worker time at each worker's
hourly rate (`dph_total`), persists daily totals and runtime cap overrides
atomically (0600) to disk, and enforces hard NixOS/env safety ceilings.
"""

import json
import os
import time
from datetime import datetime, timedelta, timezone

MIN_BUDGET_USD = 0.05


def _utc_day(ts: float) -> str:
    return datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m-%d")


def _iso(ts):
    if ts is None:
        return None
    return datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _finite_number(val):
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    f = float(val)
    if f != f or f in (float("inf"), float("-inf")):
        return None
    return f


class SpendTracker:
    def __init__(
        self,
        state_path: str = "",
        default_session_cap_usd: float = 2.0,
        default_daily_budget_usd: float = 5.0,
        max_session_cap_usd: float = 10.0,
        max_daily_budget_usd: float = 25.0,
        default_worker_dph: float = 0.45,
        max_sample_gap_s: float = 180.0,
        clock=None,
    ):
        self.state_path = (state_path or "").strip()
        self.default_session_cap_usd = round(max(MIN_BUDGET_USD, float(default_session_cap_usd)), 2)
        self.default_daily_budget_usd = round(
            max(self.default_session_cap_usd, float(default_daily_budget_usd)), 2
        )
        self.max_session_cap_usd = round(
            max(self.default_session_cap_usd, float(max_session_cap_usd)), 2
        )
        self.max_daily_budget_usd = round(
            max(self.default_daily_budget_usd, float(max_daily_budget_usd)), 2
        )
        self.default_worker_dph = max(0.01, float(default_worker_dph))
        self.max_sample_gap_s = max(10.0, float(max_sample_gap_s))
        self._now = clock or time.time
        self._state = self._fresh()
        self._load()

    @staticmethod
    def _fresh():
        return {
            "overrides": {},
            "daily": {},
            "session": {
                "active": False,
                "started_at": None,
                "last_sample_at": None,
                "cost_usd": 0.0,
                "dph": None,
                "gpu_name": None,
                "worker_ids": [],
            },
            "last_reason": None,
        }

    def _load(self):
        if not self.state_path:
            return
        try:
            with open(self.state_path, encoding="utf-8") as f:
                raw = json.load(f)
        except (OSError, ValueError):
            return
        if not isinstance(raw, dict):
            return

        # Daily ledger
        daily = raw.get("daily")
        if isinstance(daily, dict):
            clean_daily = {}
            for k, v in daily.items():
                n = _finite_number(v)
                if isinstance(k, str) and len(k) == 10 and n is not None and n >= 0:
                    clean_daily[k] = round(n, 6)
            self._state["daily"] = clean_daily

        # Persisted cap overrides (validated against hard ceilings)
        ov = raw.get("overrides")
        if isinstance(ov, dict):
            sc = _finite_number(ov.get("session_cap_usd"))
            db = _finite_number(ov.get("daily_budget_usd"))
            eff_sc = self.default_session_cap_usd
            eff_db = self.default_daily_budget_usd
            valid = False
            if db is not None and MIN_BUDGET_USD <= db <= self.max_daily_budget_usd:
                eff_db = round(db, 2)
                valid = True
            if sc is not None and MIN_BUDGET_USD <= sc <= self.max_session_cap_usd:
                eff_sc = round(sc, 2)
                valid = True
            if valid and eff_sc <= eff_db:
                self._state["overrides"] = {
                    "session_cap_usd": eff_sc,
                    "daily_budget_usd": eff_db,
                }

        # Active session (if restarting mid-session)
        sess = raw.get("session")
        if isinstance(sess, dict) and sess.get("active") is True:
            cost = _finite_number(sess.get("cost_usd"))
            started = _finite_number(sess.get("started_at"))
            last_s = _finite_number(sess.get("last_sample_at"))
            dph = _finite_number(sess.get("dph"))
            self._state["session"] = {
                "active": True,
                "started_at": started,
                "last_sample_at": last_s,
                "cost_usd": max(0.0, cost or 0.0),
                "dph": dph if (dph is not None and dph > 0) else None,
                "gpu_name": sess.get("gpu_name") if isinstance(sess.get("gpu_name"), str) else None,
                "worker_ids": [str(x) for x in (sess.get("worker_ids") or [])][:16],
            }

        lr = raw.get("last_reason")
        if isinstance(lr, str) and lr:
            self._state["last_reason"] = lr[:64]

    def _save(self):
        if not self.state_path:
            return
        try:
            parent = os.path.dirname(os.path.abspath(self.state_path))
            if parent:
                os.makedirs(parent, exist_ok=True)
            tmp = self.state_path + ".tmp"
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(self._state, f, indent=1, sort_keys=True)
                f.write("\n")
            os.replace(tmp, self.state_path)
        except OSError:
            pass

    def _prune_daily(self, now: float):
        cutoff = _utc_day(now - 30 * 86400)
        daily = self._state["daily"]
        for k in list(daily.keys()):
            if k < cutoff:
                del daily[k]

    def effective_session_cap(self) -> float:
        ov = self._state.get("overrides") or {}
        if "session_cap_usd" in ov:
            return round(float(ov["session_cap_usd"]), 2)
        return self.default_session_cap_usd

    def effective_daily_budget(self) -> float:
        ov = self._state.get("overrides") or {}
        if "daily_budget_usd" in ov:
            return round(float(ov["daily_budget_usd"]), 2)
        return self.default_daily_budget_usd

    def is_overridden(self) -> bool:
        return bool(self._state.get("overrides"))

    def daily_spent(self, now=None) -> float:
        ts = self._now() if now is None else now
        return float(self._state["daily"].get(_utc_day(ts), 0.0))

    def daily_remaining(self, now=None) -> float:
        return max(0.0, self.effective_daily_budget() - self.daily_spent(now))

    def is_daily_exhausted(self, now=None) -> bool:
        return self.daily_spent(now) >= self.effective_daily_budget() - 1e-6

    def _close_session(self):
        self._state["session"] = {
            "active": False,
            "started_at": None,
            "last_sample_at": None,
            "cost_usd": 0.0,
            "dph": None,
            "gpu_name": None,
            "worker_ids": [],
        }

    def check_breach(self, now=None):
        """Return 'daily_budget' | 'session_cap' | None for an active session."""
        sess = self._state["session"]
        if not sess.get("active"):
            return None
        if self.daily_spent(now) >= self.effective_daily_budget() - 1e-6:
            return "daily_budget"
        if float(sess.get("cost_usd") or 0.0) >= self.effective_session_cap() - 1e-6:
            return "session_cap"
        return None

    def sample(self, active_workers, paused: bool = False):
        """Record elapsed spend for currently billable workers.

        active_workers: list of {"id": ..., "dph": float|None, "gpu_name": str|None}
        Returns 'daily_budget' | 'session_cap' | None when an active session hits a cap.
        """
        now = self._now()
        sess = self._state["session"]
        day = _utc_day(now)

        if paused or not active_workers:
            if sess["active"]:
                last_ts = sess.get("last_sample_at")
                prev_dph = sess.get("dph") or self.default_worker_dph
                if last_ts is not None and now > last_ts:
                    dt = min(now - last_ts, self.max_sample_gap_s)
                    delta = prev_dph * dt / 3600.0
                    self._state["daily"][day] = round(self._state["daily"].get(day, 0.0) + delta, 6)
                self._close_session()
                self._prune_daily(now)
                self._save()
            return None

        total_dph = 0.0
        gpu_name = None
        wids = []
        for w in active_workers:
            wid = str(w.get("id")) if w.get("id") is not None else ""
            if wid:
                wids.append(wid)
            d = _finite_number(w.get("dph"))
            if d is not None and d > 0:
                total_dph += d
            else:
                total_dph += self.default_worker_dph
            if gpu_name is None and isinstance(w.get("gpu_name"), str) and w["gpu_name"].strip():
                gpu_name = w["gpu_name"].strip()[:80]
        total_dph = round(total_dph, 4)

        if not sess["active"]:
            sess["active"] = True
            sess["started_at"] = now
            sess["last_sample_at"] = now
            sess["cost_usd"] = 0.0
            sess["dph"] = total_dph
            sess["gpu_name"] = gpu_name
            sess["worker_ids"] = wids[:16]
            if self._state.get("last_reason") == "session_cap":
                self._state["last_reason"] = None
            self._prune_daily(now)
            self._save()
        else:
            last_ts = sess.get("last_sample_at") or now
            rate = sess.get("dph") or total_dph
            dt = min(max(0.0, now - last_ts), self.max_sample_gap_s)
            delta = rate * dt / 3600.0
            sess["cost_usd"] = round(float(sess.get("cost_usd") or 0.0) + delta, 6)
            sess["last_sample_at"] = now
            sess["dph"] = total_dph
            if gpu_name:
                sess["gpu_name"] = gpu_name
            sess["worker_ids"] = wids[:16]
            if delta > 0:
                self._state["daily"][day] = round(self._state["daily"].get(day, 0.0) + delta, 6)
            self._prune_daily(now)
            self._save()

        return self.check_breach(now)

    def mark_paused_for_cap(self, reason: str):
        self._state["last_reason"] = str(reason)[:64]
        self._close_session()
        self._save()

    def clear_session_cap_reason(self):
        if self._state.get("last_reason") == "session_cap":
            self._state["last_reason"] = None
            self._save()

    def update_caps(self, session_cap_usd=None, daily_budget_usd=None, reset: bool = False):
        """Update or reset runtime spend caps within configured hard ceilings.

        Returns (snapshot_dict, breach_reason_or_None).
        """
        if reset:
            self._state["overrides"] = {}
        else:
            if session_cap_usd is None and daily_budget_usd is None:
                raise ValueError("sessionCapUsd or dailyBudgetUsd is required")
            sc = self.effective_session_cap() if session_cap_usd is None else _finite_number(session_cap_usd)
            db = self.effective_daily_budget() if daily_budget_usd is None else _finite_number(daily_budget_usd)
            if sc is None:
                raise ValueError("sessionCapUsd must be a finite number")
            if db is None:
                raise ValueError("dailyBudgetUsd must be a finite number")
            sc = round(sc, 2)
            db = round(db, 2)
            if not (MIN_BUDGET_USD <= sc <= self.max_session_cap_usd):
                raise ValueError(
                    f"sessionCapUsd must be between ${MIN_BUDGET_USD:.2f} and ${self.max_session_cap_usd:.2f}"
                )
            if not (MIN_BUDGET_USD <= db <= self.max_daily_budget_usd):
                raise ValueError(
                    f"dailyBudgetUsd must be between ${MIN_BUDGET_USD:.2f} and ${self.max_daily_budget_usd:.2f}"
                )
            if sc > db:
                raise ValueError("sessionCapUsd cannot exceed dailyBudgetUsd")
            self._state["overrides"] = {
                "session_cap_usd": sc,
                "daily_budget_usd": db,
            }

        if not self.is_daily_exhausted() and self._state.get("last_reason") == "daily_budget":
            self._state["last_reason"] = None
        self._save()
        return self.snapshot(), self.check_breach()

    def snapshot(self):
        now = self._now()
        sess = self._state["session"]
        spent = self.daily_spent(now)
        daily_cap = self.effective_daily_budget()
        session_cap = self.effective_session_cap()
        return {
            "active": bool(sess.get("active")),
            "dph": round(float(sess["dph"]), 4) if sess.get("dph") is not None else None,
            "gpu": sess.get("gpu_name"),
            "sessionCostUsd": round(float(sess.get("cost_usd") or 0.0), 4),
            "sessionCapUsd": session_cap,
            "dailySpentUsd": round(spent, 4),
            "dailyBudgetUsd": daily_cap,
            "dailyRemainingUsd": round(max(0.0, daily_cap - spent), 4),
            "defaultSessionCapUsd": self.default_session_cap_usd,
            "defaultDailyBudgetUsd": self.default_daily_budget_usd,
            "maxSessionCapUsd": self.max_session_cap_usd,
            "maxDailyBudgetUsd": self.max_daily_budget_usd,
            "budgetOverridden": self.is_overridden(),
            "lastReason": self._state.get("last_reason"),
            "startedAt": _iso(sess.get("started_at")) if sess.get("active") else None,
        }
