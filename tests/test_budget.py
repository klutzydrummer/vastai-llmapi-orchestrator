#!/usr/bin/env python3
"""Unit tests for shim/budget.py SpendTracker (stdlib only)."""

import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "shim"))
from budget import SpendTracker  # noqa: E402


class SpendTrackerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.state_path = os.path.join(self.tmp.name, "llm-budget.json")
        self.now = [1_760_000_000.0]

    def _tracker(self, **kw):
        defaults = dict(
            state_path=self.state_path,
            default_session_cap_usd=2.0,
            default_daily_budget_usd=5.0,
            max_session_cap_usd=10.0,
            max_daily_budget_usd=25.0,
            default_worker_dph=0.50,
            max_sample_gap_s=3600.0,
            clock=lambda: self.now[0],
        )
        defaults.update(kw)
        return SpendTracker(**defaults)

    def test_snapshot_defaults_and_caps(self):
        t = self._tracker()
        snap = t.snapshot()
        self.assertFalse(snap["active"])
        self.assertEqual(snap["sessionCostUsd"], 0.0)
        self.assertEqual(snap["sessionCapUsd"], 2.0)
        self.assertEqual(snap["dailyBudgetUsd"], 5.0)
        self.assertEqual(snap["dailySpentUsd"], 0.0)
        self.assertEqual(snap["dailyRemainingUsd"], 5.0)
        self.assertEqual(snap["maxSessionCapUsd"], 10.0)
        self.assertEqual(snap["maxDailyBudgetUsd"], 25.0)
        self.assertFalse(snap["budgetOverridden"])

    def test_accrues_session_and_daily_spend_and_hits_session_cap(self):
        t = self._tracker(default_session_cap_usd=1.0, default_daily_budget_usd=5.0)
        workers = [{"id": 101, "dph": 1.0, "gpu_name": "RTX 4090"}]
        self.assertIsNone(t.sample(workers, paused=False))
        self.assertTrue(t.snapshot()["active"])

        # Advance 30 minutes at $1/hr -> $0.50
        self.now[0] += 1800.0
        self.assertIsNone(t.sample(workers, paused=False))
        snap = t.snapshot()
        self.assertAlmostEqual(snap["sessionCostUsd"], 0.5, places=3)
        self.assertAlmostEqual(snap["dailySpentUsd"], 0.5, places=3)
        self.assertEqual(snap["gpu"], "RTX 4090")

        # Advance another 30 minutes -> $1.00 -> hits session_cap
        self.now[0] += 1800.0
        breach = t.sample(workers, paused=False)
        self.assertEqual(breach, "session_cap")

        # Pausing for cap closes session while keeping daily spend intact
        t.mark_paused_for_cap("session_cap")
        snap = t.snapshot()
        self.assertFalse(snap["active"])
        self.assertEqual(snap["sessionCostUsd"], 0.0)
        self.assertAlmostEqual(snap["dailySpentUsd"], 1.0, places=3)
        self.assertAlmostEqual(snap["dailyRemainingUsd"], 4.0, places=3)
        self.assertEqual(snap["lastReason"], "session_cap")

    def test_hits_daily_budget_and_blocks_until_raised_or_next_day(self):
        t = self._tracker(default_session_cap_usd=1.0, default_daily_budget_usd=1.5)
        workers = [{"id": 102, "dph": 1.0, "gpu_name": "RTX 3090"}]
        # Session 1: 48 min @ $1/hr -> $0.80 (under $1.00 session cap), then worker sleeps
        t.sample(workers, paused=False)
        self.now[0] += 2880.0
        self.assertIsNone(t.sample(workers, paused=False))
        t.sample([], paused=False)
        self.assertAlmostEqual(t.daily_spent(), 0.8, places=3)

        # Session 2: 42 min @ $1/hr -> +$0.70 -> $1.50 total -> hits daily_budget before $1.00 session cap
        t.sample(workers, paused=False)
        self.now[0] += 2520.0
        breach = t.sample(workers, paused=False)
        self.assertEqual(breach, "daily_budget")
        self.assertTrue(t.is_daily_exhausted())

        t.mark_paused_for_cap("daily_budget")
        self.assertTrue(t.is_daily_exhausted())

        # Raising daily budget unblocks immediately and clears daily_budget reason
        snap, post_breach = t.update_caps(session_cap_usd=2.0, daily_budget_usd=4.0)
        self.assertIsNone(post_breach)
        self.assertFalse(t.is_daily_exhausted())
        self.assertIsNone(snap["lastReason"])
        self.assertEqual(snap["dailyBudgetUsd"], 4.0)
        self.assertAlmostEqual(snap["dailyRemainingUsd"], 2.5, places=3)

        # Next UTC day resets daily spend to 0
        self.now[0] += 86400.0
        self.assertEqual(t.daily_spent(), 0.0)

    def test_update_caps_validation_persistence_and_reset(self):
        t = self._tracker()
        with self.assertRaises(ValueError):
            t.update_caps(session_cap_usd=12.0)  # above $10 ceiling
        with self.assertRaises(ValueError):
            t.update_caps(daily_budget_usd=30.0)  # above $25 ceiling
        with self.assertRaises(ValueError):
            t.update_caps(session_cap_usd=6.0, daily_budget_usd=4.0)  # session > daily
        with self.assertRaises(ValueError):
            t.update_caps(session_cap_usd=0.01)  # below $0.05 floor

        snap, _ = t.update_caps(session_cap_usd=3.5, daily_budget_usd=9.0)
        self.assertTrue(snap["budgetOverridden"])
        self.assertEqual(snap["sessionCapUsd"], 3.5)
        self.assertEqual(snap["dailyBudgetUsd"], 9.0)

        # Reloading from disk preserves overrides
        t2 = self._tracker()
        snap2 = t2.snapshot()
        self.assertTrue(snap2["budgetOverridden"])
        self.assertEqual(snap2["sessionCapUsd"], 3.5)
        self.assertEqual(snap2["dailyBudgetUsd"], 9.0)

        # Reset restores defaults
        snap3, _ = t2.update_caps(reset=True)
        self.assertFalse(snap3["budgetOverridden"])
        self.assertEqual(snap3["sessionCapUsd"], 2.0)
        self.assertEqual(snap3["dailyBudgetUsd"], 5.0)

    def test_lowering_cap_mid_session_triggers_immediate_breach(self):
        t = self._tracker(default_session_cap_usd=3.0, default_daily_budget_usd=5.0)
        workers = [{"id": 103, "dph": 1.0, "gpu_name": "RTX 4090"}]
        t.sample(workers, paused=False)
        self.now[0] += 3600.0  # $1.00 spent
        self.assertIsNone(t.sample(workers, paused=False))

        _, breach = t.update_caps(session_cap_usd=0.75, daily_budget_usd=5.0)
        self.assertEqual(breach, "session_cap")


if __name__ == "__main__":
    unittest.main()
