"""
Unit tests for PaiGen Home Security Sentinel
"""

import os
import unittest
from pathlib import Path

from paigen.security.home_sentinel import HomeSentinel, SentinelState, SecurityEvent

class TestHomeSentinel(unittest.TestCase):

    def setUp(self):
        self.sentinel = HomeSentinel.get_instance()

    def test_01_initialization(self):
        self.assertIsNotNone(self.sentinel)
        self.assertIn("home_security", self.sentinel.config)
        self.assertTrue(self.sentinel.auto_arm_enabled)

    def test_02_arm_disarm_lifecycle(self):
        # Test Arm
        self.sentinel.arm(reason="Unit test arm")
        self.assertEqual(self.sentinel.state, SentinelState.ARMED)

        status = self.sentinel.get_status()
        self.assertEqual(status["state"], "ARMED")

        # Test Disarm
        self.sentinel.disarm(reason="Unit test disarm")
        self.assertEqual(self.sentinel.state, SentinelState.DISARMED)

        status = self.sentinel.get_status()
        self.assertEqual(status["state"], "DISARMED")

    def test_03_event_callback(self):
        received_events = []
        def handler(ev: SecurityEvent):
            received_events.append(ev)

        self.sentinel.register_callback(handler)
        self.sentinel.arm(reason="Callback verification")
        self.assertTrue(any(e.event_type == "ARMED" for e in received_events))
        self.sentinel.disarm(reason="Callback verification")

    def test_04_snapshot_listing(self):
        snapshots = self.sentinel.list_snapshots(limit=5)
        self.assertIsInstance(snapshots, list)

if __name__ == "__main__":
    unittest.main()
