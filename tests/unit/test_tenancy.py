import tempfile
import unittest
from pathlib import Path

from tests.unit import _helpers  # noqa: F401
from valhalla_server.tenancy import (AuthError, Gate, KeyStore, RateLimiter, estimate_tokens,
                                     hash_key)


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


class KeyStoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.keys = KeyStore(Path(self.tmp.name) / "tenancy.db")

    def tearDown(self):
        self.keys.close()
        self.tmp.cleanup()

    def test_keys_are_hashed_and_mapped_to_tenant(self):
        key = self.keys.add_key("acme", "pilot")
        self.assertTrue(key.startswith("vls_"))
        raw = Path(self.tmp.name, "tenancy.db").read_bytes()
        self.assertNotIn(key.encode(), raw)
        row = self.keys.lookup(key)
        self.assertEqual(row["tenant"], "acme")
        self.assertEqual(row["key_hash"], hash_key(key))
        self.assertIsNone(self.keys.lookup(key + "x"))

    def test_invalid_tenant_rejected(self):
        for bad in ("", "Acme", "a b", "../x", "x" * 65):
            with self.assertRaises(ValueError):
                self.keys.add_key(bad)

    def test_revoke_and_prefix_rules(self):
        key = self.keys.add_key("acme")
        kh = hash_key(key)
        self.assertEqual(self.keys.revoke(kh[:3]), 0)  # too short
        self.assertEqual(self.keys.revoke(kh[:12]), 1)
        self.assertIsNone(self.keys.lookup(key))
        self.assertFalse(self.keys.has_active_keys())

    def test_quota_requests_and_tokens(self):
        key = self.keys.add_key("acme", quota_requests=2, quota_tokens=100)
        kh = hash_key(key)
        self.assertIsNone(self.keys.quota_exceeded(kh))
        self.keys.add_usage(kh, requests=2)
        self.assertEqual(self.keys.quota_exceeded(kh), "requests")
        self.keys.set_limits(kh[:12], quota_requests=None)
        self.assertIsNone(self.keys.quota_exceeded(kh))
        self.keys.add_usage(kh, tokens=100)
        self.assertEqual(self.keys.quota_exceeded(kh), "tokens")
        self.assertEqual(self.keys.usage(kh), {"requests": 2, "tokens": 100})


class RateLimiterTests(unittest.TestCase):
    def test_token_bucket(self):
        clock = Clock()
        rl = RateLimiter(default_per_min=60, default_burst=3, clock=clock)
        self.assertEqual([rl.allow("k")[0] for _ in range(4)], [True, True, True, False])
        ok, retry = rl.allow("k")
        self.assertFalse(ok)
        self.assertAlmostEqual(retry, 1.0, places=3)
        clock.t += 1.0
        self.assertTrue(rl.allow("k")[0])
        self.assertFalse(rl.allow("k")[0])
        self.assertTrue(rl.allow("other")[0])  # buckets are per key

    def test_per_key_override_and_disable(self):
        clock = Clock()
        rl = RateLimiter(60, 1, clock=clock)
        self.assertTrue(rl.allow("k", per_min=60, burst=2)[0])
        self.assertTrue(rl.allow("k", per_min=60, burst=2)[0])
        self.assertFalse(rl.allow("k", per_min=60, burst=2)[0])
        self.assertTrue(all(rl.allow("z", per_min=0)[0] for _ in range(100)))


class GateTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.keys = KeyStore(Path(self.tmp.name) / "tenancy.db")

    def tearDown(self):
        self.keys.close()
        self.tmp.cleanup()

    def test_open_mode_when_no_keys(self):
        p = Gate(self.keys).authenticate({})
        self.assertEqual((p.tenant, p.mode, p.admin), ("default", "open", True))

    def test_legacy_key_maps_to_default_tenant(self):
        g = Gate(self.keys, legacy_key="legacy-secret")
        with self.assertRaises(AuthError) as cm:
            g.authenticate({})
        self.assertEqual(cm.exception.status, 401)
        p = g.authenticate({"Authorization": "Bearer legacy-secret"})
        self.assertEqual((p.tenant, p.mode, p.admin), ("default", "legacy", True))
        # Legacy key keeps working after tenant keys are added.
        self.keys.add_key("acme")
        self.assertEqual(g.authenticate({"X-API-Key": "legacy-secret"}).mode, "legacy")

    def test_tenant_key_auth_401_and_429(self):
        g = Gate(self.keys, limiter=RateLimiter(60, 2, clock=Clock()))
        key = self.keys.add_key("acme", quota_requests=3)
        with self.assertRaises(AuthError) as cm:
            g.authenticate({})
        self.assertEqual(cm.exception.status, 401)
        with self.assertRaises(AuthError) as cm:
            g.authenticate({"Authorization": "Bearer wrong"})
        self.assertEqual(cm.exception.status, 401)
        p = g.authenticate({"Authorization": f"Bearer {key}"})
        self.assertEqual((p.tenant, p.mode, p.admin), ("acme", "tenant", False))
        g.admit(p); g.charge(p)
        g.admit(p); g.charge(p)
        with self.assertRaises(AuthError) as cm:  # burst 2 exhausted
            g.admit(p)
        self.assertEqual(cm.exception.status, 429)
        self.assertIsNotNone(cm.exception.retry_after)
        g.limiter = RateLimiter(60, 100)
        g.admit(p); g.charge(p)
        with self.assertRaises(AuthError) as cm:  # quota 3 used
            g.admit(p)
        self.assertEqual(cm.exception.status, 429)
        self.assertIn("requests", cm.exception.message)

    def test_estimate_tokens(self):
        self.assertEqual(estimate_tokens(""), 0)
        self.assertEqual(estimate_tokens("abcd"), 1)
        self.assertEqual(estimate_tokens("abcde"), 2)


if __name__ == "__main__":
    unittest.main()
