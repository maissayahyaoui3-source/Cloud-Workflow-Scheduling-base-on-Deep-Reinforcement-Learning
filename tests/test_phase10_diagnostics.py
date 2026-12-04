import math
import unittest

from rl.phase10_diagnostics import evaluate_rollout_diagnostics, ppo_diagnostics
from tests.test_ppo_agent import _collect_episode


class Phase10DiagnosticsTests(unittest.TestCase):
    def test_identity_and_constant_returns(self):
        result = ppo_diagnostics([0, -1], [0, -1], [1, -1], [2, 2],
                                 [0, 1], [0.4, 0.6], 0.001, 0.2)
        self.assertAlmostEqual(result["approx_kl_old_new"], 0)
        self.assertEqual(result["clip_fraction"], 0)
        self.assertEqual(result["ratio_p50"], 1)
        self.assertIsNone(result["explained_variance"])
        self.assertAlmostEqual(result["entropy_mean"], 0.5)

    def test_known_ratios_and_explained_variance(self):
        result = ppo_diagnostics([0, 0], [math.log(0.5), math.log(1.5)],
                                 [1, 3], [1, 3], [1, 3], [1, 2], 0.1, 0.2)
        self.assertAlmostEqual(result["approx_kl_old_new"], -math.log(0.75) / 2)
        self.assertEqual(result["clip_fraction"], 1)
        self.assertAlmostEqual(result["ratio_mean"], 1)
        self.assertAlmostEqual(result["explained_variance"], 1)
        self.assertAlmostEqual(result["advantage_std"], 1)

    def test_invalid_inputs_fail_explicitly(self):
        with self.assertRaises(ValueError):
            ppo_diagnostics([0], [float("nan")], [0], [0], [0], [0], 0.01, 0.2)
        with self.assertRaises(ValueError):
            ppo_diagnostics([0], [0, 1], [0], [0], [0], [0], 0.01, 0.2)

    def test_rollout_snapshot_before_and_after_update(self):
        buffer, agent, _, _ = _collect_episode(seed=42)
        before = evaluate_rollout_diagnostics(agent, buffer)
        self.assertAlmostEqual(before["ratio_mean"], 1.0, places=6)
        self.assertAlmostEqual(before["approx_kl_old_new"], 0.0, places=6)
        agent.update(buffer)
        after = evaluate_rollout_diagnostics(agent, buffer)
        self.assertTrue(math.isfinite(after["approx_kl_old_new"]))
        self.assertGreaterEqual(after["approx_kl_old_new"], 0)
        self.assertNotAlmostEqual(after["ratio_mean"], 1.0, places=7)


if __name__ == "__main__":
    unittest.main()
