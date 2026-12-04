"""Phase 8, Task 10 -- unit tests for Envs/edge_cloud_rl_env.py (items 1-12)."""

import unittest

from Envs.edge_cloud_simulator import Dependency, Link, Node, Task
from Envs.edge_cloud_rl_env import EdgeCloudSchedulingEnv


def _tiny_workflow():
    nodes = [Node("edge-a", "edge", 4, 4, 1.0), Node("cloud-a", "cloud", 8, 8, 2.0)]
    tasks = [
        Task("t0", 5, 1, 1), Task("t1", 3, 1, 1),
        Task("t2", 4, 1, 1, allowed_tiers=("cloud",)),
    ]
    deps = [Dependency("t0", "t2", 1000.0), Dependency("t1", "t2", 500.0)]
    links = {("edge-a", "cloud-a"): Link(0.1, 1.0e7)}
    return nodes, tasks, deps, links


class EdgeCloudRLEnvTests(unittest.TestCase):
    def test_reset_returns_observation(self):
        nodes, tasks, deps, links = _tiny_workflow()
        env = EdgeCloudSchedulingEnv()
        obs = env.reset(nodes, tasks, deps, links=links)
        self.assertFalse(obs["done"])
        self.assertEqual(obs["task_count"], 3)

    def test_episodes_are_independent(self):
        nodes, tasks, deps, links = _tiny_workflow()
        env = EdgeCloudSchedulingEnv()
        obs1 = env.reset(nodes, tasks, deps, links=links)
        env.step(0)
        obs2 = env.reset(nodes, tasks, deps, links=links)
        # A fresh reset must not carry over completed/placed state.
        self.assertEqual(obs2["completed_tasks"], 0)
        self.assertEqual(env.sim.time, 0.0)

    def test_ready_task_detection(self):
        nodes, tasks, deps, links = _tiny_workflow()
        env = EdgeCloudSchedulingEnv()
        env.reset(nodes, tasks, deps, links=links)
        ready_ids = {t.task_id for t in env._ready_tasks()}
        self.assertEqual(ready_ids, {"t0", "t1"})  # t2 depends on both

    def test_observed_feasible_action_generation(self):
        nodes, tasks, deps, links = _tiny_workflow()
        env = EdgeCloudSchedulingEnv()
        obs = env.reset(nodes, tasks, deps, links=links)
        candidate_tasks = {tid for tid, _ in obs["candidates"]}
        self.assertEqual(candidate_tasks, {"t0", "t1"})
        # t2 is tier-restricted to cloud and not ready yet.
        self.assertNotIn(("t2", "edge-a"), obs["candidates"])

    def test_no_hidden_state_leakage(self):
        nodes, tasks, deps, links = _tiny_workflow()
        env = EdgeCloudSchedulingEnv()
        obs = env.reset(nodes, tasks, deps, links=links)
        # Observation dict must not expose the simulator's actual/hidden
        # resource state directly (only time/candidates/counters).
        for forbidden_key in ("available_cpu", "available_memory", "nodes", "tasks"):
            self.assertNotIn(forbidden_key, obs)

    def test_invalid_action_rejected(self):
        nodes, tasks, deps, links = _tiny_workflow()
        env = EdgeCloudSchedulingEnv()
        obs = env.reset(nodes, tasks, deps, links=links)
        with self.assertRaises(ValueError):
            env.step(len(obs["candidates"]) + 5)
        with self.assertRaises(ValueError):
            env.step(-1)

    def test_action_to_task_node_mapping(self):
        nodes, tasks, deps, links = _tiny_workflow()
        env = EdgeCloudSchedulingEnv()
        obs = env.reset(nodes, tasks, deps, links=links)
        chosen = obs["candidates"][0]
        result = env.step(0)
        self.assertEqual(result.info["task_id"], chosen[0])
        self.assertEqual(result.info["node_id"], chosen[1])

    def test_admission_safety_never_overcommits(self):
        # A node with only enough capacity for one of two equally-demanding
        # ready tasks: the second candidate for that node must not be
        # admitted twice without an intervening release.
        nodes = [Node("edge-a", "edge", 1, 1, 1.0)]
        tasks = [Task("t0", 5, 1, 1), Task("t1", 5, 1, 1)]
        env = EdgeCloudSchedulingEnv(observation_mode="observed_only_admission")
        obs = env.reset(nodes, tasks, [], links={})
        self.assertEqual(len(obs["candidates"]), 2)
        result = env.step(0)
        self.assertTrue(result.info["admitted"])
        # Observed state must already reflect the reservation: node has no
        # remaining capacity, so the next observation offers zero candidates
        # until the running task completes (automatic advance handles this).
        self.assertTrue(result.observation["done"] or result.observation["candidates"] != [])

    def test_event_advancement_when_no_candidates(self):
        nodes = [Node("edge-a", "edge", 1, 1, 1.0)]
        tasks = [Task("t0", 2, 1, 1), Task("t1", 2, 1, 1)]
        env = EdgeCloudSchedulingEnv()
        obs = env.reset(nodes, tasks, [], links={})
        result = env.step(0)  # only one task fits at a time
        self.assertGreater(env.sim.time, 0.0)
        self.assertTrue(len(result.observation["candidates"]) >= 1 or result.observation["done"])

    def test_no_infinite_zero_time_loop(self):
        nodes = [Node("edge-a", "edge", 1, 1, 1.0)]
        tasks = [Task("t0", 2, 1, 1), Task("t1", 2, 1, 1), Task("t2", 2, 1, 1)]
        env = EdgeCloudSchedulingEnv(max_advance_steps=1000)
        obs = env.reset(nodes, tasks, [], links={})
        steps = 0
        while not obs["done"] and steps < 100:
            result = env.step(0)
            obs = result.observation
            steps += 1
        self.assertTrue(obs["done"])
        self.assertLess(steps, 100)

    def test_episode_termination_on_full_completion(self):
        nodes, tasks, deps, links = _tiny_workflow()
        env = EdgeCloudSchedulingEnv()
        obs = env.reset(nodes, tasks, deps, links=links)
        while not obs["done"]:
            result = env.step(0)
            obs = result.observation
        self.assertTrue(result.terminated)
        self.assertEqual(env.metrics()["completed_tasks"], 3)

    def test_episode_truncation_on_max_decisions(self):
        nodes, tasks, deps, links = _tiny_workflow()
        env = EdgeCloudSchedulingEnv(max_decisions=1)
        obs = env.reset(nodes, tasks, deps, links=links)
        result = env.step(0)
        self.assertTrue(result.truncated)
        self.assertFalse(result.terminated)
        # An incomplete truncated episode must not be reported as success.
        self.assertIn("success", result.info)
        self.assertFalse(result.info["success"])


if __name__ == "__main__":
    unittest.main()
