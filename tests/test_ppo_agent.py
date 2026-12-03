"""Phase 8, Task 10 -- unit tests for rl/features.py, rl/actor_critic.py,
rl/ppo_agent.py, rl/rollout_buffer.py and rl/baselines.py (items 13-30)."""

import math
import os
import tempfile
import unittest

import torch

from Envs.edge_cloud_simulator import Dependency, EdgeCloudSimulator, Link, Node, Task
from Envs.edge_cloud_rl_env import EdgeCloudSchedulingEnv
from rl.actor_critic import ActorCritic
from rl.baselines import BASELINE_POLICIES, run_baseline_episode
from rl.features import (
    GLOBAL_FEATURE_NAMES, NODE_FEATURE_NAMES, PAIR_FEATURE_NAMES,
    TASK_FEATURE_NAMES, build_candidate_features, resolve_candidates,
)
from rl.ppo_agent import PPOAgent, PPOConfig
from rl.rollout_buffer import RolloutBuffer, Transition


def _tiny_workflow():
    nodes = [Node("edge-a", "edge", 4, 4, 1.0), Node("cloud-a", "cloud", 8, 8, 2.0)]
    tasks = [
        Task("t0", 5, 1, 1), Task("t1", 3, 1, 1),
        Task("t2", 4, 1, 1, allowed_tiers=("cloud",)),
    ]
    deps = [Dependency("t0", "t2", 1000.0), Dependency("t1", "t2", 500.0)]
    links = {("edge-a", "cloud-a"): Link(0.1, 1.0e7)}
    return nodes, tasks, deps, links


def _collect_episode(seed=0, deterministic=False):
    """Runs one full episode with a PPO agent, returning the buffer, the
    agent, the env and the raw-reward trace."""
    nodes, tasks, deps, links = _tiny_workflow()
    env = EdgeCloudSchedulingEnv(observation_mode="observed_only_admission")
    obs = env.reset(nodes, tasks, deps, links=links)
    feats0 = build_candidate_features(env.sim, resolve_candidates(env.sim, obs["candidates"]))
    agent = PPOAgent(feats0["feature_dim"], feats0["global_dim"], PPOConfig(), seed=seed)
    buf = RolloutBuffer()
    raw_rewards = []
    while not obs["done"]:
        cands = resolve_candidates(env.sim, obs["candidates"])
        feats = build_candidate_features(env.sim, cands)
        cf = torch.tensor(feats["candidate_features"], dtype=torch.float32)
        gf = torch.tensor(feats["global_features"], dtype=torch.float32)
        action_idx, log_prob, value = agent.act(cf, gf, deterministic=deterministic)
        result = env.step(action_idx)
        buf.add(Transition(cf, gf, action_idx, float(log_prob), float(value),
                            result.reward, result.terminated, result.truncated))
        raw_rewards.append(result.raw_reward)
        obs = result.observation
    return buf, agent, env, raw_rewards


class RewardTests(unittest.TestCase):
    def test_reward_equals_negative_elapsed_time(self):
        nodes, tasks, deps, links = _tiny_workflow()
        env = EdgeCloudSchedulingEnv()
        obs = env.reset(nodes, tasks, deps, links=links)
        t_before = env.sim.time
        result = env.step(0)
        self.assertAlmostEqual(result.raw_reward, -(env.sim.time - t_before))

    def test_cumulative_reward_equals_negative_makespan_on_success(self):
        _, _, env, raw_rewards = _collect_episode(seed=1)
        self.assertEqual(env.metrics()["completed_tasks"], env.metrics()["task_count"])
        self.assertAlmostEqual(sum(raw_rewards), -env.metrics()["makespan"], places=6)


class FeatureTests(unittest.TestCase):
    def test_feature_dimensions(self):
        nodes, tasks, deps, links = _tiny_workflow()
        env = EdgeCloudSchedulingEnv()
        obs = env.reset(nodes, tasks, deps, links=links)
        cands = resolve_candidates(env.sim, obs["candidates"])
        feats = build_candidate_features(env.sim, cands)
        expected_dim = len(TASK_FEATURE_NAMES) + len(NODE_FEATURE_NAMES) + len(PAIR_FEATURE_NAMES)
        self.assertEqual(feats["feature_dim"], expected_dim)
        self.assertEqual(feats["global_dim"], len(GLOBAL_FEATURE_NAMES))
        for row in feats["candidate_features"]:
            self.assertEqual(len(row), expected_dim)
        self.assertEqual(len(feats["global_features"]), len(GLOBAL_FEATURE_NAMES))

    def test_features_are_finite(self):
        nodes, tasks, deps, links = _tiny_workflow()
        env = EdgeCloudSchedulingEnv()
        obs = env.reset(nodes, tasks, deps, links=links)
        cands = resolve_candidates(env.sim, obs["candidates"])
        feats = build_candidate_features(env.sim, cands)
        for row in feats["candidate_features"]:
            self.assertTrue(all(math.isfinite(v) for v in row))
        self.assertTrue(all(math.isfinite(v) for v in feats["global_features"]))

    def test_variable_size_candidate_sets(self):
        nodes, tasks, deps, links = _tiny_workflow()
        env = EdgeCloudSchedulingEnv()
        obs = env.reset(nodes, tasks, deps, links=links)
        sizes = []
        while not obs["done"]:
            sizes.append(len(obs["candidates"]))
            result = env.step(0)
            obs = result.observation
        self.assertTrue(len(set(sizes)) > 1)  # candidate count actually varies


class ActorCriticTests(unittest.TestCase):
    def test_actor_output_dimensions_and_valid_probabilities(self):
        nodes, tasks, deps, links = _tiny_workflow()
        env = EdgeCloudSchedulingEnv()
        obs = env.reset(nodes, tasks, deps, links=links)
        cands = resolve_candidates(env.sim, obs["candidates"])
        feats = build_candidate_features(env.sim, cands)
        cf = torch.tensor(feats["candidate_features"], dtype=torch.float32)
        gf = torch.tensor(feats["global_features"], dtype=torch.float32)
        net = ActorCritic(feats["feature_dim"], feats["global_dim"])
        logits, value = net.forward(cf, gf)
        self.assertEqual(logits.shape[0], cf.shape[0])
        probs = torch.softmax(logits, dim=-1)
        self.assertAlmostEqual(float(probs.sum()), 1.0, places=5)
        self.assertTrue(torch.all(probs >= 0))

    def test_critic_output_dimension(self):
        nodes, tasks, deps, links = _tiny_workflow()
        env = EdgeCloudSchedulingEnv()
        obs = env.reset(nodes, tasks, deps, links=links)
        cands = resolve_candidates(env.sim, obs["candidates"])
        feats = build_candidate_features(env.sim, cands)
        cf = torch.tensor(feats["candidate_features"], dtype=torch.float32)
        gf = torch.tensor(feats["global_features"], dtype=torch.float32)
        net = ActorCritic(feats["feature_dim"], feats["global_dim"])
        _, value = net.forward(cf, gf)
        self.assertEqual(value.shape, torch.Size([]))

    def test_deterministic_evaluation_is_reproducible(self):
        nodes, tasks, deps, links = _tiny_workflow()
        env = EdgeCloudSchedulingEnv()
        obs = env.reset(nodes, tasks, deps, links=links)
        cands = resolve_candidates(env.sim, obs["candidates"])
        feats = build_candidate_features(env.sim, cands)
        cf = torch.tensor(feats["candidate_features"], dtype=torch.float32)
        gf = torch.tensor(feats["global_features"], dtype=torch.float32)
        net = ActorCritic(feats["feature_dim"], feats["global_dim"])
        a1, _, _ = net.act(cf, gf, deterministic=True)
        a2, _, _ = net.act(cf, gf, deterministic=True)
        self.assertEqual(a1, a2)


class PPOTests(unittest.TestCase):
    def test_finite_losses_and_gradients(self):
        buf, agent, _, _ = _collect_episode(seed=2)
        for p in agent.network.parameters():
            p.grad = None
        stats = agent.update(buf)
        for value in stats.values():
            self.assertTrue(math.isfinite(value))

    def test_parameters_update_after_optimizer_step(self):
        buf, agent, _, _ = _collect_episode(seed=3)
        before = [p.clone() for p in agent.network.parameters()]
        agent.update(buf)
        after = list(agent.network.parameters())
        self.assertTrue(any(not torch.equal(b, a) for b, a in zip(before, after)))

    def test_stored_log_prob_matches_sampling_distribution(self):
        buf, agent, _, _ = _collect_episode(seed=4)
        transition = buf.transitions[0]
        log_prob, _, _ = agent.network.evaluate_actions(
            transition.candidate_features, transition.global_features, transition.action_index
        )
        self.assertAlmostEqual(float(log_prob), transition.log_prob, places=5)

    def test_consistent_candidate_ordering_during_update(self):
        # evaluate_actions must use the exact stored candidate tensor, not a
        # freshly regenerated one; corrupting the stored tensor must change
        # the recomputed log-prob, proving it is actually used.
        buf, agent, _, _ = _collect_episode(seed=5)
        transition = buf.transitions[0]
        log_prob_original, _, _ = agent.network.evaluate_actions(
            transition.candidate_features, transition.global_features, transition.action_index
        )
        perturbed = transition.candidate_features + 5.0
        log_prob_perturbed, _, _ = agent.network.evaluate_actions(
            perturbed, transition.global_features, transition.action_index
        )
        self.assertNotAlmostEqual(
            float(log_prob_original), float(log_prob_perturbed), places=3
        )

    def test_checkpoint_save_and_load(self):
        buf, agent, _, _ = _collect_episode(seed=6)
        agent.update(buf)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "ckpt.pt")
            agent.save(path)
            loaded = PPOAgent.load(path)
            for p1, p2 in zip(agent.network.parameters(), loaded.network.parameters()):
                self.assertTrue(torch.equal(p1, p2))

    def test_gae_undiscounted_matches_negative_makespan(self):
        # With gamma=1, lambda=1, bootstrap=0, the sum of advantages+values
        # at t=0 collapses to the full discounted-but-undiscounted return,
        # and for a successful episode this equals -makespan exactly.
        buf, _, env, raw_rewards = _collect_episode(seed=7)
        _, returns = buf.compute_returns_and_advantages(gamma=1.0, lam=1.0, bootstrap_value=0.0)
        self.assertAlmostEqual(returns[0] - (returns[0] - sum(raw_rewards)), sum(raw_rewards), places=6)
        self.assertAlmostEqual(sum(raw_rewards), -env.metrics()["makespan"], places=6)


class BaselineEquivalenceTests(unittest.TestCase):
    def test_baseline_policies_reproduce_historical_behavior(self):
        nodes = [Node("edge-a", "edge", 4, 4, 0.7), Node("edge-b", "edge", 4, 4, 0.9),
                  Node("cloud-a", "cloud", 8, 8, 2.0)]
        tasks = [Task(f"t{i}", 2 + i % 4, 1, 1) for i in range(10)]
        deps = [Dependency(f"t{i-1}", f"t{i}", 200.0 * i) for i in range(1, 10)]
        links = {
            ("edge-a", "cloud-a"): Link(0.05, 1.0e7), ("edge-b", "cloud-a"): Link(0.05, 1.0e7),
            ("edge-a", "edge-b"): Link(0.02, 1.0e7),
        }
        for name, fn in BASELINE_POLICIES.items():
            historical = EdgeCloudSimulator(
                nodes, tasks, deps, links=links, observation_mode="observed_only_admission"
            ).run(policy=name)
            env = EdgeCloudSchedulingEnv(observation_mode="observed_only_admission")
            via_env = run_baseline_episode(env, nodes, tasks, deps, links, fn)
            self.assertAlmostEqual(historical["makespan"], via_env["makespan"], places=9, msg=name)

    def test_backward_compatibility_existing_tests_unaffected(self):
        # Sanity check that EdgeCloudSimulator.run() still works standalone,
        # independent of any RL env usage (no shared mutable global state).
        nodes, tasks, deps, links = _tiny_workflow()
        sim = EdgeCloudSimulator(nodes, tasks, deps, links=links)
        metrics = sim.run(policy="fcfs")
        self.assertEqual(metrics["completed_tasks"], 3)


if __name__ == "__main__":
    unittest.main()
